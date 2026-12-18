"""
blade30_tiler.py — turn Blade30 full-resolution frames into labelled 224 px
patch coordinates for a clean / contamination / defect patch classifier.

Reads (never writes):
    Blade30_Dataset/Blade_N/<frame>_<uuid>.jpg     full-res frames (~5456x3632)
    Blade30_Dataset/Blade_N/<frame>_<uuid>.json    LabelMe polygons
    Blade30_Dataset/Blade_N/mask/<stem>.png         low-res blade mask
    Scripts/blade30_corrections.json               manual polygon fixes
    Scripts/blade30_dedup_export_corrections_1.csv dedup feature ids + tags

The export CSV carries bboxes but not polygons, so polygons are re-read from
the LabelMe files through blade30_qc.load_annotations (which applies the same
corrections file the export was built from) and joined on instance_id.

Staged, as the session brief asks:
    --stage load        load + validate + counts, frame-level exclusions (1-2)
    --stage blade       tile one blade (--blade, default 2) -> <out>/smoke_blade_N (3)
    --stage full        full run -> <out>                                 (4)

Exclusion rules (each toggleable; see the --no-r* flags):
    R1  tag extension frames (X minus<n> / plus<n>): the source left that
        feature's geometry unlabelled there, so every tile that is not an
        annotation positive (background, partial) is excluded. Positives of
        features labelled on that frame are kept ("keep positives only",
        decided 2026-12-01: dropping the frames outright would remove 8
        features, 2 of them severe).
    R2  blade 9: unlabelled painted text, so no clean-pool tiles (background
        or Clean add-on); its defect / contamination positives are kept.
    R3  blades 8 and 30: no annotations, unknown status; excluded entirely.
    R4  not an exclusion: union_incomplete=True on patches of features that
        are edge-truncated in every frame.
    R5  known-bad masks (MASK_OVERRIDES): frame not grid-tiled; one patch
        centred on each listed polygon instead. OFF by default (opt in with
        --mask-overrides): the baseline run keeps one patch size and one
        --pos-frac everywhere, so Blade_22 frame 1 is grid-tiled with its
        (wrong) mask like any other frame.
    R6  elongation relief (OFF by default; opt in with --elongation-relief).
        A long, narrow polygon (a trailing-edge crack ~13 px wide) can cross a
        whole tile yet cover well under --pos-frac of it. For each (tile,
        polygon) pair the coverage threshold becomes
            pos_frac * (1 - a + a * exp(-r / R)),
        r = (major axis of the polygon's piece inside the tile: the farthest
        pair of its hull points) / (the polygon's mean thickness, 2 * area /
        perimeter of the WHOLE polygon). Thickness is a property of the label,
        so the tile edge never truncates it and no boundary exception is
        needed; compact blobs get r ~ 2 and almost no relief. a (--elong-a,
        0.75) sets the floor (1 - a); R (--elong-R, 34.5) is the decay scale,
        set as the largest round value at which every severe feature yields a
        patch at stride 112, blade mask 25 %, pos-frac 10 % (Blade_17:Jminus1
        qualifies for R <= ~52). Applies to every bucket.
    partial  (not toggleable) the tile overlaps an annotation, but below
        --pos-frac for all of them: neither a positive nor background (§6).

Usage (NU_CIVE7150 env):
    python blade30_tiler.py --stage load
    python blade30_tiler.py --stage blade --blade 2
    python blade30_tiler.py --stage full [--stride 112]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from PIL import Image
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import blade30_qc as qc  # noqa: E402  (LabelMe loader + corrections)

DEFAULT_EXPORT = HERE / "blade30_dedup_export_corrections_1.csv"
DEFAULT_OUT = HERE.parent / "Blade30_Tiles"

# --------------------------------------------------------------------------
# Label -> bucket (brief §3). Anything not listed raises, so a new label in
# the export can never fall silently into a default bucket.
# --------------------------------------------------------------------------

SEVERE = {
    "leading edge;erosion;continuous or deep",
    "leading edge;erosion;spotty or laminate",
    "trailing edge;crack;deep",
    "surface;burn damage;deep",
}
SCHEDULE = {
    "leading edge;erosion;coating or lep only",
    "leading edge;erosion;eroded tip",
    "trailing edge;crack;superficial",
    "surface;crack or laminate defect;superficial",
    "surface;burn damage;superficial",
    "surface;coating damage;superficial",
    "add-on;lps;worn or burnt",
    "add-on;lps;other",
}
CONTAMINATION = {
    "surface;contamination;dirt",
    "surface;contamination;other",
}
# Intact hardware. The three markings labels carry no ';ok' suffix in the
# data, so this is an explicit list rather than a pattern.
CLEAN_ADDON = {
    "add-on;lps;ok",
    "add-on;markings;cog",
    "add-on;markings;lifting point",
    "add-on;markings;text",
    "add-on;serration;ok",
    "add-on;dynotail;ok",
    "add-on;drainhole;ok",
    "add-on;tip;ok",
    "add-on;vg;ok",
}

# Highest first. "background" is never an annotation bucket; it is what an
# on-blade tile with no polygon overlap at all becomes.
PRECEDENCE = ["Severe", "Schedule", "Contamination", "Clean add-on", "background"]

# Brief §3 self-check: (features, annotations) per bucket.
EXPECTED = {
    "Severe": (11, 16),
    "Schedule": (51, 77),
    "Contamination": (55, 100),
    "Clean add-on": (93, 214),
}
EXPECTED_TOTAL = (210, 407)
EXPECTED_BLADES = 28
EXPECTED_ABSENT = {8, 30}


def bucket_of(label):
    """Map a normalised 'location;category;subtype' label to its bucket."""
    if label in SEVERE:
        return "Severe"
    if label in SCHEDULE:
        return "Schedule"
    if label in CONTAMINATION:
        return "Contamination"
    if label in CLEAN_ADDON:
        return "Clean add-on"
    raise ValueError(f"label {label!r} has no bucket in the brief's mapping")


def task_class(bucket):
    """3-way task class: Severe/Schedule -> defect, Clean add-on/background -> clean."""
    return {"Severe": "defect", "Schedule": "defect",
            "Contamination": "contamination",
            "Clean add-on": "clean", "background": "clean"}[bucket]


# --------------------------------------------------------------------------
# Known-bad masks (rule R5).
#
# The mask on these frames is wrong in a way the tiler cannot detect on its
# own, so the frame is not grid-tiled at all: blade_frac would be meaningless,
# and every "background" tile would come from wherever the bad mask points
# (on Blade_22 frame 1 that is sky). Instead the tiler emits exactly one
# 224 px patch centred on the centroid of each listed polygon, flagged
# mask_override=True. This is a short-term stand-in until the mask is fixed.
#
# Disabled in the baseline (2026-12-01, user decision): pass --mask-overrides
# to apply it. Without it, these frames are tiled normally and the bad mask's
# effect is reported (see known_bad_mask_patches in the summary).
# --------------------------------------------------------------------------

MASK_OVERRIDES = {
    # Mask covers a patch of sky on the left of the frame; the blade, and the
    # 'surface;coating damage;superficial' polygon near the top centre, lie
    # entirely outside it (mask value 0 at the polygon centroid).
    "Blade_22/1_93e9e32f-039e-4508-b8bb-ca453e5c9888": {
        "polygons": ["Blade_22/1_93e9e32f-039e-4508-b8bb-ca453e5c9888#0"],
        "note": "mask on wrong side of blade; one centred patch per polygon",
    },
}

# Tolerance (px) for "polygon touches the image edge" in R4. 20 px reproduces
# the brief's 12 features; the count is flat from 20 to 50 px (next gap: 97 px).
EDGE_TOL = 20.0

# R1 tag grammar: <letters>[minus<n>[ish]][plus<n>[ish]]
EXT_TAG_RE = re.compile(
    r"^(?P<base>[A-Za-z]+?)"
    r"(?:minus(?P<minus>\d+)(?:ish)?)?"
    r"(?:plus(?P<plus>\d+)(?:ish)?)?$"
)


# --------------------------------------------------------------------------
# Stage 1: load + validate
# --------------------------------------------------------------------------

def load_frames(root):
    """One row per image on disk, with frame number and full-res size.

    Every image must have a mask (brief §5.1: fail loudly, never substitute).
    """
    index = qc.load_index(root, verbose=False)
    missing = index.loc[index["mask_path"].isna(), "image_id"].tolist()
    if missing:
        raise FileNotFoundError(f"{len(missing)} image(s) have no blade mask, e.g. {missing[:5]}")
    index["frame"] = index["stem"].str.extract(r"^(\d+)_")[0].astype(int)
    sizes = []
    for p in index["img_path"]:
        with Image.open(p) as im:          # header only; pixels are not decoded
            sizes.append(im.size)
    index["img_w"] = [s[0] for s in sizes]
    index["img_h"] = [s[1] for s in sizes]
    return index.sort_values(["blade_no", "frame"]).reset_index(drop=True)


def load_annotations(index, export_path):
    """Export rows joined to their polygons, plus bucket / severity columns."""
    exp = pd.read_csv(export_path)
    exp["tag"] = exp["tag"].fillna("")
    poly = qc.load_annotations(index, verbose=False)
    poly["instance_id"] = poly["image_id"] + "#" + poly["shape_idx"].astype(str)

    only_exp = set(exp["instance_id"]) - set(poly["instance_id"])
    only_poly = set(poly["instance_id"]) - set(exp["instance_id"])
    if only_exp or only_poly:
        raise ValueError(f"export and LabelMe files disagree: {len(only_exp)} instance(s) "
                         f"only in the export, {len(only_poly)} only in the JSON "
                         f"(e.g. {sorted(only_exp | only_poly)[:5]})")

    ann = exp.merge(poly[["instance_id", "image_id", "points"]], on="instance_id",
                    validate="one_to_one")
    ann = ann.merge(index[["image_id", "img_w", "img_h"]], on="image_id", how="left")
    ann["bucket"] = ann["label"].map(bucket_of)
    ann["severity"] = ann["bucket"].where(ann["bucket"].isin(["Severe", "Schedule"]))
    return ann.sort_values(["blade_no", "frame", "shape_idx"]).reset_index(drop=True)


def bucket_counts(ann):
    g = ann.groupby("bucket")
    return pd.DataFrame({"features": g["feature_id"].nunique(),
                         "annotations": g.size()}).reindex(list(EXPECTED))


def validate_counts(ann, index):
    """Acceptance check 1 (brief §9.1). Raises on any mismatch."""
    problems = []
    got = bucket_counts(ann)
    for b, (nf, na) in EXPECTED.items():
        if (got.loc[b, "features"], got.loc[b, "annotations"]) != (nf, na):
            problems.append(f"{b}: got {got.loc[b].tolist()}, expected [{nf}, {na}]")
    tot = (ann["feature_id"].nunique(), len(ann))
    if tot != EXPECTED_TOTAL:
        problems.append(f"total: got {tot}, expected {EXPECTED_TOTAL}")
    blades = set(ann["blade_no"])
    absent = set(index["blade_no"]) - blades
    if len(blades) != EXPECTED_BLADES or absent != EXPECTED_ABSENT:
        problems.append(f"blades: {len(blades)} annotated, absent {sorted(absent)}")
    if (ann["feature_n_labels"] != 1).any():
        problems.append("some feature carries more than one label")
    if ann.groupby("feature_id")["label"].nunique().max() != 1:
        problems.append("feature_n_labels column is stale: a feature_id mixes labels")
    if problems:
        raise AssertionError("count check failed:\n  " + "\n  ".join(problems))
    return got


# --------------------------------------------------------------------------
# Stage 2 (frame level): resolve exclusion rules to frames / features
# --------------------------------------------------------------------------

def resolve_extension_frames(ann, index):
    """R1: frames the source left unlabelled although they hold the feature.

    The extension count is parsed from the tag, but every result is keyed on
    feature_id (never on a 'base letter': Blade_20:A and Blade_20:Aplus1 are
    different features). minus<n> counts back from the feature's first
    labelled frame, plus<n> forward from its last. Frame numbers are the
    dataset's own frame numbers; a resolved frame with no image on disk is
    kept in the table with on_disk=False.
    """
    have = set(zip(index["blade_no"], index["frame"]))
    rows = []
    tagged = ann[ann["tag"].str.contains("minus|plus", case=False)]
    for fid, g in tagged.groupby("feature_id", sort=True):
        tags = g["tag"].unique()
        if len(tags) != 1:
            raise ValueError(f"{fid}: several tags {tags}")
        m = EXT_TAG_RE.match(tags[0])
        if not m or not (m["minus"] or m["plus"]):
            raise ValueError(f"{fid}: cannot parse extension tag {tags[0]!r}")
        blade, lo, hi = int(g["blade_no"].iloc[0]), g["frame"].min(), g["frame"].max()
        back = range(lo - int(m["minus"] or 0), lo)
        fwd = range(hi + 1, hi + 1 + int(m["plus"] or 0))
        for direction, frames in (("minus", back), ("plus", fwd)):
            for f in frames:
                rows.append({"blade_no": blade, "frame": f, "ext_of": fid,
                             "direction": direction, "bucket": g["bucket"].iloc[0],
                             "on_disk": (blade, f) in have})
    return pd.DataFrame(rows)


def r1_conflicts(ext, ann):
    """Extension frames that also carry annotations of their own, and the
    features that would vanish entirely if those frames were dropped."""
    labelled = (ann.groupby(["blade_no", "frame"])["feature_id"]
                   .agg(lambda s: sorted(set(s))).rename("labelled_here"))
    clash = ext.merge(labelled, on=["blade_no", "frame"])
    ext_set = set(zip(ext["blade_no"], ext["frame"]))
    obs = ann.groupby("feature_id").apply(
        lambda g: all((b, f) in ext_set for b, f in zip(g["blade_no"], g["frame"])),
        include_groups=False)
    lost = (ann[ann["feature_id"].isin(obs[obs].index)]
              .groupby("feature_id")
              .agg(blade_no=("blade_no", "first"), bucket=("bucket", "first"),
                   frames=("frame", lambda s: sorted(set(s)))))
    return clash, lost


def touches_edge(points, w, h, tol=EDGE_TOL):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs) <= tol or min(ys) <= tol or max(xs) >= w - tol or max(ys) >= h - tol


def union_incomplete_features(ann):
    """R4: multi-frame features that are edge-truncated in every frame."""
    a = ann.assign(edge=[touches_edge(p, w, h) for p, w, h in
                         zip(ann["points"], ann["img_w"], ann["img_h"])])
    g = a.groupby("feature_id")
    out = pd.DataFrame({"n_frames": g["image_id"].nunique(), "all_edge": g["edge"].all(),
                        "bucket": g["bucket"].first()})
    return out[(out["n_frames"] > 1) & out["all_edge"]].sort_values("n_frames", ascending=False)


def mask_override_frames(index, ann):
    """R5: check every MASK_OVERRIDES entry names a real frame and polygon."""
    rows = []
    for image_id, spec in MASK_OVERRIDES.items():
        if image_id not in set(index["image_id"]):
            raise ValueError(f"MASK_OVERRIDES: no image {image_id}")
        on_frame = set(ann.loc[ann["image_id"] == image_id, "instance_id"])
        for iid in spec["polygons"]:
            if iid not in on_frame:
                raise ValueError(f"MASK_OVERRIDES: {iid} is not a polygon on {image_id}")
        unlisted = on_frame - set(spec["polygons"])
        if unlisted:
            raise ValueError(f"MASK_OVERRIDES: {image_id} has polygons not listed: {unlisted}")
        rows.append({"image_id": image_id, "n_polygons": len(spec["polygons"]),
                     "note": spec["note"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Masks (used from Stage 3 on; here only validated)
# --------------------------------------------------------------------------

def load_mask(mask_path):
    """Binary blade mask at its native (low) resolution.

    Two encodings exist in the dataset: blades 12-15 and 21-30 store clean
    0/255 PNGs at 600x400; blades 1-11 and 16-20 store 300x200 PNGs whose
    values carry lossy-compression noise around 0 and 255. Both are cut at
    128. This binarises a mask that already exists; it is not a substitute
    segmentation.

    Masks map onto the full-res frame with separate x and y scale factors.
    Blade 15's frames are 5184x3888 (4:3) while its masks are 600x400 (3:2);
    checked visually, they align when stretched per axis.
    """
    p = Path(mask_path)
    if not p.is_file():
        raise FileNotFoundError(f"blade mask missing: {p}")
    with Image.open(p) as m:
        a = np.asarray(m.convert("L"))
    return a >= 128


def survey_masks(index):
    rows = []
    for r in index.itertuples():
        with Image.open(r.mask_path) as m:
            a = np.asarray(m.convert("L"))
        rows.append({"blade_no": r.blade_no, "mask_w": a.shape[1], "mask_h": a.shape[0],
                     "binary": bool(np.isin(a, (0, 255)).all()),
                     "ambiguous_frac": float(((a > 32) & (a < 224)).mean()),
                     "aspect_err": abs(a.shape[1] / a.shape[0] - r.img_w / r.img_h),
                     "blade_frac": float((a >= 128).mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Stage 3/4: tiling and label assignment
# --------------------------------------------------------------------------

DEFECT = {"Severe", "Schedule"}
CLEAN_POOL = {"background", "Clean add-on"}
R3_BLADES = {8, 30}
R2_BLADE = 9
RANK = {b: i for i, b in enumerate(PRECEDENCE)}

MANIFEST_COLUMNS = [
    # brief §8, in order
    "patch_id", "blade_no", "frame", "image_path", "x0", "y0", "x1", "y1",
    "blade_frac", "bucket", "severity", "label", "feature_ids", "n_features",
    "union_incomplete", "excluded_by", "fold_blade", "fold_feature",
    # extras
    "task_class",       # defect / contamination / clean (3-way target)
    "pos_feature_ids",  # features meeting --pos-frac (subset of feature_ids)
    "pos_cover",        # tile-area fraction inside the winning polygon
    "mask_override",    # True for R5 centred patches
]


def add_geometry(ann):
    """Shapely polygon per annotation; invalid outlines are repaired with
    make_valid (the count is reported, never hidden)."""
    geoms, n_fixed = [], 0
    for pts in ann["points"]:
        g = Polygon(pts)
        if not g.is_valid:
            g = shapely.make_valid(g)
            n_fixed += 1
        geoms.append(g)
    out = ann.assign(geom=geoms)
    out.attrs["n_repaired"] = n_fixed
    return out


def overlap_matrix(starts, patch, n_mask, full):
    """Overlap length between each tile interval [s, s + patch) and each mask
    pixel's footprint [j, j + 1) * full / n_mask, in full-res pixels."""
    edges = np.arange(n_mask + 1) * (full / n_mask)
    lo = np.maximum(starts[:, None], edges[None, :-1])
    hi = np.minimum(starts[:, None] + patch, edges[None, 1:])
    return np.clip(hi - lo, 0.0, None)


def blade_fraction(mask, xs, ys, patch, w, h):
    """Exact area fraction of every grid tile covered by the (upsampled)
    mask, as a (len(ys), len(xs)) array. Separable, so no full-res mask is
    ever built; x and y scale independently (Blade 15)."""
    ax = overlap_matrix(xs, patch, mask.shape[1], w)
    ay = overlap_matrix(ys, patch, mask.shape[0], h)
    return ay @ mask.astype(np.float64) @ ax.T / float(patch * patch)


def cover_matrix(boxes, sub, patch):
    """(n_tiles, n_polys) fraction of each tile's area inside each polygon."""
    cov = np.zeros((len(boxes), len(sub)))
    for j, g in enumerate(sub["geom"]):
        hit = shapely.intersects(boxes, g)
        if hit.any():
            cov[hit, j] = shapely.area(shapely.intersection(boxes[hit], g)) / float(patch * patch)
    return cov


def mean_thickness(geom):
    """2 * area / perimeter: the width of a long, thin strip (and the radius of
    a disc). Computed on the whole polygon, never on a tile's piece of it."""
    return 2.0 * geom.area / geom.length if geom.length > 0 else 0.0


def clipped_major(boxes, geom):
    """Major axis of geom inside each box: the farthest pair of points of the
    clipped piece's convex hull (a diameter, so it is exact for any shape)."""
    out = np.zeros(len(boxes))
    for k, h in enumerate(shapely.convex_hull(shapely.intersection(boxes, geom))):
        c = shapely.get_coordinates(h)
        if len(c) > 1:
            d = ((c[:, None, :] - c[None, :, :]) ** 2).sum(-1)
            out[k] = math.sqrt(d.max())
    return out


def relief_factor(r, a, R):
    """R6 multiplier on --pos-frac: 1 for r = 0, falling to (1 - a)."""
    return 1.0 - a + a * np.exp(-np.asarray(r, float) / R)


def elongation_ratio(cov, boxes, sub):
    """(n_tiles, n_polys) r for every pair with partial coverage (0 elsewhere)."""
    r = np.zeros_like(cov)
    for j, g in enumerate(sub["geom"]):
        t = np.flatnonzero(cov[:, j] > 0)
        w = mean_thickness(g)
        if t.size and w > 0:
            r[t, j] = clipped_major(boxes[t], g) / w
    return r


def threshold_matrix(cov, boxes, sub, args):
    """Per-(tile, polygon) coverage threshold: --pos-frac, relaxed by R6 when
    on. Only pairs that could change outcome (between the floor and --pos-frac)
    are measured, so turning R6 on never alters an already-qualifying tile."""
    thr = np.full_like(cov, args.pos_frac)
    if not getattr(args, "r6", False) or not cov.size:
        return thr
    band = (cov >= args.pos_frac * (1 - args.elong_a)) & (cov < args.pos_frac)
    if band.any():
        r = elongation_ratio(np.where(band, cov, 0.0), boxes, sub)
        thr[band] = args.pos_frac * relief_factor(r[band], args.elong_a, args.elong_R)
    return thr


def classify(cov_row, sub, pos_frac, thr_row=None):
    """Bucket-precedence label for one tile (brief §6).

    Returns bucket, label, pos_cover, feature_ids (any overlap), and
    pos_feature_ids (overlap >= pos_frac). Within the winning bucket the
    polygon covering most of the tile supplies the label; instance_id breaks
    exact ties so the result never depends on row order.
    """
    hit = np.flatnonzero(cov_row > 0)
    feats = sorted(set(sub["feature_id"].iloc[hit]))
    thr = np.full(len(cov_row), pos_frac) if thr_row is None else thr_row
    qual = [j for j in hit if cov_row[j] >= thr[j]]
    pos_feats = sorted(set(sub["feature_id"].iloc[qual]))
    if qual:
        j = min(qual, key=lambda j: (RANK[sub["bucket"].iloc[j]], -cov_row[j],
                                     sub["instance_id"].iloc[j]))
        return sub["bucket"].iloc[j], sub["label"].iloc[j], float(cov_row[j]), feats, pos_feats
    if hit.size:
        return "partial", None, 0.0, feats, pos_feats
    return "background", None, 0.0, feats, pos_feats


def exclusion(blade_no, frame_key, bucket, args, ext_frames):
    """First rule that removes this tile from the manifest, else None."""
    if args.r3 and blade_no in R3_BLADES:
        return "R3"
    if args.r1 and frame_key in ext_frames and bucket in ("background", "partial"):
        return "R1"
    if args.r2 and blade_no == R2_BLADE and bucket in CLEAN_POOL:
        return "R2"
    if bucket == "partial":
        return "partial"
    return None


def _row(rec, x0, y0, patch, bf, bucket, label, pos_cover, feats, pos_feats,
         excluded_by, r4, override=False):
    return {
        "patch_id": f"B{rec.blade_no:02d}_F{rec.frame:03d}_x{x0:04d}_y{y0:04d}"
                    + ("_c" if override else ""),
        "blade_no": int(rec.blade_no), "frame": int(rec.frame),
        "image_path": f"{rec.blade}/{Path(rec.img_path).name}",
        "x0": int(x0), "y0": int(y0), "x1": int(x0 + patch), "y1": int(y0 + patch),
        "blade_frac": round(float(bf), 6),
        "bucket": bucket,
        "severity": bucket if bucket in DEFECT else None,
        "label": label,
        "feature_ids": feats, "n_features": len(feats),
        "union_incomplete": any(f in r4 for f in feats),
        "excluded_by": excluded_by,
        "task_class": task_class(bucket) if bucket != "partial" else None,
        "pos_feature_ids": pos_feats,
        "pos_cover": round(pos_cover, 6),
        "mask_override": override,
    }


def override_patches(rec, sub, mask, args, r4):
    """R5: one patch centred on each listed polygon's centroid, clamped to the
    image. Its bucket is the polygon's own, whatever --pos-frac says: the
    point is to keep the feature, and the tiny polygon on Blade_22 frame 1
    (1.7k px^2) could never reach 25 % of a 224 px tile anyway."""
    P = args.patch
    rows = []
    for iid in MASK_OVERRIDES[rec.image_id]["polygons"]:
        a = sub[sub["instance_id"] == iid].iloc[0]
        c = a["geom"].centroid
        x0 = int(min(max(round(c.x - P / 2), 0), rec.img_w - P))
        y0 = int(min(max(round(c.y - P / 2), 0), rec.img_h - P))
        bf = blade_fraction(mask, np.array([x0]), np.array([y0]), P, rec.img_w, rec.img_h)[0, 0]
        cov = cover_matrix(shapely.box([x0], [y0], [x0 + P], [y0 + P]), sub, P)[0]
        feats = sorted(set(sub["feature_id"][cov > 0]))
        j = list(sub["instance_id"]).index(iid)
        rows.append(_row(rec, x0, y0, P, bf, a["bucket"], a["label"], float(cov[j]),
                         feats, [a["feature_id"]], None, r4, override=True))
    return rows


def tile_frames(index, ann, args):
    """All patches (emitted + excluded) for the frames in ``index``.

    Returns (patches DataFrame, per-frame log DataFrame). Tiles below
    --min-blade-frac are not rows anywhere (they are sky / ground); they are
    only counted in the log.
    """
    P, S = args.patch, args.stride
    ext = resolve_extension_frames(ann, index)
    ext_frames = set(zip(ext["blade_no"], ext["frame"])) if len(ext) else set()
    r4 = set(union_incomplete_features(ann).index)
    by_image = {k: g.reset_index(drop=True) for k, g in ann.groupby("image_id")}
    empty = ann.iloc[:0]

    rows, log = [], []
    for rec in index.itertuples(index=False):
        sub = by_image.get(rec.image_id, empty)
        mask = load_mask(rec.mask_path)
        key = (rec.blade_no, rec.frame)
        entry = {"image_id": rec.image_id, "blade_no": rec.blade_no, "frame": rec.frame,
                 "r1_frame": key in ext_frames, "n_grid": 0, "n_low_blade": 0, "r5": False}

        if args.r5 and rec.image_id in MASK_OVERRIDES:
            new = override_patches(rec, sub, mask, args, r4)
            rows += new
            entry.update(r5=True, n_rows=len(new))
            log.append(entry)
            continue

        xs = np.arange(0, rec.img_w - P + 1, S)
        ys = np.arange(0, rec.img_h - P + 1, S)
        bf = blade_fraction(mask, xs, ys, P, rec.img_w, rec.img_h)
        iy, ix = np.nonzero(bf >= args.min_blade_frac)       # row-major: y, then x
        entry.update(n_grid=bf.size, n_low_blade=int(bf.size - iy.size))
        x0s, y0s = xs[ix], ys[iy]
        boxes = shapely.box(x0s, y0s, x0s + P, y0s + P)
        cov = cover_matrix(boxes, sub, P) if len(sub) else np.zeros((len(boxes), 0))
        thr = threshold_matrix(cov, boxes, sub, args)

        for t in range(len(boxes)):
            bucket, label, pc, feats, pos = classify(cov[t], sub, args.pos_frac, thr[t])
            rows.append(_row(rec, x0s[t], y0s[t], P, bf[iy[t], ix[t]], bucket, label, pc,
                             feats, pos, exclusion(rec.blade_no, key, bucket, args, ext_frames),
                             r4))
        entry["n_rows"] = len(boxes)
        log.append(entry)

    df = pd.DataFrame(rows, columns=[c for c in MANIFEST_COLUMNS
                                     if c not in ("fold_blade", "fold_feature")])
    return df, pd.DataFrame(log)


# --------------------------------------------------------------------------
# Fold assignment (brief §7)
# --------------------------------------------------------------------------

def _greedy_pack(items, n_folds, preset=None):
    """Assign items to folds. ``items`` is a list of (key, n_defect, n_total)
    already in packing order. An item carrying defects goes to the fold with
    the fewest defect features (ties: fewest features, lowest index); an item
    with none goes to the fold with the fewest features (ties: fewest defect
    features, lowest index)."""
    load = [[0, 0] for _ in range(n_folds)]
    out = dict(preset or {})
    for key, d, t in items:
        if key in out:
            k = out[key]
        elif d:
            k = min(range(n_folds), key=lambda k: (load[k][0], load[k][1], k))
        else:
            k = min(range(n_folds), key=lambda k: (load[k][1], load[k][0], k))
        out[key] = k
        load[k][0] += d
        load[k][1] += t
    return out


def assign_blade_folds(ann, index, n_folds, seed, include_r3):
    """fold_blade: severe blades first, one per fold, then greedy packing."""
    rng = np.random.default_rng([seed, 1])
    g = ann.groupby("blade_no")
    stats = pd.DataFrame({
        "severe": g.apply(lambda d: d.loc[d["bucket"] == "Severe", "feature_id"].nunique(),
                          include_groups=False),
        "defect": g.apply(lambda d: d.loc[d["bucket"].isin(DEFECT), "feature_id"].nunique(),
                          include_groups=False),
        "total": g["feature_id"].nunique(),
    })
    if include_r3:
        for b in sorted(R3_BLADES & set(index["blade_no"])):
            stats.loc[b] = 0
    stats = stats.sort_index()
    stats["tb"] = rng.permutation(len(stats))

    sev = stats[stats["severe"] > 0].sort_values(["severe", "defect", "tb"],
                                                  ascending=[False, False, True])
    if len(sev) > n_folds:
        raise ValueError(f"{len(sev)} severe blades cannot go to {n_folds} distinct folds")
    fold_order = rng.permutation(n_folds)
    preset = {b: int(fold_order[i]) for i, b in enumerate(sev.index)}
    rest = stats.drop(sev.index).sort_values(["defect", "total", "tb"],
                                             ascending=[False, False, True])
    items = ([(b, int(sev.at[b, "defect"]), int(sev.at[b, "total"])) for b in sev.index]
             + [(b, int(r.defect), int(r.total)) for b, r in rest.iterrows()])
    return _greedy_pack(items, n_folds, preset), stats


def feature_components(ann, patch):
    """Group features that could ever share a tile, so check 3 (no feature in
    two fold_feature folds) holds for any stride. Two polygons on one frame
    can both touch a patch x patch box only if their distance is below
    patch * sqrt(2); such features are merged (union-find). Independent of
    stride and grid, so smoke-test and full-run folds agree."""
    parent = {f: f for f in ann["feature_id"].unique()}

    def find(f):
        while parent[f] != f:
            parent[f] = parent[parent[f]]
            f = parent[f]
        return f

    link = patch * math.sqrt(2)
    for _, g in ann.groupby("image_id"):
        geoms, fids = list(g["geom"]), list(g["feature_id"])
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if fids[i] != fids[j] and shapely.distance(geoms[i], geoms[j]) <= link:
                    a, b = find(fids[i]), find(fids[j])
                    if a != b:
                        parent[max(a, b)] = min(a, b)
    return {f: find(f) for f in parent}


def assign_feature_folds(ann, index, patch, n_folds, seed):
    """fold_feature: components of features packed greedily; frames (for
    background tiles) dealt round-robin after a seeded shuffle."""
    comp = feature_components(ann, patch)
    a = ann.assign(comp=ann["feature_id"].map(comp))
    g = a.groupby("comp")
    stats = pd.DataFrame({
        "defect": g.apply(lambda d: d.loc[d["bucket"].isin(DEFECT), "feature_id"].nunique(),
                          include_groups=False),
        "total": g["feature_id"].nunique(),
    }).sort_index()
    stats["tb"] = np.random.default_rng([seed, 2]).permutation(len(stats))
    stats = stats.sort_values(["defect", "total", "tb"], ascending=[False, False, True])
    comp_fold = _greedy_pack([(c, int(r.defect), int(r.total)) for c, r in stats.iterrows()],
                             n_folds)
    feat_fold = {f: comp_fold[c] for f, c in comp.items()}

    frames = sorted(index["image_id"])
    perm = np.random.default_rng([seed, 3]).permutation(len(frames))
    frame_fold = {frames[p]: i % n_folds for i, p in enumerate(perm)}
    return feat_fold, frame_fold, stats


def attach_folds(df, ann, index, args):
    blade_fold, _ = assign_blade_folds(ann, index, args.folds, args.seed, not args.r3)
    feat_fold, frame_fold, comp_stats = assign_feature_folds(
        ann, index, args.patch, args.folds, args.seed)
    image_id = df["image_path"].str.replace(r"\.[^.]+$", "", regex=True)
    df["fold_blade"] = df["blade_no"].map(blade_fold).astype("Int64")

    def ffold(feats, iid):
        folds = {feat_fold[f] for f in feats}
        if len(folds) > 1:
            raise AssertionError(f"tile on {iid} spans features in folds {folds}: {feats}")
        return folds.pop() if folds else frame_fold[iid]

    df["fold_feature"] = pd.array([ffold(f, i) for f, i in zip(df["feature_ids"], image_id)],
                                  dtype="Int64")
    return df[MANIFEST_COLUMNS], blade_fold, comp_stats


# --------------------------------------------------------------------------
# Checks (brief §9) and summary
# --------------------------------------------------------------------------

def severe_estimate(ann, patch, stride):
    """Geometric estimate of severe patches from polygon areas: low = largest
    observation per feature, high = sum over all observations; scaled by
    (patch / stride)^2 for overlapping grids."""
    s = ann[ann["bucket"] == "Severe"]
    k = (patch / stride) ** 2 / patch ** 2
    return (float(s.groupby("feature_id")["poly_area"].max().sum() * k),
            float(s["poly_area"].sum() * k))


BRIEF_SEVERE_ESTIMATE = (122, 175)   # brief §9.7, stride 224


def run_checks(man, exc, ann, index, log, args, scope_blades=None):
    """Acceptance checks 2-7 (1 runs at load, 8 after writing). Each returns
    (passed, detail); nothing raises, so a failure is reported, not hidden."""
    res = {}
    size = index.set_index("image_id")[["img_w", "img_h"]]
    allp = pd.concat([man, exc])
    iid = allp["image_path"].str.replace(r"\.[^.]+$", "", regex=True)
    w, h = iid.map(size["img_w"]), iid.map(size["img_h"])
    oob = ((allp["x0"] < 0) | (allp["y0"] < 0) | (allp["x1"] > w) | (allp["y1"] > h)).sum()
    res["2_in_bounds"] = (bool(oob == 0), f"{oob} patches outside their image")

    ex = man[["feature_ids", "fold_feature"]].explode("feature_ids").dropna()
    bad = ex.groupby("feature_ids")["fold_feature"].nunique()
    res["3_feature_one_fold"] = (bool((bad <= 1).all()),
                                 f"{(bad > 1).sum()} features in >1 fold_feature")
    bad = man.groupby("blade_no")["fold_blade"].nunique()
    res["4_blade_one_fold"] = (bool((bad <= 1).all()), f"{(bad > 1).sum()} blades in >1 fold_blade")

    # Check 5, restated for "keep positives only": no emitted patch from an
    # R1 frame is background (or partial). Positives may remain.
    r1 = set(map(tuple, log.loc[log["r1_frame"], ["blade_no", "frame"]].values))
    on_r1 = man[[(b, f) in r1 for b, f in zip(man["blade_no"], man["frame"])]]
    n_bad = int((on_r1["bucket"] == "background").sum()) if args.r1 else 0
    res["5_no_r1_background"] = (n_bad == 0, f"{len(on_r1)} emitted patches on R1 frames, all "
                                 f"annotation positives" if n_bad == 0 else f"{n_bad} background")
    n9 = int(((man["blade_no"] == R2_BLADE) & (man["bucket"] == "background")).sum())
    res["6_no_blade9_background"] = (n9 == 0 or not args.r2, f"{n9} blade-9 background patches")

    a = ann if scope_blades is None else ann[ann["blade_no"].isin(scope_blades)]
    lo, hi = severe_estimate(a, args.patch, args.stride)
    n_sev = int((man["bucket"] == "Severe").sum())
    ok_data = lo / 2 <= n_sev <= hi * 2
    detail = (f"{n_sev} severe patches; polygon-area estimate {lo:.1f}-{hi:.1f} "
              f"(pass band {lo / 2:.1f}-{hi * 2:.1f})")
    if scope_blades is None and args.stride == 224:
        b_lo, b_hi = BRIEF_SEVERE_ESTIMATE
        ok_brief = b_lo / 2 <= n_sev <= b_hi * 2
        detail += (f"; brief's estimate {b_lo}-{b_hi} -> "
                   f"{'pass' if ok_brief else 'FAIL'} (band {b_lo / 2:.0f}-{b_hi * 2})")
    res["7_severe_vs_geometry"] = (bool(ok_data), detail)
    return res


def _counts(s):
    return {str(k): int(v) for k, v in s.items()}


def known_bad_mask_report(man, exc, ann, args):
    """What each MASK_OVERRIDES frame contributes to this run. With R5 off
    (the baseline) the frame is grid-tiled on its bad mask, so its emitted
    'background' patches are wherever that mask points (sky on Blade_22
    frame 1); this makes that contribution visible instead of silent."""
    out = {}
    for image_id, spec in MASK_OVERRIDES.items():
        blade, stem = image_id.split("/")
        if not (ann["image_id"] == image_id).any() and blade not in set(
                "Blade_" + man["blade_no"].astype(str)):
            continue                                  # not in this run's scope
        on = man["image_path"].str.startswith(image_id + ".")
        feats = sorted(set(ann.loc[ann["instance_id"].isin(spec["polygons"]), "feature_id"]))
        got = set(man.loc[on, "pos_feature_ids"].explode().dropna())
        out[image_id] = {
            "r5_applied": bool(args.r5),
            "emitted_by_bucket": _counts(man.loc[on, "bucket"].value_counts()),
            "excluded_rows": int(exc["image_path"].str.startswith(image_id + ".").sum()),
            "listed_features_with_positive_patch": sorted(got & set(feats)),
            "listed_features": feats,
            "note": spec["note"],
        }
    return out


# --------------------------------------------------------------------------
# Figure and report (Stage 4)
# --------------------------------------------------------------------------

# Light-mode chart tokens (dataviz reference palette). The positive buckets
# take categorical slots 1-4 in fixed order; background is not a category in
# any stack, so it gets neutral ink instead of a fifth hue.
INK = {"surface": "#fcfcfb", "primary": "#0b0b0b", "secondary": "#52514e",
       "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7"}
BUCKET_COLOR = {"Severe": "#2a78d6", "Schedule": "#eb6834",
                "Contamination": "#1baf7a", "Clean add-on": "#eda100",
                "background": "#898781"}
POSITIVE = ["Severe", "Schedule", "Contamination", "Clean add-on"]


def _style(ax, value_axis="y"):
    ax.set_facecolor(INK["surface"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK["axis"])
    ax.tick_params(colors=INK["secondary"], labelsize=8)
    ax.grid(axis=value_axis, color=INK["grid"], lw=0.6)
    ax.set_axisbelow(True)


def _stack(ax, table, cols, x, width=0.7):
    bottom = np.zeros(len(table))
    for c in cols:
        v = table[c].to_numpy() if c in table else np.zeros(len(table))
        ax.bar(x, v, width, bottom=bottom, color=BUCKET_COLOR[c], label=c,
               edgecolor=INK["surface"], linewidth=1.5)
        bottom += v
    return bottom


def inventory_figure(man, ann, index, path, args):
    """patch_inventory.png: (A) per bucket, (B) per fold per bucket for both
    protocols, (C) per blade stacked by bucket, severe blades marked.

    Background outnumbers the positives ~100:1, so on one linear axis every
    positive bar would vanish. A uses a log axis (labelled, values printed);
    B and C keep linear axes and split the clean background off into its own
    count (B: printed above each bar; C: its own row)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(15, 12), facecolor=INK["surface"])
    gs = fig.add_gridspec(3, 3, height_ratios=[1.05, 1, 0.75], hspace=0.55, wspace=0.28)

    # (A) per bucket
    ax = fig.add_subplot(gs[0, 0])
    _style(ax, "x")
    counts = man["bucket"].value_counts().reindex(PRECEDENCE, fill_value=0)
    y = np.arange(len(counts))[::-1]
    ax.barh(y, counts.clip(lower=0.8), 0.6, color=[BUCKET_COLOR[b] for b in counts.index])
    ax.set_xscale("log")
    ax.set_yticks(y, counts.index)
    for yi, v in zip(y, counts):
        ax.text(max(v, 1) * 1.15, yi, f"{v:,}", va="center", fontsize=8, color=INK["primary"])
    ax.set_xlim(0.8, counts.max() * 8)
    ax.set_xlabel("patches (log scale)", color=INK["secondary"], fontsize=8)
    ax.set_title("A  Patches per bucket", loc="left", fontsize=10, color=INK["primary"])

    # (B) per fold, both protocols
    for k, (col, name) in enumerate([("fold_blade", "fold_blade (primary)"),
                                     ("fold_feature", "fold_feature")]):
        ax = fig.add_subplot(gs[0, 1 + k])
        _style(ax)
        t = pd.crosstab(man[col], man["bucket"]).reindex(range(args.folds), fill_value=0)
        x = np.arange(args.folds)
        top = _stack(ax, t, POSITIVE, x)
        bg = t["background"] if "background" in t else pd.Series(0, index=t.index)
        for xi, h, b in zip(x, top, bg):
            ax.text(xi, h + top.max() * 0.02, f"{int(h)}\nbg {int(b):,}", ha="center",
                    va="bottom", fontsize=7, color=INK["secondary"])
        ax.set_ylim(0, top.max() * 1.25 if top.max() else 1)
        ax.set_xticks(x, [str(i) for i in x])
        ax.set_xlabel("fold", color=INK["secondary"], fontsize=8)
        ax.set_ylabel("positive patches", color=INK["secondary"], fontsize=8)
        ax.set_title(f"B{k + 1}  Positives per {name}", loc="left", fontsize=10,
                     color=INK["primary"])

    # (C) per blade
    blades = sorted(index["blade_no"].unique())
    tb = pd.crosstab(man["blade_no"], man["bucket"]).reindex(blades, fill_value=0)
    x = np.arange(len(blades))
    severe_blades = set(ann.loc[ann["bucket"] == "Severe", "blade_no"])

    ax = fig.add_subplot(gs[1, :])
    _style(ax)
    top = _stack(ax, tb, POSITIVE, x)
    for xi, b in zip(x, blades):
        if b in severe_blades:
            ax.text(xi, top[xi] + top.max() * 0.03, "▼", ha="center", fontsize=9,
                    color=INK["primary"])
        if args.r3 and b in R3_BLADES:
            ax.text(xi, top.max() * 0.05, "R3\nexcl.", ha="center", fontsize=7,
                    color=INK["muted"])
    ax.set_xticks(x, [str(b) for b in blades])
    ax.set_xlim(-0.6, len(blades) - 0.4)
    ax.set_ylim(0, top.max() * 1.12)
    ax.set_ylabel("positive patches", color=INK["secondary"], fontsize=8)
    ax.set_title("C  Patches per blade, stacked by bucket  (▼ blade carries severe damage)",
                 loc="left", fontsize=10, color=INK["primary"], pad=24)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BUCKET_COLOR[b]) for b in PRECEDENCE]
    handles.append(Line2D([], [], ls="", marker="v", color=INK["primary"]))
    ax.legend(handles, PRECEDENCE + ["severe-carrying blade"], ncol=6, frameon=False,
              fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)

    ax = fig.add_subplot(gs[2, :])
    _style(ax)
    bgv = tb["background"] if "background" in tb else pd.Series(0, index=tb.index)
    ax.bar(x, bgv, 0.7, color=BUCKET_COLOR["background"])
    for xi, b in zip(x, blades):
        note = ("R3 excl." if args.r3 and b in R3_BLADES else
                "R2: no clean pool" if args.r2 and b == R2_BLADE else "")
        if note:
            ax.text(xi, bgv.max() * 0.05, note, ha="center", fontsize=7, color=INK["muted"],
                    rotation=90, va="bottom")
    ax.set_xticks(x, [str(b) for b in blades])
    ax.set_xlim(-0.6, len(blades) - 0.4)
    ax.set_xlabel("blade", color=INK["secondary"], fontsize=8)
    ax.set_ylabel("background patches", color=INK["secondary"], fontsize=8)
    ax.set_title("C (cont.)  Background patches per blade", loc="left", fontsize=10,
                 color=INK["primary"])

    fig.suptitle(f"Blade30 patch inventory — patch {args.patch}, stride {args.stride}, "
                 f"pos-frac {args.pos_frac}, min-blade-frac {args.min_blade_frac}",
                 x=0.06, ha="left", fontsize=12, color=INK["primary"])
    fig.savefig(path, dpi=130, facecolor=INK["surface"], bbox_inches="tight")
    plt.close(fig)


def _md_table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_report(s, man, path):
    """tiling_report.md: counts plus anything surprising, from the summary."""
    p = s["parameters"]
    bb = s["by_bucket"]
    L = [f"# Blade30 tiling report",
         "",
         f"Patch {p['patch']} px, stride {p['stride']}, min-blade-frac {p['min_blade_frac']}, "
         f"pos-frac {p['pos_frac']}, seed {p['seed']}, {p['folds']} folds. "
         f"Rules on: R1 {p['r1']}, R2 {p['r2']}, R3 {p['r3']}, R5 (mask overrides) {p['r5']}, "
         f"R6 (elongation relief) {p.get('r6', False)}"
         + (f" (a {p['elong_a']}, R {p['elong_R']})" if p.get('r6') else "") + ".",
         "",
         f"**{s['n_patches']:,} patches emitted** from {s['n_frames']} frames; "
         f"{s['n_excluded_rows']:,} excluded rows kept in `excluded_patches.parquet`; "
         f"{s['n_tiles_below_min_blade_frac']:,} grid tiles below min-blade-frac dropped "
         "without a row.",
         "",
         "## Patches by bucket",
         "",
         _md_table([(b, f"{bb.get(b, 0):,}") for b in PRECEDENCE], ["bucket", "patches"]),
         "",
         f"Task classes: " + ", ".join(f"{k} {v:,}" for k, v in s["by_task_class"].items())
         + f". Realised clean:defect ratio **{s['clean_to_defect_ratio']}:1**.",
         "",
         "## Exclusions",
         "",
         _md_table([(r, v.get("frames", ""), v.get("patches", v.get("patches_flagged", "")))
                    for r, v in s["exclusions"].items()],
                   ["rule", "frames", "patches (R4: flagged)"]),
         "",
         "## Folds",
         ""]
    for col in ("by_fold_blade", "by_fold_feature"):
        rows = [(k, *[f"{v.get(b, 0):,}" for b in PRECEDENCE]) for k, v in s[col].items()]
        L += [f"**{col[3:]}**", "", _md_table(rows, ["fold"] + PRECEDENCE), ""]
    L += [f"fold_blade assignment (blade: fold): "
          + ", ".join(f"{k}: {v}" for k, v in s["fold_blade_assignment"].items()), "",
          f"fold_feature packs {s['fold_feature_components']['n']} groups of features that "
          f"could share a tile (largest: {s['fold_feature_components']['largest']} features).",
          "",
          "## Acceptance checks", "",
          _md_table([(k, "PASS" if v["pass"] else "**FAIL**", v["detail"])
                     for k, v in s["checks"].items()], ["check", "result", "detail"]),
          ""]

    f = s["features_without_positive_patch"]
    sev = man[man["bucket"] == "Severe"]["pos_feature_ids"].explode().value_counts()
    L += ["## Worth knowing", "",
          f"- **{f['total']} of {f['of']} features have no emitted positive patch** "
          f"({', '.join(f'{k} {v}' for k, v in f['by_bucket'].items())}). Most are smaller "
          f"than {p['pos_frac']:.0%} of a {p['patch']} px tile, so no tile can reach "
          f"--pos-frac; others lose their only qualifying tiles to --min-blade-frac or the "
          f"exclusions. Severe features with none: {', '.join(f['severe']) or 'none'}.",
          f"- Severe patches are concentrated: "
          + ", ".join(f"{k} {v}" for k, v in sev.items()) + ".",
          "- Single features dominate buckets (largest feature's share of the bucket's "
          "patches): " + "; ".join(
              f"{b} {fid} {n}/{tot} ({n / tot:.0%})"
              for b in POSITIVE
              for g in [man.loc[man["bucket"] == b, "pos_feature_ids"].explode().value_counts()]
              if len(g)
              for fid, n, tot in [(g.index[0], int(g.iloc[0]), int((man["bucket"] == b).sum()))])
          + ". A classifier evaluated on these patches is partly evaluated on a few "
            "physical features.",
          "- Folds without a severe patch (fold_blade): "
          + (", ".join(k for k, v in s["by_fold_blade"].items() if not v.get("Severe"))
             or "none")
          + ". Each severe blade has its own fold_blade fold; severe blades that yield no "
            "severe patch at these parameters: "
          + (", ".join(map(str, s["severe_blades_without_severe_patch"])) or "none") + ".",
          "- The brief's severe estimate (122-175 at stride 224) cannot be reproduced from "
          "the polygons: all severe polygon area together is ~10-16 tiles. Check 7 is "
          "therefore run against the polygon-area estimate; the brief's band is reported "
          "alongside.",
          "- Check 5 is restated for R1 'keep positives only': annotation positives on "
          "extension frames are kept; no background or partial tile from them is emitted.",
          ]
    for iid, v in s["known_bad_mask_frames"].items():
        L.append(f"- **Known-bad mask, {iid}** (R5 {'on' if v['r5_applied'] else 'off'}): "
                 f"emits {v['emitted_by_bucket'] or 'nothing'}; listed polygon positive: "
                 f"{v['listed_features_with_positive_patch'] or 'no'}. With R5 off its "
                 "background patches come from the mis-placed mask (sky), not the blade.")
    L += ["- Masks come in two encodings (300x200 with compression noise for blades 1-11 "
          "and 16-20; clean 600x400 for the rest), both cut at 128. Blade 15 frames are "
          "4:3 with 3:2 masks and are mapped per axis.",
          "- No existing inventory figure was found in the project, so `patch_inventory.png` "
          "follows the dataviz reference palette rather than an earlier figure's style.",
          ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")


def summarize_run(man, exc, ann, index, log, args, checks, blade_fold, comp_stats, scope_ann):
    order = [b for b in PRECEDENCE]
    by_bucket = man["bucket"].value_counts().reindex(order, fill_value=0)
    n_defect = int(by_bucket[["Severe", "Schedule"]].sum())
    n_clean = int(by_bucket[["Clean add-on", "background"]].sum())

    # Per-rule exclusions: frames the rule touches and patches it removed.
    frames = {
        "R1": int(log["r1_frame"].sum()) if args.r1 else 0,
        "R2": int((log["blade_no"] == R2_BLADE).sum()) if args.r2 else 0,
        "R3": int(log["blade_no"].isin(R3_BLADES).sum()) if args.r3 else 0,
        "R5": int(log["r5"].sum()) if args.r5 else 0,
    }
    excl = {r: {"frames": frames.get(r, None),
                "patches": int((exc["excluded_by"] == r).sum())}
            for r in ["R1", "R2", "R3", "partial"]}
    excl["R5"] = {"frames": frames["R5"],
                  "patches": "frame not grid-tiled; replaced by "
                             f"{int(man['mask_override'].sum())} centred patch(es)"}
    excl["R4"] = {"note": "flag only", "features": len(union_incomplete_features(ann)),
                  "patches_flagged": int(man["union_incomplete"].sum())}

    pos_feats = set(man["pos_feature_ids"].explode().dropna())
    feats = scope_ann.groupby("feature_id")["bucket"].first()
    missing = feats[~feats.index.isin(pos_feats)]

    def xtab(col):
        t = pd.crosstab(man[col], man["bucket"]).reindex(columns=order, fill_value=0)
        return {str(k): _counts(r) for k, r in t.iterrows()}

    return {
        "parameters": {k: v for k, v in vars(args).items()
                       if k not in ("func",)},
        "n_patches": int(len(man)), "n_excluded_rows": int(len(exc)),
        "n_frames": int(len(log)),
        "n_tiles_below_min_blade_frac": int(log["n_low_blade"].sum()),
        "by_bucket": _counts(by_bucket),
        "by_task_class": _counts(man["task_class"].value_counts()),
        "by_severity": _counts(man["severity"].value_counts()),
        "by_blade": xtab("blade_no"),
        "by_fold_blade": xtab("fold_blade"),
        "by_fold_feature": xtab("fold_feature"),
        "clean_to_defect_ratio": (round(n_clean / n_defect, 2) if n_defect else None),
        "exclusions": excl,
        "features_without_positive_patch": {
            "total": int(len(missing)), "of": int(len(feats)),
            "by_bucket": _counts(missing.value_counts()),
            "severe": sorted(missing[missing == "Severe"].index),
        },
        "fold_blade_assignment": {str(k): int(v) for k, v in sorted(blade_fold.items())},
        "fold_feature_components": {"n": int(len(comp_stats)),
                                    "largest": int(comp_stats["total"].max())},
        "severe_blades_without_severe_patch": sorted(
            int(b) for b in set(scope_ann.loc[scope_ann["bucket"] == "Severe", "blade_no"])
            - set(man.loc[man["bucket"] == "Severe", "blade_no"])),
        "polygons_repaired": int(ann.attrs.get("n_repaired", 0)),
        "known_bad_mask_frames": known_bad_mask_report(man, exc, scope_ann, args),
        "checks": {k: {"pass": bool(p), "detail": d} for k, (p, d) in checks.items()},
    }


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------

def write_parquet(df, path):
    df.to_parquet(path, index=False, engine="pyarrow", compression="snappy")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(args, blades=None):
    """Everything from loading to the fold-annotated manifest, in memory."""
    index = load_frames(args.root)
    ann = add_geometry(load_annotations(index, args.export))
    validate_counts(ann, index)
    scope = index if blades is None else index[index["blade_no"].isin(blades)]
    df, log = tile_frames(scope.reset_index(drop=True), ann, args)
    df, blade_fold, comp_stats = attach_folds(df, ann, index, args)
    df = df.sort_values(["blade_no", "frame", "y0", "x0", "patch_id"]).reset_index(drop=True)
    man = df[df["excluded_by"].isna()].reset_index(drop=True)
    exc = df[df["excluded_by"].notna()].reset_index(drop=True)
    return index, ann, man, exc, log, blade_fold, comp_stats


def run(args, blades=None):
    out = Path(args.out) if blades is None else Path(args.out) / f"smoke_blade_{blades[0]}"
    if args.stride != 224:
        out = out.with_name(out.name + f"_stride{args.stride}")
    out.mkdir(parents=True, exist_ok=True)

    index, ann, man, exc, log, blade_fold, comp_stats = build(args, blades)
    scope_ann = ann if blades is None else ann[ann["blade_no"].isin(blades)]
    checks = run_checks(man, exc, ann, index, log, args, blades)

    write_parquet(man, out / "patch_manifest.parquet")
    write_parquet(exc, out / "excluded_patches.parquet")
    head = man.head(200).copy()
    for c in ("feature_ids", "pos_feature_ids"):
        head[c] = head[c].map(";".join)
    head.to_csv(out / "patch_manifest_head.csv", index=False)
    log.to_csv(out / "frame_log.csv", index=False)

    # Check 8: rebuild from scratch and compare bytes.
    if args.check_repro:
        _, _, man2, *_ = build(args, blades)
        with tempfile.TemporaryDirectory() as tmp:
            write_parquet(man2, Path(tmp) / "m.parquet")
            same = sha256(Path(tmp) / "m.parquet") == sha256(out / "patch_manifest.parquet")
        checks["8_byte_identical"] = (same, f"sha256 {sha256(out / 'patch_manifest.parquet')[:16]}")

    summary = summarize_run(man, exc, ann, index, log, args, checks, blade_fold,
                            comp_stats, scope_ann)
    (out / "tiling_summary.json").write_text(json.dumps(summary, indent=1, default=str),
                                              encoding="utf-8")
    write_report(summary, man, out / "tiling_report.md")
    inventory_figure(man, scope_ann, index if blades is None
                     else index[index["blade_no"].isin(blades)], out / "patch_inventory.png", args)
    return out, summary, man, exc


def print_summary(out, s, man):
    print(f"Wrote {out}")
    print(f"Frames {s['n_frames']}; emitted {s['n_patches']} patches; "
          f"{s['n_excluded_rows']} excluded rows; "
          f"{s['n_tiles_below_min_blade_frac']} grid tiles below --min-blade-frac (not kept).")
    print("By bucket:", s["by_bucket"])
    print("By task class:", s["by_task_class"], "| clean:defect =", s["clean_to_defect_ratio"])
    print("Exclusions:")
    for r, v in s["exclusions"].items():
        print(f"  {r}: {v}")
    f = s["features_without_positive_patch"]
    print(f"Features with no emitted positive patch: {f['total']} of {f['of']} "
          f"{f['by_bucket']}; severe: {f['severe']}")
    print("Severe patches per feature:",
          _counts(man.loc[man["bucket"] == "Severe", "pos_feature_ids"].explode().value_counts()))
    print("By fold_blade:", s["by_fold_blade"])
    print("By fold_feature:", s["by_fold_feature"])
    print("Checks:")
    for k, v in s["checks"].items():
        print(f"  {'PASS' if v['pass'] else 'FAIL'}  {k}: {v['detail']}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def stage_load(args):
    index = load_frames(args.root)
    ann = load_annotations(index, args.export)
    counts = validate_counts(ann, index)

    print(f"Frames on disk: {len(index)} across {index['blade_no'].nunique()} blades; "
          f"all {len(index)} have a mask.")
    print(f"Annotations: {len(ann)} rows, {ann['feature_id'].nunique()} features, "
          f"{ann['blade_no'].nunique()} annotated blades "
          f"(absent: {sorted(set(index['blade_no']) - set(ann['blade_no']))}).")
    print("\nBucket counts (check 1 passed):")
    print(counts.to_string())
    sev = ann[ann["bucket"] == "Severe"].groupby("blade_no")["feature_id"].nunique()
    print("\nSevere features per blade:", sev.to_dict())

    ms = survey_masks(index)
    enc = ms.groupby(["mask_w", "mask_h", "binary"])["blade_no"].agg(
        lambda s: sorted(set(s)))
    print("\nMask encodings (w, h, clean 0/255) -> blades:")
    for k, v in enc.items():
        print(f"  {k}: {v}")
    print(f"  worst ambiguous-pixel fraction (32<v<224): {ms['ambiguous_frac'].max():.4f}; "
          f"worst mask/image aspect error: {ms['aspect_err'].max():.4f}")
    print(f"  frames with mask coverage < 1%: {(ms['blade_frac'] < 0.01).sum()}")

    # Stage 2 frame-level resolution, reported now because one result
    # contradicts the brief (see r1_conflicts).
    ext = resolve_extension_frames(ann, index)
    print(f"\nR1: {ext['ext_of'].nunique()} tagged features -> {len(ext)} extension frames "
          f"({ext[['blade_no', 'frame']].drop_duplicates().shape[0]} unique blade-frames; "
          f"{(~ext['on_disk']).sum()} not on disk: "
          f"{ext.loc[~ext['on_disk'], ['blade_no', 'frame', 'ext_of']].values.tolist()})")
    print("  severe features with extensions:",
          sorted(ext.loc[ext["bucket"] == "Severe", "ext_of"].unique()))
    clash, lost = r1_conflicts(ext, ann)
    print(f"  {clash[['blade_no', 'frame']].drop_duplicates().shape[0]} extension blade-frames "
          f"also carry their own annotations.")
    print(f"  Dropping R1 frames entirely would remove {len(lost)} features completely:")
    print(lost.to_string())

    r4 = union_incomplete_features(ann)
    print(f"\nR4: {len(r4)} multi-frame features edge-truncated in every frame "
          f"(tolerance {EDGE_TOL:g}px):")
    print(r4.to_string())

    print("\nR5 (mask overrides):")
    print(mask_override_frames(index, ann).to_string(index=False))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", default=str(qc.DEFAULT_ROOT), help="Blade30 image root")
    p.add_argument("--export", default=str(DEFAULT_EXPORT), help="dedup export CSV")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="output directory")
    p.add_argument("--stage", choices=["load", "blade", "full"], default="load")
    p.add_argument("--blade", type=int, default=2, help="blade for --stage blade")
    # Tiling parameters (brief §5).
    p.add_argument("--patch", type=int, default=224)
    p.add_argument("--stride", type=int, default=224, help="224 primary; 112 = 50%% overlap")
    p.add_argument("--min-blade-frac", type=float, default=0.5)
    p.add_argument("--pos-frac", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    # Exclusion toggles (all rules on by default).
    p.add_argument("--no-r1", dest="r1", action="store_false", help="keep R1 extension frames")
    p.add_argument("--no-r2", dest="r2", action="store_false", help="keep blade 9 background")
    p.add_argument("--include-blades-8-30", dest="r3", action="store_false",
                   help="tile blades 8 and 30 as background (R3 off)")
    p.add_argument("--mask-overrides", dest="r5", action="store_true",
                   help="R5 on: replace MASK_OVERRIDES frames with centred patches "
                        "(off in the baseline)")
    p.add_argument("--elongation-relief", dest="r6", action="store_true",
                   help="R6: relax --pos-frac for long, narrow polygons (off in the baseline)")
    p.add_argument("--elong-a", type=float, default=0.75, help="R6 floor: threshold >= (1 - a) * pos-frac")
    p.add_argument("--elong-R", type=float, default=34.5, help="R6 decay scale of the aspect ratio")
    p.add_argument("--no-repro-check", dest="check_repro", action="store_false",
                   help="skip check 8 (rebuild and compare bytes)")
    args = p.parse_args(argv)
    if args.stage == "load":
        stage_load(args)
    else:
        out, s, man, _ = run(args, [args.blade] if args.stage == "blade" else None)
        print_summary(out, s, man)


if __name__ == "__main__":
    main()
