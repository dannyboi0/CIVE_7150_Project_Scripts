"""
blade30_qc.py — annotation QC toolkit for the Blade30 wind-turbine-blade dataset.

Expected layout (as stored in this project):

    <root>/                       e.g. Project/Blade30_Dataset
        Blade_1/
            0_<uuid>.jpg          full-resolution drone image (~5456x3632)
            10_<uuid>.jpg
            10_<uuid>.json        LabelMe polygons (only some images have one)
            mask/
                0_<uuid>.png      low-res binary blade/background mask
                10_<uuid>.png
        Blade_2/ ...
        Blade_30/

    ``--root`` may also point at a folder whose *children* hold the Blade_N
    folders (e.g. Unmodified_Dataset/blade_1_15_with_labeldata/..); the loader
    looks one level deeper when no Blade_N folder sits directly under root.

Blade30 differs from WTBD in three ways that shape this module:

  * Annotations are LabelMe JSON *polygons*, not PASCAL VOC boxes. Bounding
    boxes and polygon areas are derived from the vertices.
  * Labels are hierarchical "location;category;subtype" strings, e.g.
    "leading edge;erosion;coating or LEP only". They are normalised to lower
    case, and can be grouped at three levels (``--level``):
        full      leading edge;erosion;coating or LEP only
        category  leading edge;erosion
        location  leading edge
  * Most images carry no JSON at all, and every image has a blade mask. The
    browser can therefore step through unannotated images (u) and overlay the
    blade mask (m), which is how missing annotations get spotted.

Manual corrections live in Scripts/blade30_corrections.json and are applied
by load_annotations on top of the original LabelMe files, which are never
edited. Each one names a polygon by instance id ('<blade>/<stem>#<shape
index>'); currently the only op is split_y (cut a polygon along a horizontal
line, optionally relabelling either part). Pass corrections=None, or
--no-corrections on the command line, to see the dataset as published.

The module keeps the same two-layer split as wtbd_qc.py:

  * DATA LAYER  — load_index / parse_labelme / load_annotations / summarize /
                  check_integrity. Pure pandas + stdlib (+ PIL for --check-sizes).
                  Runs unchanged in Colab, a notebook, or a training script.

  * VIEW LAYER  — class_grid (static, Colab-safe) and browse (interactive,
                  needs a real GUI backend, so local only).

Typical local use (VS Code terminal, NU_CIVE7150 env active). --root defaults
to ../Blade30_Dataset relative to this file, so it can usually be omitted:

    python blade30_qc.py check
    python blade30_qc.py check  --check-sizes
    python blade30_qc.py stats  --level category --csv blade30_instances.csv
    python blade30_qc.py grid   --label erosion --level category --crop
    python blade30_qc.py browse
    python blade30_qc.py browse --blade 24 --all-images --mask
    python blade30_qc.py browse --label "lps;worn or burnt"

Browser keys:  <-/-> prev/next · up/down jump 10 · b/B next/prev blade
               f cycle class filter · l cycle label level · c crop-to-defect
               m blade-mask overlay · u include unannotated images
               t toggle polygon text · s save figure · q quit

Later, in Colab:

    from blade30_qc import load_index, load_annotations, summarize, class_grid
    index = load_index("/content/Blade30_Dataset")
    df = load_annotations(index)
    summarize(df, level="category")
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

# Label levels: CLI name -> DataFrame column holding that grouping.
LEVELS = {
    "full": "label",
    "category": "loc_cat",
    "location": "location",
}

# The five top-level locations used in the Blade30 label scheme. Anything
# else in the first label field is reported by check_integrity.
KNOWN_LOCATIONS = [
    "add-on",
    "leading edge",
    "surface",
    "trailing edge",
    "tip",
]

IMAGE_EXTS = (".jpg", ".jpeg", ".png")
DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "Blade30_Dataset"
DEFAULT_CORRECTIONS = Path(__file__).resolve().parent / "blade30_corrections.json"


# --------------------------------------------------------------------------
# Data layer
# --------------------------------------------------------------------------

def _natural_key(text):
    """Sort 'Blade_2' before 'Blade_10' and '2_<uuid>' before '10_<uuid>'."""
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", str(text))]


def find_blade_dirs(root):
    """Return the Blade_N folders under ``root`` (or one level below it)."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    dirs = [d for d in root.glob("Blade_*") if d.is_dir()]
    if not dirs:
        dirs = [d for d in root.glob("*/Blade_*") if d.is_dir()]
    if not dirs:
        raise FileNotFoundError(f"No Blade_N folders found under {root}")
    return sorted(dirs, key=lambda d: _natural_key(d.name))


def load_index(root, blades=None, verbose=True):
    """One row per image: paths to the image, its JSON (if any) and its mask.

    ``blades`` optionally restricts to blade numbers, e.g. ``[1, 24]``.
    Orphan JSON and mask files (no matching image) are kept in ``attrs`` for
    check_integrity.
    """
    rows, orphan_json, orphan_mask = [], [], []
    wanted = {f"Blade_{int(b)}" for b in blades} if blades else None

    for bdir in find_blade_dirs(root):
        if wanted and bdir.name not in wanted:
            continue
        mask_dir = bdir / "mask"
        imgs = {p.stem: p for p in bdir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
        jsons = {p.stem: p for p in bdir.glob("*.json")}
        masks = ({p.stem: p for p in mask_dir.iterdir()
                  if p.suffix.lower() == ".png"} if mask_dir.is_dir() else {})

        orphan_json += [f"{bdir.name}/{s}" for s in sorted(set(jsons) - set(imgs))]
        orphan_mask += [f"{bdir.name}/{s}" for s in sorted(set(masks) - set(imgs))]

        for stem in sorted(imgs, key=_natural_key):
            rows.append({
                "image_id": f"{bdir.name}/{stem}",
                "blade": bdir.name,
                "blade_no": int(bdir.name.split("_")[-1]),
                "stem": stem,
                "img_path": str(imgs[stem]),
                "json_path": str(jsons[stem]) if stem in jsons else None,
                "mask_path": str(masks[stem]) if stem in masks else None,
            })

    index = pd.DataFrame(rows)
    if index.empty:
        raise FileNotFoundError(f"No images found under {root} (blades={blades})")
    # Rows are already in natural (blade, frame) order from the loops above.
    index.attrs["root"] = str(root)
    index.attrs["orphan_json"] = orphan_json
    index.attrs["orphan_mask"] = orphan_mask

    if verbose:
        print(f"Indexed {len(index)} images in {index['blade'].nunique()} blade "
              f"folders: {index['json_path'].notna().sum()} with JSON, "
              f"{index['mask_path'].notna().sum()} with a mask.")
    return index


def normalize_label(raw):
    """'Surface ; contamination;dirt ' -> 'surface;contamination;dirt'."""
    return ";".join(part.strip().lower() for part in str(raw).split(";"))


def _polygon_area(pts):
    """Shoelace area of a closed polygon given as [[x, y], ...]."""
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def parse_labelme(json_path, image_id=None, blade=None):
    """Parse one LabelMe file into a list of per-polygon dicts (plus meta)."""
    json_path = Path(json_path)
    with open(json_path, encoding="utf-8") as fh:
        data = json.load(fh)

    img_w = data.get("imageWidth")
    img_h = data.get("imageHeight")
    meta = {
        "image_path_field": data.get("imagePath"),
        "img_w": img_w,
        "img_h": img_h,
        "has_image_data": bool(data.get("imageData")),
    }

    rows = []
    for k, shp in enumerate(data.get("shapes", [])):
        pts = [[float(x), float(y)] for x, y in shp.get("points", [])]
        raw = (shp.get("label") or "").strip()
        rows.append({
            "image_id": image_id or json_path.stem,
            "blade": blade,
            "shape_idx": k,
            **_shape_fields(raw, shp.get("shape_type"), pts, img_w, img_h),
        })
    return rows, meta


def _shape_fields(raw, shape_type, pts, img_w, img_h):
    """Label and geometry columns of one polygon row."""
    label = normalize_label(raw)
    parts = label.split(";")
    xs = [p[0] for p in pts] or [float("nan")]
    ys = [p[1] for p in pts] or [float("nan")]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    area = _polygon_area(pts)
    return {
        "label_raw": raw,
        "label": label,
        "location": parts[0],
        "category": parts[1] if len(parts) > 1 else "",
        "subtype": parts[2] if len(parts) > 2 else "",
        "loc_cat": ";".join(parts[:2]),
        "n_parts": len(parts),
        "shape_type": shape_type,
        "n_points": len(pts),
        "xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2,
        "box_w": x2 - x1,
        "box_h": y2 - y1,
        "poly_area": area,
        "img_w": img_w,
        "img_h": img_h,
        "area_frac": area / (img_w * img_h) if img_w and img_h else float("nan"),
        "points": pts,
        "correction": "",
    }


# --------------------------------------------------------------------------
# Manual corrections (Scripts/blade30_corrections.json)
# --------------------------------------------------------------------------

def split_polygon_y(pts, y):
    """Cut a polygon along the horizontal line ``y``.

    Returns ``(above, below)``: ``above`` is the part with smaller y (higher in
    the image). The line must cross the outline exactly twice, so that each
    side is one simple polygon; anything else raises ValueError.
    """
    signs = [(p[1] > y) - (p[1] < y) for p in pts]      # -1 above, +1 below
    nz = [s for s in signs if s]
    changes = sum(a != b for a, b in zip(nz, nz[1:] + nz[:1]))
    if changes != 2:
        raise ValueError(f"y = {y:g} must cut the polygon into exactly two pieces "
                         f"(the line crosses its outline {changes} times; the "
                         f"polygon spans y {min(p[1] for p in pts):.0f}-"
                         f"{max(p[1] for p in pts):.0f})")

    def clip(keep):
        out = []
        for p, q in zip(pts, pts[1:] + pts[:1]):
            if keep(p[1]):
                out.append([p[0], p[1]])
            if keep(p[1]) != keep(q[1]):
                t = (y - p[1]) / (q[1] - p[1])
                out.append([p[0] + t * (q[0] - p[0]), float(y)])
        # drop repeats left by vertices that sit exactly on the line
        return [p for i, p in enumerate(out) if p != out[i - 1]] if len(out) > 1 else out

    above = clip(lambda v: v <= y)
    below = clip(lambda v: v >= y)
    total = _polygon_area(pts)
    if abs(_polygon_area(above) + _polygon_area(below) - total) > 1e-6 * max(total, 1):
        raise ValueError(f"cutting at y = {y:g} does not conserve the polygon's area")
    return above, below


def load_corrections(path=DEFAULT_CORRECTIONS):
    """Read the corrections list; a missing file means no corrections."""
    path = Path(path)
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("corrections", []) if isinstance(data, dict) else list(data)


def apply_corrections(rows, corrections, loaded_images=None):
    """Apply manual corrections to parsed polygon rows, in place.

    Each correction is a dict naming a polygon by ``instance_id``
    ('<blade>/<image stem>#<shape index>') and an ``op``:

      split_y   cut the polygon along the line y = ``split_at`` (image pixels).
                The upper part keeps the original shape index and takes
                ``above_label`` (default: its label is unchanged); the lower
                part becomes a new polygon with the next free shape index in
                that image and takes ``below_label`` (default: unchanged).

    Corrections for images outside ``loaded_images`` (e.g. a --blade subset)
    are skipped. One that cannot be applied raises ValueError, so a stale or
    mistyped entry never changes the counts silently. Returns one line per
    applied correction, plus any warnings.
    """
    by_id = {f"{r['image_id']}#{r['shape_idx']}": r for r in rows}
    known_labels = {r["label"] for r in rows}
    log = []
    for n, c in enumerate(corrections, 1):
        iid, op = c.get("instance_id", ""), c.get("op")
        where = f"Correction {n} ({iid}, op {op!r})"
        image_id = iid.rsplit("#", 1)[0]
        if loaded_images is not None and image_id not in loaded_images:
            continue
        if iid not in by_id:
            raise ValueError(f"{where}: no such polygon in the dataset")
        if op != "split_y":
            raise ValueError(f"{where}: unknown op (supported: split_y)")
        if c.get("split_at") is None:
            raise ValueError(f"{where}: split_y needs a split_at value")
        r, y = by_id[iid], float(c["split_at"])
        try:
            above, below = split_polygon_y(r["points"], y)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from None

        new_idx = 1 + max(q["shape_idx"] for q in rows if q["image_id"] == r["image_id"])
        above_raw = c.get("above_label", r["label_raw"])
        below_raw = c.get("below_label", r["label_raw"])
        lower = {**r, "shape_idx": new_idx,
                 **_shape_fields(below_raw, r["shape_type"], below, r["img_w"], r["img_h"]),
                 "correction": f"split_y {y:g}: lower part of #{r['shape_idx']}"}
        r.update(_shape_fields(above_raw, r["shape_type"], above, r["img_w"], r["img_h"]))
        r["correction"] = f"split_y {y:g}: upper part; lower part is #{new_idx}"
        rows.append(lower)
        by_id[f"{r['image_id']}#{new_idx}"] = lower

        log.append(f"{iid} split at y={y:g}: #{r['shape_idx']} {r['label']} (above), "
                   f"#{new_idx} {lower['label']} (below)")
        for lab in {r["label"], lower["label"]} - known_labels:
            log.append(f"  warning: label {lab!r} is used nowhere else in the "
                       "dataset; check its spelling")
    return log


def load_annotations(index, verbose=True, corrections=DEFAULT_CORRECTIONS):
    """Parse every JSON listed in ``index`` into one instance-level DataFrame.

    One row per polygon. Images without a JSON contribute no rows; they stay
    visible through ``df.attrs['index']`` (used by the browser and stats).

    ``corrections`` is the path of a corrections file (default
    Scripts/blade30_corrections.json; a missing file means none), a list of
    correction dicts, or None for the dataset exactly as published. Corrected
    rows say what was done in the ``correction`` column (see
    apply_corrections).
    """
    labelled = index[index["json_path"].notna()]
    rows, empty, broken, meta = [], [], [], {}

    for rec in labelled.itertuples(index=False):
        try:
            parsed, m = parse_labelme(rec.json_path, rec.image_id, rec.blade)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            broken.append((rec.image_id, str(exc)))
            continue
        meta[rec.image_id] = m
        if not parsed:
            empty.append(rec.image_id)
        rows.extend(parsed)

    if corrections is not None and not isinstance(corrections, list):
        corrections = load_corrections(corrections)
    n_parsed = len(rows)
    applied = apply_corrections(rows, corrections or [], set(meta))

    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=["image_id", "blade", "label", "loc_cat",
                                   "location", "points", "correction"])
    df.attrs["index"] = index
    df.attrs["n_files"] = len(labelled)
    df.attrs["empty_files"] = empty
    df.attrs["broken_files"] = broken
    df.attrs["json_meta"] = meta
    df.attrs["corrections"] = applied

    if verbose:
        print(f"Parsed {len(labelled)} JSON files -> {n_parsed} polygons across "
              f"{df['image_id'].nunique()} images.")
        if empty:
            print(f"  {len(empty)} file(s) contain no shapes.")
        if broken:
            print(f"  {len(broken)} file(s) failed to parse.")
        if applied:
            print(f"Applied manual corrections -> {len(df)} polygons:")
            for line in applied:
                print(f"  {line}")
    return df


def _match_label(df, query, level):
    """Resolve a --label query to one value at ``level``.

    Exact (case-insensitive) match wins; otherwise a unique substring match.
    """
    if query is None:
        return None
    col = LEVELS[level]
    values = sorted(df[col].dropna().unique())
    q = normalize_label(query)
    if q in values:
        return q
    hits = [v for v in values if q in v]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise ValueError(f"No {level}-level label matches {query!r}. "
                         f"Available: {values}")
    raise ValueError(f"{query!r} matches {len(hits)} {level}-level labels: "
                     f"{hits}. Be more specific, or try a coarser --level.")


def summarize(df, level="full", show=True):
    """Per-label polygon counts and size statistics, plus per-blade coverage."""
    col = LEVELS[level]
    index = df.attrs.get("index")
    n_instances = len(df)
    g = df.groupby(col)

    table = pd.DataFrame({
        "instances": g.size(),
        "share_%": (g.size() / n_instances * 100).round(1),
        "images": g["image_id"].nunique(),
        "blades": g["blade"].nunique(),
        "w_median": g["box_w"].median().round(0),
        "h_median": g["box_h"].median().round(0),
        "w_min": g["box_w"].min().round(0),
        "w_max": g["box_w"].max().round(0),
        "area_%_median": (g["area_frac"].median() * 100).round(3),
        "verts_median": g["n_points"].median(),
    }).sort_values("instances", ascending=False)
    table.index.name = f"label ({level})"

    per_image = df.groupby("image_id").agg(
        n_polys=(col, "size"),
        n_classes=(col, "nunique"),
    )

    per_blade = None
    if index is not None:
        per_blade = index.groupby("blade_no").agg(
            images=("image_id", "size"),
            with_json=("json_path", lambda s: s.notna().sum()),
        )
        polys = df.groupby("blade").size()
        per_blade["polygons"] = [int(polys.get(f"Blade_{b}", 0))
                                 for b in per_blade.index]
        per_blade["json_%"] = (per_blade["with_json"] / per_blade["images"]
                               * 100).round(1)
        per_blade.index = [f"Blade_{b}" for b in per_blade.index]

    if show:
        with pd.option_context("display.width", 180,
                               "display.max_columns", None,
                               "display.max_colwidth", 48):
            print(f"\n=== Per-label summary (level = {level}) ===")
            print(table.to_string())
            print(f"\nTotal polygons       : {n_instances}")
            print(f"Annotated images     : {df['image_id'].nunique()}")
            if index is not None:
                print(f"Total images         : {len(index)} "
                      f"({df['image_id'].nunique() / len(index) * 100:.1f}% annotated)")
            print(f"Polygons/annot. image: {per_image['n_polys'].mean():.2f} "
                  f"(max {per_image['n_polys'].max()})")
            print(f"Multi-polygon images : {(per_image['n_polys'] > 1).sum()}")
            print(f"Multi-CLASS images   : {(per_image['n_classes'] > 1).sum()}")
            if per_blade is not None:
                print("\n=== Per-blade coverage ===")
                print(per_blade.to_string())
    return table, per_image, per_blade


def check_integrity(df, check_sizes=False, oob_tol=2.0, min_area=100.0):
    """Structural checks worth running once before any modelling."""
    from collections import defaultdict

    index = df.attrs["index"]
    meta = df.attrs.get("json_meta", {})
    problems = {}

    problems["json_without_image"] = index.attrs.get("orphan_json", [])
    problems["mask_without_image"] = index.attrs.get("orphan_mask", [])
    problems["image_without_mask"] = index.loc[index["mask_path"].isna(),
                                               "image_id"].tolist()
    problems["empty_json"] = df.attrs.get("empty_files", [])
    problems["unparseable_json"] = [n for n, _ in df.attrs.get("broken_files", [])]

    # LabelMe's imagePath should name the image the JSON sits next to.
    problems["imagepath_mismatch"] = sorted(
        iid for iid, m in meta.items()
        if Path(str(m["image_path_field"]).replace("\\", "/")).stem
        != iid.split("/", 1)[1])
    problems["embedded_imagedata"] = sorted(
        iid for iid, m in meta.items() if m["has_image_data"])

    if not df.empty:
        problems["non_polygon_shapes"] = df.loc[df["shape_type"] != "polygon",
                                                "image_id"].unique().tolist()
        problems["malformed_labels"] = sorted(
            df.loc[df["n_parts"] != 3, "label_raw"].unique())
        problems["unknown_locations"] = sorted(
            set(df["location"]) - set(KNOWN_LOCATIONS))

        # Same label *field* written with different case / spacing, compared
        # field by field so 'Surface;contamination;dirt' is caught against
        # 'surface;contamination;other' (consistent acronyms like LPS are not).
        spellings = defaultdict(set)
        for raw in df["label_raw"].unique():
            for pos, part in enumerate(raw.split(";")):
                spellings[(pos, part.strip().lower())].add(part)
        problems["label_case_variants"] = sorted(
            " | ".join(sorted(v)) for v in spellings.values() if len(v) > 1)

        degenerate = df[(df["n_points"] < 3) | (df["poly_area"] <= 0)]
        problems["degenerate_polygons"] = degenerate["image_id"].tolist()

        oob = df[(df["xmin"] < -oob_tol) | (df["ymin"] < -oob_tol) |
                 (df["xmax"] > df["img_w"] + oob_tol) |
                 (df["ymax"] > df["img_h"] + oob_tol)]
        problems["out_of_bounds_polygons"] = oob["image_id"].tolist()

        tiny = df[(df["poly_area"] > 0) & (df["poly_area"] < min_area)]
        problems["very_small_polygons"] = tiny["image_id"].tolist()

    if check_sizes:
        from PIL import Image
        size_mismatch, mask_aspect, unreadable = [], [], []
        for rec in index.itertuples(index=False):
            try:
                with Image.open(rec.img_path) as im:
                    w, h = im.size
            except OSError:
                unreadable.append(rec.image_id)
                continue
            m = meta.get(rec.image_id)
            if m and (m["img_w"], m["img_h"]) != (w, h):
                size_mismatch.append(rec.image_id)
            if rec.mask_path:
                with Image.open(rec.mask_path) as mk:
                    mw, mh = mk.size
                # Masks are downscaled; only the aspect ratio has to agree.
                if abs(mw / mh - w / h) > 0.02:
                    mask_aspect.append(rec.image_id)
        problems["unreadable_images"] = unreadable
        problems["json_size_mismatch"] = size_mismatch
        problems["mask_aspect_mismatch"] = mask_aspect

    print("\n=== Integrity checks ===")
    for key, bad in problems.items():
        status = "OK" if not bad else f"{len(bad)} affected"
        preview = "" if not bad else f"  e.g. {list(bad)[:6]}"
        print(f"  {key:<24} {status}{preview}")
    return problems


# --------------------------------------------------------------------------
# View layer
# --------------------------------------------------------------------------

def _label_colors(labels):
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab20")
    return {lab: cmap(i % 20) for i, lab in enumerate(sorted(labels))}


def _load_display(path, max_side=1800):
    """Open a large JPEG at reduced resolution. Returns (image, (W, H) original).

    PIL's draft mode lets the JPEG decoder skip straight to 1/2, 1/4 or 1/8
    scale, which is what keeps the browser responsive on 20-MP frames.
    """
    from PIL import Image
    with Image.open(path) as im:
        full = im.size
        if im.format == "JPEG":
            im.draft("RGB", (max_side, max_side))
        img = im.convert("RGB")
    img.thumbnail((max_side, max_side))
    return img, full


def _crop_window(objs, full_size, pad=0.4):
    """Square window (x0, y0, x1, y1) around the polygons, clamped to the image.

    Square so panels in a grid stay the same shape however elongated the
    polygon is.
    """
    W, H = full_size
    x1 = min(o["xmin"] for o in objs)
    y1 = min(o["ymin"] for o in objs)
    x2 = max(o["xmax"] for o in objs)
    y2 = max(o["ymax"] for o in objs)
    side = min(max(x2 - x1, y2 - y1) * (1 + 2 * pad) + 80, min(W, H))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    cx = min(max(cx, side / 2), W - side / 2)
    cy = min(max(cy, side / 2), H - side / 2)
    return cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2


def _load_region(path, window, max_side=1200):
    """Read just ``window`` of the image at (up to) full resolution."""
    from PIL import Image
    x0, y0, x1, y1 = (int(round(v)) for v in window)
    with Image.open(path) as im:
        region = im.crop((x0, y0, x1, y1)).convert("RGB")
    region.thumbnail((max_side, max_side))
    return region, (x0, y0, x1, y1)


def _draw(ax, img, full_size, objs, colors, col, crop=False, pad=0.4,
          mask_path=None, show_text=True, fontsize=8, img_path=None,
          region_side=1200):
    """Render one image (in original pixel coordinates) with its polygons.

    With ``crop`` and ``img_path`` set, the zoom window is re-read from the
    full-resolution file so small defects are not shown as preview pixels.
    """
    import numpy as np
    from matplotlib.patches import Polygon

    W, H = full_size
    ax.imshow(img, extent=(0, W, H, 0), interpolation="antialiased")
    window = _crop_window(objs, full_size, pad) if crop and objs else None
    if window and img_path and (window[2] - window[0]) * img.width / W < region_side:
        region, (x0, y0, x1, y1) = _load_region(img_path, window, region_side)
        ax.imshow(region, extent=(x0, x1, y1, y0), interpolation="antialiased")
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])

    if mask_path:
        from PIL import Image
        with Image.open(mask_path) as mk:
            m = np.asarray(mk.convert("L")) > 127
        shade = np.zeros(m.shape + (4,))
        shade[~m] = (0, 0, 0, 0.5)  # dim everything that is not blade
        ax.imshow(shade, extent=(0, W, H, 0), interpolation="nearest")
        if m.any() and not m.all():
            ax.contour(np.linspace(0, W, m.shape[1]), np.linspace(0, H, m.shape[0]),
                       m.astype(float), levels=[0.5], colors="cyan",
                       linewidths=1.0)

    for o in objs:
        color = colors.get(o[col], "red")
        if len(o["points"]) >= 2:
            ax.add_patch(Polygon(o["points"], closed=True, facecolor=(*color[:3], 0.18),
                                 edgecolor=color, linewidth=1.8))
        if show_text:
            ax.text(o["xmin"], o["ymin"], o[col], fontsize=fontsize,
                    color="white", va="bottom", clip_on=True,
                    bbox=dict(facecolor=color, pad=1.2, edgecolor="none"))

    if window:
        ax.set_xlim(window[0], window[2])
        ax.set_ylim(window[3], window[1])  # inverted for images


def class_grid(df, label=None, level="full", n=16, ncols=4, crop=False,
               mask=False, seed=0, save=None, show=True):
    """Static contact sheet of annotated images. Works in Colab.

    With ``label`` set, only images containing that label (at ``level``) are
    sampled, and only those polygons are drawn.
    """
    import matplotlib.pyplot as plt

    col = LEVELS[level]
    index = df.attrs["index"].set_index("image_id")
    label = _match_label(df, label, level)
    sub = df if label is None else df[df[col] == label]
    if sub.empty:
        raise ValueError(f"No instances found for label={label!r}")

    ids = sub["image_id"].drop_duplicates()
    if len(ids) > n:
        ids = ids.sample(n, random_state=seed)
    ids = ids.tolist()

    colors = _label_colors(df[col].unique())
    ncols = min(ncols, len(ids))
    nrows = -(-len(ids) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.9 * nrows)
                             if not crop else (3.2 * ncols, 3.4 * nrows))
    axes = [axes] if nrows * ncols == 1 else list(axes.ravel())

    for ax, iid in zip(axes, ids):
        rec = index.loc[iid]
        img, full = _load_display(rec["img_path"], max_side=900)
        objs = sub[sub["image_id"] == iid].to_dict("records")
        _draw(ax, img, full, objs, colors, col, crop=crop, fontsize=6,
              mask_path=rec["mask_path"] if mask else None,
              img_path=rec["img_path"], region_side=600)
        ax.set_title(f"{rec['blade']} / {rec['stem'].split('_')[0]}", fontsize=8)

    for ax in axes[len(ids):]:
        ax.set_axis_off()

    fig.suptitle(f"{label or 'all labels'} ({level}) — {len(sub)} polygons, "
                 f"{sub['image_id'].nunique()} images"
                 + ("  (cropped)" if crop else ""), fontsize=11)
    fig.tight_layout()

    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
        print(f"Saved {save}")
    if show:
        plt.show()
    return fig


class AnnotationBrowser:
    """Arrow-key viewer over the Blade30 folders. Local GUI backend only."""

    def __init__(self, df, label=None, level="full", crop=False, mask=False,
                 all_images=False):
        import matplotlib.pyplot as plt

        self.df = df
        self.index = df.attrs["index"]
        self.paths = self.index.set_index("image_id")
        self.levels = list(LEVELS)
        self.level_idx = self.levels.index(level)
        self.crop = crop
        self.mask = mask
        self.all_images = all_images
        self.show_text = True
        self.i = 0
        self._cache = {}

        self._set_level(keep_label=_match_label(df, label, level))
        self._free_matplotlib_keys()
        self._rebuild_index()

        self.fig, self.ax = plt.subplots(figsize=(11, 8))
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._render()
        plt.show()

    @staticmethod
    def _free_matplotlib_keys():
        """Unbind matplotlib defaults that collide with the browser keys."""
        import matplotlib.pyplot as plt
        taken = {"left", "right", "c", "f", "l", "b", "B", "m", "u", "t"}
        for param in ("keymap.back", "keymap.forward", "keymap.fullscreen",
                      "keymap.yscale", "keymap.xscale"):
            try:
                plt.rcParams[param] = [k for k in plt.rcParams[param]
                                       if k not in taken]
            except Exception:
                pass

    # -- state -----------------------------------------------------------
    @property
    def level(self):
        return self.levels[self.level_idx]

    @property
    def col(self):
        return LEVELS[self.level]

    @property
    def active_label(self):
        return self.filters[self.filter_idx]

    def _set_level(self, keep_label=None):
        classes = sorted(self.df[self.col].dropna().unique())
        self.filters = [None] + classes
        self.filter_idx = (self.filters.index(keep_label)
                           if keep_label in self.filters else 0)
        self.colors = _label_colors(classes)

    def _rebuild_index(self, keep_current=True):
        current = self.ids[self.i] if keep_current and getattr(self, "ids", None) else None
        lab = self.active_label
        if lab is None and self.all_images:
            self.ids = self.index["image_id"].tolist()
        else:
            sub = self.df if lab is None else self.df[self.df[self.col] == lab]
            annotated = set(sub["image_id"])
            # Keep dataset order (blade, then frame number), not parse order.
            self.ids = [iid for iid in self.index["image_id"] if iid in annotated]
        if current in self.ids:
            self.i = self.ids.index(current)
        else:
            self.i = min(self.i, max(0, len(self.ids) - 1))

    def _jump_blade(self, step):
        blades = [iid.split("/", 1)[0] for iid in self.ids]
        here = blades[self.i]
        order = list(dict.fromkeys(blades))
        target = order[(order.index(here) + step) % len(order)]
        self.i = blades.index(target)

    # -- events ----------------------------------------------------------
    def _on_key(self, event):
        key = event.key
        if key == "f":
            self.filter_idx = (self.filter_idx + 1) % len(self.filters)
            self._rebuild_index()
        elif key == "l":
            self.level_idx = (self.level_idx + 1) % len(self.levels)
            self._set_level()
            self._rebuild_index()
        elif key == "u":
            self.all_images = not self.all_images
            self._rebuild_index()
        elif key == "c":
            self.crop = not self.crop
        elif key == "m":
            self.mask = not self.mask
        elif key == "t":
            self.show_text = not self.show_text
        elif not self.ids:
            return
        elif key == "right":
            self.i = (self.i + 1) % len(self.ids)
        elif key == "left":
            self.i = (self.i - 1) % len(self.ids)
        elif key == "down":
            self.i = (self.i + 10) % len(self.ids)
        elif key == "up":
            self.i = (self.i - 10) % len(self.ids)
        elif key == "b":
            self._jump_blade(+1)
        elif key == "B":
            self._jump_blade(-1)
        else:
            return  # let matplotlib handle q, s, etc.
        self._render()

    def _image(self, path):
        if path not in self._cache:
            if len(self._cache) > 12:
                self._cache.pop(next(iter(self._cache)))
            self._cache[path] = _load_display(path)
        return self._cache[path]

    def _render(self):
        self.ax.clear()
        lab = self.active_label
        status = (f"filter: {lab or 'all'}   level: {self.level}   "
                  f"crop: {'on' if self.crop else 'off'}   "
                  f"mask: {'on' if self.mask else 'off'}   "
                  f"unannotated: {'shown' if self.all_images and lab is None else 'hidden'}")
        if not self.ids:
            self.ax.set_axis_off()
            self.ax.set_title(f"no images match\n{status}", fontsize=10)
            self.fig.canvas.draw_idle()
            return

        iid = self.ids[self.i]
        rec = self.paths.loc[iid]
        rows = self.df[self.df["image_id"] == iid]
        n_total = len(rows)
        if lab is not None:
            rows = rows[rows[self.col] == lab]
        objs = rows.to_dict("records")

        try:
            img, full = self._image(rec["img_path"])
        except OSError as exc:
            self.ax.text(0.5, 0.5, f"cannot open {iid}\n{exc}", ha="center")
            self.ax.set_axis_off()
            full = None
        else:
            _draw(self.ax, img, full, objs, self.colors, self.col,
                  crop=self.crop, show_text=self.show_text, fontsize=8,
                  mask_path=rec["mask_path"] if self.mask else None,
                  img_path=rec["img_path"])

        if rec["json_path"] is None:
            present = "no JSON (unannotated)"
        else:
            counts = rows[self.col].value_counts()
            present = ", ".join(f"{k} x{v}" if v > 1 else k
                                for k, v in counts.items()) or "none"
            if len(present) > 140:
                present = present[:137] + "..."
            shown = (f"{n_total} polygon(s)" if lab is None
                     else f"{len(rows)} of {n_total} polygon(s)")
            present = f"{shown}: {present}"
        size = f"{full[0]}x{full[1]}" if full else "?"
        self.ax.set_title(
            f"[{self.i + 1}/{len(self.ids)}]  {rec['blade']} / {rec['stem']}.jpg"
            f"  ({size})\n{present}\n{status}", fontsize=9)
        self.fig.tight_layout()
        self.fig.canvas.draw_idle()


def browse(df, label=None, level="full", crop=False, mask=False,
           all_images=False):
    """Launch the interactive browser, with a clear error on a dead backend."""
    import matplotlib
    backend = matplotlib.get_backend().lower()
    if backend in ("agg", "module://matplotlib_inline.backend_inline"):
        raise RuntimeError(
            f"Backend {matplotlib.get_backend()!r} cannot receive key events.\n"
            "Run this file as a script from the terminal, or in a notebook "
            "cell run '%matplotlib qt' (needs pyqt) first. In Colab, use "
            "class_grid() instead — Colab has no interactive backend."
        )
    print("Keys:  <- -> prev/next | up/down jump 10 | b/B next/prev blade | "
          "f filter | l label level | c crop | m mask | u unannotated | "
          "t text | s save | q quit")
    return AnnotationBrowser(df, label=label, level=level, crop=crop,
                             mask=mask, all_images=all_images)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("command", choices=["check", "stats", "grid", "browse"])
    p.add_argument("--root", default=str(DEFAULT_ROOT),
                   help=f"dataset root holding Blade_N/ folders "
                        f"(default: {DEFAULT_ROOT})")
    p.add_argument("--blade", type=int, nargs="+",
                   help="restrict to these blade numbers, e.g. --blade 1 24")
    p.add_argument("--label", help="restrict to one label (exact or unique "
                                   "substring at the chosen --level)")
    p.add_argument("--level", choices=list(LEVELS), default="full",
                   help="label grouping: full | category | location")
    p.add_argument("--n", type=int, default=16, help="grid: images to show")
    p.add_argument("--ncols", type=int, default=4)
    p.add_argument("--crop", action="store_true", help="zoom to the defect")
    p.add_argument("--mask", action="store_true", help="overlay the blade mask")
    p.add_argument("--all-images", action="store_true",
                   help="browse: include images with no JSON")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", help="grid: write the figure to this path")
    p.add_argument("--csv", help="stats: write the polygon table to this path")
    p.add_argument("--check-sizes", action="store_true",
                   help="check: open every image/mask to verify sizes")
    p.add_argument("--no-corrections", action="store_true",
                   help=f"ignore {DEFAULT_CORRECTIONS.name} and show the "
                        "dataset as published")
    args = p.parse_args(argv)

    index = load_index(args.root, blades=args.blade)
    df = load_annotations(index, corrections=None if args.no_corrections
                          else DEFAULT_CORRECTIONS)

    if args.command == "check":
        check_integrity(df, check_sizes=args.check_sizes)
    elif args.command == "stats":
        summarize(df, level=args.level)
        if args.csv:
            out = df.copy()
            out["points"] = out["points"].map(json.dumps)
            out.to_csv(args.csv, index=False)
            print(f"\nPolygon table written to {args.csv}")
    elif args.command == "grid":
        class_grid(df, label=args.label, level=args.level, n=args.n,
                   ncols=args.ncols, crop=args.crop, mask=args.mask,
                   seed=args.seed, save=args.save)
    elif args.command == "browse":
        browse(df, label=args.label, level=args.level, crop=args.crop,
               mask=args.mask, all_images=args.all_images)
    return 0


if __name__ == "__main__":
    sys.exit(main())
