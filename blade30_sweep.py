"""
blade30_sweep.py - tiler sensitivity sweep (milestone ver 3, section 4).

Axes, as the milestone states them:
    coverage threshold (--pos-frac)   5, 10, 15, 20, 25, 30 %
    blade-mask threshold              25, 50 %
    stride                            224, 112 (50 % overlap)
with rule R5 (mask overrides) on. R1-R3 stay on, as in the baseline run.

A fourth axis turns rule R6 (elongation relief, blade30_tiler --elongation-relief)
off and on, with the tiler's default a and R.

Every cell is scored on the milestone's three selection criteria:
    C1  enough severe patches to report a rate at all
    C2  severe patches present in every fold (fold_blade, the primary protocol)
    C3  no fold whose defect patches come from a single feature

Coverage and blade-mask thresholds only change how an already-cut tile is
labelled or kept, so each stride is tiled once (at the lower mask threshold)
with every tile's coverage by every polygon stored; each cell is then a
re-labelling of that table, using the tiler's own precedence and exclusion
rules. A baseline cell (stride 224, mask 50 %, coverage 25 %, R5 off) is
recomputed and checked against the published tiling_summary.json, so the
sweep is tied to the run in the milestone.

Writes <out>/sweep_cells.csv, sweep_folds.csv, severe_feature_thresholds.csv,
sweep_report.md. Reads only; never writes the patch manifest.

Usage (NU_CIVE7150 env):
    python blade30_sweep.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import shapely

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import blade30_tiler as T  # noqa: E402


def _blade_fraction_einsum(mask, xs, ys, patch, w, h):
    """Same product as T.blade_fraction, computed without BLAS. The OpenBLAS
    kernel this env selects for the host CPU segfaults on the stride-112 shapes
    (e.g. 31x200 @ 200x300); einsum without optimize= never calls BLAS.
    Agrees with the BLAS result to ~1e-10 at stride 224 (baseline check)."""
    ax = T.overlap_matrix(xs, patch, mask.shape[1], w)
    ay = T.overlap_matrix(ys, patch, mask.shape[0], h)
    return np.einsum("ij,jk,lk->il", ay, mask.astype(np.float64), ax) / float(patch * patch)


T.blade_fraction = _blade_fraction_einsum   # tile_stride and override_patches call T.blade_fraction

POS_FRACS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
MASK_FRACS = [0.25, 0.50]
STRIDES = [224, 112]
BUCKETS = ["Severe", "Schedule", "Contamination", "Clean add-on", "background"]
POSITIVE = ["Severe", "Schedule", "Contamination", "Clean add-on"]
C1_MIN_SEVERE = 30          # see report: about 1.5x the baseline's 19, >= ~5 per fold
ELONG = (0.75, 34.5)        # R6 (a, R): the tiler's --elong-a / --elong-R defaults


def tile_stride(index, ann, stride, patch, min_mask):
    """Tile every frame once at ``stride``. Returns
    hits   one row per (tile, polygon) overlap: tile, cov, bucket, rank, feature, instance,
           r (R6 elongation ratio; measured where cov < the largest swept threshold)
    tiles  one row per tile that overlaps any polygon: tile, image_id, blade, frame, bf
    bg     per frame: counts of no-overlap tiles with bf >= 0.5 and 0.25 <= bf < 0.5
    ovr    R5 patches (rows as the tiler emits them) for MASK_OVERRIDES frames
    """
    by_image = {k: g.reset_index(drop=True) for k, g in ann.groupby("image_id")}
    r4 = set(T.union_incomplete_features(ann).index)
    args = SimpleNamespace(patch=patch)
    hits, tiles, bg, ovr = [], [], [], []
    tid = 0
    last_blade = None
    for rec in index.itertuples(index=False):
        if rec.blade_no != last_blade:
            print(f"    blade {rec.blade_no}", flush=True)
            last_blade = rec.blade_no
        sub = by_image.get(rec.image_id)
        mask = T.load_mask(rec.mask_path)
        if rec.image_id in T.MASK_OVERRIDES:
            ovr += T.override_patches(rec, sub, mask, args, r4)
        xs = np.arange(0, rec.img_w - patch + 1, stride)
        ys = np.arange(0, rec.img_h - patch + 1, stride)
        bf = T.blade_fraction(mask, xs, ys, patch, rec.img_w, rec.img_h)
        iy, ix = np.nonzero(bf >= min_mask)
        bft = bf[iy, ix]
        if sub is None or not len(sub):
            any_hit = np.zeros(len(iy), bool)
        else:
            x0s, y0s = xs[ix], ys[iy]
            boxes = shapely.box(x0s, y0s, x0s + patch, y0s + patch)
            cov = T.cover_matrix(boxes, sub, patch)
            rr = T.elongation_ratio(np.where(cov < max(POS_FRACS), cov, 0.0), boxes, sub)
            any_hit = (cov > 0).any(axis=1)
            for t in np.flatnonzero(any_hit):
                tiles.append((tid, rec.image_id, rec.blade_no, rec.frame, bft[t]))
                for j in np.flatnonzero(cov[t] > 0):
                    hits.append((tid, cov[t, j], sub["bucket"].iat[j], T.RANK[sub["bucket"].iat[j]],
                                 sub["feature_id"].iat[j], sub["instance_id"].iat[j], rr[t, j]))
                tid += 1
        nb = ~any_hit
        bg.append((rec.image_id, rec.blade_no, rec.frame,
                   int((nb & (bft >= 0.5)).sum()), int((nb & (bft < 0.5)).sum()),
                   int(bf.size)))
    hits = pd.DataFrame(hits, columns=["tile", "cov", "bucket", "rank", "feature_id", "instance_id", "r"])
    tiles = pd.DataFrame(tiles, columns=["tile", "image_id", "blade_no", "frame", "bf"])
    bg = pd.DataFrame(bg, columns=["image_id", "blade_no", "frame", "bg50", "bg25_50", "n_grid"])
    return hits, tiles, bg, pd.DataFrame(ovr)


def label_cell(hits, tiles, bg, ovr, pos_frac, min_mask, r5, ext_frames, folds, elong=None):
    """Re-label the stored tiles at one (pos_frac, min_mask, r5, R6) cell. Returns
    (positives, background counts per frame) after exclusions, with folds.
    elong = (a, R) turns R6 on: per-pair threshold pos_frac * relief_factor(r)."""
    blade_fold, feat_fold, frame_fold = folds
    ovr_ids = set(T.MASK_OVERRIDES) if r5 else set()

    t = tiles[(tiles["bf"] >= min_mask) & ~tiles["image_id"].isin(ovr_ids)]
    h = hits[hits["tile"].isin(t["tile"])]
    thr = pos_frac * (T.relief_factor(h["r"], *elong) if elong else 1.0)
    q = h[h["cov"] >= thr].sort_values(["tile", "rank", "cov", "instance_id"],
                                             ascending=[True, True, False, True])
    win = q.drop_duplicates("tile").set_index("tile")
    feats = h.groupby("tile")["feature_id"].agg(lambda s: sorted(set(s)))

    lab = t.set_index("tile").join(win[["bucket", "cov", "feature_id"]])
    lab["bucket"] = lab["bucket"].fillna("partial")
    lab["feature_ids"] = feats.reindex(lab.index)

    key = list(zip(lab["blade_no"], lab["frame"]))
    on_r1 = np.array([k in ext_frames for k in key], bool)
    excl = np.where(lab["blade_no"].isin(T.R3_BLADES), "R3",
           np.where(on_r1 & (lab["bucket"] == "partial"), "R1",
           np.where((lab["blade_no"] == T.R2_BLADE) & lab["bucket"].isin(T.CLEAN_POOL), "R2",
           np.where(lab["bucket"] == "partial", "partial", ""))))
    lab["excluded_by"] = excl
    pos = lab[lab["excluded_by"] == ""].reset_index()
    pos = pos[["image_id", "blade_no", "frame", "bucket", "cov", "feature_id", "feature_ids"]]

    if r5 and len(ovr):
        o = ovr.assign(image_id=ovr["image_path"].str.replace(r"\.[^.]+$", "", regex=True),
                       cov=ovr["pos_cover"], feature_id=ovr["pos_feature_ids"].str[0])
        o = o[o["blade_frac"].ge(0) & ~o["blade_no"].isin(T.R3_BLADES)]
        pos = pd.concat([pos, o[pos.columns]], ignore_index=True)

    pos["fold_blade"] = pos["blade_no"].map(blade_fold)
    pos["fold_feature"] = [feat_fold[f[0]] if isinstance(f, list) and f else frame_fold[i]
                           for f, i in zip(pos["feature_ids"], pos["image_id"])]

    b = bg[~bg["image_id"].isin(ovr_ids)].copy()
    b["n"] = b["bg50"] + (b["bg25_50"] if min_mask < 0.5 else 0)
    keep = ~(b["blade_no"].isin(T.R3_BLADES)
             | (b["blade_no"] == T.R2_BLADE)
             | pd.Series([k in ext_frames for k in zip(b["blade_no"], b["frame"])], index=b.index))
    b = b[keep]
    b["fold_blade"] = b["blade_no"].map(blade_fold)
    b["fold_feature"] = b["image_id"].map(frame_fold)
    n_partial = int((lab["excluded_by"] == "partial").sum())
    return pos, b, n_partial


def score(pos, b, n_folds, n_sev_feats, n_feats_by_bucket):
    """Counts, fold coverage, feature dominance and label purity for one cell."""
    row = {}
    by_b = pos["bucket"].value_counts()
    for k in POSITIVE:
        row[k] = int(by_b.get(k, 0))
    row["background"] = int(b["n"].sum() + by_b.get("background", 0))
    row["defect"] = row["Severe"] + row["Schedule"]
    row["clean_to_defect"] = round((row["background"] + row["Clean add-on"]) / max(row["defect"], 1), 1)

    sev = pos[pos["bucket"] == "Severe"]
    dfc = pos[pos["bucket"].isin(T.DEFECT)]
    row["severe_features_with_patch"] = f"{sev['feature_id'].nunique()}/{n_sev_feats}"
    row["severe_blades_with_patch"] = ",".join(str(x) for x in sorted(sev["blade_no"].unique()))
    sp = sev["feature_id"].value_counts()
    row["severe_top_feature_share"] = round(sp.iloc[0] / sp.sum(), 2) if len(sp) else None
    pf = pos.groupby("bucket")["feature_id"].nunique()
    row["features_with_patch"] = f"{int(pf.reindex(POSITIVE).fillna(0).sum())}/{sum(n_feats_by_bucket.values())}"

    fold_rows = []
    for proto in ("fold_blade", "fold_feature"):
        for k in range(n_folds):
            s = sev[sev[proto] == k]
            d = dfc[dfc[proto] == k]
            fold_rows.append({"protocol": proto, "fold": k, "severe": len(s),
                              "severe_features": s["feature_id"].nunique(),
                              "defect": len(d), "defect_features": d["feature_id"].nunique()})
    f = pd.DataFrame(fold_rows)
    for proto, tag in (("fold_blade", "blade"), ("fold_feature", "feat")):
        g = f[f["protocol"] == proto]
        row[f"severe_per_fold_{tag}"] = "/".join(str(v) for v in g["severe"])
        row[f"severe_feats_per_fold_{tag}"] = "/".join(str(v) for v in g["severe_features"])
        row[f"defect_feats_per_fold_{tag}"] = "/".join(str(v) for v in g["defect_features"])
        row[f"C2_{tag}"] = bool((g["severe"] > 0).all())
        row[f"C3_{tag}"] = bool((g["defect_features"] >= 2).all())
    row["C1"] = row["Severe"] >= C1_MIN_SEVERE

    row["severe_median_cov"] = round(float(sev["cov"].median()), 3) if len(sev) else None
    row["defect_median_cov"] = round(float(dfc["cov"].median()), 3) if len(dfc) else None
    row["defect_share_cov_lt_25"] = round(float((dfc["cov"] < 0.25).mean()), 2) if len(dfc) else None
    return row, f


def severe_thresholds(hits, tiles, ann, ext_frames, r5):
    """Per severe feature: the largest coverage any kept tile reaches, i.e. the
    highest --pos-frac at which the feature still yields a patch (Severe is top
    precedence, so no other bucket can take the tile)."""
    sev = ann[ann["bucket"] == "Severe"].groupby("feature_id").agg(
        blade_no=("blade_no", "first"), label=("label", "first"), n_obs=("instance_id", "size"),
        max_poly_area=("poly_area", "max"))
    ovr_ids = set(T.MASK_OVERRIDES) if r5 else set()
    t = tiles[~tiles["image_id"].isin(ovr_ids) & ~tiles["blade_no"].isin(T.R3_BLADES)]
    h = hits[(hits["bucket"] == "Severe")].merge(t[["tile", "bf"]], on="tile")
    out = sev.copy()
    for mm in MASK_FRACS:
        hm = h[h["bf"] >= mm]
        out[f"max_cov_mask{int(mm * 100)}"] = (hm.groupby("feature_id")["cov"].max()
                                               .reindex(out.index).round(4))
        # Highest base --pos-frac at which R6 still admits the feature.
        eff = hm["cov"] / T.relief_factor(hm["r"], *ELONG)
        out[f"max_cov_r6_mask{int(mm * 100)}"] = (eff.groupby(hm["feature_id"]).max()
                                                  .reindex(out.index).round(4))
    return out


def baseline_check(args, index, ann, folds, ext_frames, n_folds, n_sev, nfb):
    """Recompute the published run (stride 224, mask 50 %, coverage 25 %, R5 off)."""
    pub = Path(args.out).parent / "tiling_summary.json"
    hits, tiles, bg, ovr = tile_stride(index, ann, 224, args.patch, 0.25)
    pos, b, _ = label_cell(hits, tiles, bg, ovr, 0.25, 0.50, False, ext_frames, folds)
    row, _ = score(pos, b, n_folds, n_sev, nfb)
    got = {k: row[k] for k in BUCKETS}
    if not pub.is_file():
        return got, None, (hits, tiles, bg, ovr)
    want = json.loads(pub.read_text(encoding="utf-8"))["by_bucket"]
    return got, want, (hits, tiles, bg, ovr)


def write_report(cells, folds_df, sev_thr, base, path, r6_check=None):
    L = ["# Blade30 tiler sensitivity sweep", "",
         "Axes: coverage threshold (--pos-frac) 5-30 %, blade-mask threshold 25 / 50 %, "
         f"stride 224 / 112, rule R6 (elongation relief, a = {ELONG[0]:g}, R = {ELONG[1]:g}) "
         "off / on. R1-R3 on, R5 (mask overrides) on.", "",
         f"Baseline reproduction (stride 224, mask 50 %, coverage 25 %, R5 off): "
         f"recomputed {base[0]} vs published {base[1]} -> "
         f"**{'MATCH' if base[0] == base[1] else 'MISMATCH'}**.", "",
         *([f"R6 cross-check against blade30_tiler --elongation-relief (same cell): sweep "
            f"{r6_check[0]} vs tiler {r6_check[1]} -> "
            f"**{'MATCH' if r6_check[0] == r6_check[1] else 'MISMATCH'}**.", ""] if r6_check else []),
         f"Criteria: C1 severe patches >= {C1_MIN_SEVERE}; C2 every fold_blade fold holds a "
         f"severe patch; C3 every fold_blade fold's defect patches come from >= 2 features.", ""]
    cols = ["stride", "r6", "mask", "pos_frac", "Severe", "Schedule", "Contamination", "Clean add-on",
            "clean_to_defect", "severe_features_with_patch", "severe_blades_with_patch",
            "severe_per_fold_blade", "severe_feats_per_fold_blade", "defect_feats_per_fold_blade",
            "severe_per_fold_feat", "features_with_patch", "severe_median_cov",
            "defect_share_cov_lt_25", "C1", "C2_blade", "C3_blade", "C2_feat", "C3_feat"]
    c = cells[cols].copy()
    L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in c.itertuples(index=False):
        L.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    L += ["", "## Severe features: highest coverage any kept tile reaches", "",
          "A feature yields a severe patch at a given --pos-frac only if this value is at or "
          "above it. Blank = no on-blade tile touches it at that mask threshold.", ""]
    st = sev_thr.reset_index()
    L += ["| " + " | ".join(st.columns) + " |", "|" + "---|" * len(st.columns)]
    for r in st.itertuples(index=False):
        L.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


SELECTED = (112, 0.25, 0.10, True)   # stride, mask, pos_frac, R6: marked on the figure
R6_INK = "#6a4ce2"                    # violet: not a Figure 2 bucket colour


def sweep_figure(cells, sev_thr, path):
    """sweep_figure.png: four panels against the coverage threshold. Grey and
    black lines are R6 off, one per (stride, blade-mask) pair: stride told apart
    by ink and marker, mask by line style. The violet line is stride 112, mask
    25 % with R6 on. No bucket colour from Figure 2 is reused."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    INK = T.INK
    style = {112: dict(color=INK["primary"], marker="o"), 224: dict(color=INK["muted"], marker="s")}
    ls = {0.50: "-", 0.25: (0, (4, 2))}
    c = cells.copy()
    c["r6"] = c["r6"].astype(str).str.lower().eq("true")
    c["sev_feats"] = c["severe_features_with_patch"].str.split("/").str[0].astype(int)
    c["folds_with_severe"] = c["severe_per_fold_blade"].map(
        lambda s: sum(int(v) > 0 for v in str(s).split("/")))
    c["x"] = c["pos_frac"] * 100
    off, on = c[~c["r6"]], c[c["r6"] & (c["stride"] == 112) & (c["mask"] == 0.25)]
    b17 = sev_thr.loc[sev_thr["blade_no"] == 17, "max_cov_mask25"].groupby(level="stride").max()

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True)
    fig.patch.set_facecolor(INK["surface"])
    panels = [("sev_feats", "A  Severe features with at least one patch (of 11)", (0, 11.8)),
              ("folds_with_severe", "B  Blade-grouped folds holding a severe patch (of 5)", (0, 5.6)),
              ("Severe", "C  Severe patches", None),
              ("defect_share_cov_lt_25", "D  Defect patches less than 25 % covered (share)", (0, 0.42))]
    for ax, (col, title, ylim) in zip(axes.flat, panels):
        T._style(ax)
        for (st, mm), g in off.groupby(["stride", "mask"]):
            g = g.sort_values("x")
            ax.plot(g["x"], g[col], ls=ls[mm], lw=2, ms=5, mec=INK["surface"], mew=1.2,
                    **style[st])
        g = on.sort_values("x")
        ax.plot(g["x"], g[col], ls=ls[0.25], lw=2, ms=5, marker="D", color=R6_INK,
                mec=INK["surface"], mew=1.2)
        sel = c[(c["stride"] == SELECTED[0]) & (c["mask"] == SELECTED[1])
                & (c["pos_frac"] == SELECTED[2]) & (c["r6"] == SELECTED[3])]
        ax.plot(sel["x"], sel[col], "o", ms=13, mfc="none", mec=INK["primary"], mew=1.4)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK["primary"])
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xticks([5, 10, 15, 20, 25, 30])
    ax = axes[0, 1]
    ax.axhline(5, color=INK["axis"], lw=1)
    for st, v in b17.items():
        ax.axvline(v * 100, color=style[st]["color"], lw=1, ls=":")
    ax.text(b17.max() * 100 + 0.4, 0.35,
            f"blade 17's best tile (R6 off, mask 25 %):\n{b17.get(112, float('nan')) * 100:.2f} % "
            f"(stride 112), {b17.get(224, float('nan')) * 100:.2f} % (224)",
            fontsize=7.5, color=INK["secondary"], va="bottom")
    axes[1, 1].axhline(0, color=INK["axis"], lw=1)
    for ax in axes[1]:
        ax.set_xlabel("Coverage threshold: share of the tile inside the polygon (%)",
                      fontsize=8.5, color=INK["secondary"])
    handles = [Line2D([], [], lw=2, ls=ls[mm], **style[st], ms=5,
                      label=f"stride {st}, blade mask {int(mm * 100)} %")
               for st in (112, 224) for mm in (0.50, 0.25)]
    handles.append(Line2D([], [], lw=2, ls=ls[0.25], marker="D", ms=5, color=R6_INK,
                          label="stride 112, blade mask 25 %, R6 on"))
    handles.append(Line2D([], [], ls="none", marker="o", ms=11, mfc="none", mec=INK["primary"],
                          label=f"selected: stride {SELECTED[0]}, mask {int(SELECTED[1] * 100)} %, "
                                f"coverage {int(SELECTED[2] * 100)} %, R6 on"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8,
               labelcolor=INK["secondary"], bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, dpi=200, facecolor=INK["surface"])
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", default=str(T.qc.DEFAULT_ROOT))
    p.add_argument("--export", default=str(T.DEFAULT_EXPORT))
    p.add_argument("--out", default=str(T.DEFAULT_OUT / "sensitivity_sweep"))
    p.add_argument("--patch", type=int, default=224)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--strides", type=int, nargs="+", default=STRIDES)
    p.add_argument("--plot-only", action="store_true", help="redraw the figure from the CSVs")
    p.add_argument("--check-r6", help="tiling_summary.json of a tiler run with --elongation-relief "
                                      "at stride 224, mask 50 %%, pos-frac 25 %%, R5 off")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        sweep_figure(pd.read_csv(out / "sweep_cells.csv"),
                     pd.read_csv(out / "severe_feature_thresholds.csv")
                     .set_index(["stride", "feature_id"]), out / "sweep_figure.png")
        return

    index = T.load_frames(args.root)
    ann = T.add_geometry(T.load_annotations(index, args.export))
    T.validate_counts(ann, index)
    ann["poly_area"] = shapely.area(ann["geom"].values)
    ext = T.resolve_extension_frames(ann, index)
    ext_frames = set(zip(ext["blade_no"], ext["frame"]))

    blade_fold, _ = T.assign_blade_folds(ann, index, args.folds, args.seed, include_r3=False)
    feat_fold, frame_fold, _ = T.assign_feature_folds(ann, index, args.patch, args.folds, args.seed)
    folds = (blade_fold, feat_fold, frame_fold)
    n_sev = ann.loc[ann["bucket"] == "Severe", "feature_id"].nunique()
    nfb = ann.groupby("bucket")["feature_id"].nunique().to_dict()

    got, want, cache224 = baseline_check(args, index, ann, folds, ext_frames, args.folds, n_sev, nfb)
    print("Baseline recomputed:", got)
    print("Baseline published: ", want, "->", "MATCH" if got == want else "MISMATCH")
    r6_check = None
    if args.check_r6:
        pos, b, _ = label_cell(*cache224, 0.25, 0.50, False, ext_frames, folds, ELONG)
        r6_got = {k: score(pos, b, args.folds, n_sev, nfb)[0][k] for k in BUCKETS}
        r6_want = json.loads(Path(args.check_r6).read_text(encoding="utf-8"))["by_bucket"]
        r6_check = (r6_got, r6_want)
        print("R6 baseline sweep: ", r6_got)
        print("R6 baseline tiler: ", r6_want, "->", "MATCH" if r6_got == r6_want else "MISMATCH")

    cells, fold_tabs, thr = [], [], []
    for stride in args.strides:
        print(f"Tiling at stride {stride} ...", flush=True)
        hits, tiles, bg, ovr = cache224 if stride == 224 else tile_stride(
            index, ann, stride, args.patch, min(MASK_FRACS))
        t = severe_thresholds(hits, tiles, ann, ext_frames, r5=True)
        thr.append(t.assign(stride=stride))
        for r6 in (False, True):
          for mm in MASK_FRACS:
            for pf in POS_FRACS:
                pos, b, n_partial = label_cell(hits, tiles, bg, ovr, pf, mm, True, ext_frames, folds,
                                               ELONG if r6 else None)
                row, f = score(pos, b, args.folds, n_sev, nfb)
                cells.append({"stride": stride, "r6": r6, "mask": mm, "pos_frac": pf,
                              "partial_excluded": n_partial, **row})
                fold_tabs.append(f.assign(stride=stride, r6=r6, mask=mm, pos_frac=pf))
                print(f"  R6 {'on ' if r6 else 'off'} mask {mm:.2f} cov {pf:.2f}: "
                      f"severe {row['Severe']:3d} ({row['severe_features_with_patch']}) "
                      f"[{row['severe_per_fold_blade']}] defect {row['defect']:5d} "
                      f"C1 {row['C1']} C2 {row['C2_blade']} C3 {row['C3_blade']}", flush=True)

    # Per-stride parts, so a stride can be (re)run on its own; the report merges them.
    for stride in args.strides:
        pd.DataFrame([c for c in cells if c["stride"] == stride]).to_csv(
            out / f"part_cells_{stride}.csv", index=False)
        pd.concat([f for f in fold_tabs if f["stride"].iat[0] == stride]).to_csv(
            out / f"part_folds_{stride}.csv", index=False)
        pd.concat([t for t in thr if t["stride"].iat[0] == stride]).to_csv(
            out / f"part_thr_{stride}.csv")
    parts = [s for s in STRIDES if (out / f"part_cells_{s}.csv").is_file()]
    cells = pd.concat([pd.read_csv(out / f"part_cells_{s}.csv") for s in parts], ignore_index=True)
    folds_df = pd.concat([pd.read_csv(out / f"part_folds_{s}.csv") for s in parts], ignore_index=True)
    sev_thr = (pd.concat([pd.read_csv(out / f"part_thr_{s}.csv") for s in parts])
               .set_index(["stride", "feature_id"]).sort_index())
    cells.to_csv(out / "sweep_cells.csv", index=False)
    folds_df.to_csv(out / "sweep_folds.csv", index=False)
    sev_thr.to_csv(out / "severe_feature_thresholds.csv")
    write_report(cells, folds_df, sev_thr, (got, want), out / "sweep_report.md", r6_check)
    sweep_figure(cells, sev_thr, out / "sweep_figure.png")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
