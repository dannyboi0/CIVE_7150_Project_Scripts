"""
blade30_method1.py - Method 1 of the CIVE 7150 project: multinomial logistic
regression on HOG + LBP patch features over the frozen Blade30 manifest, with
the two milestone baselines, the blade- vs feature-grouped protocol comparison
and the masked-vs-unmasked experiment with its controls.

Reads (never writes):
    Blade30_Tiles/frozen_m50_c10_r6_stride112/patch_manifest.parquet   (frozen)
    Blade30_Tiles/frozen_m50_c10_r6_stride112/excluded_patches.parquet
    Blade30_Dataset/Blade_N/<frame>.jpg and Blade_N/mask/<stem>.png
    CIVE_7150_Project_Scripts/blade30_dedup_export_corrections_1.csv  (feature buckets)

Writes:
    <cache>/          tiles.parquet, X_{unmasked,masked,offblade}.npy (float16),
                      aux.npz, features_meta.json      (default: outside OneDrive)
    Blade30_Results/method1/   OOF scores, models, metrics, figures, report

Features (one JPEG decode per frame; all tiles of a frame cut from shared maps):
    HOG  grey (PIL luma), centred [-1 0 1] gradient at native resolution, 9
         unsigned bins (soft-assigned to the two nearest), 28 px cells (8 x 8
         per 224 px tile), 2 x 2-cell blocks at 1-cell stride, L2-Hys with
         eps = 157 -> 7 * 7 * 36 = 1,764 dims. 28 divides 224 and 112, so all
         tiles of a frame share one cell grid and blocks are normalised once.
    LBP  rotation-invariant uniform LBP(8, 1) (10 codes) on a 4-level pyramid
         (full, 1/2, 1/4, 1/8 by 2 x 2 averaging) -> 40 dims, each level's
         histogram divided by its pixel count. sqrt (Hellinger) at model time.
    RGB  mean and SD per channel over the tile (baseline 2).
    Every pixel is tagged S (inside the blade mask eroded by ~18 px), E (edge
    ring) or O (outside the mask dilated by ~18 px). unmasked = S + E + O,
    masked = S only (gradient magnitude zero outside S, LBP counted over S
    only - the image is never altered, so no artificial edge), offblade = O
    only (background-only control).

Stages:
    --stage features   extract features for all non-R3 tiles (manifest + partial, R1, R2)
    --stage fit        out-of-fold fits for every run (inner CV picks C)
    --stage evaluate   metrics, operating points, masked-vs-unmasked, controls, figures, report
    --stage repro      refit one fold and re-extract a few frames; compare bit for bit
    --stage policy     alert-policy study: per-fold / per-blade score normalisation of the
                       OOF defect scores (post-processing, no refits) -> results/policy/
    --stage all        features, fit, evaluate, policy
    --blade N          smoke mode: one blade, within-blade folds (fold_feature),
                       frames as bootstrap clusters. Mechanics only; numbers mean nothing.

Usage (NU_CIVE7150 env):
    python blade30_method1.py --stage all --blade 2      # end-to-end test
    python blade30_method1.py --stage all                 # full run
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_CORETYPE", "Sandybridge")  # default kernel segfaults (see memory)
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one BLAS thread per process: deterministic, parallel by task

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import blade30_qc as qc  # noqa: E402  (image / mask index)
import blade30_tiler as bt  # noqa: E402  (load_mask, bucket_of, plot style)

# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------

PROJECT = SCRIPTS.parent
DATA = PROJECT / "Blade30_Dataset"
TILES_DIR = PROJECT / "Blade30_Tiles" / "frozen_m50_c10_r6_stride112"
MANIFEST = TILES_DIR / "patch_manifest.parquet"
EXCLUDED = TILES_DIR / "excluded_patches.parquet"
EXPORT = SCRIPTS / "blade30_dedup_export_corrections_1.csv"
RESULTS = PROJECT / "Blade30_Results" / "method1"
CACHE = Path(r"D:\Danny A\CIVE7150_temp\Blade30_cache\method1")
MANIFEST_SHA_PREFIX = "2d61076f753f7f56"  # FROZEN.md, check 8

SEED = 0
P, S = 224, 112                 # tile size and stride of the frozen manifest
CELL, NB = 28, 9                # HOG cell (px) and orientation bins
BLOCK_CELLS = 7                 # blocks per tile side (8 cells, 2 x 2 blocks, stride 1)
UNIT, LEVELS = 56, 4            # LBP accumulation unit (px at full res), pyramid levels
NL = 10                         # riu2 codes for P = 8
MARGIN = 16                     # context px around the tile region (multiple of 2**(LEVELS-1))
ERODE_PX = 18.0                 # mask shrink / grow, full-res px (~1 mask px at 300 x 200)
HOG_EPS = 157.0                 # ~10 % of the median block norm on test frames
N_HOG = BLOCK_CELLS * BLOCK_CELLS * 4 * NB   # 1,764
N_LBP = LEVELS * NL                          # 40
N_FEAT = N_HOG + N_LBP                       # 1,804
VARIANTS = ("unmasked", "masked", "offblade")
REG_S, REG_E, REG_O = 0, 1, 2
FEATURE_VERSION = "1"
FEATURE_PARAMS = dict(patch=P, stride=S, cell=CELL, bins=NB, block="2x2 cells, stride 1, L2-Hys 0.2",
                      hog_eps=HOG_EPS, gradient="[-1 0 1] on PIL 'L' luma, no smoothing",
                      lbp="riu2 P=8 R=1, bilinear diagonals, >= centre", lbp_levels=LEVELS,
                      pyramid="2x2 mean", lbp_unit=UNIT, margin=MARGIN, erode_px=ERODE_PX,
                      erode_struct="3x3 square, k = round(18 / mask px), frame border not eroded",
                      mask_upsample="nearest, per-axis scale (pixel centres)", storage="float16")

CLASSES = ("clean", "contamination", "defect")
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
BG_RATIO = 10                   # background tiles per positive (defect + contamination) tile
RECALL_TARGET = 0.90            # defect-level recall that fixes the operating threshold
N_BOOT = 2000
OFFBLADE_MIN = 0.05             # background control evaluated on tiles >= 5 % off-blade
MAX_ITER = 3000
PROTO_ID = {"blade": 1, "feature": 2}

RUNS = [
    dict(name="majority__blade", kind="majority", protocol="blade"),
    dict(name="majority__feature", kind="majority", protocol="feature"),
    dict(name="rgb__blade", fs="rgb", protocol="blade"),
    dict(name="rgb__feature", fs="rgb", protocol="feature"),
    dict(name="hoglbp_unmasked__blade", fs="unmasked", protocol="blade"),
    dict(name="hoglbp_unmasked__feature", fs="unmasked", protocol="feature"),
    dict(name="hoglbp_masked__blade", fs="masked", protocol="blade"),
    # robustness check (added after the first full run): masked features with absent blocks
    # neutralised, so a linear model cannot read edge location from which blocks are zero
    dict(name="hoglbp_masked_neutral__blade", fs="masked_neutral", protocol="blade"),
    dict(name="background__blade", fs="offblade", protocol="blade"),
    dict(name="bladefrac__blade", fs="bladefrac", protocol="blade"),
    dict(name="hoglbp_unmasked_r30__blade", fs="unmasked", protocol="blade", ratio=30,
         C_from="hoglbp_unmasked__blade"),
    dict(name="hoglbp_unmasked_bal__blade", fs="unmasked", protocol="blade",
         class_weight="balanced", C_from="hoglbp_unmasked__blade"),
]
RUN_BY_NAME = {r["name"]: r for r in RUNS}
LABEL = {"majority": "Majority (all clean)", "rgb": "RGB stats LR", "hoglbp_unmasked": "HOG+LBP unmasked",
         "hoglbp_masked": "HOG+LBP masked", "hoglbp_masked_neutral": "HOG+LBP masked, absent blocks neutralised",
         "background": "Background-only", "bladefrac": "blade_frac only",
         "hoglbp_unmasked_r30": "HOG+LBP unmasked, 30:1", "hoglbp_unmasked_bal": "HOG+LBP unmasked, balanced"}


def family(name):
    return name.split("__")[0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------
# Tiles
# --------------------------------------------------------------------------

TILE_COLUMNS = ["patch_id", "blade_no", "frame", "image_path", "x0", "y0", "blade_frac", "bucket",
                "severity", "task_class", "feature_ids", "pos_feature_ids", "pos_cover",
                "fold_blade", "fold_feature", "mask_override"]


def load_tiles(blade=None):
    """Manifest rows first (scope 'manifest'), then every excluded tile except
    R3 (scope = excluded_by: partial / R1 / R2). Excluded tiles never train."""
    got = sha256(MANIFEST)
    if not got.startswith(MANIFEST_SHA_PREFIX):
        raise RuntimeError(f"manifest sha256 {got[:16]} != frozen {MANIFEST_SHA_PREFIX}")
    man = pd.read_parquet(MANIFEST)
    exc = pd.read_parquet(EXCLUDED)
    exc = exc[exc["excluded_by"] != "R3"]
    man = man[TILE_COLUMNS].assign(scope="manifest")
    exc = exc[TILE_COLUMNS].assign(scope=exc["excluded_by"].to_numpy())
    t = pd.concat([man, exc], ignore_index=True)
    if blade is not None:
        t = t[t["blade_no"] == blade].reset_index(drop=True)
    if not t["patch_id"].is_unique:
        raise AssertionError("patch_id not unique across manifest + excluded")
    if t[["fold_blade", "fold_feature"]].isna().any().any():
        raise AssertionError("non-R3 tile without a fold")
    for c in ("fold_blade", "fold_feature"):
        t[c] = t[c].astype(np.int64)
    bf = t["blade_frac"].to_numpy()
    t["band"] = np.where(bf >= 0.75, ">=75", np.where(bf >= 0.5, "50-75", "<50"))
    t["image_id"] = t["image_path"].str.replace(r"\.[^.]+$", "", regex=True)
    return t


def feature_key(t, blade):
    return dict(version=FEATURE_VERSION, params=FEATURE_PARAMS,
                manifest_sha=sha256(MANIFEST), excluded_sha=sha256(EXCLUDED), blade=blade,
                n_tiles=int(len(t)),
                patch_ids_sha=hashlib.sha256("\n".join(t["patch_id"]).encode()).hexdigest())


def cached_tiles(cfg):
    """Tiles from the cache, refusing a cache built from other inputs or parameters."""
    meta_p = cfg.cache / "features_meta.json"
    if not meta_p.is_file():
        raise FileNotFoundError(f"no feature cache at {cfg.cache}; run --stage features")
    meta = json.loads(meta_p.read_text())
    t = load_tiles(cfg.blade)
    key = json.loads(json.dumps(feature_key(t, cfg.blade)))
    if meta["key"] != key:
        raise RuntimeError(f"stale feature cache at {cfg.cache} (key mismatch); rerun --stage features")
    return t, meta


# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------

def _riu2_table(p=8):
    t = np.zeros(2 ** p, np.uint8)
    for c in range(2 ** p):
        b = [(c >> i) & 1 for i in range(p)]
        u = sum(b[i] != b[(i + 1) % p] for i in range(p))
        t[c] = sum(b) if u <= 2 else p + 1
    return t


RIU2 = _riu2_table()
_D = math.sqrt(0.5)
_OFFS = [(0, 1), (-_D, _D), (-1, 0), (-_D, -_D), (0, -1), (_D, -_D), (1, 0), (_D, _D)]


def lbp_riu2(img):
    """riu2 LBP(8, 1) codes of img[1:-1, 1:-1]; diagonal neighbours bilinear."""
    h, w = img.shape
    c = img[1:-1, 1:-1]

    def sl(oy, ox):
        return img[1 + oy:h - 1 + oy, 1 + ox:w - 1 + ox]

    code = np.zeros(c.shape, np.uint8)
    for k, (dy, dx) in enumerate(_OFFS):
        fy, fx = math.floor(dy), math.floor(dx)
        ty, tx = dy - fy, dx - fx
        if ty == 0 and tx == 0:
            nb = sl(fy, fx)
        else:
            nb = ((1 - ty) * (1 - tx) * sl(fy, fx) + (1 - ty) * tx * sl(fy, fx + 1)
                  + ty * (1 - tx) * sl(fy + 1, fx) + ty * tx * sl(fy + 1, fx + 1))
        code |= (nb >= c).astype(np.uint8) << k
    return RIU2[code]


def _down2(a):
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def _fullres(m, H, W, y0, y1, x0, x1):
    """Low-res mask sampled at full-res pixel centres, per-axis scale (blade 15:
    4:3 frames, 3:2 masks). Same footprint convention as blade30_tiler."""
    Hm, Wm = m.shape
    ys = np.clip(((np.arange(y0, y1) + 0.5) * Hm / H).astype(np.int64), 0, Hm - 1)
    xs = np.clip(((np.arange(x0, x1) + 0.5) * Wm / W).astype(np.int64), 0, Wm - 1)
    return m[np.ix_(ys, xs)]


def region_labels(mask, W):
    """S / E / O at mask resolution. k mask px ~ 18 full-res px (1 at 300 x 200,
    2 at 600 x 400). The frame border is not eroded (the blade continues past it)."""
    k = max(1, int(round(ERODE_PX / (W / mask.shape[1]))))
    st = np.ones((3, 3), bool)
    inner = ndimage.binary_erosion(mask, st, iterations=k, border_value=1)
    grown = ndimage.binary_dilation(mask, st, iterations=k, border_value=0)
    lab = np.full(mask.shape, REG_E, np.uint8)
    lab[inner] = REG_S
    lab[~grown] = REG_O
    return lab, k


def _l2hys(v):
    n = np.sqrt((v * v).sum(-1, keepdims=True) + HOG_EPS * HOG_EPS)
    v = np.minimum(v / n, 0.2)
    n = np.sqrt((v * v).sum(-1, keepdims=True) + HOG_EPS * HOG_EPS)
    return v / n


def _padded_gray(gray8, H, W, ry0, ry1, rx0, rx1):
    py0, py1 = max(ry0 - MARGIN, 0), min(ry1 + MARGIN, H)
    px0, px1 = max(rx0 - MARGIN, 0), min(rx1 + MARGIN, W)
    g = gray8[py0:py1, px0:px1].astype(np.float32)
    return np.pad(g, ((py0 - (ry0 - MARGIN), (ry1 + MARGIN) - py1),
                      (px0 - (rx0 - MARGIN), (rx1 + MARGIN) - px1)), mode="edge")


def _gradient(g, h, w):
    """Magnitude and unsigned angle of the [-1 0 1] gradient over the region
    (the 1 px around it comes from the MARGIN context)."""
    gi = g[MARGIN - 1:MARGIN + h + 1, MARGIN - 1:MARGIN + w + 1]
    gx = gi[1:-1, 2:] - gi[1:-1, :-2]
    gy = gi[2:, 1:-1] - gi[:-2, 1:-1]
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.arctan2(gy, gx)
    ang[ang < 0] += np.float32(np.pi)
    return mag, ang


def _group_features(rgb, gray8, mask, lab_m, x0s, y0s):
    """Features for tiles sharing one 112 px grid offset in a frame."""
    H, W = gray8.shape
    ry0, ry1 = int(y0s.min()), int(y0s.max()) + P
    rx0, rx1 = int(x0s.min()), int(x0s.max()) + P
    h, w = ry1 - ry0, rx1 - rx0
    n = len(x0s)
    lab = _fullres(lab_m, H, W, ry0, ry1, rx0, rx1)
    blade = _fullres(mask, H, W, ry0, ry1, rx0, rx1)
    g = _padded_gray(gray8, H, W, ry0, ry1, rx0, rx1)

    # HOG cell histograms per region: (3, Hc, Wc, NB)
    mag, ang = _gradient(g, h, w)
    tb = ang * np.float32(NB / np.pi) - np.float32(0.5)
    b0f = np.floor(tb)
    fr = tb - b0f
    b0 = b0f.astype(np.int64) % NB
    b1 = (b0 + 1) % NB
    Hc, Wc = h // CELL, w // CELL
    cid = (np.arange(h) // CELL)[:, None] * Wc + (np.arange(w) // CELL)[None, :]
    base = (lab.astype(np.int64) * (Hc * Wc) + cid) * NB
    nbin = 3 * Hc * Wc * NB
    cells = (np.bincount((base + b0).ravel(), (mag * (1 - fr)).ravel(), nbin)
             + np.bincount((base + b1).ravel(), (mag * fr).ravel(), nbin)).reshape(3, Hc, Wc, NB)
    del mag, ang, tb, b0f, fr, b0, b1, base, cid

    # LBP unit histograms per level and region: (LEVELS, 3, Hu, Wu, NL)
    Hu, Wu = h // UNIT, w // UNIT
    units = np.zeros((LEVELS, 3, Hu, Wu, NL))
    isS, isO = lab == REG_S, lab == REG_O
    gl = g
    for lv in range(LEVELS):
        if lv:
            gl = _down2(gl)
            isS = isS.reshape(isS.shape[0] // 2, 2, isS.shape[1] // 2, 2).all((1, 3))
            isO = isO.reshape(isO.shape[0] // 2, 2, isO.shape[1] // 2, 2).all((1, 3))
        m = MARGIN >> lv
        hl, wl = h >> lv, w >> lv
        codes = lbp_riu2(gl)[m - 1:m - 1 + hl, m - 1:m - 1 + wl]
        labl = np.where(isS, REG_S, np.where(isO, REG_O, REG_E)).astype(np.int64)
        u = UNIT >> lv
        uid = (np.arange(hl) // u)[:, None] * Wu + (np.arange(wl) // u)[None, :]
        idx = ((labl * (Hu * Wu) + uid) * NL + codes).ravel()
        units[lv] = np.bincount(idx, minlength=3 * Hu * Wu * NL).reshape(3, Hu, Wu, NL)
    del gl, isS, isO

    # assemble per tile
    cy, cx = (y0s - ry0) // CELL, (x0s - rx0) // CELL
    uy, ux = (y0s - ry0) // UNIT, (x0s - rx0) // UNIT
    a7, a4, a8 = np.arange(BLOCK_CELLS), np.arange(4), np.arange(8)
    full_px = (P * P) / 4.0 ** np.arange(LEVELS)
    out = {}
    for name in VARIANTS:
        C = {"unmasked": cells.sum(0), "masked": cells[REG_S], "offblade": cells[REG_O]}[name]
        U = {"unmasked": units.sum(1), "masked": units[:, REG_S], "offblade": units[:, REG_O]}[name]
        Bk = _l2hys(np.concatenate([C[:-1, :-1], C[:-1, 1:], C[1:, :-1], C[1:, 1:]], -1))
        hog = Bk[cy[:, None, None] + a7[None, :, None], cx[:, None, None] + a7[None, None, :]]
        ph = U[:, uy[:, None, None] + a4[None, :, None], ux[:, None, None] + a4[None, None, :]].sum((2, 3))
        cnt = ph.sum(-1, keepdims=True)                       # (LEVELS, n, 1)
        lbp = np.divide(ph, cnt, out=np.zeros_like(ph), where=cnt > 0)
        X = np.empty((n, N_FEAT), np.float16)
        X[:, :N_HOG] = hog.reshape(n, N_HOG)
        X[:, N_HOG:] = lbp.transpose(1, 0, 2).reshape(n, N_LBP)
        out["X_" + name] = X
        out["cnt_" + name] = (cnt[..., 0].T / full_px).astype(np.float32)

    # RGB mean / SD per tile from 112 px block sums
    hb, wb = h // S, w // S
    by, bx = (y0s - ry0) // S, (x0s - rx0) // S
    mu, sd = np.empty((n, 3)), np.empty((n, 3))
    for ch in range(3):
        a = rgb[ry0:ry1, rx0:rx1, ch]
        s1 = a.reshape(hb, S, wb, S).sum((1, 3), dtype=np.int64)
        s2 = (a.astype(np.int32) ** 2).reshape(hb, S, wb, S).sum((1, 3), dtype=np.int64)
        t1 = s1[by, bx] + s1[by + 1, bx] + s1[by, bx + 1] + s1[by + 1, bx + 1]
        t2 = s2[by, bx] + s2[by + 1, bx] + s2[by, bx + 1] + s2[by + 1, bx + 1]
        mu[:, ch] = t1 / (P * P)
        sd[:, ch] = np.sqrt(np.maximum(t2 / (P * P) - mu[:, ch] ** 2, 0.0))
    out["rgb"] = np.concatenate([mu, sd], 1).astype(np.float32)

    # original-mask blade fraction per 28 px cell (attribution) and per tile (check)
    cf = blade.reshape(Hc, CELL, Wc, CELL).mean((1, 3))
    pcf = cf[cy[:, None, None] + a8[None, :, None], cx[:, None, None] + a8[None, None, :]].reshape(n, 64)
    out["cellfrac"] = np.round(pcf * 255).astype(np.uint8)
    out["bf_re"] = pcf.mean(1).astype(np.float32)
    return out


def extract_frame(job):
    """All tiles of one frame: decode once, mask once, one pass per grid offset."""
    with Image.open(job["img"]) as im:
        im.load()
        rgb = np.asarray(im.convert("RGB"))
        gray8 = np.asarray(im.convert("L"))
    H, W = gray8.shape
    mask = bt.load_mask(job["mask"])
    lab_m, k = region_labels(mask, W)
    x0s, y0s = job["x0"], job["y0"]
    res = {}
    off = (y0s % S) * S + (x0s % S)
    for o in np.unique(off):
        sel = np.flatnonzero(off == o)
        part = _group_features(rgb, gray8, mask, lab_m, x0s[sel], y0s[sel])
        for key, v in part.items():
            if key not in res:
                res[key] = np.empty((len(x0s),) + v.shape[1:], v.dtype)
            res[key][sel] = v
    res["erode_k"] = np.full(len(x0s), k, np.int8)
    return job["rows"], res


def frame_jobs(t):
    idx = qc.load_index(DATA, verbose=False).set_index("image_id")
    jobs = []
    for iid, g in t.groupby("image_id", sort=True):
        r = idx.loc[iid]
        if not isinstance(r.mask_path, str):
            raise FileNotFoundError(f"no blade mask for {iid}")
        jobs.append(dict(image_id=iid, img=r.img_path, mask=r.mask_path,
                         rows=g.index.to_numpy(), x0=g["x0"].to_numpy(np.int64),
                         y0=g["y0"].to_numpy(np.int64)))
    jobs.sort(key=lambda j: (-len(j["rows"]), j["image_id"]))
    return jobs


AUX_KEYS = {"rgb": ((6,), np.float32), "cnt_unmasked": ((LEVELS,), np.float32),
            "cnt_masked": ((LEVELS,), np.float32), "cnt_offblade": ((LEVELS,), np.float32),
            "cellfrac": ((64,), np.uint8), "bf_re": ((), np.float32), "erode_k": ((), np.int8)}


def stage_features(cfg):
    from joblib import Parallel, delayed
    t = load_tiles(cfg.blade)
    key = json.loads(json.dumps(feature_key(t, cfg.blade)))
    cache = cfg.cache
    meta_p = cache / "features_meta.json"
    if meta_p.is_file() and not cfg.force:
        meta = json.loads(meta_p.read_text())
        if meta["key"] == key and all((cache / f"X_{v}.npy").is_file() for v in VARIANTS):
            log(f"feature cache valid at {cache}; skipping extraction (--force to redo)")
            return
    cache.mkdir(parents=True, exist_ok=True)
    meta_p.unlink(missing_ok=True)
    N = len(t)
    t.drop(columns=["image_id"]).to_parquet(cache / "tiles.parquet", index=False)
    jobs = frame_jobs(t)
    log(f"extracting {N:,} tiles from {len(jobs):,} frames with {cfg.n_jobs} workers -> {cache}")
    tmp = {v: cache / f"X_{v}.tmp.npy" for v in VARIANTS}
    mm = {v: np.lib.format.open_memmap(tmp[v], mode="w+", dtype=np.float16, shape=(N, N_FEAT))
          for v in VARIANTS}
    aux = {k: np.zeros((N,) + s, d) for k, (s, d) in AUX_KEYS.items()}
    seen = np.zeros(N, bool)
    t0 = time.perf_counter()
    gen = Parallel(n_jobs=cfg.n_jobs, return_as="generator_unordered", batch_size=1)(
        delayed(extract_frame)(j) for j in jobs)
    for i, (rows, res) in enumerate(gen, 1):
        for v in VARIANTS:
            mm[v][rows] = res["X_" + v]
        for k in AUX_KEYS:
            aux[k][rows] = res[k]
        seen[rows] = True
        if i % 50 == 0 or i == len(jobs):
            el = time.perf_counter() - t0
            log(f"  {i:,}/{len(jobs):,} frames, {el / 60:.1f} min, eta {el / i * (len(jobs) - i) / 60:.1f} min")
    if not seen.all():
        raise AssertionError(f"{(~seen).sum()} tiles not extracted")
    for v in VARIANTS:
        mm[v].flush()
    del mm
    for v in VARIANTS:
        os.replace(tmp[v], cache / f"X_{v}.npy")
    np.savez(cache / "aux.npz", **aux)
    secs = time.perf_counter() - t0
    checks = feature_checks(cache, t, aux)
    meta = dict(key=key, extracted=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(secs, 1),
                n_frames=len(jobs), n_jobs=cfg.n_jobs, checks=checks,
                scope_counts=t["scope"].value_counts().to_dict())
    meta_p.write_text(json.dumps(meta, indent=1))
    log(f"features done in {secs / 60:.1f} min; checks: {json.dumps(checks)}")
    bad = [k for k, v in checks.items() if isinstance(v, dict) and v.get("pass") is False]
    if bad:
        raise AssertionError(f"feature checks failed: {bad}")


def feature_checks(cache, t, aux):
    """(1) blade_frac recomputed from the mask mapping matches the manifest;
    (2) pairing: tiles wholly inside the shrunk mask have masked == unmasked,
    bit for bit; (3) all features finite; (4) off-blade features are exactly
    zero where a tile has no off-blade pixel."""
    out = {}
    err = np.abs(aux["bf_re"] - t["blade_frac"].to_numpy())
    out["1_blade_frac"] = {"pass": bool(err.max() < 0.02), "max_abs_err": float(err.max()),
                           "p999_abs_err": float(np.quantile(err, 0.999))}
    Xu = np.load(cache / "X_unmasked.npy", mmap_mode="r")
    Xm = np.load(cache / "X_masked.npy", mmap_mode="r")
    Xo = np.load(cache / "X_offblade.npy", mmap_mode="r")
    inner = np.flatnonzero(aux["cnt_masked"][:, 0] == 1.0)
    noff = np.flatnonzero(aux["cnt_offblade"][:, 0] == 0.0)
    same, finite, zero = True, True, True
    for i in range(0, len(t), 50_000):
        sl = slice(i, i + 50_000)
        finite &= bool(np.isfinite(Xu[sl]).all() and np.isfinite(Xm[sl]).all() and np.isfinite(Xo[sl]).all())
    for i in range(0, len(inner), 50_000):
        r = inner[i:i + 50_000]
        same &= bool(np.array_equal(Xu[r], Xm[r]))
    for i in range(0, len(noff), 50_000):
        r = noff[i:i + 50_000]
        zero &= bool(not Xo[r].any())
    out["2_pairing_interior_identical"] = dict(**{"pass": same}, n_tiles=int(len(inner)),
                                               share=round(len(inner) / len(t), 4))
    out["3_finite"] = {"pass": finite}
    out["4_offblade_zero_without_offblade_px"] = dict(**{"pass": zero}, n_tiles=int(len(noff)))
    out["erode_k_counts"] = {str(k): int(v) for k, v in zip(*np.unique(aux["erode_k"], return_counts=True))}
    return out


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

_G = {}


def _data(cache):
    """Per-process view of the cache (memmapped features)."""
    cache = Path(cache)
    if _G.get("key") != str(cache):
        t = pd.read_parquet(cache / "tiles.parquet",
                            columns=["scope", "task_class", "bucket", "blade_frac", "fold_blade", "fold_feature"])
        aux = np.load(cache / "aux.npz")
        _G.clear()
        _G.update(key=str(cache), scope=t["scope"].to_numpy(), y=t["task_class"].to_numpy(object),
                  bucket=t["bucket"].to_numpy(object), bf=t["blade_frac"].to_numpy(np.float64),
                  folds={c: t[c].to_numpy(np.int64) for c in ("fold_blade", "fold_feature")},
                  rgb=aux["rgb"].astype(np.float64),
                  X={v: np.load(cache / f"X_{v}.npy", mmap_mode="r") for v in VARIANTS})
    return _G


def fold_col(protocol, smoke):
    return "fold_feature" if smoke else f"fold_{protocol}"


def design(G, fs, rows):
    if fs == "rgb":
        return G["rgb"][rows]
    if fs == "bladefrac":
        return G["bf"][rows][:, None]
    src = "masked" if fs == "masked_neutral" else fs
    X = np.asarray(G["X"][src][rows], dtype=np.float32)
    np.sqrt(X[:, N_HOG:], out=X[:, N_HOG:])          # Hellinger for LBP histograms
    return X


def absent_mask(X):
    """True where a HOG block (36 dims) or an LBP level (10 dims) is exactly
    zero, i.e. had no pixel inside the shrunk mask."""
    n = len(X)
    hog = (X[:, :N_HOG].reshape(n, BLOCK_CELLS * BLOCK_CELLS, 4 * NB) == 0).all(-1)
    lbp = (X[:, N_HOG:].reshape(n, LEVELS, NL) == 0).all(-1)
    return np.concatenate([np.repeat(hog, 4 * NB, axis=1), np.repeat(lbp, NL, axis=1)], axis=1)


try:
    from sklearn.base import BaseEstimator, TransformerMixin

    class AbsentNeutralScaler(TransformerMixin, BaseEstimator):
        """StandardScaler for the masked set that neutralises absent blocks:
        statistics come from rows where the block is present, and absent blocks
        are set to 0 after scaling, so they add nothing to a linear score -
        neither backdrop content nor edge location."""

        def fit(self, X, y=None):
            A = absent_mask(X)
            Xp = np.where(A, np.nan, X.astype(np.float64))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mu, sd = np.nanmean(Xp, 0), np.nanstd(Xp, 0)
            self.mean_ = np.nan_to_num(mu)
            self.scale_ = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
            self.n_features_in_ = X.shape[1]
            return self

        def transform(self, X):
            Z = (X - self.mean_) / self.scale_
            Z[absent_mask(X)] = 0.0
            return Z
except ImportError:  # pragma: no cover
    pass


def make_model(fs, C, class_weight=None, warm=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    steps = []
    if fs == "bladefrac":
        steps.append(SplineTransformer(knots=np.linspace(0.5, 1.0, 6).reshape(-1, 1), degree=3,
                                       extrapolation="constant"))
    steps += [AbsentNeutralScaler() if fs == "masked_neutral" else StandardScaler(),
              LogisticRegression(C=C, max_iter=MAX_ITER, tol=1e-4, class_weight=class_weight,
                                 warm_start=warm)]
    return make_pipeline(*steps)


def train_rows(G, fold, k, ratio, key):
    """All defect, contamination and Clean add-on tiles of the training folds +
    a seeded uniform sample of background tiles (ratio per positive)."""
    pool = (G["scope"] == "manifest") & (fold != k)
    pos = np.flatnonzero(pool & (G["y"] != "clean"))
    addon = np.flatnonzero(pool & (G["bucket"] == "Clean add-on"))
    bg = np.flatnonzero(pool & (G["bucket"] == "background"))
    n_bg = min(ratio * len(pos), len(bg))
    pick = np.random.default_rng([SEED, *key]).choice(bg, n_bg, replace=False)
    rows = np.sort(np.concatenate([pos, addon, pick]))
    return rows, pool


def log_rates(G, rows, pool, class_weight):
    """log of each class's effective sampling (x weight) rate; subtracting it
    from the logits restores the training folds' true prevalence."""
    y = G["y"][rows]
    n_clean_pool = int(((G["y"] == "clean") & pool).sum())
    lr = np.zeros(3)
    lr[0] = math.log((y == "clean").sum() / n_clean_pool)
    if class_weight == "balanced":
        counts = np.array([(y == c).sum() for c in CLASSES], float)
        with np.errstate(divide="ignore"):
            lr += np.log(len(y) / (len(CLASSES) * np.maximum(counts, 1)))
    return lr


def predict(model, G, fs, rows, lr, chunk=20_000):
    """Prior-corrected class probabilities (n, 3) in CLASSES order; a class
    absent from training gets probability 0."""
    cls = list(model.classes_)
    out = np.empty((len(rows), 3), np.float32)
    for i in range(0, len(rows), chunk):
        X = design(G, fs, rows[i:i + chunk])
        d = model.decision_function(X)       # raw logits: no underflow at extreme scores
        if d.ndim == 1:                       # two classes present: logit of classes_[1] vs [0]
            d = np.stack([np.zeros_like(d), d], 1)
        z = np.full((len(X), 3), -np.inf)
        z[:, [CLASSES.index(c) for c in cls]] = d
        z = z - lr
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        out[i:i + chunk] = e / e.sum(1, keepdims=True)
    return out


def _fit(model, X, y):
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    conv = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    return int(np.max(model[-1].n_iter_)), conv


def inner_task(cache, spec, k, j, smoke):
    """Inner CV for one (outer fold k, inner fold j): fit the C grid (ascending,
    warm-started) on the outer training sample minus fold j; defect AP on every
    manifest tile of fold j (true prevalence)."""
    from sklearn.metrics import average_precision_score
    G = _data(cache)
    fold = G["folds"][fold_col(spec["protocol"], smoke)]
    ratio = spec.get("ratio", BG_RATIO)
    rows, pool = train_rows(G, fold, k, ratio, (PROTO_ID[spec["protocol"]], k, ratio))
    tr = rows[fold[rows] != j]
    lr = log_rates(G, tr, pool & (fold != j), spec.get("class_weight"))
    va = np.flatnonzero((G["scope"] == "manifest") & (fold == j))
    yva = G["y"][va] == "defect"
    Xtr, ytr = design(G, spec["fs"], tr), G["y"][tr].astype(str)
    model = make_model(spec["fs"], C_GRID[0], spec.get("class_weight"), warm=True)
    fitted, info = [], []
    for C in C_GRID:
        t0 = time.perf_counter()
        model.set_params(logisticregression__C=C)
        n_iter, conv = _fit(model, Xtr, ytr)
        fitted.append(copy.deepcopy(model))
        info.append((C, n_iter, conv, time.perf_counter() - t0))
    out = []
    for m, (C, n_iter, conv, secs) in zip(fitted, info):
        p = predict(m, G, spec["fs"], va, lr)[:, 2]
        ap = average_precision_score(yva, p) if yva.any() else np.nan
        out.append(dict(run=spec["name"], outer=k, inner=j, C=C, ap_defect=ap, n_iter=n_iter,
                        converged=conv, fit_seconds=round(secs, 2), n_train=len(tr), n_val=len(va)))
    return out


def outer_task(cache, spec, k, C, smoke):
    G = _data(cache)
    fold = G["folds"][fold_col(spec["protocol"], smoke)]
    ratio = spec.get("ratio", BG_RATIO)
    rows, pool = train_rows(G, fold, k, ratio, (PROTO_ID[spec["protocol"]], k, ratio))
    lr = log_rates(G, rows, pool, spec.get("class_weight"))
    model = make_model(spec["fs"], C, spec.get("class_weight"))
    t0 = time.perf_counter()
    n_iter, conv = _fit(model, design(G, spec["fs"], rows), G["y"][rows].astype(str))
    secs = time.perf_counter() - t0
    te = np.flatnonzero(fold == k)
    probs = predict(model, G, spec["fs"], te, lr)
    est = model[-1]
    sc = model[-2]
    yb = G["y"][rows]
    return dict(run=spec["name"], fold=k, C=C, rows=te, probs=probs, classes=list(est.classes_),
                coef=est.coef_, intercept=est.intercept_, mean=sc.mean_, scale=sc.scale_,
                log_rates=lr, n_iter=n_iter, converged=conv, fit_seconds=round(secs, 2),
                n_train=len(rows), n_defect=int((yb == "defect").sum()),
                n_contamination=int((yb == "contamination").sum()),
                n_clean=int((yb == "clean").sum()), clean_rate=float(math.exp(lr[0])) if
                spec.get("class_weight") is None else np.nan)


def stage_fit(cfg):
    from joblib import Parallel, delayed
    t, _ = cached_tiles(cfg)
    res_dir = cfg.results
    (res_dir / "oof_scores").mkdir(parents=True, exist_ok=True)
    (res_dir / "models").mkdir(parents=True, exist_ok=True)
    runs = [r for r in RUNS if not cfg.runs or r["name"] in cfg.runs]
    folds_of = {p: sorted(np.unique(t.loc[t["scope"] == "manifest", fold_col(p, cfg.smoke)]))
                for p in PROTO_ID}
    cv_runs = [r for r in runs if r.get("kind") != "majority" and "C_from" not in r]
    big = {"unmasked", "masked", "offblade", "masked_neutral"}
    tasks = [(r, k, j) for r in cv_runs for k in folds_of[r["protocol"]]
             for j in folds_of[r["protocol"]] if j != k]
    tasks.sort(key=lambda x: (x[0]["fs"] not in big, x[0]["name"], x[1], x[2]))
    log(f"inner CV: {len(tasks)} tasks x {len(C_GRID)} C values, {cfg.n_jobs_fit} workers")
    t0 = time.perf_counter()
    inner = Parallel(n_jobs=cfg.n_jobs_fit, batch_size=1, verbose=cfg.verbose)(
        delayed(inner_task)(str(cfg.cache), r, k, j, cfg.smoke) for r, k, j in tasks)
    inner = pd.DataFrame([row for part in inner for row in part])
    log(f"inner CV done in {(time.perf_counter() - t0) / 60:.1f} min")

    sel_p = res_dir / "selected_C.csv"
    old_sel = pd.read_csv(sel_p) if sel_p.is_file() else pd.DataFrame(columns=["run", "outer", "C"])
    sel = {}
    if len(inner):
        old_inner_p = res_dir / "inner_cv.csv"
        if old_inner_p.is_file():
            prev = pd.read_csv(old_inner_p)
            inner = pd.concat([prev[~prev["run"].isin(inner["run"].unique())], inner], ignore_index=True)
        inner.to_csv(old_inner_p, index=False)
        mean_ap = (inner.groupby(["run", "outer", "C"])["ap_defect"].mean().reset_index()
                   .sort_values(["run", "outer", "C"]))
        for (run, k), g in mean_ap.groupby(["run", "outer"]):
            g = g.dropna(subset=["ap_defect"])
            sel[(run, k)] = float(g.loc[g["ap_defect"].idxmax(), "C"]) if len(g) else float(np.median(C_GRID))
    for _, r in old_sel.iterrows():
        sel.setdefault((r["run"], int(r["outer"])), float(r["C"]))
    for r in runs:
        if "C_from" in r:
            for k in folds_of[r["protocol"]]:
                sel[(r["name"], k)] = sel[(r["C_from"], k)]
    pd.DataFrame([dict(run=a, outer=b, C=c) for (a, b), c in sorted(sel.items())]).to_csv(sel_p, index=False)

    fit_runs = [r for r in runs if r.get("kind") != "majority"]
    otasks = [(r, k, sel[(r["name"], k)]) for r in fit_runs for k in folds_of[r["protocol"]]]
    log(f"outer fits: {len(otasks)} tasks")
    t0 = time.perf_counter()
    outs = Parallel(n_jobs=cfg.n_jobs_fit, batch_size=1, verbose=cfg.verbose)(
        delayed(outer_task)(str(cfg.cache), r, k, C, cfg.smoke) for r, k, C in otasks)
    log(f"outer fits done in {(time.perf_counter() - t0) / 60:.1f} min")

    fit_log = []
    N = len(t)
    for r in runs:
        probs = np.full((N, 3), np.nan, np.float32)
        fcol = t[fold_col(r["protocol"], cfg.smoke)].to_numpy()
        if r.get("kind") == "majority":
            probs[:] = (1.0, 0.0, 0.0)
        else:
            for o in [o for o in outs if o["run"] == r["name"]]:
                if np.isfinite(probs[o["rows"]]).any():
                    raise AssertionError("tile scored twice")
                probs[o["rows"]] = o["probs"]
                np.savez(res_dir / "models" / f"{r['name']}__fold{o['fold']}.npz",
                         coef=o["coef"], intercept=o["intercept"], mean=o["mean"], scale=o["scale"],
                         log_rates=o["log_rates"], classes=np.array(o["classes"]), C=o["C"])
                fit_log.append({k: v for k, v in o.items()
                                if k not in ("rows", "probs", "coef", "intercept", "mean", "scale",
                                             "log_rates", "classes")})
        if not np.isfinite(probs).all():
            raise AssertionError(f"{r['name']}: {(~np.isfinite(probs).all(1)).sum()} tiles unscored")
        pd.DataFrame({"row": np.arange(N, dtype=np.int32), "patch_id": t["patch_id"], "scope": t["scope"],
                      "fold": fcol.astype(np.int8), "p_clean": probs[:, 0],
                      "p_contamination": probs[:, 1], "p_defect": probs[:, 2]}
                     ).to_parquet(res_dir / "oof_scores" / f"{r['name']}.parquet", index=False,
                                  compression="zstd")
    fl_p = res_dir / "fit_log.csv"
    fl = pd.DataFrame(fit_log)
    if fl_p.is_file() and len(fl):
        prev = pd.read_csv(fl_p)
        fl = pd.concat([prev[~prev["run"].isin(fl["run"].unique())], fl], ignore_index=True)
    if len(fl):
        fl.to_csv(fl_p, index=False)
    log(f"wrote OOF scores for {len(runs)} runs to {res_dir / 'oof_scores'}")


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

class Ev:
    """Arrays shared by every evaluation."""

    def __init__(self, t, aux, smoke):
        self.t = t
        self.smoke = smoke
        sc = t["scope"].to_numpy()
        self.man = sc == "manifest"
        self.part = sc == "partial"
        self.evalm = self.man | self.part
        self.y = t["task_class"].to_numpy(object)
        self.bucket = t["bucket"].to_numpy(object)
        self.band = t["band"].to_numpy(object)
        self.blade = t["blade_no"].to_numpy()
        self.aux = aux
        clus = t["image_path"] if smoke else t["blade_no"]
        self.cluster, self.cluster_names = pd.factorize(clus, sort=True)
        self.nc = len(self.cluster_names)

        exp = pd.read_csv(EXPORT)
        f = exp.groupby("feature_id").agg(label=("label", "first"), blade_no=("blade_no", "first"))
        f["bucket"] = f["label"].map(bt.bucket_of)
        defect = f[f["bucket"].isin(["Severe", "Schedule"])]
        self.feats_all = f

        def pairs(mask, col):
            s = t.loc[mask, col].explode().dropna()
            return pd.DataFrame({"row": s.index.to_numpy(np.int64), "feature": s.to_numpy()})

        pa = pairs(self.evalm, "feature_ids")
        pp = pairs(self.man, "pos_feature_ids")
        blades_here = set(t["blade_no"])
        defect = defect[defect["blade_no"].isin(blades_here)]
        self.feats = defect.copy()
        fid = list(self.feats.index)
        code = {f_: i for i, f_ in enumerate(fid)}
        self.nf = len(fid)
        pa = pa[pa["feature"].isin(code)]
        pp = pp[pp["feature"].isin(code)]
        self.pa_rows, self.pa_f = pa["row"].to_numpy(), pa["feature"].map(code).to_numpy()
        self.pp_rows, self.pp_f = pp["row"].to_numpy(), pp["feature"].map(code).to_numpy()
        self.severe = (self.feats["bucket"] == "Severe").to_numpy()
        for p in PROTO_ID:
            col = fold_col(p, smoke)
            ff = pd.Series(t[col].to_numpy()[self.pa_rows]).groupby(self.pa_f).agg(["min", "max"])
            if (ff["min"] != ff["max"]).any():
                raise AssertionError(f"defect feature in >1 {col} fold")
            self.feats[f"fold_{p}"] = ff["min"].reindex(range(self.nf)).to_numpy()
        self.feats["n_tiles_any"] = np.bincount(self.pa_f, minlength=self.nf)
        self.feats["n_tiles_pos"] = np.bincount(self.pp_f, minlength=self.nf)
        touches_defect = np.zeros(len(t), bool)
        touches_defect[self.pa_rows] = True
        cat = np.where(self.man, self.bucket, "")
        cat = np.where(self.part & touches_defect, "partial on defect", cat)
        cat = np.where(self.part & ~touches_defect, "partial, other", cat)
        cat = np.where(sc == "R1", "R1", cat)
        cat = np.where(sc == "R2", "R2", cat)
        self.cat = cat
        self.blades_eval = np.unique(self.blade[self.evalm])
        self.frames_per_blade = t[self.evalm].groupby("blade_no")["image_path"].nunique()

    def fscore(self, p, kind="any"):
        rows, f = (self.pa_rows, self.pa_f) if kind == "any" else (self.pp_rows, self.pp_f)
        out = np.full(self.nf, -np.inf)
        np.maximum.at(out, f, p[rows])
        return out


def order_threshold(scores, frac):
    """Highest threshold at which >= frac of `scores` are >= threshold."""
    v = np.sort(scores[np.isfinite(scores)])[::-1]
    n = max(1, math.ceil(frac * len(scores) - 1e-9))
    return float(v[min(n, len(v)) - 1]) if len(v) else np.nan


def threshold_for_recall(scores_pos, target):
    return order_threshold(scores_pos, target)


def threshold_for_far(scores_neg, far):
    """Lowest threshold whose false-alarm rate on scores_neg is <= far."""
    v = np.sort(scores_neg)[::-1]
    n_fp = int(math.floor(far * len(v) + 1e-9))
    if n_fp >= len(v):
        return float(v[-1])
    return float(np.nextafter(v[n_fp], np.inf))


def tile_metrics(ev, p, name):
    from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support
    m = ev.man
    y = ev.y[m].astype(str)
    pm = p[m]
    pred = np.array(CLASSES)[pm.argmax(1)]
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=list(CLASSES), zero_division=0)
    row = dict(run=name, macro_f1=f1_score(y, pred, labels=list(CLASSES), average="macro", zero_division=0))
    for i, c in enumerate(CLASSES):
        yc = y == c
        row.update({f"precision_{c}": pr[i], f"recall_{c}": rc[i], f"f1_{c}": f1[i], f"n_{c}": int(sup[i]),
                    f"ap_{c}": average_precision_score(yc, pm[:, i]) if yc.any() else np.nan,
                    f"prevalence_{c}": yc.mean()})
    # within-blade AP: ranks tiles inside each blade only, so it cannot reward a
    # model for scoring whole defect-rich blades higher (mean over blades with a defect)
    blade = ev.blade[m]
    aps = [average_precision_score(y[blade == b] == "defect", pm[blade == b, 2])
           for b in np.unique(blade) if (y[blade == b] == "defect").any()]
    row["ap_defect_within_blade_mean"] = float(np.mean(aps)) if aps else np.nan
    row["n_blades_with_defect"] = len(aps)
    return row


def per_fold_metrics(ev, p, name, fold):
    from sklearn.metrics import average_precision_score, f1_score
    rows = []
    for k in np.unique(fold[ev.man]):
        m = ev.man & (fold == k)
        y = ev.y[m].astype(str)
        pred = np.array(CLASSES)[p[m].argmax(1)]
        r = dict(run=name, fold=int(k), n_tiles=int(m.sum()), n_defect=int((y == "defect").sum()),
                 n_contamination=int((y == "contamination").sum()),
                 macro_f1=f1_score(y, pred, labels=list(CLASSES), average="macro", zero_division=0))
        for i, c in ((1, "contamination"), (2, "defect")):
            r[f"ap_{c}"] = average_precision_score(y == c, p[m, i]) if (y == c).any() else np.nan
        rows.append(r)
    return rows


def pr_points(y, s, max_pts=600):
    from sklearn.metrics import precision_recall_curve
    pr, rc, _ = precision_recall_curve(y, s)
    if len(pr) > max_pts:
        keep = np.unique(np.r_[np.linspace(0, len(pr) - 1, max_pts).astype(int), len(pr) - 1])
        pr, rc = pr[keep], rc[keep]
    return pr, rc


def flagged_counts(ev, p_def, thr, mask=None):
    """Flagged tiles per blade by category at threshold (eval scope by default)."""
    m = ev.evalm if mask is None else mask
    f = m & (p_def >= thr)
    df = pd.DataFrame({"blade_no": ev.blade[f], "cat": ev.cat[f]})
    tab = df.groupby(["blade_no", "cat"]).size().unstack(fill_value=0)
    tab = tab.reindex(ev.blades_eval, fill_value=0)
    tab["total"] = tab.sum(axis=1)
    return tab


def operating_point(ev, p, name, fold, target=RECALL_TARGET):
    pd_ = p[:, 2]
    s_any, s_pos = ev.fscore(pd_, "any"), ev.fscore(pd_, "pos")
    thr = order_threshold(s_any, target)
    det_any, det_pos = s_any >= thr, s_pos >= thr
    has_pos = np.isfinite(s_pos)
    man_def = ev.man & (ev.y == "defect")
    man_clean = ev.man & (ev.y == "clean")
    man_cont = ev.man & (ev.y == "contamination")
    fl = pd_ >= thr
    tab = flagged_counts(ev, pd_, thr)
    tab_all = flagged_counts(ev, pd_, thr, mask=np.ones(len(pd_), bool))
    per_frame = tab["total"] / ev.frames_per_blade.reindex(tab.index)
    tp = int((fl & man_def).sum())
    fp_man = int((fl & ev.man & ~(ev.y == "defect")).sum())
    row = dict(run=name, threshold=thr,
               defect_feature_recall=det_any.mean(), defect_features_found=int(det_any.sum()),
               defect_features=int(ev.nf),
               strict_feature_recall=det_pos[has_pos].mean() if has_pos.any() else np.nan,
               strict_features_found=int(det_pos[has_pos].sum()), strict_features=int(has_pos.sum()),
               severe_found=int(det_any[ev.severe].sum()), severe_features=int(ev.severe.sum()),
               tile_recall_defect=(fl & man_def).sum() / max(man_def.sum(), 1),
               tile_precision_defect=tp / max(tp + fp_man, 1),
               clean_far=(fl & man_clean).sum() / max(man_clean.sum(), 1),
               contamination_flag_rate=(fl & man_cont).sum() / max(man_cont.sum(), 1),
               flagged_total=int(tab["total"].sum()),
               flagged_per_blade_median=float(tab["total"].median()),
               flagged_per_blade_mean=float(tab["total"].mean()),
               flagged_per_blade_max=int(tab["total"].max()),
               flagged_per_frame_median=float(per_frame.median()),
               flagged_with_R1R2_total=int(tab_all["total"].sum()),
               flagged_severe_tiles=int((fl & ev.man & (ev.bucket == "Severe")).sum()),
               flagged_schedule_tiles=int((fl & ev.man & (ev.bucket == "Schedule")).sum()))
    feats = ev.feats.reset_index().rename(columns={"index": "feature_id"})
    feats = feats.assign(run=name, score_any=s_any, score_pos=s_pos, detected=det_any,
                         detected_strict=np.where(has_pos, det_pos, np.nan),
                         rank=pd.Series(-s_any).rank(method="min").to_numpy().astype(int))
    tab = tab.assign(run=name, frames=ev.frames_per_blade.reindex(tab.index).to_numpy(),
                     flagged_with_R1R2=tab_all["total"].reindex(tab.index).to_numpy())
    return row, thr, tab.reset_index(), feats


def lofo_check(ev, p, name, protocol, target=RECALL_TARGET):
    """Threshold for fold k chosen on the other folds' features only."""
    pd_ = p[:, 2]
    s_any = ev.fscore(pd_, "any")
    ffold = ev.feats[f"fold_{protocol}"].to_numpy()
    fold = ev.t[fold_col(protocol, ev.smoke)].to_numpy()
    found = severe = 0
    rows = []
    flagged = pd.Series(0, index=ev.blades_eval)
    for k in np.unique(fold[ev.man]):
        other = ffold != k
        thr = order_threshold(s_any[other], target)
        mine = ffold == k
        found += int((s_any[mine] >= thr).sum())
        severe += int((s_any[mine & ev.severe] >= thr).sum())
        m = ev.evalm & (fold == k)
        flagged = flagged.add(flagged_counts(ev, pd_, thr, mask=m)["total"], fill_value=0)
        rows.append(dict(run=name, fold=int(k), threshold=thr, features_in_fold=int(mine.sum())))
    summ = dict(run=name, lofo_features_found=found, lofo_feature_recall=found / ev.nf,
                lofo_severe_found=severe, lofo_flagged_per_blade_median=float(flagged.median()),
                lofo_flagged_total=int(flagged.sum()))
    return summ, rows


def sweep(ev, p, name, n_q=400):
    pd_ = p[:, 2]
    s_any, s_pos = ev.fscore(pd_, "any"), ev.fscore(pd_, "pos")
    has_pos = np.isfinite(s_pos)
    q = np.quantile(pd_[ev.evalm], np.linspace(0, 1, n_q + 1))
    thrs = np.unique(np.r_[s_any[np.isfinite(s_any)], q])
    srt = lambda a: np.sort(a)  # noqa: E731
    def_s = srt(pd_[ev.man & (ev.y == "defect")])
    cln_s = srt(pd_[ev.man & (ev.y == "clean")])
    fa = srt(s_any)
    fp_ = srt(s_pos[has_pos])
    sev = srt(s_any[ev.severe])

    def above(sorted_a, th):
        return len(sorted_a) - np.searchsorted(sorted_a, th, "left")

    blade_counts = np.stack([above(srt(pd_[ev.evalm & (ev.blade == b)]), thrs) for b in ev.blades_eval], 1)
    return pd.DataFrame(dict(run=name, threshold=thrs,
                             defect_feature_recall=above(fa, thrs) / ev.nf,
                             strict_feature_recall=above(fp_, thrs) / max(has_pos.sum(), 1),
                             severe_found=above(sev, thrs),
                             tile_recall_defect=above(def_s, thrs) / max(len(def_s), 1),
                             clean_far=above(cln_s, thrs) / max(len(cln_s), 1),
                             flagged_per_blade_median=np.median(blade_counts, 1),
                             flagged_per_blade_mean=blade_counts.mean(1),
                             flagged_per_blade_max=blade_counts.max(1)))


def severe_curve(ev, sweeps, feats):
    """For k = 1..n_severe: the highest threshold that finds >= k severe
    features (pooled, never per fold) and the workload there; the feature
    that completes step k is the k-th best-ranked severe feature."""
    rows = []
    for name, sw in sweeps.items():
        if RUN_BY_NAME.get(name, {}).get("kind") == "majority":     # all scores tied: no ranking
            continue
        fe = feats[(feats["run"] == name) & (feats["bucket"] == "Severe")].sort_values("score_any", ascending=False)
        for k in range(1, int(ev.severe.sum()) + 1):
            g = sw[sw["severe_found"] >= k]
            if not len(g):
                continue
            b = g.loc[g["threshold"].idxmax()]
            rows.append(dict(run=name, k=k, threshold=b["threshold"],
                             flagged_per_blade_median=b["flagged_per_blade_median"],
                             flagged_per_blade_max=b["flagged_per_blade_max"],
                             defect_features_found=int(round(b["defect_feature_recall"] * ev.nf)),
                             clean_far=b["clean_far"], tile_recall_defect=b["tile_recall_defect"],
                             kth_feature=fe["feature_id"].iloc[k - 1], kth_feature_rank_of_all=int(fe["rank"].iloc[k - 1])))
    return pd.DataFrame(rows)


# ---- bootstrap helpers (clusters = blades; frames in smoke mode) ----------

def boot_weights(nc, seed_key):
    rng = np.random.default_rng([SEED, *seed_key])
    return rng.multinomial(nc, np.full(nc, 1.0 / nc), size=N_BOOT).astype(np.float64)


def _ratio(num, den):
    """num / den per bootstrap replicate; NaN where a replicate drew no tiles."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def ci(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return (float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))) if len(a) else (np.nan, np.nan)


def auc_matrix(s, y, c, nc):
    """Pairwise (positive cluster, negative cluster) win counts, so a weighted
    (cluster-bootstrap) ROC AUC is w M w / ((w npos)(w nneg))."""
    pos, neg = s[y], s[~y]
    cp, cn = c[y], c[~y]
    M = np.zeros((nc, nc))
    for b in range(nc):
        nb = np.sort(neg[cn == b])
        if not len(nb):
            continue
        lo = np.searchsorted(nb, pos, "left")
        hi = np.searchsorted(nb, pos, "right")
        M[:, b] = np.bincount(cp, weights=lo + 0.5 * (hi - lo), minlength=nc)
    return M, np.bincount(cp, minlength=nc).astype(float), np.bincount(cn, minlength=nc).astype(float)


def auc_w(M, npos, nneg, W):
    num = np.einsum("ba,ac,bc->b", W, M, W)
    den = (W @ npos) * (W @ nneg)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


class APBoot:
    """Average precision (sklearn's step definition) under cluster weights."""

    def __init__(self, s, y, c):
        o = np.argsort(-s, kind="stable")
        self.s, self.y, self.c = s[o], y[o].astype(float), c[o]
        self.ends = np.r_[np.flatnonzero(np.diff(self.s) != 0), len(s) - 1]

    def __call__(self, w):
        wt = w[self.c]
        tp = np.cumsum(wt * self.y)[self.ends]
        fp = np.cumsum(wt * (1 - self.y))[self.ends]
        if tp[-1] <= 0:
            return np.nan
        prec = tp / np.maximum(tp + fp, 1e-300)
        rec = tp / tp[-1]
        return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def masked_vs_unmasked(ev, pu, comps, thr_u):
    """Band gap (50-75 % minus >= 75 % blade) of the clean false-alarm rate and
    of defect recall, unmasked minus each comparator (masked; masked with absent
    blocks neutralised), at matched operating points, with a paired cluster
    bootstrap. Thresholds are fixed; OOF scores are not refit."""
    m = ev.man & np.isin(ev.band, ["50-75", ">=75"])
    yd = ev.y == "defect"
    yc = ev.y == "clean"
    lo = ev.band == "50-75"
    W = boot_weights(ev.nc, (7, 1))
    su = pu[:, 2]
    models = [("unmasked", su)] + [(k, v[:, 2]) for k, v in comps.items()]
    ref_rec = (su[m & yd] >= thr_u).mean()
    ref_far = (su[m & yc] >= thr_u).mean()
    rows = []

    def counts(s, thr, ymask):
        out = {}
        for band, bm in (("50-75", lo), (">=75", ~lo)):
            sel = m & ymask & bm
            out[band] = (np.bincount(ev.cluster[sel], minlength=ev.nc).astype(float),
                         np.bincount(ev.cluster[sel], weights=(s[sel] >= thr).astype(float),
                                     minlength=ev.nc))
        return out

    levels = [("operating point", ref_rec, ref_far)] + [(f"recall {r:.1f}", r, None) for r in (0.5, 0.7, 0.9)] \
        + [(f"FAR {f:g}", None, f) for f in (0.001, 0.01, 0.05)]
    for lvl, rec_t, far_t in levels:
        for metric, ymask, match in (("clean_far", yc, rec_t), ("defect_recall", yd, far_t)):
            if match is None:
                continue
            res = {}
            for model, s in models:
                if metric == "clean_far":     # match tile-level defect recall
                    thr = threshold_for_recall(s[m & yd], match)
                else:                          # match clean false-alarm rate
                    thr = threshold_for_far(s[m & yc], match)
                c = counts(s, thr, ymask)
                pt = {b: c[b][1].sum() / max(c[b][0].sum(), 1) for b in c}
                bt_ = {b: _ratio(W @ c[b][1], W @ c[b][0]) for b in c}
                res[model] = (thr, pt, bt_)
                g_pt = pt["50-75"] - pt[">=75"]
                g_bt = bt_["50-75"] - bt_[">=75"]
                rows.append(dict(level=lvl, metric=metric, model=model, threshold=thr,
                                 matched_on="tile defect recall" if metric == "clean_far" else "clean FAR",
                                 matched_value=match, rate_50_75=pt["50-75"], rate_ge75=pt[">=75"],
                                 gap=g_pt, gap_ci_lo=ci(g_bt)[0], gap_ci_hi=ci(g_bt)[1]))
            gu = res["unmasked"][2]["50-75"] - res["unmasked"][2][">=75"]
            pu_ = res["unmasked"][1]
            for name in comps:
                gm = res[name][2]["50-75"] - res[name][2][">=75"]
                pm_ = res[name][1]
                did = (pu_["50-75"] - pu_[">=75"]) - (pm_["50-75"] - pm_[">=75"])
                lo_, hi_ = ci(gu - gm)
                rows.append(dict(level=lvl, metric=metric, model=f"DiD (unmasked - {name})",
                                 matched_on="tile defect recall" if metric == "clean_far" else "clean FAR",
                                 matched_value=match, gap=did, gap_ci_lo=lo_, gap_ci_hi=hi_))
    # threshold-free: band-wise ROC AUC, defect vs clean
    aucs = {}
    for model, s in models:
        for band, bm in (("50-75", lo), (">=75", ~lo)):
            sel = m & bm & (yd | yc)
            M, npos, nneg = auc_matrix(s[sel], yd[sel], ev.cluster[sel], ev.nc)
            aucs[(model, band)] = (auc_w(M, npos, nneg, np.ones((1, ev.nc)))[0], auc_w(M, npos, nneg, W))
        g_bt = aucs[(model, "50-75")][1] - aucs[(model, ">=75")][1]
        rows.append(dict(level="threshold-free", metric="roc_auc", model=model,
                         rate_50_75=aucs[(model, "50-75")][0], rate_ge75=aucs[(model, ">=75")][0],
                         gap=aucs[(model, "50-75")][0] - aucs[(model, ">=75")][0],
                         gap_ci_lo=ci(g_bt)[0], gap_ci_hi=ci(g_bt)[1]))
    du = aucs[("unmasked", "50-75")][1] - aucs[("unmasked", ">=75")][1]
    for name in comps:
        dm = aucs[(name, "50-75")][1] - aucs[(name, ">=75")][1]
        pt = ((aucs[("unmasked", "50-75")][0] - aucs[("unmasked", ">=75")][0])
              - (aucs[(name, "50-75")][0] - aucs[(name, ">=75")][0]))
        rows.append(dict(level="threshold-free", metric="roc_auc", model=f"DiD (unmasked - {name})", gap=pt,
                         gap_ci_lo=ci(du - dm)[0], gap_ci_hi=ci(du - dm)[1]))
    band_n = {b: dict(clean=int((m & yc & (ev.band == b)).sum()), defect=int((m & yd & (ev.band == b)).sum()))
              for b in ("50-75", ">=75")}
    return pd.DataFrame(rows), band_n


def controls(ev, P):
    """Defect AP of the background-only and blade_frac-only models against
    prevalence (and the main model on the same tiles), cluster-bootstrap CIs."""
    W = boot_weights(ev.nc, (7, 2))
    off = ev.aux["cnt_offblade"][:, 0] >= OFFBLADE_MIN
    subsets = {"all labelled tiles": ev.man, f"tiles >= {OFFBLADE_MIN:.0%} off-blade": ev.man & off,
               "50-75 % blade band": ev.man & (ev.band == "50-75")}
    rows = []
    for sub_name, sm in subsets.items():
        y = ev.y[sm] == "defect"
        if not y.any():
            continue
        c = ev.cluster[sm]
        prev_bt = _ratio(W @ np.bincount(c, weights=y.astype(float), minlength=ev.nc),
                         W @ np.bincount(c, minlength=ev.nc).astype(float))
        for run in ("background__blade", "bladefrac__blade", "hoglbp_unmasked__blade",
                    "hoglbp_masked__blade", "hoglbp_masked_neutral__blade", "rgb__blade"):
            if run not in P:
                continue
            ap = APBoot(P[run][sm, 2].astype(np.float64), y, c)
            pt = ap(np.ones(ev.nc))
            bt_ = np.array([ap(w) for w in W])
            rows.append(dict(subset=sub_name, run=run, n_tiles=int(sm.sum()), n_defect=int(y.sum()),
                             prevalence=y.mean(), ap_defect=pt, ap_ci_lo=ci(bt_)[0], ap_ci_hi=ci(bt_)[1],
                             ap_minus_prev_ci_lo=ci(bt_ - prev_bt)[0], ap_minus_prev_ci_hi=ci(bt_ - prev_bt)[1]))
    return pd.DataFrame(rows)


def hog_cell_map():
    m = np.empty(N_HOG, np.int64)
    for by in range(BLOCK_CELLS):
        for bx in range(BLOCK_CELLS):
            for ci_, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                j0 = ((by * BLOCK_CELLS + bx) * 4 + ci_) * NB
                m[j0:j0 + NB] = (by + dy) * 8 + (bx + dx)
    return m


def attribution(ev, cfg, run, fs, p, thr, protocol="blade"):
    """Exact split of each tile's defect-vs-clean logit over its 64 HOG cells
    (+ one non-spatial LBP term). Off-blade share = sum_c f_off,c |cell_c| /
    (sum_c |cell_c| + |lbp|), f_off from the original blade mask."""
    G = _data(cfg.cache)
    cmap = hog_cell_map()
    perm = np.argsort(cmap, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(cmap[perm])) + 1]
    fold = ev.t[fold_col(protocol, ev.smoke)].to_numpy()
    out = []
    for k in np.unique(fold[ev.man]):
        mdl = np.load(cfg.results / "models" / f"{run}__fold{k}.npz")
        cls = list(mdl["classes"])
        w = mdl["coef"][cls.index("defect")] - mdl["coef"][cls.index("clean")]
        rows = np.flatnonzero(ev.man & (fold == k))
        for i in range(0, len(rows), 20_000):
            r = rows[i:i + 20_000]
            X = design(G, fs, r)
            Z = (X - mdl["mean"]) / mdl["scale"]
            if fs == "masked_neutral":
                Z[absent_mask(X)] = 0.0
            Cn = Z * w
            cells = np.add.reduceat(Cn[:, :N_HOG][:, perm], starts, axis=1)
            lbp = Cn[:, N_HOG:].sum(1)
            f_off = 1.0 - ev.aux["cellfrac"][r].astype(np.float64) / 255.0
            tot = np.abs(cells).sum(1) + np.abs(lbp)
            out.append(pd.DataFrame({"row": r, "fold": k,
                                     "offblade_share": (f_off * np.abs(cells)).sum(1) / np.maximum(tot, 1e-12),
                                     "offblade_signed": (f_off * cells).sum(1),
                                     "lbp_share": np.abs(lbp) / np.maximum(tot, 1e-12),
                                     "offblade_area": f_off.mean(1)}))
    a = pd.concat(out, ignore_index=True)
    a["run"] = run
    a["band"] = ev.band[a["row"]]
    a["task_class"] = ev.y[a["row"]]
    a["flagged"] = p[a["row"], 2] >= thr
    summ = (a.groupby(["run", "band", "task_class", "flagged"])
            .agg(n=("row", "size"), offblade_share_mean=("offblade_share", "mean"),
                 offblade_share_median=("offblade_share", "median"),
                 offblade_area_mean=("offblade_area", "mean"),
                 offblade_signed_mean=("offblade_signed", "mean"), lbp_share_mean=("lbp_share", "mean"))
            .reset_index())
    return a, summ


# ---- figures ---------------------------------------------------------------

SERIES = {"hoglbp_unmasked": "#2a78d6", "hoglbp_masked": "#eb6834", "rgb": "#1baf7a",
          "hoglbp_masked_neutral": "#eda100"}
CAT_COLOR = {"Severe": "#2a78d6", "Schedule": "#eb6834", "partial on defect": "#ee7fac",
             "Contamination": "#1baf7a", "Clean add-on": "#eda100", "background": "#898781",
             "partial, other": "#c3c2b7"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "axes.labelcolor": bt.INK["secondary"], "text.color": bt.INK["primary"],
                         "figure.facecolor": bt.INK["surface"], "savefig.facecolor": bt.INK["surface"]})
    return plt


def fig_pr(ev, P, path):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), constrained_layout=True)
    panels = [(axes[0], "defect", 2, "blade", "A  Defect vs rest, blade-grouped folds"),
              (axes[1], "contamination", 1, "blade", "B  Contamination vs rest, blade-grouped folds"),
              (axes[2], "defect", 2, "both", "C  Defect: blade- vs feature-grouped folds")]
    m = ev.man
    for ax, cls, ci_, mode, title in panels:
        bt._style(ax)
        y = ev.y[m] == cls
        prev = y.mean()
        ax.axhline(prev, color=bt.INK["muted"], lw=1.2, ls=(0, (3, 3)))
        ax.text(0.99, prev * 0.85, f"prevalence {prev:.2%} (majority rule)", ha="right", va="top",
                fontsize=7.5, color=bt.INK["secondary"])
        if mode == "blade":
            series = [(f, f"{f}__blade", "-") for f in ("hoglbp_unmasked", "hoglbp_masked", "rgb")]
        else:
            series = [("hoglbp_unmasked", "hoglbp_unmasked__blade", "-"),
                      ("hoglbp_unmasked", "hoglbp_unmasked__feature", (0, (4, 2))),
                      ("rgb", "rgb__blade", "-"), ("rgb", "rgb__feature", (0, (4, 2)))]
        for fam, run, ls in series:
            if run not in P:
                continue
            from sklearn.metrics import average_precision_score
            s = P[run][m, ci_]
            pr, rc = pr_points(y, s)
            ap = average_precision_score(y, s)
            proto = run.split("__")[1]
            lab = f"{LABEL[fam]}" + (f" ({proto} folds)" if mode == "both" else "") + f"  AP {ap:.3f}"
            ax.step(rc, pr, where="post", color=SERIES[fam], lw=2, ls=ls, label=lab)
        ax.set_yscale("log")
        ax.set_ylim(max(prev / 3, 1e-4), 1.05)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Recall (labelled tiles, out of fold)")
        ax.set_ylabel("Precision at true prevalence")
        ax.set_title(title, loc="left")
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_operating(ev, sweeps, ops, path):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for ax, mode, title in ((axes[0], "blade", "A  Blade-grouped folds"),
                            (axes[1], "both", "B  HOG+LBP unmasked: blade- vs feature-grouped")):
        bt._style(ax)
        if mode == "blade":
            series = [(f, f"{f}__blade", "-") for f in ("hoglbp_unmasked", "hoglbp_masked", "rgb")] \
                + [("hoglbp_masked_neutral", "hoglbp_masked_neutral__blade", (0, (4, 2)))]
        else:
            series = [("hoglbp_unmasked", "hoglbp_unmasked__blade", "-"),
                      ("hoglbp_unmasked", "hoglbp_unmasked__feature", (0, (4, 2)))]
        for fam, run, ls in series:
            if run not in sweeps:
                continue
            sw = sweeps[run].sort_values("threshold", ascending=False)
            y = np.maximum(sw["flagged_per_blade_median"].to_numpy(), 0.5)
            proto = run.split("__")[1]
            lab = LABEL[fam] + (f" ({proto} folds)" if mode == "both" else "")
            ax.step(sw["defect_feature_recall"], y, where="post", color=SERIES[fam], lw=2, ls=ls, label=lab)
            op = ops[run]
            ax.plot([op["defect_feature_recall"]], [max(op["flagged_per_blade_median"], 0.5)], "o",
                    ms=8, color=SERIES[fam], mec=bt.INK["surface"], mew=2)
        ax.axvline(RECALL_TARGET, color=bt.INK["muted"], lw=1.2, ls=(0, (3, 3)))
        ax.text(RECALL_TARGET, 0.02, f" target {RECALL_TARGET:.0%}", transform=ax.get_xaxis_transform(),
                fontsize=7.5, color=bt.INK["secondary"], va="bottom")
        ax.set_yscale("log")
        ax.set_xlim(0, 1.01)
        ax.set_xlabel(f"Defect-level recall (share of {ev.nf} defect features with >= 1 firing tile)")
        ax.set_ylabel("Flagged tiles per blade (median over blades)")
        ax.set_title(title, loc="left")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_operating_severe(ev, sc, ops, path):
    """Severe-level version of fig_operating: workload needed to find k of the
    severe features. Each model's 90 %-of-all-defects operating point is a
    different (lower) threshold, so it is drawn as an open diamond above the
    curve, joined to it by a dotted leader: the gap is the extra workload the
    all-defect target costs beyond finding every severe feature."""
    plt = _plt()
    from matplotlib.lines import Line2D
    n_sev = int(ev.severe.sum())
    n_bl = ev.feats.loc[ev.severe, "blade_no"].nunique()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for ax, mode, title in ((axes[0], "blade", "A  Blade-grouped folds"),
                            (axes[1], "both", "B  HOG+LBP unmasked: blade- vs feature-grouped")):
        bt._style(ax)
        if mode == "blade":
            series = [(f, f"{f}__blade", "-") for f in ("hoglbp_unmasked", "hoglbp_masked", "rgb")] \
                + [("hoglbp_masked_neutral", "hoglbp_masked_neutral__blade", (0, (4, 2)))]
        else:
            series = [("hoglbp_unmasked", "hoglbp_unmasked__blade", "-"),
                      ("hoglbp_unmasked", "hoglbp_unmasked__feature", (0, (4, 2)))]
        for i, (fam, run, ls) in enumerate(series):
            d = sc[sc["run"] == run].sort_values("k")
            if not len(d):
                continue
            k = np.r_[0, d["k"].to_numpy(), n_sev + 0.5]
            y = np.maximum(np.r_[0, d["flagged_per_blade_median"].to_numpy(),
                                d["flagged_per_blade_median"].iloc[-1]], 0.5)
            proto = run.split("__")[1]
            lab = LABEL[fam] + (f" ({proto} folds)" if mode == "both" else "")
            ax.step(k, y, where="post", color=SERIES[fam], lw=2, ls=ls, label=lab)
            op = ops[run]
            if op["severe_found"] == n_sev:
                xo = n_sev + 0.1 + 0.09 * i               # spread the diamonds along the last level
                yo = max(op["flagged_per_blade_median"], 0.5)
                ax.plot([xo, xo], [y[-1], yo], color=SERIES[fam], lw=1, ls=(0, (1, 1.5)))
                ax.plot([xo], [yo], "D", ms=6.5, mfc=bt.INK["surface"], mec=SERIES[fam], mew=2)
        handles, labels = ax.get_legend_handles_labels()
        handles.append(Line2D([], [], ls="none", marker="D", ms=6.5, mfc=bt.INK["surface"],
                              mec=bt.INK["secondary"], mew=2))
        labels.append(f"Workload at the {RECALL_TARGET:.0%}-of-all-{ev.nf}-defects threshold (off the curve)")
        ax.set_yscale("log")
        ax.set_xlim(0, n_sev + 0.5)
        ax.set_xticks(range(0, n_sev + 1))
        ax.set_xlabel(f"Severe features found (k of {n_sev}, pooled out of fold; {n_bl} blades)")
        ax.set_ylabel("Flagged tiles per blade (median over blades)")
        ax.set_title(title, loc="left")
        ax.legend(handles, labels, frameon=False, fontsize=7.5, loc="upper left")
    axes[0].text(0.015, 0.30, "Curve: lowest workload that\nfinds k severe features.\n"
                 "Each step is one feature;\n0 tiles is drawn at 0.5.",
                 transform=axes[0].transAxes, ha="left", va="bottom", fontsize=7, color=bt.INK["secondary"])
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_flagged(tab, run, thr, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 4.2), constrained_layout=True)
    bt._style(ax)
    x = np.arange(len(tab))
    bottom = np.zeros(len(tab))
    for c in CAT_COLOR:
        v = tab[c].to_numpy() if c in tab else np.zeros(len(tab))
        if not v.any():
            continue
        ax.bar(x, v, 0.72, bottom=bottom, color=CAT_COLOR[c], label=c, edgecolor=bt.INK["surface"], lw=1.2)
        bottom += v
    ax.set_xticks(x, [str(b) for b in tab["blade_no"]])
    ax.set_xlabel("Blade")
    ax.set_ylabel("Flagged tiles at the operating threshold")
    ax.set_title(f"Flagged tiles per blade, {run} (threshold {thr:.3g}), labelled + partial tiles",
                 loc="left")
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper right")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_masked(mvu, path):
    plt = _plt()
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), constrained_layout=True)
    for ax, metric, title, unit in ((axes[0], "clean_far", "A  Clean-tile false-alarm rate", "Clean FAR"),
                                    (axes[1], "defect_recall", "B  Defect recall (tiles)", "Defect recall")):
        bt._style(ax)
        d = mvu[(mvu["level"] == "operating point") & (mvu["metric"] == metric)]
        models = [mo for mo in ("unmasked", "masked", "masked_neutral") if (d["model"] == mo).any()]
        for i, model in enumerate(models):
            r = d[d["model"] == model].iloc[0]
            xs = np.array([0, 1]) + (i - (len(models) - 1) / 2) * 0.12
            ys = np.array([r["rate_50_75"], r["rate_ge75"]])
            ax.plot(xs, ys, marker="o", color=SERIES[f"hoglbp_{model}"], lw=2, ms=8,
                    ls="-" if model != "masked_neutral" else (0, (4, 2)),
                    mec=bt.INK["surface"], mew=2, label=LABEL[f"hoglbp_{model}"])
        lines = []
        for model in models[1:]:
            r = d[d["model"] == f"DiD (unmasked - {model})"]
            if len(r):
                r = r.iloc[0]
                lines.append(f"Gap diff., unmasked - {model.replace('_', ' ')}: {r['gap'] * 100:+.1f} pp "
                             f"[{r['gap_ci_lo'] * 100:+.1f}, {r['gap_ci_hi'] * 100:+.1f}]")
        if lines:
            ax.text(0.02, 0.97, "\n".join(lines) + "\n(95 % cluster-bootstrap CI)",
                    transform=ax.transAxes, va="top", fontsize=7.5, color=bt.INK["primary"])
        ax.set_xticks([0, 1], ["50-75 % blade", ">= 75 % blade"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel(unit)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1 if metric == "clean_far" else 0))
        top = np.nanmax(d[["rate_50_75", "rate_ge75"]].to_numpy(float))
        ax.set_ylim(0, top * 1.35)                      # headroom for the CI text
        ax.set_title(title, loc="left")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, ncol=len(lab), loc="outside lower center")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_feature_qc(t, cfg, path):
    """One severe edge-band tile: regions, unmasked and masked gradient magnitude."""
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    cand = t[(t["scope"] == "manifest") & (t["bucket"] == "Severe") & (t["band"] == "50-75")]
    if not len(cand):
        cand = t[(t["scope"] == "manifest") & (t["band"] == "50-75")]
    r = cand.sort_values(["pos_cover", "patch_id"], ascending=[False, True]).iloc[0]
    idx = qc.load_index(DATA, blades=[int(r["blade_no"])], verbose=False).set_index("image_id")
    rec = idx.loc[r["image_id"]]
    with Image.open(rec.img_path) as im:
        im.load()
        rgb = np.asarray(im.convert("RGB"))
        gray8 = np.asarray(im.convert("L"))
    H, W = gray8.shape
    mask = bt.load_mask(rec.mask_path)
    lab_m, k = region_labels(mask, W)
    y0, x0 = int(r["y0"]), int(r["x0"])
    lab = _fullres(lab_m, H, W, y0, y0 + P, x0, x0 + P)
    blade = _fullres(mask, H, W, y0, y0 + P, x0, x0 + P)
    g = _padded_gray(gray8, H, W, y0, y0 + P, x0, x0 + P)
    mag, _ = _gradient(g, P, P)
    cmap = LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#9dc8f7", "#2370cd", "#0e3d7e"])
    vmax = np.quantile(mag, 0.99)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), constrained_layout=True)
    axes[0].imshow(rgb[y0:y0 + P, x0:x0 + P])
    axes[0].contour(blade.astype(float), [0.5], colors=["#eda100"], linewidths=1.5)
    axes[0].contour((lab == REG_S).astype(float), [0.5], colors=["#2a78d6"], linewidths=1.5)
    axes[0].set_title("A  Tile, blade mask (yellow) and\nshrunk mask used by 'masked' (blue)", loc="left")
    axes[1].imshow(mag, cmap=cmap, vmin=0, vmax=vmax)
    axes[1].set_title("B  Gradient magnitude, unmasked", loc="left")
    axes[2].imshow(np.where(lab == REG_S, mag, 0), cmap=cmap, vmin=0, vmax=vmax)
    axes[2].set_title("C  Masked: magnitude zero outside the\nshrunk mask (image untouched)", loc="left")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{r['patch_id']}  ({r['bucket']}, blade_frac {r['blade_frac']:.2f}, "
                 f"erosion {k} mask px)", x=0.01, ha="left", fontsize=9, color=bt.INK["secondary"])
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---- report ----------------------------------------------------------------

def _md(df, cols=None, fmt=None):
    if df is None or not len(df):
        return "(not available)"
    df = df if cols is None else df[[c for c in cols if c in df.columns]]
    fmt = fmt or {}
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    lines = [head, sep]
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in fmt and isinstance(v, (int, float, np.floating, np.integer)) and pd.notna(v):
                cells.append(fmt[c].format(v))
            elif isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else f"{v:.4g}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(cfg, meta, tm, ops, lofo, proto_cmp, mvu, band_n, ctrl, attr_summ, sel_c, fit_log,
                 sev_curve=None):
    pct = "{:.1%}"
    L = [f"# Method 1 - multinomial logistic regression on HOG + LBP{'  (SMOKE TEST: blade ' + str(cfg.blade) + ', within-blade folds; numbers are mechanics only)' if cfg.smoke else ''}",
         "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `blade30_method1.py`. Manifest sha256 "
         f"`{meta['key']['manifest_sha'][:16]}`; feature cache `{cfg.cache}`.", ""]
    L += ["## Features", "",
          f"- {meta['key']['n_tiles']:,} tiles from {meta['n_frames']:,} frames "
          f"({', '.join(f'{k} {v:,}' for k, v in meta['scope_counts'].items())}); extraction "
          f"{meta['seconds'] / 60:.1f} min with {meta['n_jobs']} workers.",
          "- HOG 1,764 dims (28 px cells, 9 unsigned bins, 2x2 blocks, L2-Hys, eps 157, native resolution) + "
          "riu2 LBP(8,1) on a 4-level pyramid (40 dims).",
          f"- Checks: {json.dumps(meta['checks'])}", ""]
    L += ["## Tile-level metrics (labelled tiles, pooled out of fold, true prevalence)", "",
          "Argmax uses prior-corrected probabilities. AP is one-vs-rest. `ap_defect` pools all out-of-fold "
          "scores, so it also penalises calibration differences between the five fold models; "
          "`ap_defect_fold_mean` is the mean of the per-fold APs (each fold ranked on its own scale); "
          "`ap_defect_within_blade_mean` is the mean AP over the blades with a defect tile, ranking tiles "
          "only inside a blade, so a model cannot gain by scoring defect-rich blades higher as a whole.", "",
          _md(tm, ["run", "macro_f1", "ap_clean", "ap_contamination", "ap_defect", "ap_defect_fold_mean",
                   "ap_defect_within_blade_mean", "prevalence_defect",
                   "precision_defect", "recall_defect", "precision_contamination", "recall_contamination"]), ""]
    L += [f"## Operating point: highest threshold with defect-level recall >= {RECALL_TARGET:.0%}", "",
          "Defect-level recall counts a defect feature as found if any firing labelled or partial tile "
          "touches it (denominator: all defect features). Strict = labelled tiles carrying the feature in "
          "`pos_feature_ids` only. Severe recall is pooled (k of 11), never per fold. Flagged tiles per blade "
          "count labelled + partial tiles; `flagged_with_R1R2_total` adds R1/R2 tiles (deployment workload "
          "sensitivity only).", "",
          _md(ops, ["run", "threshold", "defect_features_found", "defect_features", "strict_features_found",
                    "strict_features", "severe_found", "severe_features", "tile_recall_defect",
                    "tile_precision_defect", "clean_far", "flagged_per_blade_median", "flagged_per_blade_max",
                    "flagged_per_frame_median", "flagged_total", "flagged_with_R1R2_total",
                    "flagged_severe_tiles", "flagged_schedule_tiles"]), ""]
    L += ["### Leave-one-fold-out threshold check", "",
          "Each fold's threshold is chosen on the other folds' features only, then applied to that fold.", "",
          _md(lofo), ""]
    if sev_curve is not None and len(sev_curve):
        main_runs = [r for r in ("hoglbp_unmasked__blade", "hoglbp_unmasked__feature", "hoglbp_masked__blade",
                                 "hoglbp_masked_neutral__blade", "rgb__blade", "rgb__feature")
                     if r in set(sev_curve["run"])]
        piv = (sev_curve.pivot(index="k", columns="run", values="flagged_per_blade_median")[main_runs]
               .reset_index().rename(columns={"k": "severe found (k)"}))
        last = sev_curve.loc[sev_curve.groupby("run")["k"].idxmax(),
                             ["run", "k", "threshold", "flagged_per_blade_median", "defect_features_found",
                              "clean_far", "kth_feature", "kth_feature_rank_of_all"]]
        L += ["## Severe-level operating curve", "",
              f"Median flagged tiles per blade needed to find k of the {int(sev_curve['k'].max())} severe "
              "features (pooled out of fold, never per fold). The severe features sit on only "
              "a few blades, so each step is one feature and the last step rests on a single feature; "
              "treat it as descriptive, not as a tuned target.", "", _md(piv), "",
              "Last step per run (the feature that completes the set and its rank among all defect features):",
              "", _md(last), ""]
    L += ["## Protocol comparison (blade- vs feature-grouped folds)", "", _md(proto_cmp), ""]
    L += ["## Masked vs unmasked", "",
          f"Band sizes (labelled tiles): {json.dumps(band_n)}. Gap = rate(50-75 % blade) - rate(>= 75 %). "
          "DiD = gap(unmasked) - gap(comparator). Comparators: `masked` (features from the shrunk blade "
          "mask only, standard scaling, so an absent block is a constant that still carries edge location) "
          "and `masked_neutral` (same features; scaling statistics from rows where the block is present "
          "and absent blocks set to 0 after scaling, so they add nothing to the linear score). "
          "Clean FAR compared at matched tile-level defect recall; defect "
          f"recall at matched clean FAR; 'operating point' matches the unmasked model's values at its threshold. "
          f"95 % CIs: paired cluster bootstrap over {'frames' if cfg.smoke else 'blades'} (B = {N_BOOT}), OOF "
          "scores and thresholds held fixed.", "",
          _md(mvu, ["level", "metric", "model", "matched_on", "matched_value", "threshold", "rate_50_75",
                    "rate_ge75", "gap", "gap_ci_lo", "gap_ci_hi"]), "",
          "Note: the R5 patch on Blade_22 frame 1 lies on the wrong side of its blade mask (blade_frac 0), "
          "so all its masked features are zero and the masked models cannot see it; it is one of the 62 "
          "defect features in every model's denominator.", ""]
    L += ["## Controls", "", "AP of defect vs rest against prevalence; CIs by cluster bootstrap.", "",
          _md(ctrl), ""]
    L += ["## Attribution (share of the defect-vs-clean logit from off-blade HOG cells)", "",
          "Each HOG dimension belongs to one cell, so the logit splits exactly over the 64 cells plus one "
          "LBP term. `offblade_area_mean` is the off-blade share of the tile's area: a share above it means "
          "the backdrop is over-weighted. In the masked model, off-blade cells carry zeroed features whose "
          "standardised values are non-zero, so their share measures edge *location*, not backdrop content. "
          "In the neutralised masked model, wholly absent blocks contribute exactly 0; what remains on "
          "off-blade cells comes from blocks that straddle the shrunk-mask boundary.",
          "", _md(attr_summ), ""]
    L += ["## Selected C (inner CV, defect AP)", "", _md(sel_c), ""]
    if fit_log is not None and len(fit_log):
        L += ["## Fit log", "", _md(fit_log), ""]
    (cfg.results / "method1_report.md").write_text("\n".join(L), encoding="utf-8")


def stage_evaluate(cfg):
    t, meta = cached_tiles(cfg)
    aux = dict(np.load(cfg.cache / "aux.npz"))
    ev = Ev(t, aux, cfg.smoke)
    log(f"evaluating: {ev.nf} defect features ({ev.severe.sum()} severe), {ev.nc} clusters")
    P = {}
    for r in RUNS:
        f = cfg.results / "oof_scores" / f"{r['name']}.parquet"
        if f.is_file():
            d = pd.read_parquet(f)
            if not (d["patch_id"].to_numpy() == t["patch_id"].to_numpy()).all():
                raise AssertionError(f"{f} rows do not match the cache")
            P[r["name"]] = d[["p_clean", "p_contamination", "p_defect"]].to_numpy(np.float64)
    tm, pf, ops, lofo, lofo_folds, flagged, feats, sweeps, opd, thr = [], [], [], [], [], [], [], {}, {}, {}
    pr_rows = []
    for name, p in P.items():
        proto = RUN_BY_NAME[name]["protocol"]
        fold = t[fold_col(proto, cfg.smoke)].to_numpy()
        tm.append(tile_metrics(ev, p, name))
        pf += per_fold_metrics(ev, p, name, fold)
        row, th, tab, fe = operating_point(ev, p, name, fold)
        ops.append(row)
        opd[name], thr[name] = row, th
        flagged.append(tab)
        feats.append(fe)
        s, fr = lofo_check(ev, p, name, proto)
        lofo.append(s)
        lofo_folds += fr
        sweeps[name] = sweep(ev, p, name)
        for cls, i in (("defect", 2), ("contamination", 1)):
            y = ev.y[ev.man] == cls
            if y.any():
                pr, rc = pr_points(y, p[ev.man, i])
                pr_rows.append(pd.DataFrame({"run": name, "class": cls, "recall": rc, "precision": pr}))
    out = cfg.results
    tm, ops, lofo = pd.DataFrame(tm), pd.DataFrame(ops), pd.DataFrame(lofo)
    # mean of per-fold defect AP: each fold ranked on its own scale, so it is
    # insensitive to calibration differences between fold models (pooled AP is not)
    tm["ap_defect_fold_mean"] = tm["run"].map(pd.DataFrame(pf).groupby("run")["ap_defect"].mean())
    tm.to_csv(out / "metrics_tile.csv", index=False)
    pd.DataFrame(pf).to_csv(out / "metrics_tile_per_fold.csv", index=False)
    ops.to_csv(out / "operating_points.csv", index=False)
    lofo.to_csv(out / "lofo_threshold_check.csv", index=False)
    pd.DataFrame(lofo_folds).to_csv(out / "lofo_thresholds_per_fold.csv", index=False)
    pd.concat(flagged, ignore_index=True).to_csv(out / "flagged_per_blade.csv", index=False)
    fe = pd.concat(feats, ignore_index=True)
    fe.to_csv(out / "defect_level_recall.csv", index=False)
    fe[fe["bucket"] == "Severe"][["run", "feature_id", "blade_no", "fold_blade", "score_any", "rank",
                                  "detected", "n_tiles_any", "n_tiles_pos"]].to_csv(
        out / "severe_k_of_11.csv", index=False)
    pd.concat(sweeps.values(), ignore_index=True).to_csv(out / "threshold_sweep.csv", index=False)
    sev_curve = severe_curve(ev, sweeps, fe)
    sev_curve.to_csv(out / "severe_curve.csv", index=False)
    pd.concat(pr_rows, ignore_index=True).to_parquet(out / "pr_curves.parquet", index=False)

    # protocol comparison
    cmp_rows = []
    for fam in ("majority", "rgb", "hoglbp_unmasked"):
        a, b = f"{fam}__blade", f"{fam}__feature"
        if a in P and b in P:
            ta, tb = tm.set_index("run").loc[a], tm.set_index("run").loc[b]
            oa, ob = opd[a], opd[b]
            for metric, va, vb in (("ap_defect", ta["ap_defect"], tb["ap_defect"]),
                                   ("ap_contamination", ta["ap_contamination"], tb["ap_contamination"]),
                                   ("macro_f1", ta["macro_f1"], tb["macro_f1"]),
                                   ("threshold", oa["threshold"], ob["threshold"]),
                                   ("tile_recall_defect@op", oa["tile_recall_defect"], ob["tile_recall_defect"]),
                                   ("clean_far@op", oa["clean_far"], ob["clean_far"]),
                                   ("flagged_per_blade_median@op", oa["flagged_per_blade_median"],
                                    ob["flagged_per_blade_median"]),
                                   ("severe_found@op", oa["severe_found"], ob["severe_found"])):
                cmp_rows.append(dict(model=fam, metric=metric, blade_grouped=va, feature_grouped=vb,
                                     feature_minus_blade=vb - va))
    proto_cmp = pd.DataFrame(cmp_rows)
    proto_cmp.to_csv(out / "protocol_comparison.csv", index=False)

    mvu, band_n, ctrl, attr_summ = pd.DataFrame(), {}, pd.DataFrame(), pd.DataFrame()
    comps = {k: P[f"hoglbp_{k}__blade"] for k in ("masked", "masked_neutral") if f"hoglbp_{k}__blade" in P}
    if "hoglbp_unmasked__blade" in P and comps:
        mvu, band_n = masked_vs_unmasked(ev, P["hoglbp_unmasked__blade"], comps, thr["hoglbp_unmasked__blade"])
        mvu.to_csv(out / "masked_vs_unmasked.csv", index=False)
        log("masked vs unmasked done")
    ctrl = controls(ev, P)
    ctrl.to_csv(out / "controls.csv", index=False)
    log("controls done")
    attr = []
    summs = []
    for run, fs in (("hoglbp_unmasked__blade", "unmasked"), ("hoglbp_masked__blade", "masked"),
                    ("hoglbp_masked_neutral__blade", "masked_neutral")):
        if run in P:
            a, s = attribution(ev, cfg, run, fs, P[run], thr[run])
            attr.append(a)
            summs.append(s)
    if attr:
        pd.concat(attr, ignore_index=True).to_parquet(out / "attribution_tiles.parquet", index=False,
                                                      compression="zstd")
        attr_summ = pd.concat(summs, ignore_index=True)
        attr_summ.to_csv(out / "attribution.csv", index=False)
        log("attribution done")

    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    fig_pr(ev, P, figs / "fig_pr_curves.png")
    fig_operating(ev, sweeps, opd, figs / "fig_operating_curve.png")
    fig_operating_severe(ev, sev_curve, opd, figs / "fig_operating_curve_severe.png")
    main = "hoglbp_unmasked__blade"
    if main in P:
        ft = pd.concat(flagged, ignore_index=True)
        fig_flagged(ft[ft["run"] == main], main, thr[main], figs / "fig_flagged_per_blade.png")
    if len(mvu):
        fig_masked(mvu, figs / "fig_masked_vs_unmasked.png")
    fig_feature_qc(t, cfg, figs / "fig_feature_qc.png")
    sel_c = pd.read_csv(out / "selected_C.csv") if (out / "selected_C.csv").is_file() else pd.DataFrame()
    if len(sel_c):
        sel_c = sel_c.pivot(index="run", columns="outer", values="C").reset_index()
    fit_log = pd.read_csv(out / "fit_log.csv") if (out / "fit_log.csv").is_file() else None
    if fit_log is not None:
        fit_log = (fit_log.groupby("run").agg(folds=("fold", "size"), n_train_mean=("n_train", "mean"),
                                              n_iter_max=("n_iter", "max"), all_converged=("converged", "all"),
                                              fit_seconds_mean=("fit_seconds", "mean")).reset_index())
    write_report(cfg, meta, tm, ops, lofo, proto_cmp, mvu, band_n, ctrl, attr_summ, sel_c, fit_log, sev_curve)
    run_cfg = dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"), seed=SEED, smoke=cfg.smoke, blade=cfg.blade,
                   cache=str(cfg.cache), results=str(cfg.results), feature_key=meta["key"],
                   c_grid=C_GRID, bg_ratio=BG_RATIO, recall_target=RECALL_TARGET, n_boot=N_BOOT,
                   offblade_min=OFFBLADE_MIN, runs=RUNS, script_sha256=sha256(Path(__file__)),
                   python=sys.version, platform=platform.platform(),
                   versions={m: __import__(m).__version__ for m in ("numpy", "pandas", "scipy", "sklearn",
                                                                     "joblib", "PIL", "pyarrow")})
    (out / "run_config.json").write_text(json.dumps(run_cfg, indent=1, default=str))
    log(f"evaluation written to {out}")


# --------------------------------------------------------------------------
# Reproducibility check
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Alert policy: per-fold / per-blade score normalisation (no refits)
# --------------------------------------------------------------------------

POLICY_BASES = ["hoglbp_unmasked__blade", "hoglbp_masked__blade", "hoglbp_masked_neutral__blade",
                "rgb__blade", "hoglbp_unmasked__feature"]
POLICIES = {"raw": "Global threshold on raw score (as reported)",
            "foldz": "Per-fold robust z of the logit",
            "bladez": "Per-blade robust z of the logit",
            "bladerank": "Per-blade rank (review budget per blade)"}
POLICY_SHORT = {"raw": "global (raw)", "foldz": "per-fold z", "bladez": "per-blade z", "bladerank": "per-blade rank"}
POLICY_STYLE = {"raw": (bt.INK["primary"], "-"), "foldz": ("#2a78d6", (0, (1, 1.5))),
                "bladez": ("#eb6834", (0, (4, 2))), "bladerank": ("#1baf7a", "-")}


def _logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-300, 1 - 1e-16)   # wide clip: no artificial ties
    return np.log(p) - np.log1p(-p)


def normalise(ev, p_def, policy, fold):
    """Alert score under a policy. Group statistics come from the group's scored
    evaluation tiles (labelled + partial) and use no labels, so the rule is
    available at deployment (a survey covers the whole blade). R1/R2 tiles get
    their group's transform. Every transform is strictly increasing within a
    group, so within-group rankings (and within-group AP) are unchanged."""
    if policy == "raw":
        return np.asarray(p_def, np.float64)
    z = _logit(p_def)
    groups = fold if policy == "foldz" else ev.blade
    out = np.full(len(z), np.nan)
    for g in np.unique(groups):
        gm = groups == g
        ref = np.sort(z[gm & ev.evalm])
        if not len(ref):
            continue
        if policy == "bladerank":            # 1 - share of the blade's tiles scoring >= this tile
            out[gm] = 1.0 - (len(ref) - np.searchsorted(ref, z[gm], "left")) / len(ref)
        else:                                # robust z: median and MAD of the group's logits
            med = np.median(ref)
            mad = np.median(np.abs(ref - med)) * 1.4826
            out[gm] = (z[gm] - med) / max(mad, 1e-9)
    return out


def _ap_grouped(y, s, groups):
    from sklearn.metrics import average_precision_score
    aps = [average_precision_score(y[groups == g], s[groups == g]) for g in np.unique(groups) if y[groups == g].any()]
    return float(np.mean(aps)) if aps else np.nan


def policy_boot(ev, s, W, target=RECALL_TARGET):
    """Paired cluster bootstrap over blades with the threshold RE-CHOSEN in every
    replicate: the highest threshold finding >= target of the (blade-weighted)
    defect features, then the weighted median and total of flagged tiles per
    blade. Returns (B, 3): threshold, median flagged per blade, total flagged."""
    s_any = ev.fscore(s, "any")
    cl = {b: i for i, b in enumerate(ev.cluster_names)}
    fb = ev.feats["blade_no"].map(cl).to_numpy()
    order = np.argsort(-s_any, kind="stable")
    sa, fbo = s_any[order], fb[order]
    per_blade = [np.sort(s[ev.evalm & (ev.blade == b)]) for b in ev.blades_eval]
    bidx = np.array([cl[b] for b in ev.blades_eval])
    res = np.full((len(W), 3), np.nan)
    for r, w in enumerate(W):
        cw = np.cumsum(w[fbo])
        if cw[-1] <= 0:
            continue
        thr = sa[np.searchsorted(cw, target * cw[-1] - 1e-9)]
        cnt = np.array([len(v) - np.searchsorted(v, thr, "left") for v in per_blade])
        bw = w[bidx].astype(int)
        res[r] = (thr, np.median(np.repeat(cnt, bw)), (cnt * bw).sum())
    return res


def fig_policy_operating(sweeps, ops, path, kind="all"):
    """2 x 2 panels (one per model), lines = alert policies. kind='all': x =
    defect-level recall over all features; kind='severe': x = severe k of 11."""
    plt = _plt()
    from matplotlib.lines import Line2D
    bases = POLICY_BASES[:4]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True, sharey=True)
    for ax, base in zip(axes.ravel(), bases):
        bt._style(ax)
        for pol, (col, ls) in POLICY_STYLE.items():
            name = f"{base}+{pol}"
            if name not in sweeps:
                continue
            op = ops.set_index("run").loc[name]
            if kind == "all":
                sw = sweeps[name].sort_values("threshold", ascending=False)
                ax.step(sw["defect_feature_recall"], np.maximum(sw["flagged_per_blade_median"], 0.5),
                        where="post", color=col, lw=2, ls=ls)
                ax.plot([op["defect_feature_recall"]], [max(op["flagged_per_blade_median"], 0.5)], "o", ms=7,
                        color=col, mec=bt.INK["surface"], mew=1.5)
            else:
                d = sweeps[name]
                ks = np.arange(0, 12)
                ys = [max(d.loc[d["severe_found"] >= k, "flagged_per_blade_median"].min(), 0.5) if k else 0.5
                      for k in ks]
                ax.step(np.r_[ks, 11.5], np.r_[ys, ys[-1]], where="post", color=col, lw=2, ls=ls)
        if kind == "all":
            ax.axvline(RECALL_TARGET, color=bt.INK["muted"], lw=1.2, ls=(0, (3, 3)))
            ax.set_xlim(0, 1.01)
            ax.set_xlabel("Defect-level recall (share of 62 defect features found)")
        else:
            ax.set_xlim(0, 11.5)
            ax.set_xticks(range(12))
            ax.set_xlabel("Severe features found (k of 11, pooled)")
        ax.set_yscale("log")
        ax.set_ylabel("Flagged tiles per blade (median)")
        ax.set_title(LABEL[base.split("__")[0]] + ", blade-grouped folds", loc="left")
    h = [Line2D([], [], color=c, lw=2, ls=ls) for c, ls in POLICY_STYLE.values()]
    lab = [POLICY_SHORT[p] for p in POLICY_STYLE]
    if kind == "all":
        h.append(Line2D([], [], ls="none", marker="o", ms=7, color=bt.INK["secondary"]))
        lab.append(f"operating point ({RECALL_TARGET:.0%} of features)")
    fig.legend(h, lab, frameon=False, fontsize=8.5, ncol=len(lab), loc="outside lower center")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_policy_per_blade(tabs, ops, base, path):
    """Flagged tiles on each blade at each policy's own operating point."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 4.2), constrained_layout=True)
    bt._style(ax)
    pols = list(POLICY_STYLE)
    for i, pol in enumerate(pols):
        name = f"{base}+{pol}"
        tab = tabs[tabs["run"] == name].sort_values("blade_no")
        if not len(tab):
            continue
        col, _ = POLICY_STYLE[pol]
        x = np.arange(len(tab)) + (i - 1.5) * 0.17
        op = ops.set_index("run").loc[name]
        ax.plot(x, np.maximum(tab["total"], 0.5), "o", ms=5.5, color=col, mec=bt.INK["surface"], mew=1,
                label=f"{POLICY_SHORT[pol]}: median {op['flagged_per_blade_median']:.0f}, "
                      f"max {op['flagged_per_blade_max']:,}, total {op['flagged_total']:,}")
        blades = tab["blade_no"].to_numpy()
    ax.set_xticks(np.arange(len(blades)), [str(b) for b in blades])
    ax.set_yscale("log")
    ax.set_xlabel("Blade")
    ax.set_ylabel("Flagged tiles (labelled + partial)")
    ax.set_title(f"{LABEL[base.split('__')[0]]}: flagged tiles per blade at each policy's "
                 f"{RECALL_TARGET:.0%} operating point", loc="left")
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=7.5, ncol=2, loc="outside lower center")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_policy_boot(bdiff, path):
    """Forest plot: workload ratio (policy / global) at the 90 % target, 95 % CI."""
    plt = _plt()
    d = bdiff.copy()
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(d) + 1.4), constrained_layout=True)
    bt._style(ax)
    y = np.arange(len(d))[::-1]
    for yi, (_, r) in zip(y, d.iterrows()):
        col, _ = POLICY_STYLE[r["policy"]]
        ax.plot([r["ratio_ci_lo"], r["ratio_ci_hi"]], [yi, yi], color=col, lw=2)
        ax.plot([r["ratio"]], [yi], "o", ms=7, color=col, mec=bt.INK["surface"], mew=1.5)
    ax.axvline(1.0, color=bt.INK["muted"], lw=1.2, ls=(0, (3, 3)))
    ax.set_yticks(y, [f"{LABEL[r['base'].split('__')[0]]} ({r['base'].split('__')[1]} folds): "
                      f"{POLICY_SHORT[r['policy']]}" for _, r in d.iterrows()], fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel(f"Median flagged tiles per blade at {RECALL_TARGET:.0%} defect-level recall,\n"
                  "policy / global threshold (threshold re-chosen in each bootstrap replicate)")
    ax.set_title("Workload ratio vs the global threshold, 95 % CI (blades)", loc="left")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def stage_policy(cfg):
    from sklearn.metrics import average_precision_score
    t, _ = cached_tiles(cfg)
    aux = dict(np.load(cfg.cache / "aux.npz"))
    ev = Ev(t, aux, cfg.smoke)
    out = cfg.results / "policy"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    W = boot_weights(ev.nc, (7, 3))
    ones = np.ones((1, ev.nc))
    ops, lofo, tabs, feats, aps, bt_rows, sweeps, boots = [], [], [], [], [], [], {}, {}
    y_man = ev.y[ev.man] == "defect"
    for base in POLICY_BASES:
        f = cfg.results / "oof_scores" / f"{base}.parquet"
        if not f.is_file():
            continue
        d = pd.read_parquet(f)
        if not (d["patch_id"].to_numpy() == t["patch_id"].to_numpy()).all():
            raise AssertionError(f"{f} rows do not match the cache")
        p_def = d["p_defect"].to_numpy(np.float64)
        proto = RUN_BY_NAME[base]["protocol"]
        fold = t[fold_col(proto, cfg.smoke)].to_numpy()
        for pol in POLICIES:
            name = f"{base}+{pol}"
            s = normalise(ev, p_def, pol, fold)
            P3 = np.zeros((len(s), 3))
            P3[:, 2] = s                                   # every routine below reads column 2 only
            row, thr, tab, fe = operating_point(ev, P3, name, fold)
            row.update(base=base, policy=pol)
            ops.append(row)
            tabs.append(tab)
            feats.append(fe)
            sm, _ = lofo_check(ev, P3, name, proto)
            lofo.append(dict(base=base, policy=pol, **sm))
            sweeps[name] = sweep(ev, P3, name)
            aps.append(dict(run=name, base=base, policy=pol,
                            ap_defect_pooled=average_precision_score(y_man, s[ev.man]),
                            ap_defect_fold_mean=_ap_grouped(y_man, s[ev.man], fold[ev.man]),
                            ap_defect_within_blade_mean=_ap_grouped(y_man, s[ev.man], ev.blade[ev.man])))
            boots[(base, pol)] = (policy_boot(ev, s, W), policy_boot(ev, s, ones)[0])
        log(f"policy: {base} done")
    ops, lofo, aps = pd.DataFrame(ops), pd.DataFrame(lofo), pd.DataFrame(aps)
    tabs = pd.concat(tabs, ignore_index=True)
    fe = pd.concat(feats, ignore_index=True)
    sev = severe_curve(ev, sweeps, fe)

    # invariants: monotone-within-group transforms cannot change within-group AP.
    # Per-fold z is monotone within a blade only when folds hold whole blades.
    inv = []
    for base in aps["base"].unique():
        a = aps[aps["base"] == base].set_index("policy")
        nested = ["raw", "bladez", "bladerank"] + (["foldz"] if RUN_BY_NAME[base]["protocol"] == "blade" else [])
        inv.append(dict(base=base,
                        within_blade_ap_equal=bool(np.allclose(a.loc[nested, "ap_defect_within_blade_mean"],
                                                               a.loc["raw", "ap_defect_within_blade_mean"], atol=1e-9)),
                        fold_mean_ap_equal_foldz=bool(np.isclose(a.loc["foldz", "ap_defect_fold_mean"], a.loc["raw", "ap_defect_fold_mean"], atol=1e-9))))
    inv = pd.DataFrame(inv)
    if not (inv["within_blade_ap_equal"].all() and inv["fold_mean_ap_equal_foldz"].all()):
        raise AssertionError(f"normalisation changed a within-group ranking:\n{inv}")

    # bootstrap: policy vs global, paired, threshold re-chosen per replicate
    for (base, pol), (b, pt) in boots.items():
        if pol == "raw":
            continue
        braw, praw = boots[(base, "raw")]
        ratio = b[:, 1] / np.maximum(braw[:, 1], 0.5)
        bt_rows.append(dict(base=base, policy=pol, median_raw=praw[1], median_policy=pt[1],
                            ratio=pt[1] / max(praw[1], 0.5), ratio_ci_lo=ci(ratio)[0], ratio_ci_hi=ci(ratio)[1],
                            median_diff=pt[1] - praw[1], median_diff_ci_lo=ci(b[:, 1] - braw[:, 1])[0],
                            median_diff_ci_hi=ci(b[:, 1] - braw[:, 1])[1],
                            total_raw=praw[2], total_policy=pt[2],
                            total_ratio_ci_lo=ci(b[:, 2] / np.maximum(braw[:, 2], 1))[0],
                            total_ratio_ci_hi=ci(b[:, 2] / np.maximum(braw[:, 2], 1))[1],
                            p_policy_lower=float(np.mean(b[:, 1] < braw[:, 1]))))
    bdiff = pd.DataFrame(bt_rows)

    ops.to_csv(out / "policy_operating_points.csv", index=False)
    lofo.to_csv(out / "policy_lofo.csv", index=False)
    aps.to_csv(out / "policy_ap.csv", index=False)
    bdiff.to_csv(out / "policy_bootstrap.csv", index=False)
    tabs.to_csv(out / "policy_flagged_per_blade.csv", index=False)
    sev.to_csv(out / "policy_severe_curve.csv", index=False)
    fe[["run", "feature_id", "blade_no", "bucket", "score_any", "rank", "detected"]].to_csv(
        out / "policy_defect_level_recall.csv", index=False)
    inv.to_csv(out / "policy_invariants.csv", index=False)

    fg = out / "figures"
    fig_policy_operating(sweeps, ops, fg / "fig_policy_operating_curves.png", "all")
    fig_policy_operating(sweeps, ops, fg / "fig_policy_severe_curves.png", "severe")
    fig_policy_per_blade(tabs, ops, "hoglbp_unmasked__blade", fg / "fig_policy_per_blade_unmasked.png")
    fig_policy_boot(bdiff, fg / "fig_policy_workload_ratio.png")

    # which features change status at the operating point (policy vs raw)
    det = fe.pivot_table(index=["feature_id", "bucket"], columns="run", values="detected").reset_index()
    flips = []
    for base in POLICY_BASES:
        for pol in ("foldz", "bladez", "bladerank"):
            a, b = f"{base}+raw", f"{base}+{pol}"
            if a in det and b in det:
                for _, r in det.iterrows():
                    if r[a] != r[b]:
                        flips.append(dict(base=base, policy=pol, feature_id=r["feature_id"], bucket=r["bucket"],
                                          found_raw=bool(r[a]), found_policy=bool(r[b])))
    flips = pd.DataFrame(flips)
    flips.to_csv(out / "policy_feature_flips.csv", index=False)

    cols = ["base", "policy", "threshold", "defect_features_found", "strict_features_found", "severe_found",
            "flagged_per_blade_median", "flagged_per_blade_max", "flagged_total", "clean_far", "tile_recall_defect"]
    s11 = sev[sev["k"] == sev["k"].max()][["run", "flagged_per_blade_median", "kth_feature"]]
    L = ["# Alert policy: per-blade score normalisation (Method 1 OOF scores, no refits)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `blade30_method1.py --stage policy`.", "",
         "Policies (all use only unlabelled scores of the group's labelled + partial tiles):", ""]
    L += [f"- `{k}`: {v}" for k, v in POLICIES.items()]
    L += ["", "Every transform is strictly increasing within its group, so within-blade AP (and fold-mean AP "
          f"for per-fold z) is unchanged by construction; checked: {json.dumps(inv.to_dict('records'))}.", "",
          f"## Operating points ({RECALL_TARGET:.0%} defect-level recall)", "", _md(ops, cols), "",
          "## Leave-one-fold-out threshold check", "", _md(lofo), "",
          "## Workload vs the global threshold (paired cluster bootstrap over blades, B = "
          f"{N_BOOT}, threshold re-chosen in every replicate)", "", _md(bdiff), "",
          "## AP of the defect score under each policy", "", _md(aps), "",
          "## Cost of finding all 11 severe features", "", _md(s11), "",
          "## Defect features whose status changes at the operating point", "", _md(flips), ""]
    (out / "per_blade_normalisation.md").write_text("\n".join(L), encoding="utf-8")
    log(f"policy study written to {out}")


def stage_repro(cfg):
    """Refit fold 0 of the main run and compare with the saved model; re-extract
    three frames and compare features with the cache, bit for bit."""
    t, _ = cached_tiles(cfg)
    run = RUN_BY_NAME["hoglbp_unmasked__blade"]
    sel = pd.read_csv(cfg.results / "selected_C.csv")
    k = int(sorted(np.unique(t[fold_col("blade", cfg.smoke)]))[0])
    C = float(sel[(sel["run"] == run["name"]) & (sel["outer"] == k)]["C"].iloc[0])
    o = outer_task(str(cfg.cache), run, k, C, cfg.smoke)
    saved = np.load(cfg.results / "models" / f"{run['name']}__fold{k}.npz")
    same_model = bool(np.array_equal(o["coef"], saved["coef"]) and np.array_equal(o["intercept"], saved["intercept"]))
    oof = pd.read_parquet(cfg.results / "oof_scores" / f"{run['name']}.parquet")
    same_scores = bool(np.array_equal(oof["p_defect"].to_numpy()[o["rows"]], o["probs"][:, 2]))
    jobs = frame_jobs(t)
    picks = [jobs[0], jobs[len(jobs) // 2], jobs[-1]]
    same_feat = True
    for j in picks:
        rows, res = extract_frame(j)
        for v in VARIANTS:
            X = np.load(cfg.cache / f"X_{v}.npy", mmap_mode="r")
            same_feat &= bool(np.array_equal(X[rows], res["X_" + v]))
    out = dict(refit_fold=k, C=C, model_identical=same_model, oof_scores_identical=same_scores,
               features_identical_on_frames=[j["image_id"] for j in picks], features_identical=same_feat)
    (cfg.results / "repro_check.json").write_text(json.dumps(out, indent=1))
    log(f"repro: {out}")
    if not (same_model and same_scores and same_feat):
        raise AssertionError("reproducibility check failed")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["features", "fit", "evaluate", "repro", "policy", "all"], required=True)
    ap.add_argument("--blade", type=int, default=None, help="smoke mode: one blade, within-blade folds")
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--n-jobs", type=int, default=10, help="feature extraction workers (~1.7 GB each)")
    ap.add_argument("--n-jobs-fit", type=int, default=12, help="model-fitting workers")
    ap.add_argument("--runs", nargs="*", default=None, help="subset of run names for --stage fit")
    ap.add_argument("--force", action="store_true", help="re-extract even if the cache is valid")
    ap.add_argument("--verbose", type=int, default=5, help="joblib progress verbosity for fits")
    cfg = ap.parse_args(argv)
    cfg.smoke = cfg.blade is not None
    if cfg.smoke:
        cfg.cache = cfg.cache / f"smoke_blade_{cfg.blade}"
        cfg.results = cfg.results / f"smoke_blade_{cfg.blade}"
    cfg.results.mkdir(parents=True, exist_ok=True)
    log(f"stage {cfg.stage}; cache {cfg.cache}; results {cfg.results}"
        f"{'; SMOKE (within-blade folds)' if cfg.smoke else ''}")
    if cfg.stage in ("features", "all"):
        stage_features(cfg)
    if cfg.stage in ("fit", "all"):
        stage_fit(cfg)
    if cfg.stage in ("evaluate", "all"):
        stage_evaluate(cfg)
    if cfg.stage in ("policy", "all"):
        stage_policy(cfg)
    if cfg.stage == "repro":
        stage_repro(cfg)


if __name__ == "__main__":
    main()
