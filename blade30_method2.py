"""
blade30_method2.py - Method 2 of the CIVE 7150 project: transfer learning with an
ImageNet-pretrained ResNet-18 (Lecture 18) on the same 615,958 tiles, folds and
training samples as Method 1, evaluated with Method 1's own code.

Reads (never writes):
    Method 1 cache: tiles.parquet + features_meta.json    (blade30_method1.cached_tiles)
    Blade30_Dataset/Blade_N/<frame>.jpg                   (pixels: one decode per frame per pass)
    Blade30_Results/method1/oof_scores/*.parquet          (comparison and combination)
    <cache>/weights/resnet18-f37072fd.pth                 (torchvision IMAGENET1K_V1, local copy)

Writes:
    <cache>/   emb_resnet18.npy (float16, N x 512), models/*.pt, shards/*.npz   (outside OneDrive)
    Blade30_Results/method2/   OOF scores, logs, metrics, comparison, figures, report

Runs:
    cnn_frozen__{blade,feature}   frozen backbone (eval mode): 512-d global-average-pool embedding per
                                  tile, then Method 1's head unchanged (standardised multinomial LR, C by
                                  inner CV on defect AP, same training sample, same prior correction)
    cnn_ft__{blade,feature}       all layers fine-tuned. Early stopping on an inner fold of the training
                                  folds (fold k+1), refit on all four training folds for the chosen number
                                  of epochs, held-out fold scored once
    combo_<v>_{mean,rank}__blade  equal-weight average of cnn_<v>__blade and hoglbp_unmasked__blade
                                  (probabilities; pooled percentile ranks of p_defect). Nothing tuned.

Pixels: tiles are cut at native resolution (224 px, no resize) from the decoded frame; RGB / 255,
ImageNet mean/std. Training tiles of a fold are cut once into RAM (uint8); augmentation is one of the 8
flip / 90-degree-rotation transforms, on the GPU. No colour jitter, no crops.

Stages: weights, embed, frozen, finetune, repro, evaluate, all (= embed frozen finetune evaluate)
    --blade N  smoke mode as in Method 1 (one blade, within-blade folds on fold_feature). Mechanics only.

Usage (NU_CIVE7150_gpu env):
    python blade30_method2.py --stage weights
    python blade30_method2.py --stage all --blade 2 --epochs 2     # end-to-end test
    python blade30_method2.py --stage embed frozen evaluate          # cnn_frozen
    python blade30_method2.py --stage finetune repro evaluate        # cnn_ft
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_CORETYPE", "Sandybridge")     # see Method 1 / memory
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")    # deterministic cuBLAS

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import functools  # noqa: E402
from collections import deque  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import blade30_method1 as bm1  # noqa: E402  (tiles, sampling, prior correction, evaluation)
import blade30_tiler as bt  # noqa: E402  (plot style)

log = bm1.log
sha256 = bm1.sha256

# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------

PROJECT, DATA = bm1.PROJECT, bm1.DATA
RESULTS = PROJECT / "Blade30_Results" / "method2"
M1_RESULTS = bm1.RESULTS
CACHE = Path(r"D:\Danny A\CIVE7150_temp\Blade30_cache\method2")
M1_CACHE = bm1.CACHE
WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"   # torchvision IMAGENET1K_V1
WEIGHTS_FILE = "resnet18-f37072fd.pth"

SEED = bm1.SEED
CLASSES = bm1.CLASSES
P = bm1.P                                  # 224 px tile, used at native resolution
EMB_DIM = 512
EMB_VERSION = "1"
MEAN = (0.485, 0.456, 0.406)               # ImageNet normalisation of the pretrained weights
STD = (0.229, 0.224, 0.225)
BATCH = 128
EVAL_BATCH = 512
E_MAX = 15                                 # schedule length (epochs) and early-stopping cap
PATIENCE = 3
WARMUP = 1.0                               # epochs of linear warm-up (from 10 % of the base rate)
LR_BACKBONE = 1e-4
LR_HEAD = 1e-3
WD = 1e-4                                  # AdamW weight decay on conv / linear weights only
PROTO_ID = bm1.PROTO_ID
M2_RUNS = ["cnn_frozen__blade", "cnn_frozen__feature", "cnn_ft__blade", "cnn_ft__feature"]
M1_REFS = ["hoglbp_unmasked__blade", "hoglbp_unmasked__feature", "rgb__blade"]
REF = {"blade": "hoglbp_unmasked__blade", "feature": "hoglbp_unmasked__feature"}
BUDGETS = (50, 100, 285, 500, 1000)        # flagged tiles per blade (median) for matched-workload recall
LABEL = {"cnn_ft": "ResNet-18 fine-tuned", "cnn_frozen": "ResNet-18 frozen + LR",
         "hoglbp_unmasked": "HOG+LBP unmasked LR", "rgb": "RGB stats LR",
         "combo_ft_mean": "HOG+LBP + fine-tuned CNN, mean prob.", "combo_ft_rank": "HOG+LBP + fine-tuned CNN, mean rank",
         "combo_frozen_mean": "HOG+LBP + frozen CNN, mean prob.", "combo_frozen_rank": "HOG+LBP + frozen CNN, mean rank"}
SERIES = {"cnn_ft": "#eb6834", "cnn_frozen": "#eda100", "hoglbp_unmasked": "#2a78d6", "rgb": "#1baf7a",
          "combo_ft_mean": "#7d4fb0", "combo_ft_rank": "#7d4fb0", "combo_frozen_mean": "#b07d4f",
          "combo_frozen_rank": "#b07d4f"}


def family(name):
    return name.split("__")[0]


def protocol_of(name):
    return name.split("__")[1]


# --------------------------------------------------------------------------
# Tiles and pixels
# --------------------------------------------------------------------------

def m1_ns(cfg):
    c = M1_CACHE / f"smoke_blade_{cfg.blade}" if cfg.smoke else M1_CACHE
    return SimpleNamespace(cache=c, blade=cfg.blade)


def tiles(cfg):
    """Method 1's rows, in Method 1's order (frozen-manifest sha256 and cache key checked)."""
    return bm1.cached_tiles(m1_ns(cfg))


def table(t):
    """The arrays Method 1's train_rows / log_rates read."""
    return dict(scope=t["scope"].to_numpy(), y=t["task_class"].to_numpy(object),
                bucket=t["bucket"].to_numpy(object),
                folds={c: t[c].to_numpy(np.int64) for c in ("fold_blade", "fold_feature")})


def _decode(path):
    with Image.open(path) as im:
        im.load()
        return np.array(im.convert("RGB"))            # same pixels as Method 1 (no EXIF rotation); writable


def frame_groups(t, rows):
    rows = np.asarray(rows, np.int64)
    paths = t["image_path"].to_numpy()[rows]
    codes, uniq = pd.factorize(paths, sort=True)
    order = np.argsort(codes, kind="stable")
    cuts = np.flatnonzero(np.diff(codes[order])) + 1
    x0, y0 = t["x0"].to_numpy(np.int64), t["y0"].to_numpy(np.int64)
    out = []
    for seg in np.split(order, cuts):
        r = rows[seg]
        out.append((uniq[codes[seg[0]]], r, x0[r], y0[r]))
    return out


def iter_frames(cfg, t, rows):
    """Yield (rows, x0, y0, rgb) one frame at a time; JPEGs decoded ahead in threads
    (PIL releases the GIL), each frame once."""
    groups = frame_groups(t, rows)
    it = iter(groups)
    with ThreadPoolExecutor(cfg.threads) as ex:
        q = deque()
        for g in it:
            q.append((g, ex.submit(_decode, DATA / g[0])))
            if len(q) >= cfg.threads + 2:
                break
        while q:
            g, f = q.popleft()
            nxt = next(it, None)
            if nxt is not None:
                q.append((nxt, ex.submit(_decode, DATA / nxt[0])))
            img = f.result()
            H, W = img.shape[:2]
            path, r, x0, y0 = g
            if (x0 < 0).any() or (y0 < 0).any() or (x0 + P > W).any() or (y0 + P > H).any():
                raise AssertionError(f"tile outside frame {path} ({W} x {H})")
            yield r, x0, y0, img


def cut_tiles(cfg, t, rows):
    """uint8 (n, P, P, 3) pixels of sorted `rows`, cut at native resolution."""
    rows = np.asarray(rows, np.int64)
    if not (np.diff(rows) > 0).all():
        raise AssertionError("rows must be sorted and unique")
    X = np.empty((len(rows), P, P, 3), np.uint8)
    for r, x0, y0, img in iter_frames(cfg, t, rows):
        for a, xx, yy in zip(np.searchsorted(rows, r), x0, y0):
            X[a] = img[yy:yy + P, xx:xx + P]
    return X


# --------------------------------------------------------------------------
# Torch helpers (imported lazily: LR workers never load torch)
# --------------------------------------------------------------------------

def setup_torch(cfg):
    import torch
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(cfg.torch_threads)
    want = cfg.device
    if want == "auto":
        want = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.dev = torch.device(want)
    cfg.amp = cfg.dev.type == "cuda"
    cfg.gpu = torch.cuda.get_device_name(0) if cfg.dev.type == "cuda" else platform.processor()
    cfg.mean_t = torch.tensor(MEAN, device=cfg.dev).view(1, 3, 1, 1)
    cfg.std_t = torch.tensor(STD, device=cfg.dev).view(1, 3, 1, 1)
    log(f"torch {torch.__version__} on {cfg.dev} ({cfg.gpu}); amp={cfg.amp}")
    return torch


def weights_path(cfg):
    return cfg.cache_root / "weights" / WEIGHTS_FILE


def stage_weights(cfg):
    import torch
    dst = weights_path(cfg)
    if dst.is_file() and sha256(dst).startswith(WEIGHTS_FILE.split("-")[1][:8]):
        log(f"weights present and verified: {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    log(f"downloading {WEIGHTS_URL} -> {dst}")
    torch.hub.download_url_to_file(WEIGHTS_URL, str(dst), hash_prefix="f37072fd", progress=False)
    log(f"weights sha256 {sha256(dst)}")


def _meanpool():
    import torch.nn as nn

    class MeanPool(nn.Module):
        """Global average pool as a plain mean: same values as AdaptiveAvgPool2d(1), but its
        CUDA backward is deterministic."""

        def forward(self, x):
            return x.mean((2, 3), keepdim=True)

    return MeanPool()


def seed_of(*key):
    return int(np.random.default_rng([SEED, *key]).integers(2 ** 31 - 1))


def new_model(cfg, n_out, seed=0):
    """ImageNet ResNet-18 from the local weights file; fc -> Linear(512, n_out) (seeded) or
    Identity (embedding)."""
    import torch
    import torch.nn as nn
    import torchvision
    wp = weights_path(cfg)
    if not wp.is_file():
        raise FileNotFoundError(f"no weights at {wp}; run --stage weights")
    m = torchvision.models.resnet18(weights=None)
    m.load_state_dict(torch.load(wp, map_location="cpu", weights_only=True))
    m.avgpool = _meanpool()
    if n_out:
        torch.manual_seed(seed)
        m.fc = nn.Linear(EMB_DIM, n_out)
    else:
        m.fc = nn.Identity()
    return m.to(cfg.dev)            # NCHW: channels_last trains ~7x slower on this torch/cuDNN build


def _norm(cfg, x_u8):
    """(n, 3, P, P) uint8 on device -> normalised float, contiguous NCHW."""
    import torch
    x = x_u8.float().div_(255.0)
    x = (x - cfg.mean_t) / cfg.std_t
    return x.contiguous()


def _autocast(cfg):
    import torch
    return torch.autocast(device_type=cfg.dev.type, dtype=torch.float16, enabled=cfg.amp)


def score_rows(cfg, model, t, rows, out_dim):
    """Model outputs for every tile in `rows` (sorted), streaming frames from JPEG: each
    frame is decoded once, sent to the device whole, and its tiles are cut there."""
    import torch
    rows = np.asarray(rows, np.int64)
    out = np.empty((len(rows), out_dim), np.float32)
    ar = torch.arange(P, device=cfg.dev)
    model.eval()
    done = 0
    t0 = time.perf_counter()
    with torch.inference_mode(), _autocast(cfg):
        for r, x0, y0, img in iter_frames(cfg, t, rows):
            f = torch.from_numpy(img).to(cfg.dev, non_blocking=False)     # (H, W, 3) uint8
            pos = np.searchsorted(rows, r)
            xs, ys = torch.from_numpy(x0).to(cfg.dev), torch.from_numpy(y0).to(cfg.dev)
            for i in range(0, len(r), EVAL_BATCH):
                iy = ys[i:i + EVAL_BATCH, None] + ar
                ix = xs[i:i + EVAL_BATCH, None] + ar
                xb = f[iy[:, :, None], ix[:, None, :]].permute(0, 3, 1, 2)
                out[pos[i:i + EVAL_BATCH]] = model(_norm(cfg, xb)).float().cpu().numpy()
            done += len(r)
            if cfg.verbose and done // 50_000 != (done - len(r)) // 50_000:
                log(f"  scored {done:,}/{len(rows):,} tiles ({done / (time.perf_counter() - t0):.0f}/s)")
    return out


def predict_ram(cfg, model, X, idx):
    """Raw logits for in-RAM tiles X[idx] (no augmentation)."""
    import torch
    model.eval()
    out = np.empty((len(idx), 3), np.float32)
    with torch.inference_mode(), _autocast(cfg):
        for i in range(0, len(idx), EVAL_BATCH):
            xb = torch.from_numpy(X[idx[i:i + EVAL_BATCH]]).to(cfg.dev).permute(0, 3, 1, 2)
            out[i:i + EVAL_BATCH] = model(_norm(cfg, xb)).float().cpu().numpy()
    return out


def prior_softmax(logits, lr):
    """Method 1's prior correction: subtract each class's log sampling rate from its logit,
    so probabilities reflect the training folds' true prevalence."""
    z = logits.astype(np.float64) - lr
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True)).astype(np.float32)


# --------------------------------------------------------------------------
# Stage: frozen embeddings
# --------------------------------------------------------------------------

def emb_key(t):
    import hashlib
    return dict(version=EMB_VERSION, weights=WEIGHTS_FILE, n=int(len(t)), pool="mean", amp="fp16 autocast (cuda)",
                patch_ids_sha=hashlib.sha256("\n".join(t["patch_id"]).encode()).hexdigest())


def stage_embed(cfg):
    t, _ = tiles(cfg)
    out, meta_p = cfg.cache / "emb_resnet18.npy", cfg.cache / "emb_meta.json"
    key = emb_key(t)
    if out.is_file() and meta_p.is_file() and not cfg.force:
        if json.loads(meta_p.read_text())["key"] == key:
            log(f"embeddings valid at {out}; skipping (--force to redo)")
            return
    torch = setup_torch(cfg)
    cfg.cache.mkdir(parents=True, exist_ok=True)
    model = new_model(cfg, 0).eval()
    log(f"embedding {len(t):,} tiles with the frozen ResNet-18 -> {out}")
    t0 = time.perf_counter()
    E = score_rows(cfg, model, t, np.arange(len(t)), EMB_DIM)
    secs = time.perf_counter() - t0
    if not np.isfinite(E).all():
        raise AssertionError("non-finite embedding")
    np.save(out, E.astype(np.float16))
    meta_p.write_text(json.dumps(dict(key=key, seconds=round(secs, 1), device=cfg.gpu, torch=torch.__version__,
                                      created=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
    log(f"embeddings done in {secs / 60:.1f} min ({len(t) / secs:.0f} tiles/s)")


# --------------------------------------------------------------------------
# Stage: Method 1's LR head on the frozen embeddings
# --------------------------------------------------------------------------

_G2 = {}


def _data2(m1cache, emb):
    """Per-process view: Method 1's tile table + the memmapped embeddings as feature set
    'cnn_frozen' (bm1.design reads G['X'][fs]; its LBP sqrt touches columns >= 1,764 only,
    which a 512-column array does not have)."""
    key = (str(m1cache), str(emb))
    if _G2.get("key") != key:
        t = pd.read_parquet(Path(m1cache) / "tiles.parquet",
                            columns=["scope", "task_class", "bucket", "fold_blade", "fold_feature"])
        X = np.load(emb, mmap_mode="r")
        if X.shape != (len(t), EMB_DIM):
            raise AssertionError("embeddings do not match the tile table")
        _G2.clear()
        _G2.update(key=key, scope=t["scope"].to_numpy(), y=t["task_class"].to_numpy(object),
                   bucket=t["bucket"].to_numpy(object),
                   folds={c: t[c].to_numpy(np.int64) for c in ("fold_blade", "fold_feature")},
                   X={"cnn_frozen": X})
    return _G2


def _one_blas_thread(fn):
    """Run an LR fit with one BLAS thread wherever it is called. joblib workers already have one
    (they inherit Method 1's OPENBLAS_NUM_THREADS=1), but this module imports numpy before Method 1
    sets that, so a fit in this process (repro, --n-jobs-fit 1) would otherwise use every core and
    differ in the last bits (fold 0: p_defect up to 1.4e-3 apart)."""
    @functools.wraps(fn)
    def wrap(*a, **kw):
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1, user_api="blas"):
            return fn(*a, **kw)
    return wrap


@_one_blas_thread
def frozen_inner(m1cache, emb, spec, k, j, smoke):
    """bm1.inner_task on the embeddings: C grid (warm-started) on the outer training sample
    minus fold j; defect AP on every manifest tile of fold j."""
    from sklearn.metrics import average_precision_score
    G = _data2(m1cache, emb)
    fold = G["folds"][bm1.fold_col(spec["protocol"], smoke)]
    rows, pool = bm1.train_rows(G, fold, k, bm1.BG_RATIO, (PROTO_ID[spec["protocol"]], k, bm1.BG_RATIO))
    tr = rows[fold[rows] != j]
    lr = bm1.log_rates(G, tr, pool & (fold != j), None)
    va = np.flatnonzero((G["scope"] == "manifest") & (fold == j))
    yva = G["y"][va] == "defect"
    Xtr, ytr = bm1.design(G, spec["fs"], tr), G["y"][tr].astype(str)
    model = bm1.make_model(spec["fs"], bm1.C_GRID[0], None, warm=True)
    out = []
    for C in bm1.C_GRID:
        t0 = time.perf_counter()
        model.set_params(logisticregression__C=C)
        n_iter, conv = bm1._fit(model, Xtr, ytr)
        secs = time.perf_counter() - t0
        p = bm1.predict(model, G, spec["fs"], va, lr)[:, 2]
        out.append(dict(run=spec["name"], outer=k, inner=j, C=C,
                        ap_defect=average_precision_score(yva, p) if yva.any() else np.nan,
                        n_iter=n_iter, converged=conv, fit_seconds=round(secs, 2), n_train=len(tr), n_val=len(va)))
    return out


@_one_blas_thread
def frozen_outer(m1cache, emb, spec, k, C, smoke):
    G = _data2(m1cache, emb)
    fold = G["folds"][bm1.fold_col(spec["protocol"], smoke)]
    rows, pool = bm1.train_rows(G, fold, k, bm1.BG_RATIO, (PROTO_ID[spec["protocol"]], k, bm1.BG_RATIO))
    lr = bm1.log_rates(G, rows, pool, None)
    model = bm1.make_model(spec["fs"], C)
    t0 = time.perf_counter()
    n_iter, conv = bm1._fit(model, bm1.design(G, spec["fs"], rows), G["y"][rows].astype(str))
    secs = time.perf_counter() - t0
    te = np.flatnonzero(fold == k)
    probs = bm1.predict(model, G, spec["fs"], te, lr)
    est, sc = model[-1], model[-2]
    yb = G["y"][rows]
    return dict(run=spec["name"], fold=k, C=C, rows=te, probs=probs, classes=list(est.classes_), coef=est.coef_,
                intercept=est.intercept_, mean=sc.mean_, scale=sc.scale_, log_rates=lr, n_iter=n_iter,
                converged=conv, fit_seconds=round(secs, 2), n_train=len(rows),
                n_defect=int((yb == "defect").sum()), n_contamination=int((yb == "contamination").sum()),
                n_clean=int((yb == "clean").sum()))


def write_oof(cfg, t, name, probs, fold):
    if not np.isfinite(probs).all():
        raise AssertionError(f"{name}: {(~np.isfinite(probs).all(1)).sum()} tiles unscored")
    (cfg.results / "oof_scores").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row": np.arange(len(t), dtype=np.int32), "patch_id": t["patch_id"], "scope": t["scope"],
                  "fold": fold.astype(np.int8), "p_clean": probs[:, 0], "p_contamination": probs[:, 1],
                  "p_defect": probs[:, 2]}).to_parquet(cfg.results / "oof_scores" / f"{name}.parquet",
                                                       index=False, compression="zstd")


def _merge_csv(path, df, key="run"):
    if path.is_file() and len(df):
        prev = pd.read_csv(path)
        df = pd.concat([prev[~prev[key].isin(df[key].unique())], df], ignore_index=True)
    if len(df):
        df.to_csv(path, index=False)


def stage_frozen(cfg):
    from joblib import Parallel, delayed
    t, _ = tiles(cfg)
    emb = cfg.cache / "emb_resnet18.npy"
    meta = json.loads((cfg.cache / "emb_meta.json").read_text())
    if meta["key"] != emb_key(t):
        raise RuntimeError("stale embeddings; rerun --stage embed")
    m1c = str(m1_ns(cfg).cache)
    specs = [dict(name=f"cnn_frozen__{p}", fs="cnn_frozen", protocol=p) for p in cfg.protocols]
    folds_of = {p: sorted(np.unique(t.loc[t["scope"] == "manifest", bm1.fold_col(p, cfg.smoke)])) for p in PROTO_ID}
    tasks = [(s, k, j) for s in specs for k in folds_of[s["protocol"]] for j in folds_of[s["protocol"]] if j != k]
    log(f"frozen head inner CV: {len(tasks)} tasks x {len(bm1.C_GRID)} C, {cfg.n_jobs_fit} workers")
    t0 = time.perf_counter()
    inner = Parallel(n_jobs=cfg.n_jobs_fit, batch_size=1)(
        delayed(frozen_inner)(m1c, str(emb), s, k, j, cfg.smoke) for s, k, j in tasks)
    inner = pd.DataFrame([r for part in inner for r in part])
    log(f"inner CV done in {(time.perf_counter() - t0) / 60:.1f} min")
    mean_ap = inner.groupby(["run", "outer", "C"])["ap_defect"].mean().reset_index()
    sel = {}
    for (run, k), g in mean_ap.groupby(["run", "outer"]):
        g = g.dropna(subset=["ap_defect"])
        sel[(run, k)] = float(g.loc[g["ap_defect"].idxmax(), "C"]) if len(g) else float(np.median(bm1.C_GRID))
    otasks = [(s, k, sel[(s["name"], k)]) for s in specs for k in folds_of[s["protocol"]]]
    outs = Parallel(n_jobs=cfg.n_jobs_fit, batch_size=1)(
        delayed(frozen_outer)(m1c, str(emb), s, k, C, cfg.smoke) for s, k, C in otasks)
    res = cfg.results
    (res / "models").mkdir(parents=True, exist_ok=True)
    fit_log = []
    for s in specs:
        probs = np.full((len(t), 3), np.nan, np.float32)
        for o in [o for o in outs if o["run"] == s["name"]]:
            if np.isfinite(probs[o["rows"]]).any():
                raise AssertionError("tile scored twice")
            probs[o["rows"]] = o["probs"]
            np.savez(res / "models" / f"{s['name']}__fold{o['fold']}.npz", coef=o["coef"], intercept=o["intercept"],
                     mean=o["mean"], scale=o["scale"], log_rates=o["log_rates"], classes=np.array(o["classes"]), C=o["C"])
            fit_log.append({k: v for k, v in o.items() if k not in ("rows", "probs", "coef", "intercept", "mean",
                                                                     "scale", "log_rates", "classes")})
        write_oof(cfg, t, s["name"], probs, t[bm1.fold_col(s["protocol"], cfg.smoke)].to_numpy())
    _merge_csv(res / "inner_cv.csv", inner)
    _merge_csv(res / "selected_C.csv", pd.DataFrame([dict(run=a, outer=b, C=c) for (a, b), c in sorted(sel.items())]))
    _merge_csv(res / "fit_log.csv", pd.DataFrame(fit_log))
    log(f"cnn_frozen OOF scores written for {[s['name'] for s in specs]}")


# --------------------------------------------------------------------------
# Stage: fine-tuning
# --------------------------------------------------------------------------

def lr_mult(frac, total):
    """Linear warm-up over WARMUP epochs (from 10 %), then cosine to 0 at `total` epochs."""
    if frac < WARMUP:
        return 0.1 + 0.9 * frac / WARMUP
    return 0.5 * (1.0 + math.cos(math.pi * min((frac - WARMUP) / max(total - WARMUP, 1e-9), 1.0)))


def make_opt(model):
    import torch
    groups = {"bb_w": [], "bb_n": [], "fc_w": [], "fc_n": []}
    for n, p in model.named_parameters():
        groups[("fc_" if n.startswith("fc.") else "bb_") + ("w" if p.ndim > 1 else "n")].append(p)
    pg = [dict(params=groups["bb_w"], lr=LR_BACKBONE, base_lr=LR_BACKBONE, weight_decay=WD),
          dict(params=groups["bb_n"], lr=LR_BACKBONE, base_lr=LR_BACKBONE, weight_decay=0.0),
          dict(params=groups["fc_w"], lr=LR_HEAD, base_lr=LR_HEAD, weight_decay=WD),
          dict(params=groups["fc_n"], lr=LR_HEAD, base_lr=LR_HEAD, weight_decay=0.0)]
    return torch.optim.AdamW(pg, betas=(0.9, 0.999), eps=1e-8)


def _augment(cfg, xb, yb, codes):
    """One of the 8 dihedral transforms per tile (code // 4: horizontal flip; code % 4: number of
    90-degree rotations). Tiles are regrouped by code, labels follow; batch order is immaterial."""
    import torch
    px, py = [], []
    for c in range(8):
        sel = np.flatnonzero(codes == c)
        if not len(sel):
            continue
        s = torch.from_numpy(sel).to(cfg.dev)
        v = xb.index_select(0, s)
        if c >= 4:
            v = v.flip(-1)
        if c % 4:
            v = torch.rot90(v, c % 4, dims=(-2, -1))
        px.append(v)
        py.append(yb.index_select(0, s))
    return torch.cat(px), torch.cat(py)


def train_epochs(cfg, model, X, y, idx, n_epochs, key, val=None):
    """Train for up to n_epochs over tiles X[idx]; with `val`, stop after PATIENCE epochs
    without a better inner-validation score. Returns (history, best_epoch)."""
    import torch
    import torch.nn.functional as F
    opt = make_opt(model)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    spe = len(idx) // BATCH
    hist, best_crit, best_ep = [], -np.inf, 0
    yt = torch.from_numpy(y.astype(np.int64))
    for ep in range(1, n_epochs + 1):
        model.train()
        rng = np.random.default_rng([SEED, *key, ep])
        perm = rng.permutation(idx)[: spe * BATCH].reshape(spe, BATCH)
        codes = rng.integers(0, 8, size=perm.shape)
        t0 = time.perf_counter()
        loss_sum = torch.zeros((), device=cfg.dev)
        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(np.take, X, perm[0], 0)
            for b in range(spe):
                xb_np = fut.result()
                if b + 1 < spe:
                    fut = ex.submit(np.take, X, perm[b + 1], 0)
                m = lr_mult(ep - 1 + b / spe, cfg.e_max)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * m
                xb = torch.from_numpy(xb_np).to(cfg.dev).permute(0, 3, 1, 2)
                yb = yt[perm[b]].to(cfg.dev)
                xb, yb = _augment(cfg, xb, yb, codes[b])
                with _autocast(cfg):
                    out = model(_norm(cfg, xb))
                loss = F.cross_entropy(out.float(), yb)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                loss_sum += loss.detach()
        rec = dict(epoch=ep, train_loss=float(loss_sum) / spe, lr_mult_end=m,
                   train_seconds=round(time.perf_counter() - t0, 1), n_train=len(idx))
        if val is not None:
            t1 = time.perf_counter()
            ap, vloss = val(model)
            rec.update(val_ap=ap, val_loss=vloss, val_seconds=round(time.perf_counter() - t1, 1))
            crit = ap if np.isfinite(ap) else -vloss
            if crit > best_crit + 1e-12:
                best_crit, best_ep = crit, ep
            rec["best_epoch_so_far"] = best_ep
        hist.append(rec)
        if cfg.verbose:
            log(f"    epoch {ep}: loss {rec['train_loss']:.4f}"
                + (f", inner AP {rec['val_ap']:.4f}" if val is not None else "") + f" ({rec['train_seconds']} s)")
        if val is not None and ep - best_ep >= cfg.patience:
            break
    return hist, (best_ep if val is not None else n_epochs)


def finetune_fold(cfg, t, G, proto, k, folds, tag="main"):
    """One outer fold: Method 1's training sample; inner fold j = next fold for early stopping
    (background re-weighted to the fold's true prevalence); refit on all training folds for
    the best epoch count; score every held-out tile (all scopes)."""
    from sklearn.metrics import average_precision_score
    fold = G["folds"][bm1.fold_col(proto, cfg.smoke)]
    pid = PROTO_ID[proto]
    rows, pool = bm1.train_rows(G, fold, k, bm1.BG_RATIO, (pid, k, bm1.BG_RATIO))
    j = folds[(folds.index(k) + 1) % len(folds)]
    t0 = time.perf_counter()
    X = cut_tiles(cfg, t, rows)
    cut_s = time.perf_counter() - t0
    y = np.array([CLASSES.index(c) for c in G["y"][rows]], np.int64)
    va_m = fold[rows] == j
    tr_idx, va_idx = np.flatnonzero(~va_m), np.flatnonzero(va_m)
    lr_in = bm1.log_rates(G, rows[tr_idx], pool & (fold != j), None)
    bg = G["bucket"][rows] == "background"
    n_bg_pool = int(((G["scope"] == "manifest") & (fold == j) & (G["bucket"] == "background")).sum())
    w = np.ones(len(rows))
    if (va_m & bg).any():
        w[va_m & bg] = n_bg_pool / (va_m & bg).sum()
    yv, wv = y[va_idx], w[va_idx]
    log(f"  {proto} fold {k}: {len(rows):,} training tiles cut in {cut_s:.0f} s; inner fold {j}: "
        f"{len(tr_idx):,} train / {len(va_idx):,} val ({int((yv == 2).sum())} defect)")

    def val(model):
        lg = predict_ram(cfg, model, X, va_idx)
        p = prior_softmax(lg, lr_in)
        ap = average_precision_score(yv == 2, p[:, 2], sample_weight=wv) if (yv == 2).any() else np.nan
        z = lg.astype(np.float64)
        z -= z.max(1, keepdims=True)
        ll = z[np.arange(len(z)), yv] - np.log(np.exp(z).sum(1))
        return float(ap), float(-(wv * ll).sum() / wv.sum())

    model = new_model(cfg, 3, seed_of(pid, k, 0))
    hA, best_ep = train_epochs(cfg, model, X, y, tr_idx, cfg.e_max, (pid, k, 0), val=val)
    del model
    model = new_model(cfg, 3, seed_of(pid, k, 1))
    hB, _ = train_epochs(cfg, model, X, y, np.arange(len(rows)), best_ep, (pid, k, 1))
    del X
    te = np.flatnonzero(fold == k)
    t1 = time.perf_counter()
    logits = score_rows(cfg, model, t, te, 3)
    score_s = time.perf_counter() - t1
    lr = bm1.log_rates(G, rows, pool, None)
    probs = prior_softmax(logits, lr)
    hist = ([dict(phase="early_stop", **h) for h in hA] + [dict(phase="refit", **h) for h in hB])
    best_ap = max((h["val_ap"] for h in hA if np.isfinite(h["val_ap"])), default=np.nan)
    summ = dict(run=f"cnn_ft__{proto}", fold=int(k), inner_fold=int(j), best_epoch=int(best_ep),
                best_inner_ap=best_ap, epochs_run=len(hA), n_train=len(rows), n_inner_train=len(tr_idx),
                n_inner_val=len(va_idx), n_val_defect=int((yv == 2).sum()), cut_seconds=round(cut_s, 1),
                train_seconds=round(sum(h["train_seconds"] + h.get("val_seconds", 0) for h in hA + hB), 1),
                score_seconds=round(score_s, 1), n_scored=len(te), device=cfg.gpu)
    return dict(rows=te, logits=logits, probs=probs, log_rates=lr, hist=hist, summ=summ, model=model)


def shard_path(cfg, name, k, tag="main"):
    return cfg.cache / "shards" / f"{name}__fold{k}{'' if tag == 'main' else '__' + tag}.npz"


def stage_finetune(cfg):
    import torch
    t, _ = tiles(cfg)
    setup_torch(cfg)
    G = table(t)
    (cfg.cache / "shards").mkdir(parents=True, exist_ok=True)
    (cfg.cache / "models").mkdir(parents=True, exist_ok=True)
    for proto in cfg.protocols:
        name = f"cnn_ft__{proto}"
        fcol = bm1.fold_col(proto, cfg.smoke)
        folds = [int(f) for f in sorted(np.unique(t.loc[t["scope"] == "manifest", fcol]))]
        for k in folds:
            sp = shard_path(cfg, name, k)
            if sp.is_file() and not cfg.force:
                log(f"{name} fold {k}: shard present, skipping")
                continue
            log(f"{name} fold {k}: fine-tuning")
            r = finetune_fold(cfg, t, G, proto, k, folds)
            torch.save(r["model"].state_dict(), cfg.cache / "models" / f"{name}__fold{k}.pt")
            np.savez(sp, rows=r["rows"], logits=r["logits"], probs=r["probs"], log_rates=r["log_rates"],
                     best_epoch=r["summ"]["best_epoch"])
            h = pd.DataFrame(r["hist"]).assign(run=name, fold=k)
            _append_csv(cfg.results / "train_log.csv", h, keys=(name, k))
            _append_csv(cfg.results / "selected_epochs.csv", pd.DataFrame([r["summ"]]), keys=(name, k))
            log(f"{name} fold {k}: best epoch {r['summ']['best_epoch']}, inner AP {r['summ']['best_inner_ap']:.4f}, "
                f"train {r['summ']['train_seconds'] / 60:.1f} min, scored {len(r['rows']):,} tiles in "
                f"{r['summ']['score_seconds'] / 60:.1f} min")
            del r
            torch.cuda.empty_cache() if cfg.dev.type == "cuda" else None
        assemble_ft(cfg, t, name, proto, folds)


def _append_csv(path, df, keys):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        prev = pd.read_csv(path)
        prev = prev[~((prev["run"] == keys[0]) & (prev["fold"] == keys[1]))]
        df = pd.concat([prev, df], ignore_index=True)
    df.to_csv(path, index=False)


def assemble_ft(cfg, t, name, proto, folds):
    sps = [shard_path(cfg, name, k) for k in folds]
    if not all(s.is_file() for s in sps):
        log(f"{name}: {sum(s.is_file() for s in sps)} of {len(folds)} folds done; OOF file not written yet")
        return
    probs = np.full((len(t), 3), np.nan, np.float32)
    for s in sps:
        d = np.load(s)
        if np.isfinite(probs[d["rows"]]).any():
            raise AssertionError("tile scored twice")
        probs[d["rows"]] = d["probs"]
    write_oof(cfg, t, name, probs, t[bm1.fold_col(proto, cfg.smoke)].to_numpy())
    log(f"{name}: OOF scores written")


# --------------------------------------------------------------------------
# Stage: reproducibility
# --------------------------------------------------------------------------

def stage_repro(cfg):
    """Refit the first fold of cnn_ft__blade and compare with the saved shard (reused from an
    earlier run when its refit shard is on disk, unless --force); refit the first fold of
    cnn_frozen__blade (CPU, LR) and compare with the saved OOF scores."""
    import torch
    t, _ = tiles(cfg)
    setup_torch(cfg)
    G = table(t)
    proto = "blade"
    name = f"cnn_ft__{proto}"
    fcol = bm1.fold_col(proto, cfg.smoke)
    folds = [int(f) for f in sorted(np.unique(t.loc[t["scope"] == "manifest", fcol]))]
    k = folds[0]
    out = dict(device=cfg.gpu, torch=torch.__version__, cudnn=torch.backends.cudnn.version(), fold=k)
    saved = shard_path(cfg, name, k)
    rp = cfg.results / "repro_check.json"
    prev = json.loads(rp.read_text()) if rp.is_file() else {}
    if (not cfg.force and "cnn_ft" in prev and prev.get("fold") == k
            and shard_path(cfg, name, k, "repro").is_file()):
        out["cnn_ft"] = prev["cnn_ft"]          # GPU refit already done (its shard is on disk)
        log(f"repro: reusing the {name} fold {k} refit (--force to redo it)")
    elif saved.is_file():
        d = np.load(saved)
        log(f"repro: refitting {name} fold {k}")
        r = finetune_fold(cfg, t, G, proto, k, folds, tag="repro")
        np.savez(shard_path(cfg, name, k, "repro"), rows=r["rows"], logits=r["logits"], probs=r["probs"])
        a, b = d["probs"][:, 2].astype(np.float64), r["probs"][:, 2].astype(np.float64)
        from scipy.stats import spearmanr
        out["cnn_ft"] = dict(best_epoch_saved=int(d["best_epoch"]), best_epoch_refit=r["summ"]["best_epoch"],
                             logits_identical=bool(np.array_equal(d["logits"], r["logits"])),
                             p_defect_max_abs_diff=float(np.abs(a - b).max()),
                             p_defect_median_abs_diff=float(np.median(np.abs(a - b))),
                             p_defect_rel_logit_max_abs_diff=float(np.abs(bm1._logit(a) - bm1._logit(b)).max()),
                             spearman=float(spearmanr(a, b).statistic), n_tiles=len(a))
    oof = cfg.results / "oof_scores" / "cnn_frozen__blade.parquet"
    sel_p = cfg.results / "selected_C.csv"
    if oof.is_file() and sel_p.is_file():
        sel = pd.read_csv(sel_p)
        C = float(sel[(sel["run"] == "cnn_frozen__blade") & (sel["outer"] == k)]["C"].iloc[0])
        spec = dict(name="cnn_frozen__blade", fs="cnn_frozen", protocol=proto)
        o = frozen_outer(str(m1_ns(cfg).cache), str(cfg.cache / "emb_resnet18.npy"), spec, k, C, cfg.smoke)
        from scipy.stats import spearmanr
        cols = ["p_clean", "p_contamination", "p_defect"]
        a = pd.read_parquet(oof, columns=cols).to_numpy()[o["rows"]]
        d = np.abs(a.astype(np.float64) - o["probs"])
        out["cnn_frozen"] = dict(oof_identical=bool(np.array_equal(a, o["probs"])), C=C, n_iter=int(o["n_iter"]),
                                 prob_max_abs_diff=float(d.max()),
                                 p_defect_spearman=float(spearmanr(a[:, 2], o["probs"][:, 2]).statistic),
                                 n_tiles=len(a))
    rp.write_text(json.dumps(out, indent=1))
    log(f"repro: {out}")


# --------------------------------------------------------------------------
# Evaluation (Method 1's functions) and the paired comparison
# --------------------------------------------------------------------------

def load_oof(path, t):
    d = pd.read_parquet(path)
    if not (d["patch_id"].to_numpy() == t["patch_id"].to_numpy()).all():
        raise AssertionError(f"{path} rows do not match the tiles")
    return d[["p_clean", "p_contamination", "p_defect"]].to_numpy(np.float64)


def defect_only_metrics(ev, p, name):
    from sklearn.metrics import average_precision_score
    m = ev.man
    y = ev.y[m] == "defect"
    return dict(run=name, ap_defect=average_precision_score(y, p[m, 2]), prevalence_defect=y.mean(),
                ap_defect_within_blade_mean=bm1._ap_grouped(y, p[m, 2], ev.blade[m]))


def per_fold_ap(ev, p, name, fold):
    from sklearn.metrics import average_precision_score
    rows = []
    for k in np.unique(fold[ev.man]):
        m = ev.man & (fold == k)
        y = ev.y[m] == "defect"
        rows.append(dict(run=name, fold=int(k), n_tiles=int(m.sum()), n_defect=int(y.sum()),
                         ap_defect=average_precision_score(y, p[m, 2]) if y.any() else np.nan))
    return rows


def _budget_tables(ev, s):
    """Per-blade flagged counts and feature detections at every distinct feature score
    (defect-level recall only changes there)."""
    s_any = ev.fscore(s, "any")
    thr = np.sort(np.unique(s_any[np.isfinite(s_any)]))[::-1]
    per_blade = [np.sort(s[ev.evalm & (ev.blade == b)]) for b in ev.blades_eval]
    cnt = np.stack([len(v) - np.searchsorted(v, thr, "left") for v in per_blade], 0)   # (blades, thr)
    found = s_any[:, None] >= thr[None, :]                                              # (features, thr)
    return thr, cnt, found


def _blade_clusters(ev, W):
    """Cluster index of each defect feature and of each evaluated blade. In smoke mode the
    clusters are frames, so only unweighted (all-ones) point estimates are allowed and every
    feature / blade maps to cluster 0."""
    cl = {b: i for i, b in enumerate(ev.cluster_names)}
    if not ev.smoke:
        return ev.feats["blade_no"].map(cl).to_numpy(), np.array([cl[b] for b in ev.blades_eval])
    if not np.all(W == 1):
        raise ValueError("bootstrap over blades is not available in smoke mode")
    return np.zeros(ev.nf, int), np.zeros(len(ev.blades_eval), int)


def budget_recall(ev, s, W, budget):
    """Defect-level recall at a workload budget: the lowest threshold whose (blade-weighted)
    median flagged tiles per blade is <= budget, and the weighted share of features found
    there. W: (B, n_clusters) bootstrap weights over blades. Returns (B, 2): recall, threshold."""
    thr, cnt, found = _budget_tables(ev, s)
    fb, bidx = _blade_clusters(ev, W)
    out = np.full((len(W), 2), np.nan)
    for r, w in enumerate(W):
        bw, fw = w[bidx].astype(int), w[fb]
        if bw.sum() == 0 or fw.sum() == 0:
            continue
        med = np.median(np.repeat(cnt, bw, axis=0), axis=0)
        ok = np.flatnonzero(med <= budget)
        if not len(ok):
            out[r] = (0.0, np.inf)
            continue
        i = ok.max()
        out[r] = ((fw * found[:, i]).sum() / fw.sum(), thr[i])
    return out


def ap_boot(ev, s, fold, W, wb_blades):
    """Pooled, fold-mean and within-blade defect AP under cluster (blade) weights."""
    from sklearn.metrics import average_precision_score
    m = ev.man
    y, sv, c, f = ev.y[m] == "defect", s[m], ev.cluster[m], fold[m]
    pooled = bm1.APBoot(sv, y, c)
    per_f = [bm1.APBoot(sv[f == k], y[f == k], c[f == k]) for k in np.unique(f) if y[f == k].any()]
    cl = {b: i for i, b in enumerate(ev.cluster_names)}
    blades = [b for b in wb_blades]
    ap_b = np.array([average_precision_score(y[ev.blade[m] == b], sv[ev.blade[m] == b]) for b in blades])
    bi = np.zeros(len(blades), int) if ev.smoke else np.array([cl[b] for b in blades])
    res = np.full((len(W), 3), np.nan)
    with np.errstate(invalid="ignore"):
        for r, w in enumerate(W):
            fm = [a(w) for a in per_f]
            res[r] = (pooled(w), np.nanmean(fm) if np.isfinite(fm).any() else np.nan,
                      (w[bi] * ap_b).sum() / w[bi].sum() if w[bi].sum() > 0 else np.nan)
    return res


def compare_pair(ev, t, P, a, b, smoke, W):
    """Paired differences a - b by tile, cluster bootstrap over blades (same W for both),
    thresholds re-chosen in every replicate."""
    proto = protocol_of(b)
    fold = t[bm1.fold_col(proto, smoke)].to_numpy()
    sa, sb = P[a][:, 2], P[b][:, 2]
    one = np.ones((1, ev.nc))
    rows = []

    def add(metric, va, vb, ba=None, bb=None, ratio=False):
        r = dict(model=a, reference=b, metric=metric, model_value=va, reference_value=vb, diff=va - vb)
        if ba is not None and not smoke:
            d = ba - bb
            r.update(diff_ci_lo=bm1.ci(d)[0], diff_ci_hi=bm1.ci(d)[1],
                     p_model_lower=float(np.mean(d[np.isfinite(d)] < 0)) if np.isfinite(d).any() else np.nan)
            if ratio:
                q = ba / np.maximum(bb, 0.5)
                r.update(ratio=va / max(vb, 0.5), ratio_ci_lo=bm1.ci(q)[0], ratio_ci_hi=bm1.ci(q)[1])
        rows.append(r)

    if not smoke:
        pa_, pb_ = bm1.policy_boot(ev, sa, W), bm1.policy_boot(ev, sb, W)
        qa, qb = bm1.policy_boot(ev, sa, one)[0], bm1.policy_boot(ev, sb, one)[0]
        add("flagged_per_blade_median@op", qa[1], qb[1], pa_[:, 1], pb_[:, 1], ratio=True)
        add("flagged_total@op", qa[2], qb[2], pa_[:, 2], pb_[:, 2], ratio=True)
    for bud in BUDGETS:
        ra, rb = budget_recall(ev, sa, one, bud)[0], budget_recall(ev, sb, one, bud)[0]
        if smoke:
            add(f"defect_feature_recall@{bud}/blade", ra[0], rb[0])
        else:
            add(f"defect_feature_recall@{bud}/blade", ra[0], rb[0],
                budget_recall(ev, sa, W, bud)[:, 0], budget_recall(ev, sb, W, bud)[:, 0])
    wb = [bl for bl in np.unique(ev.blade[ev.man]) if (ev.y[ev.man & (ev.blade == bl)] == "defect").any()]
    xa, xb = ap_boot(ev, sa, fold, one, wb)[0], ap_boot(ev, sb, fold, one, wb)[0]
    if smoke:
        ba = bb = [None] * 3
    else:
        Ba, Bb = ap_boot(ev, sa, fold, W, wb), ap_boot(ev, sb, fold, W, wb)
        ba, bb = [Ba[:, i] for i in range(3)], [Bb[:, i] for i in range(3)]
    for i, mname in enumerate(("ap_defect_pooled", "ap_defect_fold_mean", "ap_defect_within_blade_mean")):
        add(mname, xa[i], xb[i], ba[i], bb[i])
    return rows


def feature_comparison(ev, t, P, feats, a, b, budget):
    """Per defect feature: found / rank under model a and reference b at each model's own
    operating point and at a matched workload."""
    fa = feats[feats["run"] == a].set_index("feature_id")
    fb = feats[feats["run"] == b].set_index("feature_id")
    one = np.ones((1, ev.nc))
    tha = budget_recall(ev, P[a][:, 2], one, budget)[0, 1]
    thb = budget_recall(ev, P[b][:, 2], one, budget)[0, 1]
    r5 = set(t.loc[t["mask_override"].fillna(False).astype(bool), "feature_ids"].explode().dropna())
    out = fa[["bucket", "blade_no", "fold_blade", "n_tiles_any", "n_tiles_pos"]].copy()
    out["model"], out["reference"] = a, b
    out["rank_model"], out["rank_reference"] = fa["rank"], fb["rank"].reindex(fa.index)
    out["score_model"], out["score_reference"] = fa["score_any"], fb["score_any"].reindex(fa.index)
    out["found_model@op"], out["found_reference@op"] = fa["detected"], fb["detected"].reindex(fa.index)
    out[f"found_model@{budget}"] = fa["score_any"] >= tha
    out[f"found_reference@{budget}"] = fb["score_any"].reindex(fa.index) >= thb
    st = np.where(out["found_model@op"] & out["found_reference@op"], "both",
                  np.where(out["found_model@op"], "model only", np.where(out["found_reference@op"], "reference only", "neither")))
    out["status@op"] = st
    out["note"] = ["R5 patch (outside its blade mask)" if f in r5 else
                   ("partial tiles only" if n == 0 else "") for f, n in zip(out.index, out["n_tiles_pos"])]
    return out.reset_index()


def stage_evaluate(cfg):
    from scipy.stats import rankdata
    t, meta = tiles(cfg)
    ev = bm1.Ev(t, {}, cfg.smoke)
    log(f"evaluating: {ev.nf} defect features ({ev.severe.sum()} severe), {ev.nc} clusters")
    P, source = {}, {}
    for name in M2_RUNS:
        f = cfg.results / "oof_scores" / f"{name}.parquet"
        if f.is_file():
            P[name], source[name] = load_oof(f, t), "method2"
    m1r = M1_RESULTS / f"smoke_blade_{cfg.blade}" if cfg.smoke else M1_RESULTS
    for name in M1_REFS:
        f = m1r / "oof_scores" / f"{name}.parquet"
        if f.is_file():
            P[name], source[name] = load_oof(f, t), "method1"
    N = len(t)
    for v in ("ft", "frozen"):
        a, b = f"cnn_{v}__blade", REF["blade"]
        if a in P and b in P:
            P[f"combo_{v}_mean__blade"] = (P[a] + P[b]) / 2.0
            R = np.full((N, 3), np.nan)
            R[:, 2] = (rankdata(P[a][:, 2]) + rankdata(P[b][:, 2])) / (2.0 * N)
            P[f"combo_{v}_rank__blade"] = R
            for c in ("mean", "rank"):
                nm = f"combo_{v}_{c}__blade"
                source[nm] = "combination"
                d = pd.DataFrame({"row": np.arange(N, dtype=np.int32), "patch_id": t["patch_id"], "scope": t["scope"],
                                  "fold": t[bm1.fold_col("blade", cfg.smoke)].to_numpy().astype(np.int8),
                                  "p_clean": P[nm][:, 0], "p_contamination": P[nm][:, 1], "p_defect": P[nm][:, 2]})
                d.to_parquet(cfg.results / "oof_scores" / f"{nm}.parquet", index=False, compression="zstd")
    if not any(s == "method2" for s in source.values()):
        raise FileNotFoundError("no Method 2 OOF scores yet")
    tm, pf, ops, lofo, lofo_f, flagged, feats, sweeps, opd, thr, pr_rows = [], [], [], [], [], [], [], {}, {}, {}, []
    for name, p in P.items():
        proto = protocol_of(name)
        fold = t[bm1.fold_col(proto, cfg.smoke)].to_numpy()
        full = np.isfinite(p).all()
        tm.append(dict(bm1.tile_metrics(ev, p, name) if full else defect_only_metrics(ev, p, name), source=source[name]))
        pf += per_fold_ap(ev, p, name, fold)
        row, th, tab, fe = bm1.operating_point(ev, p, name, fold)
        ops.append(dict(row, source=source[name]))
        opd[name], thr[name] = row, th
        flagged.append(tab)
        feats.append(fe)
        s_, fr = bm1.lofo_check(ev, p, name, proto)
        lofo.append(s_)
        lofo_f += fr
        sweeps[name] = bm1.sweep(ev, p, name)
        for cls, i in (("defect", 2), ("contamination", 1)):
            y = ev.y[ev.man] == cls
            if y.any() and np.isfinite(p[ev.man, i]).all():
                pr, rc = bm1.pr_points(y, p[ev.man, i])
                pr_rows.append(pd.DataFrame({"run": name, "class": cls, "recall": rc, "precision": pr}))
    out = cfg.results
    tm, ops, lofo = pd.DataFrame(tm), pd.DataFrame(ops), pd.DataFrame(lofo)
    tm["ap_defect_fold_mean"] = tm["run"].map(pd.DataFrame(pf).groupby("run")["ap_defect"].mean())
    tm.to_csv(out / "metrics_tile.csv", index=False)
    pd.DataFrame(pf).to_csv(out / "metrics_tile_per_fold.csv", index=False)
    ops.to_csv(out / "operating_points.csv", index=False)
    lofo.to_csv(out / "lofo_threshold_check.csv", index=False)
    pd.DataFrame(lofo_f).to_csv(out / "lofo_thresholds_per_fold.csv", index=False)
    pd.concat(flagged, ignore_index=True).to_csv(out / "flagged_per_blade.csv", index=False)
    fe = pd.concat(feats, ignore_index=True)
    fe.to_csv(out / "defect_level_recall.csv", index=False)
    fe[fe["bucket"] == "Severe"][["run", "feature_id", "blade_no", "fold_blade", "score_any", "rank", "detected",
                                  "n_tiles_any", "n_tiles_pos"]].to_csv(out / "severe_k_of_11.csv", index=False)
    pd.concat(sweeps.values(), ignore_index=True).to_csv(out / "threshold_sweep.csv", index=False)
    sev = bm1.severe_curve(ev, sweeps, fe)
    sev.to_csv(out / "severe_curve.csv", index=False)
    pd.concat(pr_rows, ignore_index=True).to_parquet(out / "pr_curves.parquet", index=False)

    # protocol comparison (same rows as Method 1's table)
    cmp_rows = []
    tmi = tm.set_index("run")
    for fam in ("cnn_ft", "cnn_frozen", "hoglbp_unmasked"):
        a, b = f"{fam}__blade", f"{fam}__feature"
        if a in P and b in P:
            for metric, va, vb in (("ap_defect", tmi.loc[a, "ap_defect"], tmi.loc[b, "ap_defect"]),
                                   ("ap_defect_fold_mean", tmi.loc[a, "ap_defect_fold_mean"], tmi.loc[b, "ap_defect_fold_mean"]),
                                   ("ap_defect_within_blade_mean", tmi.loc[a, "ap_defect_within_blade_mean"],
                                    tmi.loc[b, "ap_defect_within_blade_mean"]),
                                   ("macro_f1", tmi.loc[a, "macro_f1"], tmi.loc[b, "macro_f1"]),
                                   ("threshold", opd[a]["threshold"], opd[b]["threshold"]),
                                   ("tile_recall_defect@op", opd[a]["tile_recall_defect"], opd[b]["tile_recall_defect"]),
                                   ("clean_far@op", opd[a]["clean_far"], opd[b]["clean_far"]),
                                   ("flagged_per_blade_median@op", opd[a]["flagged_per_blade_median"],
                                    opd[b]["flagged_per_blade_median"]),
                                   ("severe_found@op", opd[a]["severe_found"], opd[b]["severe_found"])):
                cmp_rows.append(dict(model=fam, metric=metric, blade_grouped=va, feature_grouped=vb,
                                     feature_minus_blade=vb - va))
    proto_cmp = pd.DataFrame(cmp_rows)
    proto_cmp.to_csv(out / "protocol_comparison.csv", index=False)

    # paired comparison against HOG+LBP unmasked LR (same protocol), and per-feature lists
    W = bm1.boot_weights(ev.nc, (8, 1))
    comp, fcomp = [], []
    m1_budget = int(round(opd[REF["blade"]]["flagged_per_blade_median"])) if REF["blade"] in opd else 285
    for a in P:
        if source[a] == "method1":
            continue
        b = REF[protocol_of(a)]
        if b not in P:
            continue
        comp += compare_pair(ev, t, P, a, b, cfg.smoke, W)
        fcomp.append(feature_comparison(ev, t, P, fe, a, b, m1_budget))
        log(f"paired comparison: {a} vs {b} done")
    comp = pd.DataFrame(comp)
    comp.to_csv(out / "method_comparison.csv", index=False)
    fcomp = pd.concat(fcomp, ignore_index=True) if fcomp else pd.DataFrame()
    fcomp.to_csv(out / "feature_comparison.csv", index=False)

    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    main = "cnn_ft__blade" if "cnn_ft__blade" in P else "cnn_frozen__blade"
    fig_pr(ev, P, figs / "fig_pr_curves.png")
    fig_operating(ev, sweeps, opd, figs / "fig_operating_curve.png")
    fig_operating_severe(ev, sev, opd, figs / "fig_operating_curve_severe.png")
    if main in P:
        ft_ = pd.concat(flagged, ignore_index=True)
        bm1.fig_flagged(ft_[ft_["run"] == main], main, thr[main], figs / "fig_flagged_per_blade.png")
    if len(comp) and not cfg.smoke:
        fig_comparison(comp, figs / "fig_method_comparison.png")
    write_report(cfg, meta, tm, ops, lofo, proto_cmp, sev, comp, fcomp, m1_budget)
    run_config(cfg, meta)
    log(f"evaluation written to {out}")


# --------------------------------------------------------------------------
# Figures (Method 1's style; Method 1's figure functions hard-code its own series)
# --------------------------------------------------------------------------

BLADE_SERIES = [("cnn_ft", "cnn_ft__blade", "-"), ("cnn_frozen", "cnn_frozen__blade", "-"),
                ("hoglbp_unmasked", "hoglbp_unmasked__blade", "-"), ("rgb", "rgb__blade", "-"),
                ("combo_ft_mean", "combo_ft_mean__blade", (0, (4, 2))),
                ("combo_ft_rank", "combo_ft_rank__blade", (0, (1, 1.5)))]
PROTO_SERIES = [("cnn_ft", "cnn_ft__blade", "-"), ("cnn_ft", "cnn_ft__feature", (0, (4, 2))),
                ("cnn_frozen", "cnn_frozen__blade", "-"), ("cnn_frozen", "cnn_frozen__feature", (0, (4, 2))),
                ("hoglbp_unmasked", "hoglbp_unmasked__blade", "-"),
                ("hoglbp_unmasked", "hoglbp_unmasked__feature", (0, (4, 2)))]


def fig_pr(ev, P, path):
    from sklearn.metrics import average_precision_score
    plt = bm1._plt()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.4), constrained_layout=True)
    panels = [(axes[0], "defect", 2, BLADE_SERIES[:4], False, "A  Defect vs rest, blade-grouped folds"),
              (axes[1], "contamination", 1, BLADE_SERIES[:4], False, "B  Contamination vs rest, blade-grouped folds"),
              (axes[2], "defect", 2, PROTO_SERIES, True, "C  Defect: blade- vs feature-grouped folds")]
    m = ev.man
    for ax, cls, ci_, series, both, title in panels:
        bt._style(ax)
        y = ev.y[m] == cls
        prev = y.mean()
        ax.axhline(prev, color=bt.INK["muted"], lw=1.2, ls=(0, (3, 3)))
        ax.text(0.99, prev * 0.85, f"prevalence {prev:.2%} (majority rule)", ha="right", va="top",
                fontsize=7.5, color=bt.INK["secondary"])
        for fam, run, ls in series:
            if run not in P or not np.isfinite(P[run][m, ci_]).all():
                continue
            s = P[run][m, ci_]
            pr, rc = bm1.pr_points(y, s)
            lab = LABEL[fam] + (f" ({protocol_of(run)} folds)" if both else "") + \
                f"  AP {average_precision_score(y, s):.3f}"
            ax.step(rc, pr, where="post", color=SERIES[fam], lw=2, ls=ls, label=lab)
        ax.set_yscale("log")
        ax.set_ylim(max(prev / 3, 1e-4), 1.05)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Recall (labelled tiles, out of fold)")
        ax.set_ylabel("Precision at true prevalence")
        ax.set_title(title, loc="left")
        # below the axes: inside, every corner holds either a curve or the prevalence label
        ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.13))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_operating(ev, sweeps, ops, path):
    plt = bm1._plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for ax, series, both, title in ((axes[0], BLADE_SERIES, False, "A  Blade-grouped folds"),
                                    (axes[1], PROTO_SERIES, True, "B  Blade- vs feature-grouped folds")):
        bt._style(ax)
        for fam, run, ls in series:
            if run not in sweeps:
                continue
            sw = sweeps[run].sort_values("threshold", ascending=False)
            y = np.maximum(sw["flagged_per_blade_median"].to_numpy(), 0.5)
            lab = LABEL[fam] + (f" ({protocol_of(run)} folds)" if both else "")
            ax.step(sw["defect_feature_recall"], y, where="post", color=SERIES[fam], lw=2, ls=ls, label=lab)
            op = ops[run]
            ax.plot([op["defect_feature_recall"]], [max(op["flagged_per_blade_median"], 0.5)], "o",
                    ms=7, color=SERIES[fam], mec=bt.INK["surface"], mew=2)
        ax.axvline(bm1.RECALL_TARGET, color=bt.INK["muted"], lw=1.2, ls=(0, (3, 3)))
        ax.text(bm1.RECALL_TARGET, 0.02, f" target {bm1.RECALL_TARGET:.0%}", transform=ax.get_xaxis_transform(),
                fontsize=7.5, color=bt.INK["secondary"], va="bottom")
        ax.set_yscale("log")
        ax.set_xlim(0, 1.01)
        ax.set_xlabel(f"Defect-level recall (share of {ev.nf} defect features with >= 1 firing tile)")
        ax.set_ylabel("Flagged tiles per blade (median over blades)")
        ax.set_title(title, loc="left")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_operating_severe(ev, sc, ops, path):
    plt = bm1._plt()
    from matplotlib.lines import Line2D
    n_sev = int(ev.severe.sum())
    n_bl = ev.feats.loc[ev.severe, "blade_no"].nunique()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for ax, series, both, title in ((axes[0], BLADE_SERIES, False, "A  Blade-grouped folds"),
                                    (axes[1], PROTO_SERIES, True, "B  Blade- vs feature-grouped folds")):
        bt._style(ax)
        x_end = n_sev + 0.25 + 0.07 * len(series)       # room for the off-curve diamonds
        for i, (fam, run, ls) in enumerate(series):
            d = sc[sc["run"] == run].sort_values("k")
            if not len(d):
                continue
            k = np.r_[0, d["k"].to_numpy(), x_end]
            y = np.maximum(np.r_[0, d["flagged_per_blade_median"].to_numpy(), d["flagged_per_blade_median"].iloc[-1]], 0.5)
            lab = LABEL[fam] + (f" ({protocol_of(run)} folds)" if both else "")
            ax.step(k, y, where="post", color=SERIES[fam], lw=2, ls=ls, label=lab)
            op = ops[run]
            if op["severe_found"] == n_sev:
                xo, yo = n_sev + 0.1 + 0.07 * i, max(op["flagged_per_blade_median"], 0.5)
                ax.plot([xo, xo], [y[-1], yo], color=SERIES[fam], lw=1, ls=(0, (1, 1.5)))
                ax.plot([xo], [yo], "D", ms=6, mfc=bt.INK["surface"], mec=SERIES[fam], mew=2)
        h, lbl = ax.get_legend_handles_labels()
        h.append(Line2D([], [], ls="none", marker="D", ms=6, mfc=bt.INK["surface"], mec=bt.INK["secondary"], mew=2))
        lbl.append(f"Workload at the {bm1.RECALL_TARGET:.0%}-of-all-{ev.nf}-defects threshold (off the curve)")
        ax.set_yscale("log")
        ax.set_xlim(0, x_end)
        ax.set_xticks(range(0, n_sev + 1))
        ax.set_xlabel(f"Severe features found (k of {n_sev}, pooled out of fold; {n_bl} blades)")
        ax.set_ylabel("Flagged tiles per blade (median over blades)")
        ax.set_title(title, loc="left")
        ax.legend(h, lbl, frameon=False, fontsize=7, loc="upper left")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_comparison(comp, path):
    """Forest plot: paired differences (model - HOG+LBP unmasked LR), 95 % cluster-bootstrap CI."""
    plt = bm1._plt()
    panels = [("flagged_per_blade_median@op", "ratio", "Workload at 90 % defect-level recall\n(ratio of median flagged tiles per blade)", True),
              ("defect_feature_recall@285/blade", "diff", "Defect-level recall at 285 tiles per blade\n(difference)", False),
              ("ap_defect_fold_mean", "diff", "Fold-mean defect AP\n(difference)", False),
              ("ap_defect_within_blade_mean", "diff", "Within-blade defect AP\n(difference)", False)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), constrained_layout=True)
    for ax, (metric, kind, title, logx) in zip(axes, panels):
        bt._style(ax)
        d = comp[comp["metric"] == metric].reset_index(drop=True)
        if not len(d):
            ax.set_visible(False)
            continue
        for i, r in d.iterrows():
            v, lo, hi = (r["ratio"], r.get("ratio_ci_lo"), r.get("ratio_ci_hi")) if kind == "ratio" else \
                (r["diff"], r.get("diff_ci_lo"), r.get("diff_ci_hi"))
            col = SERIES.get(family(r["model"]), bt.INK["primary"])
            ax.plot([lo, hi], [i, i], color=col, lw=2)
            ax.plot([v], [i], "o", color=col, ms=6)
        ax.axvline(1.0 if kind == "ratio" else 0.0, color=bt.INK["muted"], lw=1.2, ls=(0, (3, 3)))
        if logx:
            ax.set_xscale("log")
        ax.set_yticks(range(len(d)), [r["model"] for _, r in d.iterrows()], fontsize=7)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def run_config(cfg, meta):
    try:
        import torch
        import torchvision
        tv = dict(torch=torch.__version__, torchvision=torchvision.__version__, cuda=torch.version.cuda,
                  cudnn=torch.backends.cudnn.version(),
                  gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        tv = {}
    rc = dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"), seed=SEED, smoke=cfg.smoke, blade=cfg.blade,
              cache=str(cfg.cache), results=str(cfg.results), m1_feature_key=meta["key"],
              weights=dict(file=WEIGHTS_FILE, url=WEIGHTS_URL,
                           sha256=sha256(weights_path(cfg)) if weights_path(cfg).is_file() else None),
              recipe=dict(batch=BATCH, e_max=cfg.e_max, patience=cfg.patience, warmup_epochs=WARMUP,
                          lr_backbone=LR_BACKBONE, lr_head=LR_HEAD, weight_decay=WD, optimizer="AdamW",
                          schedule="linear warm-up then cosine", amp="fp16 autocast", augmentation="D4 (flips x rot90)",
                          normalisation=dict(mean=MEAN, std=STD), resize=None, bg_ratio=bm1.BG_RATIO,
                          inner_fold="next fold of the same protocol", refit="all training folds, best epoch count"),
              deterministic=dict(cudnn_benchmark=False, cudnn_deterministic=True,
                                 use_deterministic_algorithms="warn_only", cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG")),
              budgets=BUDGETS, n_boot=bm1.N_BOOT, recall_target=bm1.RECALL_TARGET,
              script_sha256=sha256(Path(__file__)), method1_sha256=sha256(Path(bm1.__file__)),
              python=sys.version, platform=platform.platform(),
              versions=dict(**{m: __import__(m).__version__ for m in ("numpy", "pandas", "scipy", "sklearn", "PIL")}, **tv))
    (cfg.results / "run_config.json").write_text(json.dumps(rc, indent=1, default=str))


def write_report(cfg, meta, tm, ops, lofo, proto_cmp, sev, comp, fcomp, budget):
    md = bm1._md
    res = cfg.results
    L = ["# Method 2 - ImageNet ResNet-18 transfer learning", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `blade30_method2.py`. Same 615,958 tiles, folds, training "
         f"samples and evaluation code as Method 1 (manifest sha256 `{bm1.MANIFEST_SHA_PREFIX}`)."
         + (" **SMOKE RUN: one blade, within-blade folds; numbers mean nothing.**" if cfg.smoke else ""), "",
         "## Models", "",
         "- `cnn_frozen`: ImageNet ResNet-18 (torchvision IMAGENET1K_V1) frozen in eval mode; 512-d global-average-pool "
         "embedding of every tile at native 224 px (ImageNet mean/std, no resize); then Method 1's head unchanged "
         "(standardised multinomial LR, C by inner CV on defect AP, same 10:1 background sample, clean-logit prior correction).",
         f"- `cnn_ft`: all layers fine-tuned. AdamW (backbone {LR_BACKBONE:g}, head {LR_HEAD:g}, weight decay {WD:g} on "
         f"weights only), batch {BATCH}, fp16 autocast, {WARMUP:g}-epoch warm-up then cosine over {cfg.e_max} epochs; "
         "plain cross-entropy (no class weights); augmentation = one of the 8 flip / 90-degree-rotation transforms per tile "
         "(no colour jitter, no crops). Early stopping: inner fold = the next fold of the same protocol, taken from the "
         f"training folds only; defect AP on its sample tiles with background re-weighted to true prevalence; patience "
         f"{cfg.patience}. Then refit on all four training folds for the best epoch count and score every held-out tile once. "
         "Prior correction as Method 1 (log sampling rates subtracted from the logits).",
         "- `combo_<v>_mean` / `combo_<v>_rank`: equal-weight average of `cnn_<v>__blade` and `hoglbp_unmasked__blade` "
         "(three probabilities; pooled percentile ranks of p_defect). Nothing is tuned.", ""]
    se = res / "selected_epochs.csv"
    if se.is_file():
        L += ["### Fine-tuning per fold", "", md(pd.read_csv(se)), ""]
    sc = res / "selected_C.csv"
    if sc.is_file():
        s = pd.read_csv(sc)
        s = s[s["run"].str.startswith("cnn_frozen")]
        if len(s):
            L += ["### Frozen head: selected C (inner CV, defect AP)", "",
                  md(s.pivot(index="run", columns="outer", values="C").reset_index()), ""]
    L += ["## Tile-level metrics (labelled tiles, pooled out of fold, true prevalence)", "",
          "Method 1 rows are read from its OOF files for reference. Pooled AP penalises level differences between fold "
          "models; compare on fold-mean AP, within-blade AP and the workload curve.", "",
          md(tm, ["run", "source", "macro_f1", "ap_clean", "ap_contamination", "ap_defect", "ap_defect_fold_mean",
                  "ap_defect_within_blade_mean", "precision_defect", "recall_defect", "precision_contamination",
                  "recall_contamination"]), "",
          f"## Operating point: highest threshold with defect-level recall >= {bm1.RECALL_TARGET:.0%}", "",
          md(ops, ["run", "threshold", "defect_features_found", "defect_features", "strict_features_found",
                   "strict_features", "severe_found", "severe_features", "tile_recall_defect", "tile_precision_defect",
                   "clean_far", "flagged_per_blade_median", "flagged_per_blade_max", "flagged_per_frame_median",
                   "flagged_total", "flagged_with_R1R2_total"]), "",
          "### Leave-one-fold-out threshold check", "", md(lofo), "",
          "## Severe-level operating curve (pooled k of 11, never per fold)", ""]
    if len(sev):
        piv = sev.pivot(index="k", columns="run", values="flagged_per_blade_median").reset_index()
        L += [md(piv.rename(columns={"k": "severe found (k)"})), "", "Last step per run:", "",
              md(sev[sev["k"] == sev["k"].max()], ["run", "k", "threshold", "flagged_per_blade_median",
                                                   "defect_features_found", "clean_far", "kth_feature",
                                                   "kth_feature_rank_of_all"]), ""]
    L += ["## Protocol comparison (blade- vs feature-grouped folds)", "", md(proto_cmp), "",
          "## Paired comparison with HOG+LBP unmasked LR (same protocol)", "",
          f"Differences are model minus reference, paired by tile. 95 % CIs: cluster bootstrap over blades "
          f"(B = {bm1.N_BOOT}), the operating threshold and the matched-workload threshold re-chosen in every replicate. "
          f"`defect_feature_recall@X/blade`: share of the {int(ops['defect_features'].iloc[0])} defect features found at the lowest threshold whose median "
          "flagged tiles per blade is <= X. `p_model_lower`: share of replicates where the model's value is below the "
          "reference's.", "", md(comp), "",
          f"## Per-feature comparison (each model's own operating point, and at {budget} tiles per blade)", ""]
    if len(fcomp):
        cols = ["model", "feature_id", "bucket", "blade_no", "rank_model", "rank_reference", "found_model@op",
                "found_reference@op", f"found_model@{budget}", f"found_reference@{budget}", "note"]
        diff = fcomp[(fcomp["status@op"].isin(["model only", "reference only"]))
                     | (fcomp[f"found_model@{budget}"] != fcomp[f"found_reference@{budget}"])
                     | (fcomp["feature_id"] == "Blade_20:A") | (fcomp["note"] != "")]
        L += ["Rows: features whose status differs between the two models (at either point), plus Blade_20:A, the R5 "
              "patch and the partial-tile-only features.", "", md(diff.sort_values(["model", "feature_id"]), cols), "",
              "Counts at each model's own operating point:", "",
              md(fcomp.groupby(["model", "status@op"]).size().unstack(fill_value=0).reset_index()), ""]
    rp = res / "repro_check.json"
    if rp.is_file():
        L += ["## Reproducibility", "", "```json", rp.read_text(), "```", ""]
    (res / "method2_report.md").write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

STAGES = ["weights", "embed", "frozen", "finetune", "repro", "evaluate", "all"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", nargs="+", choices=STAGES, required=True)
    ap.add_argument("--blade", type=int, default=None, help="smoke mode: one blade, within-blade folds")
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--protocols", nargs="+", default=["blade", "feature"], choices=["blade", "feature"])
    ap.add_argument("--epochs", type=int, default=E_MAX, help="schedule length / early-stopping cap")
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=6, help="JPEG decode threads")
    ap.add_argument("--torch-threads", type=int, default=8)
    ap.add_argument("--n-jobs-fit", type=int, default=12, help="LR workers for the frozen head")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    cfg = ap.parse_args(argv)
    cfg.smoke = cfg.blade is not None
    cfg.e_max = cfg.epochs
    cfg.verbose = not cfg.quiet
    cfg.cache_root = cfg.cache
    if cfg.smoke:
        cfg.cache = cfg.cache / f"smoke_blade_{cfg.blade}"
        cfg.results = cfg.results / f"smoke_blade_{cfg.blade}"
    cfg.results.mkdir(parents=True, exist_ok=True)
    cfg.cache.mkdir(parents=True, exist_ok=True)
    st = set(cfg.stage)
    if "all" in st:
        st |= {"embed", "frozen", "finetune", "evaluate"}
    log(f"stages {sorted(st)}; cache {cfg.cache}; results {cfg.results}"
        f"{'; SMOKE (within-blade folds)' if cfg.smoke else ''}")
    if "weights" in st:
        stage_weights(cfg)
    if "embed" in st:
        stage_embed(cfg)
    if "frozen" in st:
        stage_frozen(cfg)
    if "finetune" in st:
        stage_finetune(cfg)
    if "repro" in st:
        stage_repro(cfg)
    if "evaluate" in st:
        stage_evaluate(cfg)


if __name__ == "__main__":
    main()
