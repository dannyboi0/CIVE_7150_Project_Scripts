"""
wtbd_qc.py — annotation QC toolkit for the WTBD wind-turbine-blade defect dataset.

Expected layout (matches the Figshare release):

    <root>/
        Images/         0.jpg ... 1064.jpg
        Annotations/    0.xml ... 1064.xml   (PASCAL VOC)

The module is split into two layers on purpose:

  * DATA LAYER  — parse_voc / load_annotations / summarize / check_integrity
                  Pure pandas + stdlib. No GUI. Imports and runs unchanged in
                  Google Colab, in a notebook, or inside a training script.

  * VIEW LAYER  — class_grid (static, Colab-safe) and browse (interactive,
                  needs a real GUI backend, so local only).

Typical local use (VS Code terminal, conda env active):

    python wtbd_qc.py check  --root data/WTBD
    python wtbd_qc.py stats  --root data/WTBD
    python wtbd_qc.py grid   --root data/WTBD --label thunderstrike --crop
    python wtbd_qc.py browse --root data/WTBD
    python wtbd_qc.py browse --root data/WTBD --label hide_craze

Browser keys:  ←/→ prev/next · ↑/↓ jump 10 · f cycle class filter
               c toggle crop-to-defect · s save figure · q quit

Later, in Colab:

    from wtbd_qc import load_annotations, summarize, class_grid
    df = load_annotations("/content/WTBD/Annotations")
    summarize(df)
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

# The six defect classes defined in the WTBD paper. Used to flag typos and
# case variants in the XML, and to keep colours stable across every figure.
DEFECT_CLASSES = [
    "corrosion",
    "surface_injure",
    "thunderstrike",
    "craze",
    "crack",
    "hide_craze",
]

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


# --------------------------------------------------------------------------
# Data layer
# --------------------------------------------------------------------------

def resolve_dirs(root=None, images=None, annotations=None):
    """Return (images_dir, annotations_dir) as Paths."""
    if images and annotations:
        return Path(images), Path(annotations)
    if root is None:
        raise ValueError("Pass --root, or both --images and --annotations.")
    root = Path(root)
    img_dir = next((root / n for n in ("Images", "images", "JPEGImages")
                    if (root / n).is_dir()), root / "Images")
    ann_dir = next((root / n for n in ("Annotations", "annotations", "labels")
                    if (root / n).is_dir()), root / "Annotations")
    return img_dir, ann_dir


def parse_voc(xml_path):
    """Parse one PASCAL VOC file into a list of per-instance dicts.

    An image with no <object> elements yields an empty list.
    """
    root = ET.parse(xml_path).getroot()
    stem = Path(xml_path).stem

    size = root.find("size")
    img_w = int(float(size.find("width").text)) if size is not None else None
    img_h = int(float(size.find("height").text)) if size is not None else None

    filename_el = root.find("filename")
    filename = filename_el.text if filename_el is not None else f"{stem}.jpg"

    rows = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        box = obj.find("bndbox")
        if box is None:
            continue
        # Coordinates are occasionally written as floats; cast through float.
        x1, y1, x2, y2 = (int(float(box.find(k).text))
                          for k in ("xmin", "ymin", "xmax", "ymax"))
        w, h = x2 - x1, y2 - y1
        rows.append({
            "image_id": stem,
            "filename": filename,
            "label": (name_el.text or "").strip() if name_el is not None else "",
            "xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2,
            "box_w": w,
            "box_h": h,
            "box_area": w * h,
            "aspect": (w / h) if h else float("nan"),
            "img_w": img_w,
            "img_h": img_h,
            "area_frac": (w * h) / (img_w * img_h) if img_w and img_h else float("nan"),
        })
    return rows


def load_annotations(ann_dir, verbose=True):
    """Parse every XML in ``ann_dir`` into one instance-level DataFrame.

    One row per annotated defect instance. The WTBD release has 1,065 images
    but 1,568 instances, so the row count exceeds the file count.
    """
    ann_dir = Path(ann_dir)
    xml_files = sorted(ann_dir.glob("*.xml"),
                       key=lambda p: (len(p.stem), p.stem))  # natural-ish order
    if not xml_files:
        raise FileNotFoundError(f"No .xml files found in {ann_dir}")

    rows, empty, broken = [], [], []
    for xml_path in xml_files:
        try:
            parsed = parse_voc(xml_path)
        except ET.ParseError as exc:
            broken.append((xml_path.name, str(exc)))
            continue
        if not parsed:
            empty.append(xml_path.stem)
        rows.extend(parsed)

    df = pd.DataFrame(rows)
    df.attrs["n_files"] = len(xml_files)
    df.attrs["empty_files"] = empty
    df.attrs["broken_files"] = broken
    df.attrs["ann_dir"] = str(ann_dir)

    if verbose:
        print(f"Parsed {len(xml_files)} XML files -> "
              f"{len(df)} instances across {df['image_id'].nunique()} images.")
        if empty:
            print(f"  {len(empty)} file(s) contain no <object> elements.")
        if broken:
            print(f"  {len(broken)} file(s) failed to parse.")
    return df


def summarize(df, show=True):
    """Per-class instance counts and bounding-box dimension statistics."""
    n_instances = len(df)
    g = df.groupby("label")

    table = pd.DataFrame({
        "instances": g.size(),
        "share_%": (g.size() / n_instances * 100).round(1),
        "images": g["image_id"].nunique(),
        "w_median": g["box_w"].median().round(0),
        "h_median": g["box_h"].median().round(0),
        "w_min": g["box_w"].min(),
        "w_max": g["box_w"].max(),
        "h_min": g["box_h"].min(),
        "h_max": g["box_h"].max(),
        "area_%_median": (g["area_frac"].median() * 100).round(2),
        "aspect_median": g["aspect"].median().round(2),
    }).sort_values("instances", ascending=False)

    # Images carrying more than one annotated defect — the co-occurrence the
    # paper points to as the reason instances outnumber images.
    per_image = df.groupby("image_id").agg(
        n_boxes=("label", "size"),
        n_classes=("label", "nunique"),
    )

    if show:
        with pd.option_context("display.width", 160,
                               "display.max_columns", None):
            print("\n=== Per-class summary ===")
            print(table.to_string())
            print(f"\nTotal instances : {n_instances}")
            print(f"Total images    : {df['image_id'].nunique()}")
            print(f"Instances/image : {per_image['n_boxes'].mean():.2f} "
                  f"(max {per_image['n_boxes'].max()})")
            print(f"Multi-defect images   : "
                  f"{(per_image['n_boxes'] > 1).sum()}")
            print(f"Multi-CLASS images    : "
                  f"{(per_image['n_classes'] > 1).sum()}")
    return table, per_image


def check_integrity(df, img_dir, ann_dir, check_sizes=False):
    """Structural checks worth running once before any modelling."""
    img_dir, ann_dir = Path(img_dir), Path(ann_dir)
    problems = {}

    img_stems = {p.stem for p in img_dir.iterdir()
                 if p.suffix.lower() in IMAGE_EXTS}
    ann_stems = {p.stem for p in ann_dir.glob("*.xml")}

    problems["xml_without_image"] = sorted(ann_stems - img_stems)
    problems["image_without_xml"] = sorted(img_stems - ann_stems)
    problems["empty_xml"] = df.attrs.get("empty_files", [])
    problems["unparseable_xml"] = [n for n, _ in df.attrs.get("broken_files", [])]

    unknown = sorted(set(df["label"]) - set(DEFECT_CLASSES))
    problems["unknown_labels"] = unknown

    degenerate = df[(df["box_w"] <= 0) | (df["box_h"] <= 0)]
    problems["degenerate_boxes"] = degenerate["image_id"].tolist()

    oob = df[(df["xmin"] < 0) | (df["ymin"] < 0) |
             (df["xmax"] > df["img_w"]) | (df["ymax"] > df["img_h"])]
    problems["out_of_bounds_boxes"] = oob["image_id"].tolist()

    tiny = df[df["box_area"] < 100]  # under 10x10 px
    problems["very_small_boxes"] = tiny["image_id"].tolist()

    if check_sizes:
        from PIL import Image
        mismatched = []
        for stem, grp in df.groupby("image_id"):
            path = _image_path(img_dir, stem)
            if path is None:
                continue
            with Image.open(path) as im:
                w, h = im.size
            if (w, h) != (grp["img_w"].iloc[0], grp["img_h"].iloc[0]):
                mismatched.append(stem)
        problems["xml_size_mismatch"] = mismatched

    print("\n=== Integrity checks ===")
    for key, bad in problems.items():
        status = "OK" if not bad else f"{len(bad)} affected"
        preview = "" if not bad else f"  e.g. {bad[:8]}"
        print(f"  {key:<22} {status}{preview}")
    return problems


def _image_path(img_dir, stem):
    for ext in IMAGE_EXTS:
        p = Path(img_dir) / f"{stem}{ext}"
        if p.exists():
            return p
    return None


# --------------------------------------------------------------------------
# View layer
# --------------------------------------------------------------------------

def _label_colors(labels=None):
    import matplotlib.pyplot as plt
    labels = list(labels) if labels is not None else DEFECT_CLASSES
    cmap = plt.get_cmap("tab10")
    return {lab: cmap(i % 10) for i, lab in enumerate(labels)}


def _draw_boxes(ax, img, objs, colors, crop=False, pad=0.4, fontsize=8):
    """Render one image with its boxes onto an existing axes."""
    import matplotlib.patches as patches

    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])

    for o in objs:
        color = colors.get(o["label"], "red")
        ax.add_patch(patches.Rectangle(
            (o["xmin"], o["ymin"]), o["box_w"], o["box_h"],
            fill=False, linewidth=1.8, edgecolor=color))
        ax.text(o["xmin"], o["ymin"] - 4, o["label"],
                fontsize=fontsize, color="white", va="bottom",
                bbox=dict(facecolor=color, pad=1.2, edgecolor="none"))

    if crop and objs:
        x1 = min(o["xmin"] for o in objs)
        y1 = min(o["ymin"] for o in objs)
        x2 = max(o["xmax"] for o in objs)
        y2 = max(o["ymax"] for o in objs)
        w, h = img.width, img.height
        # Square window around the defect, clamped to the image, so panels in
        # a grid stay the same shape no matter how elongated the box is.
        side = min(max(x2 - x1, y2 - y1) * (1 + 2 * pad) + 40, min(w, h))
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        cx = min(max(cx, side / 2), w - side / 2)
        cy = min(max(cy, side / 2), h - side / 2)
        ax.set_xlim(cx - side / 2, cx + side / 2)
        ax.set_ylim(cy + side / 2, cy - side / 2)  # inverted for images


def class_grid(df, img_dir, label=None, n=16, ncols=4, crop=False,
               seed=0, save=None, show=True):
    """Static contact sheet of annotated images. Works in Colab.

    With ``label`` set, only images containing that class are sampled, and
    only that class's boxes are drawn.
    """
    import matplotlib.pyplot as plt
    from PIL import Image

    sub = df if label is None else df[df["label"] == label]
    if sub.empty:
        raise ValueError(f"No instances found for label={label!r}")

    ids = sub["image_id"].drop_duplicates()
    if len(ids) > n:
        ids = ids.sample(n, random_state=seed)
    ids = ids.tolist()

    colors = _label_colors(sorted(df["label"].unique()))
    nrows = -(-len(ids) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.3 * nrows))
    axes = [axes] if nrows * ncols == 1 else list(axes.ravel())

    for ax, stem in zip(axes, ids):
        path = _image_path(img_dir, stem)
        if path is None:
            ax.set_axis_off()
            continue
        rows = sub[sub["image_id"] == stem].to_dict("records")
        with Image.open(path) as im:
            _draw_boxes(ax, im.convert("RGB"), rows, colors, crop=crop, fontsize=7)
        ax.set_title(f"{stem}", fontsize=8)

    for ax in axes[len(ids):]:
        ax.set_axis_off()

    fig.suptitle(f"{label or 'all classes'} — {len(sub)} instances, "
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
    """Arrow-key viewer over the annotated directory. Local GUI backend only."""

    def __init__(self, df, img_dir, label=None, crop=False):
        import matplotlib.pyplot as plt

        self.df = df
        self.img_dir = Path(img_dir)
        self.classes = sorted(df["label"].unique())
        self.filters = [None] + self.classes
        self.filter_idx = self.filters.index(label) if label in self.filters else 0
        self.crop = crop
        self.colors = _label_colors(self.classes)
        self.i = 0

        self._free_matplotlib_keys()
        self._rebuild_index()

        self.fig, self.ax = plt.subplots(figsize=(8.5, 8.5))
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._render()
        plt.show()

    @staticmethod
    def _free_matplotlib_keys():
        """Matplotlib binds left/right to view history and f to fullscreen."""
        import matplotlib.pyplot as plt
        for param, key in (("keymap.back", "left"),
                           ("keymap.forward", "right"),
                           ("keymap.fullscreen", "f")):
            try:
                plt.rcParams[param] = [k for k in plt.rcParams[param] if k != key]
            except Exception:
                pass

    @property
    def active_label(self):
        return self.filters[self.filter_idx]

    def _rebuild_index(self):
        lab = self.active_label
        sub = self.df if lab is None else self.df[self.df["label"] == lab]
        self.ids = sub["image_id"].drop_duplicates().tolist()
        self.i = min(self.i, max(0, len(self.ids) - 1))

    def _on_key(self, event):
        if not self.ids:
            return
        key = event.key
        if key == "right":
            self.i = (self.i + 1) % len(self.ids)
        elif key == "left":
            self.i = (self.i - 1) % len(self.ids)
        elif key == "down":
            self.i = (self.i + 10) % len(self.ids)
        elif key == "up":
            self.i = (self.i - 10) % len(self.ids)
        elif key == "f":
            self.filter_idx = (self.filter_idx + 1) % len(self.filters)
            self._rebuild_index()
        elif key == "c":
            self.crop = not self.crop
        else:
            return  # let matplotlib handle q, s, etc.
        self._render()

    def _render(self):
        from PIL import Image

        self.ax.clear()
        if not self.ids:
            self.ax.set_axis_off()
            self.fig.canvas.draw_idle()
            return

        stem = self.ids[self.i]
        path = _image_path(self.img_dir, stem)
        lab = self.active_label
        rows = self.df[self.df["image_id"] == stem]
        if lab is not None:
            rows = rows[rows["label"] == lab]
        objs = rows.to_dict("records")

        if path is None:
            self.ax.text(0.5, 0.5, f"missing image for {stem}", ha="center")
            self.ax.set_axis_off()
        else:
            with Image.open(path) as im:
                _draw_boxes(self.ax, im.convert("RGB"), objs,
                            self.colors, crop=self.crop, fontsize=9)

        present = ", ".join(sorted({o["label"] for o in objs})) or "none"
        self.ax.set_title(
            f"[{self.i + 1}/{len(self.ids)}]  {stem}.jpg   defects: {present}\n"
            f"filter: {lab or 'all'}   crop: {'on' if self.crop else 'off'}",
            fontsize=10)
        self.fig.canvas.draw_idle()


def browse(df, img_dir, label=None, crop=False):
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
    print("Keys:  <- -> prev/next | up/down jump 10 | f filter class | "
          "c crop | s save | q quit")
    return AnnotationBrowser(df, img_dir, label=label, crop=crop)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("command", choices=["check", "stats", "grid", "browse"])
    p.add_argument("--root", help="dataset root containing Images/ and Annotations/")
    p.add_argument("--images")
    p.add_argument("--annotations")
    p.add_argument("--label", help="restrict to one defect class")
    p.add_argument("--n", type=int, default=16, help="grid: images to show")
    p.add_argument("--ncols", type=int, default=4)
    p.add_argument("--crop", action="store_true", help="zoom to the defect")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", help="grid: write the figure to this path")
    p.add_argument("--csv", help="stats: write the instance table to this path")
    p.add_argument("--check-sizes", action="store_true",
                   help="check: open every image to verify XML <size>")
    args = p.parse_args(argv)

    img_dir, ann_dir = resolve_dirs(args.root, args.images, args.annotations)
    df = load_annotations(ann_dir)

    if args.command == "check":
        check_integrity(df, img_dir, ann_dir, check_sizes=args.check_sizes)
    elif args.command == "stats":
        summarize(df)
        if args.csv:
            df.to_csv(args.csv, index=False)
            print(f"\nInstance table written to {args.csv}")
    elif args.command == "grid":
        class_grid(df, img_dir, label=args.label, n=args.n, ncols=args.ncols,
                   crop=args.crop, seed=args.seed, save=args.save)
    elif args.command == "browse":
        browse(df, img_dir, label=args.label, crop=args.crop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
