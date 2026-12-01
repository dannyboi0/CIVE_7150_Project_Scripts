"""
blade30_dedup.py — manual de-duplication tagger for Blade30 defect labels.

Blade30 images are overlapping drone frames swept along each blade, so one
physical defect (or add-on) is usually annotated in several consecutive
frames. This tool lets you sweep each blade frame by frame and group those
repeated labels under a shared, per-blade tag. Labels you leave untagged are
treated as unique physical features.

    python blade30_dedup.py                    # open the GUI (NU_CIVE7150 env)
    python blade30_dedup.py --blade 24         # start on Blade_24
    python blade30_dedup.py --export out.csv   # write the CSV from saved tags, no GUI

Workflow
  * Pick a blade, step through its frames with <- / ->.
  * Click inside a polygon, or on its text label, to select it (click again
    on overlapping polygons to cycle through them).
  * In the "Tagging" tab choose a tag from the drop-down, or "Add new tag..."
    to create one (letters and digits only). Choosing a different tag
    overwrites the current one; "Remove tag" clears it.
  * Give every label that shows the same physical feature the same tag,
    including long features such as a stretch of leading-edge erosion that
    runs across many frames.
  * Every change is autosaved to the state file (default
    Scripts/blade30_dedup_state.json), so you can stop and resume any time.
  * "Export CSV..." writes one row per label in the whole dataset with its
    blade, image, label, tag and a feature_id (blade:tag for tagged labels,
    the label's own instance_id otherwise). The number of unique physical
    features is the number of distinct feature_id values.

Keys:  <- / -> frame · Home / End first / last frame · PgUp / PgDn blade
       Esc deselect · N new tag · R re-apply last tag · Del remove tag
       Z zoom to selection at full resolution · Ctrl+E export
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blade30_qc as qc  # noqa: E402  (data loaders and image helpers)

HERE = Path(__file__).resolve().parent
DEFAULT_STATE = HERE / "blade30_dedup_state.json"
DEFAULT_EXPORT = HERE / "blade30_dedup_export.csv"
STATE_VERSION = 1
TAG_RE = re.compile(r"[A-Za-z0-9]+")
MAX_SIDE = 2400          # display resolution of a frame (long side, px)

EXPORT_COLUMNS = [
    "instance_id", "blade", "blade_no", "image", "frame", "shape_idx",
    "label", "label_raw", "location", "category", "subtype", "correction",
    "tag", "feature_id", "feature_size", "feature_n_frames",
    "feature_n_labels", "blade_reviewed",
    "xmin", "ymin", "xmax", "ymax", "poly_area",
]


# --------------------------------------------------------------------------
# Data layer (no GUI; importable from a notebook)
# --------------------------------------------------------------------------

def instance_table(df, index):
    """Polygon table from blade30_qc.load_annotations plus the ids used here.

    ``instance_id`` is '<blade>/<image stem>#<shape index in the JSON>', which
    stays stable as long as the JSON files are not edited. A polygon split by
    a correction in blade30_corrections.json keeps its id for the upper part;
    the lower part gets the next free index in its image.
    """
    out = df.copy()
    out["instance_id"] = out["image_id"] + "#" + out["shape_idx"].astype(str)
    names = {r.image_id: Path(r.img_path).name for r in index.itertuples()}
    out["image"] = out["image_id"].map(names)
    stem = out["image_id"].str.split("/", n=1).str[1]
    out["frame"] = pd.to_numeric(stem.str.extract(r"^(\d+)")[0],
                                 errors="coerce").fillna(-1).astype(int)
    out["blade_no"] = out["blade"].str.extract(r"(\d+)$")[0].astype(int)
    return (out.sort_values(["blade_no", "frame", "shape_idx"])
               .reset_index(drop=True))


class TagStore:
    """Per-blade tags and their assignment to label instances, autosaved."""

    def __init__(self, path, inst):
        self.path = Path(path)
        self.blade_of = dict(zip(inst["instance_id"], inst["blade"]))
        self.tags = {}         # blade -> [tag, ...]
        self.assign = {}       # instance_id -> tag
        self.reviewed = set()  # blades marked as fully reviewed
        self.orphans = {}      # saved assignments whose label no longer exists
        self.warning = None
        self.load()

    # -- persistence -----------------------------------------------------
    def load(self):
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            backup = self.path.with_name(
                f"{self.path.stem}.unreadable-{datetime.now():%Y%m%d-%H%M%S}.json")
            try:
                os.replace(self.path, backup)
            except OSError:
                backup = None
            self.warning = (f"Could not read {self.path.name} ({exc}). Started "
                            f"empty" + (f"; the old file was kept as {backup.name}."
                                        if backup else "."))
            return
        self.tags = {b: list(t) for b, t in data.get("tags", {}).items()}
        self.reviewed = set(data.get("reviewed", []))
        for iid, tag in data.get("assignments", {}).items():
            blade = self.blade_of.get(iid)
            if blade is None:
                self.orphans[iid] = tag
                continue
            self.assign[iid] = tag
            if tag not in self.tags.setdefault(blade, []):
                self.tags[blade].append(tag)
        if self.orphans:
            self.warning = (f"{len(self.orphans)} saved tag assignment(s) refer to "
                            "labels that no longer exist; they are kept in the "
                            "state file but ignored.")

    def save(self):
        """Write atomically. Returns None on success, else an error string."""
        data = {
            "version": STATE_VERSION,
            "updated": datetime.now().isoformat(timespec="seconds"),
            "tags": {b: self.blade_tags(b) for b in sorted(self.tags, key=qc._natural_key)},
            "assignments": {**self.orphans,
                            **dict(sorted(self.assign.items(),
                                          key=lambda kv: qc._natural_key(kv[0])))},
            "reviewed": sorted(self.reviewed, key=qc._natural_key),
        }
        tmp = self.path.with_name(self.path.name + ".tmp")
        for attempt in range(5):  # OneDrive can briefly lock the file
            try:
                tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
                os.replace(tmp, self.path)
                return None
            except OSError as exc:
                err = str(exc)
                time.sleep(0.2 * (attempt + 1))
        return err

    # -- queries ---------------------------------------------------------
    def blade_tags(self, blade):
        return sorted(self.tags.get(blade, []), key=qc._natural_key)

    def members(self, blade, tag):
        return [iid for iid, t in self.assign.items()
                if t == tag and self.blade_of.get(iid) == blade]

    def count(self, blade, tag):
        return len(self.members(blade, tag))

    def canonical(self, blade, tag):
        """Existing spelling of ``tag`` on this blade (case-insensitive)."""
        for t in self.tags.get(blade, []):
            if t.lower() == tag.lower():
                return t
        return None

    # -- edits -----------------------------------------------------------
    def add_tag(self, blade, tag):
        tag = tag.strip()
        if not TAG_RE.fullmatch(tag):
            raise ValueError(f"Tags must be alphanumeric, got {tag!r}")
        existing = self.canonical(blade, tag)
        if existing:
            return existing
        self.tags.setdefault(blade, []).append(tag)
        return tag

    def set_tag(self, iid, tag):
        tag = self.add_tag(self.blade_of[iid], tag)
        self.assign[iid] = tag
        return tag, self.save()

    def clear_tag(self, iid):
        self.assign.pop(iid, None)
        return self.save()

    def prune_unused(self, blade):
        """Drop this blade's tags that no label carries. Returns (removed, err)."""
        used = {t for iid, t in self.assign.items() if self.blade_of.get(iid) == blade}
        removed = [t for t in self.tags.get(blade, []) if t not in used]
        self.tags[blade] = [t for t in self.tags.get(blade, []) if t in used]
        return removed, self.save()

    def set_reviewed(self, blade, flag):
        (self.reviewed.add if flag else self.reviewed.discard)(blade)
        return self.save()


def feature_ids(inst, assign):
    """blade:tag for tagged labels, the label's own instance_id otherwise."""
    tags = inst["instance_id"].map(assign)
    return (inst["blade"] + ":" + tags.fillna("")).where(tags.notna(),
                                                          inst["instance_id"])


def export_csv(inst, store, path):
    """One row per label instance in the dataset, with its tag and feature id."""
    out = inst.copy()
    out["tag"] = out["instance_id"].map(store.assign).fillna("")
    out["feature_id"] = feature_ids(out, store.assign)
    g = out.groupby("feature_id")
    out["feature_size"] = g["instance_id"].transform("size")
    out["feature_n_frames"] = g["image_id"].transform("nunique")
    out["feature_n_labels"] = g["label"].transform("nunique")
    out["blade_reviewed"] = out["blade"].isin(store.reviewed)
    for c in ("xmin", "ymin", "xmax", "ymax", "poly_area"):
        out[c] = out[c].round(1)
    out = out[EXPORT_COLUMNS]
    out.to_csv(path, index=False)
    return out


def export_summary(out):
    n_tags = out.loc[out["tag"] != "", "feature_id"].nunique()
    mixed = out.loc[out["feature_n_labels"] > 1, "feature_id"].nunique()
    return (f"{len(out)} labels -> {out['feature_id'].nunique()} unique features "
            f"({(out['tag'] != '').sum()} labels grouped under {n_tags} tags; "
            f"{mixed} tag(s) mix different labels; "
            f"{out.loc[out['blade_reviewed'], 'blade'].nunique()} blade(s) "
            f"marked reviewed).")


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------

def _gui_imports():
    """Qt is imported lazily so the data layer works without a GUI."""
    global QtCore, QtGui, QtWidgets, Qt, FigureCanvasQTAgg, NavigationToolbar2QT
    global Figure, Polygon, MplPath, colormaps
    from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets
    from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                   NavigationToolbar2QT)
    from matplotlib.figure import Figure
    from matplotlib.patches import Polygon
    from matplotlib.path import Path as MplPath
    from matplotlib import colormaps
    Qt = QtCore.Qt


NONE_KEY = "__none__"
NEW_KEY = "__new__"

HELP_TEXT = (
    "<b>Keys</b>: ←/→ frame &middot; Home/End first/last frame &middot; "
    "PgUp/PgDn blade &middot; Esc deselect &middot; N new tag &middot; "
    "R re-apply last tag &middot; Del remove tag &middot; Z zoom to selection "
    "(full resolution) &middot; Ctrl+E export.<br>"
    "Click inside a polygon or on its label to select it; click again where "
    "polygons overlap to cycle through them. The toolbar's pan/zoom tools "
    "must be switched off to select.<br>"
    "Tags belong to one blade. Labels left untagged count as unique features. "
    "Every change is saved immediately."
)


def _make_dialog_class():
    class NewTagDialog(QtWidgets.QDialog):
        """Text field for a new alphanumeric tag, with Accept / Cancel."""

        def __init__(self, parent, blade, existing):
            super().__init__(parent)
            self.setWindowTitle("Add new tag")
            self.setModal(True)
            self.existing = {t.lower(): t for t in existing}

            lay = QtWidgets.QVBoxLayout(self)
            lay.addWidget(QtWidgets.QLabel(
                f"New tag for {blade} (letters and digits only):"))
            self.edit = QtWidgets.QLineEdit()
            self.edit.setMaxLength(32)
            self.edit.setPlaceholderText("e.g. LE1, LPS3, Dirt2")
            self.edit.setValidator(QtGui.QRegularExpressionValidator(
                QtCore.QRegularExpression(r"[A-Za-z0-9]*"), self))
            lay.addWidget(self.edit)
            self.hint = QtWidgets.QLabel(" ")
            self.hint.setStyleSheet("color: gray")
            lay.addWidget(self.hint)

            row = QtWidgets.QHBoxLayout()
            row.addStretch(1)
            self.accept_btn = QtWidgets.QPushButton("Accept")
            self.accept_btn.setDefault(True)
            cancel = QtWidgets.QPushButton("Cancel")
            row.addWidget(self.accept_btn)
            row.addWidget(cancel)
            lay.addLayout(row)

            self.accept_btn.clicked.connect(self.accept)
            cancel.clicked.connect(self.reject)
            self.edit.textChanged.connect(self._validate)
            self._validate("")
            self.setMinimumWidth(340)

        def _validate(self, text):
            self.accept_btn.setEnabled(bool(TAG_RE.fullmatch(text)))
            match = self.existing.get(text.lower()) if text else None
            self.hint.setText(f"'{match}' already exists on this blade and will "
                              "be applied." if match else " ")

        def tag(self):
            return self.edit.text().strip()

        @classmethod
        def get_tag(cls, parent, blade, existing):
            dlg = cls(parent, blade, existing)
            return dlg.tag() if dlg.exec() else None

    return NewTagDialog


def _tag_color(tag):
    cmap = colormaps["tab10"]
    return cmap(zlib.crc32(tag.encode()) % 10)


def _make_window_class():
    NewTagDialog = _make_dialog_class()
    QShortcut = getattr(QtGui, "QShortcut", None) or QtWidgets.QShortcut
    USER = Qt.ItemDataRole.UserRole

    class DedupWindow(QtWidgets.QMainWindow):
        dialog_class = NewTagDialog

        def __init__(self, index, inst, store, start_blade=None,
                     export_path=DEFAULT_EXPORT):
            super().__init__()
            self.index = index
            self.inst = inst
            self.store = store
            self.export_path = Path(export_path)
            self.paths = index.set_index("image_id")
            self.rec = inst.set_index("instance_id")
            self.by_image = {k: g for k, g in inst.groupby("image_id", sort=False)}
            self.blades = list(dict.fromkeys(index["blade"]))
            self.blade_idx = 0
            self.frames, self.frame_idx = [], 0
            self.selected = None
            self.artists = {}
            self.full = (1, 1)
            self.region_artist = None
            self.zoomed = False
            self.last_tag = {}
            self.labelled_only = False
            self.show_text = True
            self._cache = OrderedDict()
            self._pool = ThreadPoolExecutor(max_workers=2)
            cmap = colormaps["tab20"]
            self.class_colors = {lab: cmap(i % 20) for i, lab
                                 in enumerate(sorted(inst["label"].unique()))}

            self._build_ui()
            self._build_shortcuts()
            start = 0
            if start_blade is not None and f"Blade_{start_blade}" in self.blades:
                start = self.blades.index(f"Blade_{start_blade}")
            self.set_blade(start)
            if store.warning:
                QtWidgets.QMessageBox.warning(self, "Tag state", store.warning)

        # ---------------------------------------------------------- layout
        def _button(self, text, slot, tip=None):
            b = QtWidgets.QPushButton(text)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            # clicked() passes a `checked` bool; drop it so slots with optional
            # arguments (export(path=None)) are called with their defaults.
            b.clicked.connect(lambda _checked=False: slot())
            if tip:
                b.setToolTip(tip)
            return b

        def _build_ui(self):
            self.setWindowTitle("Blade30 de-duplication tagger")
            self.resize(1600, 950)

            viewer = QtWidgets.QWidget()
            vlay = QtWidgets.QVBoxLayout(viewer)
            vlay.setContentsMargins(4, 4, 4, 4)

            nav = QtWidgets.QHBoxLayout()
            self.blade_combo = QtWidgets.QComboBox()
            self.blade_combo.setMinimumWidth(300)
            self.blade_combo.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
            self.blade_combo.activated.connect(self.set_blade)
            nav.addWidget(QtWidgets.QLabel("Blade:"))
            nav.addWidget(self.blade_combo)
            nav.addWidget(self._button("◀ Blade", lambda: self.set_blade(self.blade_idx - 1), "PgUp"))
            nav.addWidget(self._button("Blade ▶", lambda: self.set_blade(self.blade_idx + 1), "PgDn"))
            nav.addSpacing(16)
            nav.addWidget(self._button("◀ Frame", lambda: self.step(-1), "Left arrow"))
            nav.addWidget(self._button("Frame ▶", lambda: self.step(+1), "Right arrow"))
            nav.addSpacing(16)
            self.labelled_cb = QtWidgets.QCheckBox("Labelled frames only")
            self.labelled_cb.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.labelled_cb.toggled.connect(self._toggle_labelled)
            self.text_cb = QtWidgets.QCheckBox("Label text")
            self.text_cb.setChecked(True)
            self.text_cb.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.text_cb.toggled.connect(self._toggle_text)
            nav.addWidget(self.labelled_cb)
            nav.addWidget(self.text_cb)
            nav.addStretch(1)
            nav.addWidget(self._button("Export CSV…", self.export, "Ctrl+E"))
            vlay.addLayout(nav)

            self.header = QtWidgets.QLabel()
            self.header.setStyleSheet("font-weight: bold; padding: 2px")
            vlay.addWidget(self.header)

            self.fig = Figure(facecolor="#202020")
            self.canvas = FigureCanvasQTAgg(self.fig)
            self.ax = self.fig.add_axes([0, 0, 1, 1])
            self.canvas.mpl_connect("button_press_event", self._on_press)
            self.toolbar = NavigationToolbar2QT(self.canvas, viewer)
            vlay.addWidget(self.toolbar)
            vlay.addWidget(self.canvas, 1)

            self.tabs = QtWidgets.QTabWidget()
            self.tabs.setMinimumWidth(400)
            self.tabs.addTab(self._build_tag_tab(), "Tagging")
            self.tabs.addTab(self._build_summary_tab(), "Blade summary")

            split = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
            split.addWidget(viewer)
            split.addWidget(self.tabs)
            split.setStretchFactor(0, 1)
            split.setSizes([1180, 420])
            self.setCentralWidget(split)

        def _build_tag_tab(self):
            w = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(w)

            box = QtWidgets.QGroupBox("Selected label")
            bl = QtWidgets.QVBoxLayout(box)
            self.sel_info = QtWidgets.QLabel()
            self.sel_info.setWordWrap(True)
            self.sel_info.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse)
            bl.addWidget(self.sel_info)

            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("Tag:"))
            self.tag_combo = QtWidgets.QComboBox()
            self.tag_combo.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                                         QtWidgets.QSizePolicy.Policy.Fixed)
            self.tag_combo.activated.connect(self._on_tag_chosen)
            self.remove_btn = self._button("Remove tag", self.remove_tag, "Del")
            row.addWidget(self.tag_combo, 1)
            row.addWidget(self.remove_btn)
            bl.addLayout(row)

            bl.addWidget(QtWidgets.QLabel(
                "Other labels with this tag (double-click to jump):"))
            self.members = QtWidgets.QListWidget()
            self.members.itemDoubleClicked.connect(
                lambda item: self._defer(self.jump_to, item.data(USER)))
            bl.addWidget(self.members)
            lay.addWidget(box, 3)

            fbox = QtWidgets.QGroupBox("Labels in this frame (click to select)")
            fl = QtWidgets.QVBoxLayout(fbox)
            self.frame_list = QtWidgets.QListWidget()
            self.frame_list.itemClicked.connect(
                lambda item: self._defer(self.select, item.data(USER)))
            fl.addWidget(self.frame_list)
            lay.addWidget(fbox, 2)

            helptext = QtWidgets.QLabel(HELP_TEXT)
            helptext.setWordWrap(True)
            helptext.setStyleSheet("color: gray; font-size: 11px")
            lay.addWidget(helptext)
            return w

        def _table(self, headers):
            t = QtWidgets.QTableWidget(0, len(headers))
            t.setHorizontalHeaderLabels(headers)
            t.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
            t.verticalHeader().setVisible(False)
            hh = t.horizontalHeader()
            hh.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
            for c in range(1, len(headers)):
                hh.setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
            return t

        def _build_summary_tab(self):
            w = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(w)
            self.sum_label = QtWidgets.QLabel()
            self.sum_label.setWordWrap(True)
            lay.addWidget(self.sum_label)
            self.reviewed_cb = QtWidgets.QCheckBox("Mark this blade as reviewed")
            self.reviewed_cb.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.reviewed_cb.toggled.connect(self._toggle_reviewed)
            lay.addWidget(self.reviewed_cb)

            lay.addWidget(QtWidgets.QLabel("<b>Labels on this blade</b>"))
            self.class_table = self._table(["Label", "Labels", "Unique"])
            lay.addWidget(self.class_table, 2)

            lay.addWidget(QtWidgets.QLabel(
                "<b>Tags on this blade</b> (double-click to jump to the first label)"))
            self.tag_table = self._table(["Tag", "Labels", "Frames", "Label classes"])
            self.tag_table.horizontalHeader().setSectionResizeMode(
                0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
            self.tag_table.horizontalHeader().setSectionResizeMode(
                3, QtWidgets.QHeaderView.ResizeMode.Stretch)
            self.tag_table.cellDoubleClicked.connect(self._jump_to_tag_row)
            lay.addWidget(self.tag_table, 2)
            prune = QtWidgets.QHBoxLayout()
            prune.addStretch(1)
            prune.addWidget(self._button(
                "Delete unused tags", self.prune_tags,
                "Remove tags with 0 labels from this blade's drop-down"))
            lay.addLayout(prune)

            note = QtWidgets.QLabel(
                "A tag whose labels use different classes is counted once in "
                "each of those classes in the 'Unique' column; such tags are "
                "marked ⚠.")
            note.setWordWrap(True)
            note.setStyleSheet("color: gray; font-size: 11px")
            lay.addWidget(note)
            self.global_label = QtWidgets.QLabel()
            self.global_label.setWordWrap(True)
            lay.addWidget(self.global_label)
            return w

        def _build_shortcuts(self):
            binds = {
                "Left": lambda: self.step(-1),
                "Right": lambda: self.step(+1),
                "Home": lambda: self.goto_frame(0),
                "End": lambda: self.goto_frame(len(self.frames) - 1),
                "PgUp": lambda: self.set_blade(self.blade_idx - 1),
                "PgDown": lambda: self.set_blade(self.blade_idx + 1),
                "Delete": self.remove_tag,
                "Backspace": self.remove_tag,
                "Escape": lambda: self.select(None),
                "N": self.new_tag_for_selection,
                "R": self.repeat_last_tag,
                "Z": self.toggle_zoom,
                "Ctrl+E": self.export,
            }
            self._shortcuts = []
            for key, fn in binds.items():
                sc = QShortcut(QtGui.QKeySequence(key), self)
                sc.activated.connect(fn)
                self._shortcuts.append(sc)

        def _defer(self, fn, *args):
            # Lists are rebuilt by these calls; never do that inside their own
            # click signal.
            QtCore.QTimer.singleShot(0, lambda: fn(*args))

        # ---------------------------------------------------------- state
        @property
        def blade(self):
            return self.blades[self.blade_idx]

        def _blade_text(self, blade):
            n_img = int((self.index["blade"] == blade).sum())
            n_lab = int((self.inst["blade"] == blade).sum())
            mark = "✓ " if blade in self.store.reviewed else ""
            return f"{mark}{blade}  —  {n_img} frames, {n_lab} labels"

        def _refresh_blade_combo(self):
            self.blade_combo.blockSignals(True)
            if self.blade_combo.count() != len(self.blades):
                self.blade_combo.clear()
                self.blade_combo.addItems([self._blade_text(b) for b in self.blades])
            else:
                for i, b in enumerate(self.blades):
                    self.blade_combo.setItemText(i, self._blade_text(b))
            self.blade_combo.setCurrentIndex(self.blade_idx)
            self.blade_combo.blockSignals(False)

        def set_blade(self, i, keep_image=None):
            self.blade_idx = i % len(self.blades)
            imgs = self.index.loc[self.index["blade"] == self.blade,
                                  "image_id"].tolist()
            if self.labelled_only:
                imgs = [x for x in imgs if x in self.by_image]
            self.frames = imgs
            self.frame_idx = 0
            if keep_image is not None and imgs:
                if keep_image in imgs:
                    self.frame_idx = imgs.index(keep_image)
                else:  # nearest following frame in blade order
                    order = self.index["image_id"].tolist()
                    pos = order.index(keep_image)
                    later = [j for j, x in enumerate(imgs) if order.index(x) > pos]
                    self.frame_idx = later[0] if later else len(imgs) - 1
            self._refresh_blade_combo()
            self.reviewed_cb.blockSignals(True)
            self.reviewed_cb.setChecked(self.blade in self.store.reviewed)
            self.reviewed_cb.blockSignals(False)
            self.render_frame()
            self.refresh_summary()

        def step(self, d):
            if not self.frames:
                return
            j = self.frame_idx + d
            if not 0 <= j < len(self.frames):
                self.statusBar().showMessage(
                    f"{'First' if j < 0 else 'Last'} frame of {self.blade} "
                    f"— PgUp/PgDn changes blade.", 4000)
                return
            self.frame_idx = j
            self.render_frame()

        def goto_frame(self, j):
            if self.frames:
                self.frame_idx = max(0, min(j, len(self.frames) - 1))
                self.render_frame()

        def jump_to(self, iid):
            if iid not in self.rec.index:
                return
            r = self.rec.loc[iid]
            b = self.blades.index(r["blade"])
            if b != self.blade_idx:
                self.set_blade(b)
            self.frame_idx = self.frames.index(r["image_id"])
            self.render_frame()
            self.select(iid)

        # ---------------------------------------------------------- images
        def _future(self, path):
            fut = self._cache.get(path)
            if fut is None:
                fut = self._pool.submit(qc._load_display, path, MAX_SIDE)
                self._cache[path] = fut
                while len(self._cache) > 8:
                    self._cache.popitem(last=False)
            else:
                self._cache.move_to_end(path)
            return fut

        def _prefetch(self):
            for d in (1, 2, -1):
                j = self.frame_idx + d
                if 0 <= j < len(self.frames):
                    self._future(self.paths.loc[self.frames[j], "img_path"])

        # ---------------------------------------------------------- drawing
        def render_frame(self):
            self.ax.clear()
            self.ax.set_axis_off()
            self.artists = {}
            self.region_artist = None
            self.zoomed = False
            self.selected = None

            if not self.frames:
                self.ax.text(0.5, 0.5, f"{self.blade} has no labelled frames",
                             color="white", ha="center", transform=self.ax.transAxes)
                self.header.setText(f"{self.blade}: no frames to show")
                self._refresh_frame_list()
                self._refresh_tag_panel()
                self.canvas.draw_idle()
                return

            image_id = self.frames[self.frame_idx]
            rec = self.paths.loc[image_id]
            try:
                img, full = self._future(rec["img_path"]).result()
            except OSError as exc:
                self.ax.text(0.5, 0.5, f"cannot open {image_id}\n{exc}",
                             color="white", ha="center", transform=self.ax.transAxes)
                full = (1, 1)
                img = None
            self.full = full
            W, H = full
            if img is not None:
                self.ax.imshow(img, extent=(0, W, H, 0), zorder=0,
                               interpolation="antialiased")
            self.ax.set_xlim(0, W)
            self.ax.set_ylim(H, 0)

            rows = self.by_image.get(image_id)
            if rows is not None:
                for r in rows.itertuples(index=False):
                    if len(r.points) < 2:
                        continue
                    patch = Polygon(r.points, closed=True, zorder=2)
                    self.ax.add_patch(patch)
                    # Keep the label inside the frame: drop it below the top
                    # edge and right-align it near the right edge, otherwise
                    # it is clipped away and cannot be clicked.
                    near_top = r.ymin < 0.04 * H
                    near_right = r.xmin > 0.7 * W
                    text = self.ax.text(
                        min(r.xmax, W) if near_right else max(r.xmin, 0),
                        max(r.ymin, 0), "", fontsize=8,
                        va="top" if near_top else "bottom",
                        ha="right" if near_right else "left",
                        clip_on=True, zorder=4,
                        bbox=dict(pad=1.5, edgecolor="none"))
                    self.artists[r.instance_id] = SimpleNamespace(
                        patch=patch, text=text, path=MplPath(r.points),
                        area=r.poly_area, label=r.label, shape_idx=r.shape_idx,
                        row=r)
            self.toolbar.update()  # reset the pan/zoom history for this frame

            n = len(self.artists)
            json_note = "" if rec["json_path"] else "   (no JSON: unannotated frame)"
            self.header.setText(
                f"{self.blade}   ·   image {self.frame_idx + 1} / {len(self.frames)}"
                f"   ·   {Path(rec['img_path']).name}   ({W}×{H})"
                f"   ·   {n} label{'s' if n != 1 else ''}{json_note}")
            self._refresh_frame_list()
            self.update_styles()
            self._refresh_tag_panel()
            self._prefetch()

        def update_styles(self):
            assign = self.store.assign
            sel_tag = assign.get(self.selected) if self.selected else None
            for iid, a in self.artists.items():
                tag = assign.get(iid)
                color = _tag_color(tag) if tag else self.class_colors.get(a.label, (1, 0, 0, 1))
                selected = iid == self.selected
                sibling = bool(tag) and tag == sel_tag and not selected
                a.patch.set_edgecolor("yellow" if selected else color)
                a.patch.set_facecolor((1, 1, 0, 0.22) if selected else (*color[:3], 0.15))
                a.patch.set_linewidth(3.5 if selected else 2.6 if (tag or sibling) else 1.5)
                a.patch.set_linestyle("--" if sibling else "-")
                a.patch.set_zorder(3 if selected else 2)
                a.text.set_text(f"#{a.shape_idx} {a.label}" + (f"   [{tag}]" if tag else ""))
                a.text.get_bbox_patch().set_facecolor("yellow" if selected else color)
                a.text.set_color("black" if selected else "white")
                a.text.set_fontweight("bold" if tag else "normal")
                a.text.set_visible(self.show_text or selected)
            self.canvas.draw_idle()

        # ---------------------------------------------------------- selection
        def _on_press(self, event):
            if event.button != 1 or self.toolbar.mode != "":
                return
            # Labels drawn last sit on top, so test them last-first.
            for iid, a in reversed(list(self.artists.items())):
                if a.text.get_visible() and a.text.contains(event)[0]:
                    self.select(iid)
                    return
            if event.inaxes is not self.ax:
                return
            x, y = event.xdata, event.ydata
            hits = [iid for _, iid in sorted(
                (a.area, iid) for iid, a in self.artists.items()
                if a.path.contains_point((x, y)))]
            if not hits:
                self.select(None)
            elif self.selected in hits and len(hits) > 1:
                self.select(hits[(hits.index(self.selected) + 1) % len(hits)])
            else:
                self.select(hits[0])

        def select(self, iid):
            if iid is not None and iid not in self.artists:
                iid = None
            self.selected = iid
            self.update_styles()
            self._refresh_tag_panel()
            self._refresh_frame_list()

        def _refresh_frame_list(self):
            self.frame_list.blockSignals(True)
            self.frame_list.clear()
            for iid, a in sorted(self.artists.items(), key=lambda kv: kv[1].shape_idx):
                tag = self.store.assign.get(iid)
                item = QtWidgets.QListWidgetItem(
                    f"#{a.shape_idx}  {a.label}" + (f"    [{tag}]" if tag else ""))
                item.setData(USER, iid)
                self.frame_list.addItem(item)
                if iid == self.selected:
                    self.frame_list.setCurrentItem(item)
            self.frame_list.blockSignals(False)

        def _refresh_tag_panel(self):
            iid = self.selected
            self.tag_combo.blockSignals(True)
            self.tag_combo.clear()
            self.members.clear()
            if iid is None:
                self.sel_info.setText("No label selected.<br>Click inside a polygon "
                                      "or on its label in the image.")
                self.tag_combo.addItem("— select a label first —", NONE_KEY)
                self.tag_combo.setEnabled(False)
                self.remove_btn.setEnabled(False)
                self.tag_combo.blockSignals(False)
                return

            r = self.rec.loc[iid]
            tag = self.store.assign.get(iid)
            self.sel_info.setText(
                f"<b>{r['label']}</b><br>"
                f"{r['blade']} &middot; frame {r['frame']} &middot; polygon #{r['shape_idx']}"
                f"<br><span style='color:gray'>{r['image']}<br>"
                f"raw label: {r['label_raw']} &middot; area {r['poly_area']:,.0f} px²"
                + (f"<br>corrected: {r['correction']}" if r.get("correction") else "")
                + f"</span><br>Tag: <b>{tag or 'none (unique)'}</b>")
            self.tag_combo.addItem("— no tag (unique) —", NONE_KEY)
            for t in self.store.blade_tags(self.blade):
                n = self.store.count(self.blade, t)
                self.tag_combo.addItem(f"{t}    ({n} label{'s' if n != 1 else ''})", t)
            self.tag_combo.insertSeparator(self.tag_combo.count())
            self.tag_combo.addItem("Add new tag…", NEW_KEY)
            self.tag_combo.setCurrentIndex(max(self.tag_combo.findData(tag), 0) if tag else 0)
            self.tag_combo.setEnabled(True)
            self.remove_btn.setEnabled(bool(tag))
            self.tag_combo.blockSignals(False)

            if tag:
                others = [m for m in self.store.members(self.blade, tag) if m != iid]
                others.sort(key=lambda m: (self.rec.at[m, "frame"], self.rec.at[m, "shape_idx"]))
                for m in others:
                    rm = self.rec.loc[m]
                    here = "  (this frame)" if rm["image_id"] == self.frames[self.frame_idx] else ""
                    item = QtWidgets.QListWidgetItem(
                        f"frame {rm['frame']:>3}   #{rm['shape_idx']}   {rm['label']}{here}")
                    item.setData(USER, m)
                    self.members.addItem(item)

        # ---------------------------------------------------------- tagging
        def _on_tag_chosen(self, i):
            if self.selected is None:
                return
            data = self.tag_combo.itemData(i)
            if data == NEW_KEY:
                self.new_tag_for_selection()
            elif data == NONE_KEY:
                self.remove_tag()
            elif data:
                self.apply_tag(data)

        def new_tag_for_selection(self):
            if self.selected is None:
                self.statusBar().showMessage("Select a label first.", 3000)
                return
            tag = self.dialog_class.get_tag(self, self.blade,
                                            self.store.blade_tags(self.blade))
            if tag:
                self.apply_tag(tag)
            else:
                self._refresh_tag_panel()  # put the drop-down back

        def apply_tag(self, tag):
            if self.selected is None:
                return
            tag, err = self.store.set_tag(self.selected, tag)
            self.last_tag[self.blade] = tag
            self._after_change(f"Tagged #{self.artists[self.selected].shape_idx} as {tag}", err)

        def repeat_last_tag(self):
            tag = self.last_tag.get(self.blade)
            if self.selected is None or not tag:
                self.statusBar().showMessage(
                    "Select a label, and tag something on this blade first.", 3000)
                return
            self.apply_tag(tag)

        def remove_tag(self):
            if self.selected is None or self.selected not in self.store.assign:
                return
            err = self.store.clear_tag(self.selected)
            self._after_change("Tag removed", err)

        def _after_change(self, msg, err):
            self.update_styles()
            self._refresh_tag_panel()
            self._refresh_frame_list()
            self.refresh_summary()
            if err:
                QtWidgets.QMessageBox.warning(
                    self, "Save failed",
                    f"Could not write {self.store.path}:\n{err}\n\nThe change is "
                    "kept in memory; it will be saved with the next change.")
            else:
                self.statusBar().showMessage(f"{msg} — saved to {self.store.path.name}", 4000)

        # ---------------------------------------------------------- zoom
        def toggle_zoom(self):
            W, H = self.full
            if self.zoomed:
                if self.region_artist is not None:
                    self.region_artist.remove()
                    self.region_artist = None
                self.ax.set_xlim(0, W)
                self.ax.set_ylim(H, 0)
                self.zoomed = False
            elif self.selected is not None:
                r = self.rec.loc[self.selected]
                window = qc._crop_window([r.to_dict()], self.full, pad=0.6)
                path = self.paths.loc[r["image_id"], "img_path"]
                self.statusBar().showMessage("Loading full-resolution crop…")
                QtWidgets.QApplication.processEvents()
                region, (x0, y0, x1, y1) = qc._load_region(path, window, max_side=1600)
                self.region_artist = self.ax.imshow(
                    region, extent=(x0, x1, y1, y0), zorder=1, interpolation="antialiased")
                self.ax.set_xlim(window[0], window[2])
                self.ax.set_ylim(window[3], window[1])
                self.zoomed = True
                self.statusBar().showMessage("Zoomed to selection (Z to zoom out)", 3000)
            else:
                self.statusBar().showMessage("Select a label to zoom to it.", 3000)
                return
            self.canvas.draw_idle()

        # ---------------------------------------------------------- summary
        def refresh_summary(self):
            blade = self.blade
            sub = self.inst[self.inst["blade"] == blade]
            assign = self.store.assign
            feat = feature_ids(sub, assign)
            tags = sub["instance_id"].map(assign)
            n_frames = int((self.index["blade"] == blade).sum())
            self.sum_label.setText(
                f"<b>{blade}</b>: {n_frames} frames ({sub['image_id'].nunique()} "
                f"labelled), {len(sub)} labels<br>"
                f"<b>{feat.nunique()} unique features</b> — {int(tags.notna().sum())} "
                f"labels grouped under {tags.nunique()} tag(s), "
                f"{int(tags.isna().sum())} untagged (each unique).")

            table = (pd.DataFrame({"label": sub["label"], "feat": feat})
                     .groupby("label")
                     .agg(n=("feat", "size"), unique=("feat", "nunique"))
                     .sort_values("n", ascending=False))
            self._fill(self.class_table,
                       [(lab, int(r["n"]), int(r["unique"]))
                        for lab, r in table.iterrows()])

            rows, self._tag_rows = [], []
            for t in self.store.blade_tags(blade):
                mem = sub[sub["instance_id"].isin(self.store.members(blade, t))]
                labs = sorted(mem["label"].unique())
                rows.append((t, len(mem), mem["image_id"].nunique(),
                             ("⚠ " if len(labs) > 1 else "") + ", ".join(labs)))
                first = mem.sort_values(["frame", "shape_idx"])["instance_id"]
                self._tag_rows.append(first.iloc[0] if len(first) else None)
            self._fill(self.tag_table, rows)

            all_feat = feature_ids(self.inst, assign)
            self.global_label.setText(
                f"<span style='color:gray'>Whole dataset: {len(assign)} of "
                f"{len(self.inst)} labels tagged · {all_feat.nunique()} unique "
                f"features so far · {len(self.store.reviewed)} of "
                f"{len(self.blades)} blades marked reviewed</span>")

        @staticmethod
        def _fill(table, rows):
            table.setRowCount(len(rows))
            for i, row in enumerate(rows):
                for j, val in enumerate(row):
                    item = QtWidgets.QTableWidgetItem(str(val))
                    if j > 0 and str(val).isdigit():
                        item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                              | Qt.AlignmentFlag.AlignVCenter)
                    table.setItem(i, j, item)

        def prune_tags(self):
            removed, err = self.store.prune_unused(self.blade)
            self._after_change(f"Deleted {len(removed)} unused tag(s)"
                               + (f": {', '.join(removed)}" if removed else ""), err)

        def _jump_to_tag_row(self, row, _col):
            if 0 <= row < len(self._tag_rows) and self._tag_rows[row]:
                self._defer(self.jump_to, self._tag_rows[row])

        # ---------------------------------------------------------- toggles
        def _toggle_labelled(self, flag):
            current = self.frames[self.frame_idx] if self.frames else None
            self.labelled_only = flag
            self.set_blade(self.blade_idx, keep_image=current)

        def _toggle_text(self, flag):
            self.show_text = flag
            self.update_styles()

        def _toggle_reviewed(self, flag):
            err = self.store.set_reviewed(self.blade, flag)
            self._refresh_blade_combo()
            self.refresh_summary()
            if err:
                QtWidgets.QMessageBox.warning(self, "Save failed", err)

        # ---------------------------------------------------------- export
        def export(self, path=None):
            if path is None:
                path, _ = QtWidgets.QFileDialog.getSaveFileName(
                    self, "Export de-duplication CSV", str(self.export_path),
                    "CSV files (*.csv)")
                if not path:
                    return None
            try:
                out = export_csv(self.inst, self.store, path)
            except PermissionError:
                QtWidgets.QMessageBox.warning(
                    self, "Export failed",
                    f"Could not write {path}.\nIs it open in Excel? Close it and "
                    "export again.")
                return None
            self.export_path = Path(path)
            msg = f"Wrote {path}\n\n{export_summary(out)}"
            self.statusBar().showMessage(f"Exported {len(out)} rows to {Path(path).name}", 6000)
            if not getattr(self, "_quiet", False):
                QtWidgets.QMessageBox.information(self, "Export complete", msg)
            return out

        def closeEvent(self, event):
            self.store.save()
            self._pool.shutdown(wait=False, cancel_futures=True)
            super().closeEvent(event)

    return DedupWindow


def build_window(index, inst, store, start_blade=None, export_path=DEFAULT_EXPORT):
    """Create the QApplication (if needed) and the tagger window."""
    _gui_imports()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = _make_window_class()(index, inst, store, start_blade=start_blade,
                               export_path=export_path)
    return app, win


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--root", default=str(qc.DEFAULT_ROOT),
                   help=f"dataset root holding Blade_N/ (default: {qc.DEFAULT_ROOT})")
    p.add_argument("--state", default=str(DEFAULT_STATE),
                   help=f"autosaved tag file (default: {DEFAULT_STATE})")
    p.add_argument("--blade", type=int, help="blade number to open first")
    p.add_argument("--export", metavar="CSV",
                   help="write the export CSV from the saved tags and exit (no GUI)")
    args = p.parse_args(argv)

    index = qc.load_index(args.root)
    df = qc.load_annotations(index)
    inst = instance_table(df, index)
    store = TagStore(args.state, inst)
    if store.warning:
        print("Warning:", store.warning)

    if args.export:
        out = export_csv(inst, store, args.export)
        print(f"Wrote {args.export}: {export_summary(out)}")
        return 0

    app, win = build_window(index, inst, store, start_blade=args.blade)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
