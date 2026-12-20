"""Shared helpers for the VisDrone2019-MOT scripts: config loading and annotation parsing.

VisDrone-MOT annotation line (one object in one frame):
    frame, target_id, left, top, width, height, score, category, truncation, occlusion
  score    1 = evaluated, 0 = ignored
  category 0 = ignored region, 1-10 = the ten object classes (YOLO ID = category - 1), 11 = others
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parent
PATH_KEYS = ("mot_root", "weights", "out_dir")

# Column indices in an annotation array
FRAME, TID, X, Y, W, H, SCORE, CAT = range(8)

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def parse_overrides(pairs):
    """['imgsz=1280', 'split=test-dev'] -> {'imgsz': 1280, 'split': 'test-dev'} (values parsed as YAML)."""
    out = {}
    for kv in pairs:
        if "=" not in kv:
            raise SystemExit(f"Override must be key=value, got: {kv!r}")
        k, v = kv.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def resolve(p):
    p = Path(p).expanduser()
    return p if p.is_absolute() else (REPO / p).resolve()


def load_config(path, overrides=()):
    cfg = yaml.safe_load(resolve(path).read_text()) or {}
    cfg.update(parse_overrides(overrides))
    for k in PATH_KEYS:
        if cfg.get(k):
            cfg[k] = resolve(cfg[k])
    return cfg


def split_dir(cfg, split=None):
    return Path(cfg["mot_root"]) / f"VisDrone2019-MOT-{split or cfg['split']}"


def list_sequences(cfg, split=None):
    seq_root = split_dir(cfg, split) / "sequences"
    if not seq_root.is_dir():
        raise SystemExit(f"Sequence folder not found: {seq_root}")
    names = cfg.get("sequences") if split is None else None
    names = names or sorted(d.name for d in seq_root.iterdir() if d.is_dir())
    return seq_root, names


def run_name(cfg):
    """Output-folder name, built as sot_track.py builds it: <detector run>_<tracker>_<split>,
    e.g. yolov8n_1024_bytetrack_val. ONNX weights add _onnx, so they don't overwrite the best.pt results."""
    if cfg.get("run_name"):
        return cfg["run_name"]
    w = Path(cfg["weights"])
    # runs/visdrone/yolov8n_1024/weights/best.pt -> yolov8n_1024 (the train.py run); a plain yolov8n.pt -> yolov8n
    detector = w.parent.parent.name if w.parent.name == "weights" else w.stem
    if f"_{cfg['imgsz']}_" not in f"{detector}_":    # yolov8n_640 and yolov8n_640_mot both say 640 already
        detector += f"_img{cfg['imgsz']}"      # tracking at an image size the run name doesn't already say
    if w.suffix == ".onnx":
        detector += "_onnx"
    tracker = Path(cfg.get("tracker", "bytetrack.yaml")).stem      # bytetrack.yaml -> bytetrack
    return f"{detector}_{tracker}_{cfg['split']}"


def read_annotations(txt):
    """Parse a VisDrone-MOT annotation file into an (N, 10) float array. Tolerates trailing commas."""
    rows = []
    for line in Path(txt).read_text().splitlines():
        vals = [v for v in line.strip().split(",") if v.strip() != ""]
        if len(vals) >= 8:
            vals = [float(v) for v in vals[:10]]
            rows.append(vals + [0.0] * (10 - len(vals)))
    return np.asarray(rows, dtype=float).reshape(-1, 10)


def ioa(boxes, regions):
    """For each box (x, y, w, h), the largest fraction of its area inside any one region (x, y, w, h)."""
    if len(boxes) == 0 or len(regions) == 0:
        return np.zeros(len(boxes))
    bx1, by1 = boxes[:, 0:1], boxes[:, 1:2]
    bx2, by2 = bx1 + boxes[:, 2:3], by1 + boxes[:, 3:4]
    rx1, ry1 = regions[:, 0], regions[:, 1]
    rx2, ry2 = rx1 + regions[:, 2], ry1 + regions[:, 3]
    iw = np.clip(np.minimum(bx2, rx2) - np.maximum(bx1, rx1), 0, None)
    ih = np.clip(np.minimum(by2, ry2) - np.maximum(by1, ry1), 0, None)
    area = np.clip(boxes[:, 2:3] * boxes[:, 3:4], 1e-9, None)
    return (iw * ih / area).max(axis=1)


def drop_in_ignored(rows, regions_by_frame, thr):
    """Remove rows (MOT layout: frame, id, x, y, w, h, ...) lying >= thr inside an ignored region of their frame."""
    if len(rows) == 0 or not regions_by_frame:
        return rows
    keep = np.ones(len(rows), dtype=bool)
    for f in np.unique(rows[:, FRAME]).astype(int):
        regions = regions_by_frame.get(f)
        if regions is None:
            continue
        idx = np.flatnonzero(rows[:, FRAME] == f)
        keep[idx] = ioa(rows[idx, X:H + 1], regions) < thr
    return rows[keep]


def ignored_regions(ann):
    """{frame: (k, 4) array of ignored-region boxes} from an annotation array."""
    reg = ann[ann[:, CAT] == 0]
    return {int(f): reg[reg[:, FRAME] == f, X:H + 1] for f in np.unique(reg[:, FRAME])}


def iou_matrix(a, b):
    """IoU of every box in a with every box in b; boxes are rows of (x, y, w, h). Returns (len(a), len(b))."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    iw = np.clip(np.minimum(a[:, 0:1] + a[:, 2:3], b[:, 0] + b[:, 2]) - np.maximum(a[:, 0:1], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, 1:2] + a[:, 3:4], b[:, 1] + b[:, 3]) - np.maximum(a[:, 1:2], b[:, 1]), 0, None)
    inter = iw * ih
    return inter / np.clip(a[:, 2:3] * a[:, 3:4] + b[:, 2] * b[:, 3] - inter, 1e-9, None)


def rows_by_frame(rows, n_frames):
    """Split annotation rows into a list with one (k, 10) array per frame 1..n_frames (empty where none)."""
    rows = rows[np.argsort(rows[:, FRAME], kind="stable")]
    cuts = np.searchsorted(rows[:, FRAME], np.arange(1, n_frames + 2))
    return [rows[cuts[i]:cuts[i + 1]] for i in range(n_frames)]


# ------------------------------------------------------------------ which model produced a result

def weights_fingerprint(weights):
    """Identify the exact model in a weights file, so a result can be checked against the file now at that path.
    weights_id: first 10 hex digits of the file's SHA-1 (any retraining changes it);
    weights_epochs, weights_trained: from the train.py run folder it sits in (args.yaml, run_summary.json),
    when there is one; otherwise None and the file's modification time."""
    w = Path(weights)
    fp = {"weights_id": hashlib.sha1(w.read_bytes()).hexdigest()[:10], "weights_epochs": None,
          "weights_trained": datetime.fromtimestamp(w.stat().st_mtime).isoformat(timespec="seconds")}
    run_dir = w.parent.parent if w.parent.name == "weights" else None     # .../<run>/weights/best.pt -> <run>
    if run_dir and (run_dir / "args.yaml").exists():
        fp["weights_epochs"] = yaml.safe_load((run_dir / "args.yaml").read_text()).get("epochs")
    if run_dir and (run_dir / "run_summary.json").exists():
        fp["weights_trained"] = json.loads((run_dir / "run_summary.json").read_text()).get("recorded_at",
                                                                                          fp["weights_trained"])
    return fp


# ------------------------------------------------------------------ the experiments table (results/mot/experiments.*)

EXPERIMENT_COLS = ["run", "split", "epochs", "weights_id", "mAP50", "mAP50_95", "HOTA", "DetA", "AssA",
                   "MOTA", "IDF1", "IDSW", "fps"]                       # columns of experiments.md, in order


def update_experiments(out_dir, add=None, remove_runs=()):
    """Rewrite <out_dir>/experiments.csv and experiments.md: drop the rows of remove_runs, replace the row of
    the same run as `add` (a summary dict from mot_track.py), and add `add`. Rows are sorted by split, then run."""
    table = Path(out_dir) / "experiments.csv"
    rows = pd.read_csv(table) if table.exists() else pd.DataFrame(columns=["run"])
    drop = set(remove_runs) | ({add["run"]} if add else set())
    rows = rows[~rows["run"].isin(drop)]
    if add:
        rows = pd.concat([rows, pd.DataFrame([add])], ignore_index=True)
    if rows.empty:                                       # nothing left: no table
        table.unlink(missing_ok=True)
        table.with_suffix(".md").unlink(missing_ok=True)
        return table
    rows = rows.sort_values(["split", "run"])
    rows.to_csv(table, index=False)

    def cell(col, v):                                    # one formatted table cell; '–' where a value is missing
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "–"
        if col in ("epochs", "IDSW"):
            return str(int(v))
        if col == "fps":
            return f"{v:.1f}"
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    cols = [c for c in EXPERIMENT_COLS if c in rows.columns]
    shown = pd.DataFrame({c: [cell(c, v) for v in rows[c]] for c in cols})
    table.with_suffix(".md").write_text(shown.to_markdown(index=False, disable_numparse=True,
                                                          colalign=["left"] * 2 + ["right"] * (len(cols) - 2))
                                        + "\n")
    return table
