"""Shared helpers for the VisDrone2019-MOT scripts: config loading and annotation parsing.

VisDrone-MOT annotation line (one object in one frame):
    frame, target_id, left, top, width, height, score, category, truncation, occlusion
  score    1 = evaluated, 0 = ignored
  category 0 = ignored region, 1-10 = the ten object classes (YOLO ID = category - 1), 11 = others
"""
from pathlib import Path

import numpy as np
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
    """yolov8n_1024_val: the training run folder of the weights, plus the split."""
    return cfg.get("run_name") or f"{Path(cfg['weights']).parent.parent.name}_{cfg['split']}"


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
