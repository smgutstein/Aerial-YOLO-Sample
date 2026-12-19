#!/usr/bin/env python3
"""Fine-tune an Ultralytics YOLO model on VisDrone, with settings from a YAML config file.

Examples:
    python train.py                                       # everything from configs/train_params.cfg
    python train.py --smoke                               # 1 epoch, to check paths, GPU and export
    python train.py model=yolov8n.pt imgsz=1024           # override config values for this run
    python train.py --config configs/other.cfg lr0=0.005 optimizer=SGD

Overrides are key=value pairs; values are parsed as YAML (0.005 -> float, true -> bool, null -> None).
Relative `data` and `project` paths are taken relative to this repo, not the folder you run from.
Outputs go to <project>/<name>/ (weights/best.pt, results.csv, args.yaml, plots).
After training, best.pt is exported once per entry in the config's `export` list (if any).
"""
import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

REPO = Path(__file__).resolve().parent                   # folder containing this script


def parse_overrides(pairs):
    """['imgsz=1024', 'cos_lr=true'] -> {'imgsz': 1024, 'cos_lr': True}"""
    out = {}
    for kv in pairs:
        if "=" not in kv:
            raise SystemExit(f"Override must be key=value, got: {kv!r}")
        k, v = kv.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def repo_path(p) -> str:
    """Absolute path: relative paths are taken relative to the repo, absolute ones are kept."""
    p = Path(p)
    return str(p if p.is_absolute() else (REPO / p).resolve())


def export_best(best_pt: Path, exports):
    """Export best.pt once per entry in the config's `export` list; return the output paths.

    Each export is written next to best.pt and named after it (best.onnx, best.engine, ...),
    so use one entry per format: two entries with the same format would overwrite each other.
    """
    outputs = []
    for spec in exports:
        out = Path(YOLO(best_pt).export(**spec))          # e.g. .../weights/best.onnx
        outputs.append(out)
        print(f"Exported: {out}")
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=REPO / "configs" / "train_params.cfg", type=Path)
    ap.add_argument("--smoke", action="store_true", help="1 epoch, run name prefixed with smoke_")
    ap.add_argument("overrides", nargs="*", help="key=value settings that override the config file")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text()) or {}
    cfg.update(parse_overrides(args.overrides))

    # Paths relative to the repo, so the script works from any folder (applied after overrides)
    cfg["project"] = repo_path(cfg.get("project", "runs/visdrone"))
    cfg["data"] = repo_path(cfg["data"])

    model_path = cfg.pop("model")
    exports = cfg.pop("export", None) or []               # not a train() argument, so remove it first
    if isinstance(exports, dict):                         # allow a single entry without the list dash
        exports = [exports]

    cfg["name"] = cfg.get("name") or f"{Path(model_path).stem}_{cfg.get('imgsz', 640)}"
    if args.smoke:
        cfg["epochs"], cfg["name"] = 1, f"smoke_{cfg['name']}"
    if isinstance(cfg.get("batch"), float) and cfg["batch"] >= 1:
        cfg["batch"] = int(cfg["batch"])          # 16.0 -> 16 (fixed size); <1 stays a memory fraction

    print(f"Model: {model_path}")
    print("Settings passed to model.train():")
    for k, v in cfg.items():
        print(f"  {k}: {v}")

    model = YOLO(model_path)
    model.train(**cfg)
    best = Path(model.trainer.best)                       # path Ultralytics actually saved, .../weights/best.pt
    print(f"\nDone. Weights: {best}")

    if exports:
        export_best(best, exports)


if __name__ == "__main__":
    main()