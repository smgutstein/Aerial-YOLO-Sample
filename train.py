#!/usr/bin/env python3
"""Fine-tune an Ultralytics YOLO model on VisDrone, with settings from a YAML config file.

Examples:
    python train.py                                       # everything from train_config.yaml
    python train.py --smoke                               # 1 epoch, to check paths and GPU
    python train.py model=yolo26n.pt imgsz=1024           # override config values for this run
    python train.py --config my_other_config.yaml lr0=0.005 optimizer=SGD

Overrides are key=value pairs; values are parsed as YAML (0.005 -> float, true -> bool, null -> None).
Outputs go to <project>/<name>/ (weights/best.pt, results.csv, args.yaml, plots).
"""
import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO


def parse_overrides(pairs):
    """['imgsz=1024', 'cos_lr=true'] -> {'imgsz': 1024, 'cos_lr': True}"""
    out = {}
    for kv in pairs:
        if "=" not in kv:
            raise SystemExit(f"Override must be key=value, got: {kv!r}")
        k, v = kv.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="./configs/train_params.cfg", type=Path)
    ap.add_argument("--smoke", action="store_true", help="1 epoch, run name prefixed with smoke_")
    ap.add_argument("overrides", nargs="*", help="key=value settings that override the config file")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text()) or {}

    REPO = Path(__file__).resolve().parent              
    cfg["project"] = str((REPO / cfg.get("project", "runs/visdrone")).resolve())
    cfg.update(parse_overrides(args.overrides))

    model_path = cfg.pop("model")
    cfg["name"] = cfg.get("name") or f"{Path(model_path).stem}_{cfg.get('imgsz', 640)}"
    if args.smoke:
        cfg["epochs"], cfg["name"] = 1, f"smoke_{cfg['name']}"
    if isinstance(cfg.get("batch"), float) and cfg["batch"] >= 1:
        cfg["batch"] = int(cfg["batch"])          # 16.0 -> 16 (fixed size); <1 stays a memory fraction

    print(f"Model: {model_path}")
    print("Settings passed to model.train():")
    for k, v in cfg.items():
        print(f"  {k}: {v}")

    YOLO(model_path).train(**cfg)
    print(f"\nDone. Weights: {Path(cfg.get('project', 'runs/detect')) / cfg['name'] / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()