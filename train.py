#!/usr/bin/env python3
"""Fine-tune an Ultralytics YOLO model on VisDrone, with settings from a YAML config file,
then save a complete record of the run in its own folder.

Examples:
    python train.py                                       # everything from configs/train_params.cfg
    python train.py --smoke                               # 1 epoch, to check paths, GPU, export and record
    python train.py model=yolov8n.pt imgsz=1024           # override config values for this run
    python train.py --config configs/other.cfg lr0=0.005 optimizer=SGD
    python train.py --evaluate-only runs/visdrone/yolov8n_640   # record an existing run, no training

Overrides are key=value pairs; values are parsed as YAML (0.005 -> float, true -> bool, null -> None).
Relative `data` and `project` paths are taken relative to this repo, not the folder you run from.

After training (or with --evaluate-only), the run folder gets:
    weights/best.onnx    one export per entry in the config's `export` list
    run_summary.json     model size, accuracy of best.pt, training summary, ONNX parity, environment
    per_class.csv        precision, recall, mAP50, mAP50-95 of best.pt for each class
    final_eval/          plots from the final evaluation
These files are what make_table.py reads; benchmark.py adds benchmark.json.
"""
import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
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


# ---------------------------------------------------------------------------------------------
# Run record: everything needed to compare this run with others, saved in the run folder
# ---------------------------------------------------------------------------------------------
def training_summary(run_dir: Path, epochs_planned: int) -> dict:
    """Best epoch, epochs run, best vs last-epoch val mAP, and training time, from results.csv."""
    r = pd.read_csv(run_dir / "results.csv")
    r.columns = r.columns.str.strip()                    # Ultralytics pads column names with spaces
    col = "metrics/mAP50-95(B)"                          # val mAP50-95 after each epoch
    best_row = r[col].idxmax()
    epochs_run = int(r["epoch"].max())
    return {
        "epochs_planned": epochs_planned,
        "epochs_run": epochs_run,
        "early_stopped": epochs_run < epochs_planned,
        "best_epoch": int(r.loc[best_row, "epoch"]),
        "best_epoch_val_mAP50_95": round(float(r.loc[best_row, col]), 4),
        "last_epoch_val_mAP50_95": round(float(r[col].iloc[-1]), 4),
        # recent Ultralytics versions log cumulative seconds in a "time" column
        "train_time_min": round(float(r["time"].max()) / 60, 1) if "time" in r.columns else None,
    }


def model_size(weights: Path, imgsz: int) -> dict:
    """Parameters and GFLOPs of the fused model (as used at inference), at 640 and at the run's imgsz."""
    from ultralytics.utils.torch_utils import get_flops
    model = YOLO(weights)
    model.fuse()                                         # merge conv + batch-norm, as validation does
    net = model.model
    return {
        "params_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 3),
        "GFLOPs_640": round(get_flops(net, 640), 1),
        "GFLOPs_imgsz": round(get_flops(net, imgsz), 1),
    }


def evaluate(weights: Path, data: str, imgsz: int, run_dir: Path, name: str, **val_args):
    """Validate weights on the val set; return (overall metrics, per-class DataFrame)."""
    m = YOLO(weights, task="detect").val(data=data, imgsz=imgsz, plots=True, verbose=False,
                                          project=str(run_dir), name=name, exist_ok=True, **val_args)
    overall = {"P": round(float(m.box.mp), 4), "R": round(float(m.box.mr), 4),
               "mAP50": round(float(m.box.map50), 4), "mAP50_95": round(float(m.box.map), 4)}
    rows = []
    for i, c in enumerate(m.box.ap_class_index):         # classes present in the val set
        p, r, ap50, ap = m.box.class_result(i)           # precision, recall, AP50, AP50-95 for class i
        rows.append({"class": m.names[int(c)], "P": round(float(p), 4), "R": round(float(r), 4),
                     "mAP50": round(float(ap50), 4), "mAP50_95": round(float(ap), 4)})
    return overall, pd.DataFrame(rows)


def onnx_parity(pt: Path, onnx_path: Path, data: str, imgsz: int, run_dir: Path, **val_args) -> dict:
    """mAP of best.onnx vs best.pt under identical conditions.

    The ONNX export has a fixed 1 x 3 x imgsz x imgsz input, so Ultralytics validates it one square image
    at a time. best.pt is validated the same way here (batch=1, rect=False); otherwise differences in
    padding would show up as a false accuracy difference.
    """
    val_args = {k: v for k, v in val_args.items() if k != "batch"}
    out = {}
    for name, path in [("pt", pt), ("onnx", onnx_path)]:
        overall, _ = evaluate(path, data, imgsz, run_dir, f"parity_{name}", batch=1, rect=False, **val_args)
        out[f"{name}_mAP50_95"] = overall["mAP50_95"]
    out["diff_mAP50_95"] = round(out["onnx_mAP50_95"] - out["pt_mAP50_95"], 4)
    out["onnx_MB"] = round(onnx_path.stat().st_size / 1e6, 1)
    return out


def environment() -> dict:
    """Software versions and hardware the run was evaluated with."""
    import torch
    import ultralytics
    env = {"python": platform.python_version(), "ultralytics": ultralytics.__version__,
           "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    try:
        import onnxruntime
        env["onnxruntime"] = onnxruntime.__version__
    except ImportError:
        env["onnxruntime"] = None
    return env


def record_run(run_dir: Path, data: str, eval_cfg: dict, trainer_info: dict | None = None):
    """Evaluate a finished run and save run_summary.json and per_class.csv in its folder."""
    args = yaml.safe_load((run_dir / "args.yaml").read_text())       # settings the run was trained with
    imgsz = int(args["imgsz"])
    best = run_dir / "weights" / "best.pt"
    onnx_path = best.with_suffix(".onnx")
    val_args = {k: v for k, v in eval_cfg.items() if k != "onnx_parity"}   # e.g. batch, max_det, device

    print(f"\nRecording {run_dir.name}: evaluating {best.name} at imgsz={imgsz} with {val_args}")
    overall, per_class = evaluate(best, data, imgsz, run_dir, "final_eval", **val_args)

    summary = {
        "run": run_dir.name,
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "identity": {"model": Path(str(args["model"])).stem, "imgsz": imgsz, "epochs": args.get("epochs"),
                     "seed": args.get("seed"), "batch_setting": args.get("batch"),
                     "patience": args.get("patience"), "optimizer_setting": args.get("optimizer"),
                     # actual batch size and optimizer are only known while training (not for --evaluate-only)
                     **(trainer_info or {"batch_used": None, "optimizer_used": None, "lr_used": None})},
        "size": model_size(best, imgsz),
        "accuracy": {**overall, "eval_settings": val_args},
        "training": training_summary(run_dir, int(args["epochs"])),
        "export": (onnx_parity(best, onnx_path, data, imgsz, run_dir, **val_args)
                   if eval_cfg.get("onnx_parity", True) and onnx_path.exists() else None),
        "environment": environment(),
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    per_class.to_csv(run_dir / "per_class.csv", index=False)
    print(f"Saved {run_dir / 'run_summary.json'} and per_class.csv: "
          f"mAP50 {overall['mAP50']}, mAP50-95 {overall['mAP50_95']}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=REPO / "configs" / "train_params.cfg", type=Path)
    ap.add_argument("--smoke", action="store_true", help="1 epoch, run name prefixed with smoke_")
    ap.add_argument("--evaluate-only", type=Path, metavar="RUN_DIR",
                    help="don't train: export and record an existing run folder (e.g. runs/visdrone/yolov8n_640)")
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
    eval_cfg = cfg.pop("evaluate", None) or {}            # final-evaluation settings, not a train() argument
    eval_cfg.setdefault("device", cfg.get("device", 0))

    # --- Record an existing run (no training) ---
    if args.evaluate_only:
        run_dir = Path(repo_path(args.evaluate_only))
        best = run_dir / "weights" / "best.pt"
        if not best.exists():
            raise SystemExit(f"{best} not found")
        export_best(best, exports)
        record_run(run_dir, cfg["data"], eval_cfg)
        return

    # --- Train ---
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

    # Values only known during training: the batch size AutoBatch chose and the optimizer actually used
    opt = model.trainer.optimizer
    trainer_info = {"batch_used": int(model.trainer.batch_size),
                    "optimizer_used": type(opt).__name__,
                    "lr_used": opt.param_groups[0].get("initial_lr", opt.param_groups[0]["lr"])}

    if exports:
        export_best(best, exports)
    record_run(best.parent.parent, cfg["data"], eval_cfg, trainer_info)


if __name__ == "__main__":
    main()
