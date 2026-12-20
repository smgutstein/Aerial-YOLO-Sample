#!/usr/bin/env python3
"""Build comparison tables from the records saved in each run folder. Loads no models, runs nothing.

Reads, for each run listed in the config (or every run folder with a run_summary.json):
    run_summary.json   written by train.py    model size, accuracy, training summary, ONNX parity, environment
    per_class.csv      written by train.py    per-class P, R, mAP50, mAP50-95
    benchmark.json     written by benchmark.py (optional)   latency / FPS

Usage:
    python make_table.py                                 # uses configs/make_table.cfg
    python make_table.py --config configs/other.cfg

Writes to the config's out_dir (results/det, next to results/sot and results/mot):
    experiments.csv          every recorded metric, one row per run (for analysis)
    experiments.md           the main comparison table, for the README
    per_class.csv            one row per run and class
    per_class_mAP50_95.md    per-class mAP50-95, one column per run, for the README
    <run>/                   copies of the files in copy_files from each run folder (runs/ itself isn't in git)
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parent                   # folder containing this script


def repo_path(p) -> Path:
    """Relative paths are taken relative to the repo; absolute paths are kept."""
    p = Path(p)
    return p if p.is_absolute() else (REPO / p).resolve()


def load_run(run_dir: Path) -> dict:
    """One flat dict per run: run_summary.json + benchmark.json, nested keys joined with '.'."""
    summary = json.loads((run_dir / "run_summary.json").read_text())
    summary["accuracy"].pop("eval_settings", None)       # kept in the JSON; too detailed for the table
    row = pd.json_normalize(summary, sep=".").iloc[0].to_dict()

    bench_file = run_dir / "benchmark.json"
    if bench_file.exists():
        bench = json.loads(bench_file.read_text())
        for kind in ("model_only", "end_to_end"):
            for backend, stats in bench.get(kind, {}).items():
                for k, v in stats.items():
                    row[f"speed.{kind}.{backend}.{k}"] = v
        row["speed.hardware"] = bench.get("hardware")
    return row


def fmt(v, digits=3):
    """Table cell: '–' for missing values, numbers rounded."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=REPO / "configs" / "make_table.cfg", type=Path)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    runs_dir = repo_path(cfg["runs_dir"])
    out_dir = repo_path(cfg.get("out_dir", "results/det"))
    runs = cfg.get("runs") or sorted(d.name for d in runs_dir.iterdir()
                                     if (d / "run_summary.json").exists() and not d.name.startswith("smoke_"))

    rows, class_rows = [], []
    for run in runs:
        run_dir = runs_dir / run
        if not (run_dir / "run_summary.json").exists():
            print(f"Skipping {run}: no run_summary.json (run train.py --evaluate-only {run_dir})")
            continue
        row = load_run(run_dir)
        if "speed.hardware" not in row:
            print(f"Note: {run} has no benchmark.json yet (run benchmark.py); speed columns left empty")
        if row.get("training.early_stopped"):
            print(f"Note: {run} stopped early at epoch {row['training.epochs_run']}; not directly comparable")
        rows.append(row)
        pc = pd.read_csv(run_dir / "per_class.csv")
        pc.insert(0, "run", run)
        class_rows.append(pc)

    if not rows:
        raise SystemExit("No recorded runs found.")

    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "experiments.csv", index=False)
    per_class = pd.concat(class_rows, ignore_index=True)
    per_class.to_csv(out_dir / "per_class.csv", index=False)

    # --- Copies of each run's own records and plots, so they can go in git (runs/ is ignored) ---
    copy_files = cfg.get("copy_files") or []
    for run in df["run"]:
        missing = []
        for name in copy_files:
            src = runs_dir / run / name
            if src.exists():
                (out_dir / run).mkdir(exist_ok=True)
                shutil.copy2(src, out_dir / run / name)
            else:
                missing.append(name)
        if missing:
            print(f"Note: {run} has no {', '.join(missing)}; not copied")

    # --- Main README table: one row per run ---
    def col(name):                                       # a column, or all-missing if no run recorded it
        return df[name] if name in df.columns else pd.Series([None] * len(df))

    table = pd.DataFrame({
        "Run": df["run"],
        "Params (M)": col("size.params_M").map(lambda v: fmt(v, 2)),
        "GFLOPs": col("size.GFLOPs_imgsz").map(lambda v: fmt(v, 1)),
        "P": col("accuracy.P").map(fmt),
        "R": col("accuracy.R").map(fmt),
        "mAP50": col("accuracy.mAP50").map(fmt),
        "mAP50-95": col("accuracy.mAP50_95").map(fmt),
        "Best / last epoch": [f"{b} / {e}" for b, e in zip(col("training.best_epoch"), col("training.epochs_run"))],
        "ONNX Δ mAP50-95": col("export.diff_mAP50_95").map(lambda v: fmt(v, 4)),
        "GPU ms (PyTorch)": col("speed.model_only.pytorch_gpu.mean_ms").map(lambda v: fmt(v, 2)),
        "GPU ms (ONNX)": col("speed.model_only.onnx_gpu.mean_ms").map(lambda v: fmt(v, 2)),
        "CPU ms (ONNX)": col("speed.model_only.onnx_cpu_4t.mean_ms").map(lambda v: fmt(v, 1)),
        "End-to-end ms (GPU)": col("speed.end_to_end.pytorch_gpu.total_ms").map(lambda v: fmt(v, 2)),
    })
    hardware = sorted({h for h in col("speed.hardware") if isinstance(h, str)})
    notes = ["GFLOPs at each run's own image size. mAP: best.pt on val (VisDrone2019-DET val, 548 images).",
             "Latency: batch size 1, mean ms per image; model-only unless marked end-to-end; "
             "CPU = ONNX Runtime limited to 4 threads.",
             "Hardware: " + ("; ".join(hardware) if hardware else "not recorded")]
    md = table.to_markdown(index=False, disable_numparse=True,      # keep the formatted text as is
                           colalign=("left",) + ("right",) * (len(table.columns) - 1))
    (out_dir / "experiments.md").write_text(md + "\n\n" + "\n".join(f"- {n}" for n in notes) + "\n")

    # --- Per-class mAP50-95, one column per run ---
    pivot = per_class.pivot(index="class", columns="run", values="mAP50_95")
    pivot = pivot[[r for r in df["run"] if r in pivot.columns]]                  # runs in table order
    pivot = pivot.reindex(per_class.drop_duplicates("class")["class"])           # classes in dataset order
    (out_dir / "per_class_mAP50_95.md").write_text(pivot.to_markdown(floatfmt=".3f") + "\n")

    print("\n" + md + "\n")
    print(f"Wrote experiments.csv, experiments.md, per_class.csv, per_class_mAP50_95.md to {out_dir}"
          + (f", and copied {len(copy_files)} files per run to {out_dir}/<run>/" if copy_files else ""))


if __name__ == "__main__":
    main()
