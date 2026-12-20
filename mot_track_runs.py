#!/usr/bin/env python3
"""Track with each DET run (model + image size): the DET model as it is, and/or its MOT fine-tuned version.

For each run in the config and each kind of model in `track`:
    det        runs/visdrone/<run>/weights/best.pt                        (the baseline: no MOT training)
    finetuned  <project of finetune_config>/<run><name_suffix>/weights/best.pt   (from mot_finetune_runs.py)
runs mot_track.py with those weights at the image size the model was trained at (read from its args.yaml).
Everything else (tracker, split, thresholds, data) comes from track_config.

With skip_tracked, a run is skipped when its results already come from the same model (same weights id,
see mot_utils.weights_fingerprint) and the same tracking settings (track_config unchanged). So asking for
both det and finetuned doesn't redo finished baselines, and a rerun picks up where it stopped.
Each run is its own process, so each starts with a clean GPU, and a failure doesn't stop the others.

Results: results/mot/<model run>_<tracker>_<split>/ for each, one row each in results/mot/experiments.md.
Ends with a table of every run, in the order run: which model (DET or fine-tuned), and how long it took
(wall clock, including model loading and scoring) or why it was skipped, plus the total.

Usage:
    uv run python mot_track_runs.py                               # uses configs/mot_runs.cfg (shared with the other loop)
    uv run python mot_track_runs.py --config configs/other.cfg
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import yaml

from mot_utils import load_config, run_name, weights_fingerprint

REPO = Path(__file__).resolve().parent                   # folder containing this script


def repo_path(p) -> Path:
    """Relative paths are taken relative to the repo; absolute paths are kept."""
    p = Path(p)
    return p if p.is_absolute() else (REPO / p).resolve()


def hms(seconds) -> str:
    """Seconds -> h:mm:ss, e.g. 3725.4 -> 1:02:05."""
    return str(timedelta(seconds=round(seconds)))


def already_tracked(track_config: Path, weights: Path, imgsz: int) -> bool:
    """True if mot_track.py's results for these weights come from this exact model (same weights id) and
    the same tracking settings (its saved config_used.cfg is identical to track_config now)."""
    tcfg = load_config(track_config)
    out = Path(tcfg["out_dir"]) / run_name({**tcfg, "weights": weights, "imgsz": imgsz, "run_name": None})
    summary, used = out / "summary.json", out / "config_used.cfg"
    if not summary.exists() or not used.exists():
        return False
    same_model = json.loads(summary.read_text()).get("weights_id") == weights_fingerprint(weights)["weights_id"]
    return same_model and used.read_text() == track_config.read_text()


KIND_LABEL = {"det": "DET", "finetuned": "fine-tuned"}   # how each kind of model is shown


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=REPO / "configs" / "mot_runs.cfg", type=Path)
    cfg = yaml.safe_load(repo_path(ap.parse_args().config).read_text())
    runs_dir, track_config = repo_path(cfg["det_runs_dir"]), repo_path(cfg["track_config"])
    kinds = cfg.get("track", ["det"])
    if not set(kinds) <= {"det", "finetuned"}:
        raise SystemExit(f"track must list det and/or finetuned, not {kinds}")
    # Where the fine-tuned runs are: `project` in finetune_config, as mot_finetune_runs.py puts them
    ft_project = repo_path(yaml.safe_load(repo_path(cfg["finetune_config"]).read_text()).get("project", "runs/visdrone"))

    failed = []
    rows = []                                            # (model kind, run folder, outcome) in the order run
    start_all = time.perf_counter()
    for kind in kinds:
        for run in cfg["runs"]:
            run_dir = runs_dir / run if kind == "det" else ft_project / f"{run}{cfg.get('name_suffix', '_mot')}"
            label = run_dir.name                         # yolov8n_640 or yolov8n_640_mot
            weights = run_dir / "weights" / "best.pt"
            if not weights.exists() or not (run_dir / "args.yaml").exists():
                print(f"\n{label}: {weights} not found" + (" (not fine-tuned yet)" if kind == "finetuned" else ""))
                rows.append((kind, label, f"{'missing':>9s}   (no weights" + (", not fine-tuned yet)" if kind == "finetuned"
                                                                          else ")")))
                continue
            imgsz = int(yaml.safe_load((run_dir / "args.yaml").read_text())["imgsz"])   # size it was trained at
            if cfg.get("skip_tracked", True) and already_tracked(track_config, weights, imgsz):
                print(f"\n{label}: already tracked with this model and these settings, skipped")
                rows.append((kind, label, f"{'skipped':>9s}   (already tracked)"))
                continue

            print(f"\n===== {label} ({KIND_LABEL[kind]} model, imgsz {imgsz})", flush=True)
            cmd = [sys.executable, "mot_track.py", "--config", str(track_config),
                   f"weights={weights}", f"imgsz={imgsz}"]
            start = time.perf_counter()
            ok = subprocess.run(cmd, cwd=REPO).returncode == 0
            secs = time.perf_counter() - start
            if not ok:
                failed.append(label)
            rows.append((kind, label, f"{hms(secs):>9s}" + ("" if ok else "   FAILED")))
            print(f"===== {label} ({KIND_LABEL[kind]} model): {hms(secs)}", flush=True)

    # Every run, in the order run: which model, and its time (or why it didn't run); then the total
    total = time.perf_counter() - start_all
    print("\nTime per run (wall clock):")
    print(f"  {'model':11s} {'run':20s} {'time':>9s}")
    for kind, label, outcome in rows:
        print(f"  {KIND_LABEL[kind]:11s} {label:20s} {outcome}")
    print(f"  {'':11s} {'total':20s} {hms(total):>9s}")

    print("\nDone: see results/mot/experiments.md" if not failed else f"\nFailed: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
