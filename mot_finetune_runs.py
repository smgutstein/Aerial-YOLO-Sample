#!/usr/bin/env python3
"""Fine-tune each DET run (model + image size) on VisDrone2019-MOT frames, one after another.

For each run in the config, runs train.py with finetune_config (configs/mot_finetune.cfg), starting from that
run's best.pt, at the image size it was trained at (read from its args.yaml), and named <run><name_suffix>,
e.g. runs/visdrone_mot/yolov8n_640_mot. train.py records each run as usual (run_summary.json, per_class.csv).
Each run is its own process, so each starts with a clean GPU, and a failure doesn't stop the others.

A fine-tuned run that already exists is handled like this:
    finished, with the same settings as now   -> skipped (so a rerun resumes where it stopped)
    settings differ (e.g. epochs), or never finished (no run_summary.json)
        if_changed: archive  -> moved to <project>_archive/<name>_<date-time>/, then trained again.
                                Tracking results made with it (results/mot/*, found by the weights path in
                                their summary.json) move to results/mot_archive/ too, and leave experiments.md,
                                so they can't pass for results of the new model.
        if_changed: stop     -> nothing is trained; the runs to move or delete are listed
"Settings" = everything in finetune_config that affects training, plus the starting weights and image size,
compared with the run's own args.yaml. All runs are checked before any training starts.
Prints how long each run took (wall clock) and the total.

Needs mot_to_yolo.py to have been run once (the frames are the same for every model and image size).

Usage:
    uv run python mot_finetune_runs.py                             # uses configs/mot_runs.cfg (shared with the other loop)
    uv run python mot_finetune_runs.py --config configs/other.cfg
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from mot_utils import update_experiments

REPO = Path(__file__).resolve().parent                   # folder containing this script

# Settings that don't change the trained model, so a difference in them doesn't make a run out of date
NOT_COMPARED = {"name", "project", "exist_ok", "device", "workers", "plots", "cache", "verbose",
                "export", "evaluate"}
PATH_SETTINGS = {"data", "model"}                        # compared as resolved paths, not as text


def repo_path(p) -> Path:
    """Relative paths are taken relative to the repo; absolute paths are kept."""
    p = Path(p)
    return p if p.is_absolute() else (REPO / p).resolve()


def hms(seconds) -> str:
    """Seconds -> h:mm:ss, e.g. 3725.4 -> 1:02:05."""
    return str(timedelta(seconds=round(seconds)))


def changed_settings(wanted: dict, run_dir: Path) -> list[str]:
    """Settings in `wanted` whose value differs from what the existing run used (its args.yaml),
    as 'key: old -> new' strings. Empty list = same settings."""
    used = yaml.safe_load((run_dir / "args.yaml").read_text())
    diffs = []
    for k, v in wanted.items():
        if k in NOT_COMPARED:
            continue
        old = used.get(k)
        same = repo_path(old) == repo_path(v) if k in PATH_SETTINGS and old is not None else old == v
        if not same:
            diffs.append(f"{k}: {old} -> {v}")
    return diffs


def check_existing(out_dir: Path, wanted: dict):
    """What to do with an existing run folder: ('train', why) / ('skip', why) / ('replace', why)."""
    if not out_dir.exists():
        return "train", "new"
    if not (out_dir / "run_summary.json").exists() or not (out_dir / "args.yaml").exists():
        return "replace", "never finished (no run_summary.json)"
    diffs = changed_settings(wanted, out_dir)
    if diffs:
        return "replace", "settings changed: " + "; ".join(diffs)
    return "skip", "already trained with these settings"


def move_to_archive(folder: Path, stamp: str) -> Path:
    """Move a folder to <its parent>_archive/<name>_<stamp>/ (a unique name; nothing is overwritten or deleted)."""
    base = folder.parent.with_name(folder.parent.name + "_archive") / f"{folder.name}_{stamp}"
    dest, n = base, 1
    while dest.exists():                                 # never move into (or over) an earlier archive
        n += 1
        dest = base.with_name(f"{base.name}_{n}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(folder), str(dest))
    return dest


def archive(out_dir: Path, results_dir: Path | None):
    """Archive a fine-tuned run, and the tracking results made with its weights, under the same date-time.
    Returns (archived run folder, list of archived results folders)."""
    stamp = datetime.fromtimestamp(out_dir.stat().st_mtime).strftime("%Y%m%d-%H%M%S")
    run_path = out_dir.resolve()
    moved = []
    if results_dir is not None and results_dir.is_dir():
        for summary in sorted(results_dir.glob("*/summary.json")):
            used = Path(json.loads(summary.read_text()).get("weights", "")).resolve()
            if used.is_relative_to(run_path):            # tracked with this run's weights
                moved.append((summary.parent.name, move_to_archive(summary.parent, stamp)))
        if moved:                                        # their rows leave the experiments table
            update_experiments(results_dir, remove_runs=[name for name, _ in moved])
    return move_to_archive(out_dir, stamp), [dest for _, dest in moved]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=REPO / "configs" / "mot_runs.cfg", type=Path)
    cfg = yaml.safe_load(repo_path(ap.parse_args().config).read_text())
    runs_dir, finetune_config = repo_path(cfg["det_runs_dir"]), repo_path(cfg["finetune_config"])
    ft = yaml.safe_load(finetune_config.read_text())
    project = repo_path(ft.get("project", "runs/visdrone"))   # where train.py puts the fine-tuned runs
    # Where mot_track.py puts tracking results (out_dir in track_config), to archive results made with old runs
    track_cfg = repo_path(cfg["track_config"]) if cfg.get("track_config") else None
    results_dir = (repo_path(yaml.safe_load(track_cfg.read_text()).get("out_dir", "results/mot"))
                   if track_cfg and track_cfg.exists() else None)
    if_changed = cfg.get("if_changed", "archive")
    if if_changed not in ("archive", "stop"):
        raise SystemExit(f"if_changed must be archive or stop, not {if_changed!r}")

    # --- 1. Check every run before training anything: what will happen to each
    plan, failed = [], []                                # plan: (run, weights, imgsz, name, action, why)
    for run in cfg["runs"]:
        run_dir = runs_dir / run
        weights = run_dir / "weights" / "best.pt"
        if not weights.exists() or not (run_dir / "args.yaml").exists():
            print(f"{run}: {weights} or args.yaml not found, skipped")
            failed.append(run)
            continue
        imgsz = int(yaml.safe_load((run_dir / "args.yaml").read_text())["imgsz"])   # size it was trained at
        name = f"{run}{cfg.get('name_suffix', '_mot')}"
        wanted = {**ft, "model": str(weights), "imgsz": imgsz}       # what train.py will be given
        action, why = check_existing(project / name, wanted)
        plan.append((run, weights, imgsz, name, action, why))

    print("\nPlan:")
    for run, _, imgsz, name, action, why in plan:
        print(f"  {run:14s} imgsz {imgsz:<5d} {action:8s} {why}")

    to_replace = [p for p in plan if p[4] == "replace"]
    if to_replace and if_changed == "stop":
        print(f"\nStopped (if_changed: stop): these runs exist but are out of date. Nothing was trained.")
        print("Move or delete them, or set if_changed: archive in the config, and run again:")
        for _, _, _, name, _, _ in to_replace:
            print(f"  {project / name}")
        sys.exit(1)

    # --- 2. Train
    times = {}                                           # run -> seconds taken
    start_all = time.perf_counter()
    for run, weights, imgsz, name, action, why in plan:
        if action == "skip":
            continue
        if action == "replace":
            old_run, old_results = archive(project / name, results_dir)
            print(f"\n{run}: {why}\n  archived old run to {old_run}")
            for r in old_results:
                print(f"  archived its tracking results to {r} (and removed them from experiments.md)")

        print(f"\n===== {run} (imgsz {imgsz}) -> {project / name}", flush=True)
        cmd = [sys.executable, "train.py", "--config", str(finetune_config),
               f"model={weights}", f"imgsz={imgsz}", f"name={name}"]
        start = time.perf_counter()
        if subprocess.run(cmd, cwd=REPO).returncode != 0:
            failed.append(run)
        times[run] = time.perf_counter() - start
        print(f"===== {run}: {hms(times[run])}", flush=True)

    # --- Time per run and in total
    total = time.perf_counter() - start_all
    print("\nTime per run (wall clock):")
    for run, secs in times.items():
        print(f"  {run:20s} {hms(secs):>9s}" + ("   FAILED" if run in failed else ""))
    for run, *_, action, _ in plan:
        if action == "skip":
            print(f"  {run:20s} {'skipped':>9s}   (already trained with these settings)")
    print(f"  {'total':20s} {hms(total):>9s}")

    print(f"\nFine-tuned runs are in {project}" if not failed else f"\nFailed or not found: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
