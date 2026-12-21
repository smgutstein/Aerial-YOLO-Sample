#!/usr/bin/env bash
# The whole pipeline with one model, YOLOv8n at 640, in about 40 minutes on an RTX 4090
# (run_all.sh does all six models and takes about 9 hours).
# Settings: configs/quick/*.cfg, copies of the full configs with only the model and output folders changed.
# Outputs go to runs/quick/ and results/quick/, so the full results in results/ are left alone.
#
# Usage (from the repo folder; needs the VisDrone data in data/DET, data/MOT, data/SOT):
#     bash run_quick.sh
# Stops at the first command that fails. Everything printed also goes to logs/run_quick_<date-time>.log.

set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
log="logs/run_quick_$(date '+%Y%m%d-%H%M%S').log"
exec > >(tee -a "$log") 2>&1

step() { echo; echo "########## $*  ($(date '+%H:%M'))"; }
start=$SECONDS

step "1. MOT scoring tests";             uv run python test_mot_track.py
step "2. VisDrone -> YOLO datasets";      uv run python det_to_yolo.py
                                          uv run python mot_to_yolo.py
step "3. Train YOLOv8n at 640 on DET (~22 min, with ONNX export and evaluation)"
                                          uv run python train.py --config configs/quick/train_params.cfg
step "4. Speed benchmark";               uv run python benchmark.py --config configs/quick/benchmark.cfg
step "5. Detection table";               uv run python make_table.py --config configs/quick/make_table.cfg
step "6. Single-object tracking";        uv run python sot_track.py --config configs/quick/sot_params.cfg
step "7. Fine-tune on MOT frames (~11 min)"
                                          uv run python mot_finetune_runs.py --config configs/quick/mot_runs.cfg
step "8. Multi-object tracking, before and after fine-tuning"
                                          uv run python mot_track_runs.py --config configs/quick/mot_runs.cfg
step "9. Demo GIF of the better of the two"
                                          uv run python render_mot.py --config configs/quick/render_mot.cfg

echo; echo "Done in $(( (SECONDS - start) / 60 )) min. Results: results/quick/  Log: $log"
