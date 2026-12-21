#!/usr/bin/env bash
# The whole pipeline with one model, YOLOv8n at 640, in about 40 minutes on an RTX 4090
# (run_all.sh does all six models and takes about 9 hours).
# Settings: configs/quick/*.cfg, copies of the full configs with only the model and output folders changed.
# Outputs go to runs/quick/ and results/quick/, so the full results in results/ are left alone.
#
# Usage (from the repo folder; needs uv and the VisDrone data in data/DET, data/MOT, data/SOT, see the README):
#     bash run_quick.sh
# Stops at the first command that fails. Everything printed also goes to logs/run_quick_<date-time>.log.

set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
log="logs/run_quick_$(date '+%Y%m%d-%H%M%S').log"
exec > >(tee -a "$log") 2>&1

step() { echo; echo "########## $*  ($(date '+%H:%M'))"; }
start=$SECONDS

# 0. Set up or update the Python environment, then check that PyTorch can use the GPU. uv sync creates .venv/
#    with the exact versions in uv.lock (about 6 GB the first time; seconds once it exists). Stops here, with a
#    pointer to the README's Setup section, if uv is missing or no GPU is visible.
command -v uv >/dev/null || { echo "uv not found. Install it with:  curl -LsSf https://astral.sh/uv/install.sh | sh"
                              echo "(see Reproduce > Setup in the README)"; exit 1; }
step "0. Python environment and GPU check"
                                          uv sync
                                          uv run python -c "import sys, torch
ok = torch.cuda.is_available()
print('GPU:', torch.cuda.get_device_name(0) if ok else 'none visible to PyTorch')
sys.exit(0 if ok else 'No CUDA GPU: check the NVIDIA driver with nvidia-smi (see Reproduce > Setup in the README)')"

# 1. Check the MOT scoring code before anything else. It scores tiny made-up videos whose answers are known,
#    in seconds, so a broken environment (e.g. TrackEval with an incompatible numpy) shows up now, not after
#    half an hour of training. No real data is used and nothing is written.
step "1. MOT scoring tests";             uv run python test_mot_track.py

# 2. Convert VisDrone's annotations to YOLO's format: one label file per image, one "class cx cy w h" line per
#    object. DET images go to data/DET_yolo/; every 5th MOT train frame and every 10th val frame go to
#    data/MOT_yolo/. Each writes the dataset yaml that Ultralytics reads. Under a minute.
step "2. VisDrone -> YOLO datasets";      uv run python det_to_yolo.py
                                          uv run python mot_to_yolo.py

# 3. Fine-tune YOLOv8n (COCO weights) on VisDrone DET for 100 epochs at 640. Then export best.pt to ONNX and
#    evaluate both, recording size, accuracy, per-class AP and the ONNX difference (run_summary.json,
#    per_class.csv). The model is in runs/quick/det/yolov8n_640/.
step "3. Train YOLOv8n at 640 on DET (~22 min, with ONNX export and evaluation)"
                                          uv run python train.py --config configs/quick/train_params.cfg

# 4. Measure speed at batch size 1: the network alone (PyTorch and ONNX Runtime on the GPU, ONNX Runtime on 4
#    CPU threads), and end to end through Ultralytics' predict, including pre- and post-processing.
#    Writes benchmark.json next to the model.
step "4. Speed benchmark";               uv run python benchmark.py --config configs/quick/benchmark.cfg

# 5. Collect the records from steps 3 and 4 into tables: results/quick/det/experiments.md (accuracy, size,
#    speed) and per_class_mAP50_95.md. Reads saved files only; runs no model.
step "5. Detection table";               uv run python make_table.py --config configs/quick/make_table.cfg

# 6. Single-object tracking on VisDrone SOT val: the detector with ByteTrack follows the one target given in
#    frame 1. Scored with success AUC, precision@20 px and normalized precision, per video and per attribute
#    (results/quick/sot/).
step "6. Single-object tracking";        uv run python sot_track.py --config configs/quick/sot_params.cfg

# 7. Fine-tune the DET model from step 3 on the MOT frames from step 2 (plus the DET train images, so it keeps
#    what it learned): 30 epochs, a gentler learning rate. The model is in runs/quick/mot/yolov8n_640_mot/.
step "7. Fine-tune on MOT frames (~11 min)"
                                          uv run python mot_finetune_runs.py --config configs/quick/mot_runs.cfg

# 8. Multi-object tracking on the 7 VisDrone MOT val videos with ByteTrack: once with the DET model (step 3)
#    and once with the fine-tuned one (step 7), to see what fine-tuning adds. Scored with TrackEval (HOTA,
#    MOTA, IDF1) on the five classes VisDrone scores; results/quick/mot/experiments.md compares the two.
step "8. Multi-object tracking, before and after fine-tuning"
                                          uv run python mot_track_runs.py --config configs/quick/mot_runs.cfg

# 9. Draw the better of the two runs' tracks (by HOTA) on a val video: an MP4 and a GIF for a README
#    (results/quick/mot_demo.*). Uses the saved tracks; nothing is tracked again.
step "9. Demo GIF of the better of the two"
                                          uv run python render_mot.py --config configs/quick/render_mot.cfg

echo; echo "Done in $(( (SECONDS - start) / 60 )) min. Results: results/quick/  Log: $log"
