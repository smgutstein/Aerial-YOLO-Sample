#!/usr/bin/env bash
# Run the whole project from scratch, in order: data preparation, DET training, speed benchmark, tables,
# single-object tracking, MOT fine-tuning, multi-object tracking. Each step's settings are in its own
# config file (configs/*.cfg); the only settings here are the DET runs to train.
#
# Usage (from the repo folder; needs the VisDrone data in data/DET, data/MOT, data/SOT):
#     bash run_all.sh               # everything; stops if runs/ or results/ already hold results
#     bash run_all.sh benchmark     # start at a later step, e.g. after a failure (steps listed below)
# Stops at the first step that fails. Everything printed also goes to logs/run_all_<date-time>.log.

set -euo pipefail
cd "$(dirname "$0")"

# DET runs to train: <initial weights>:<image size>. Run folders are named <model>_<imgsz> (e.g. yolov8n_640);
# keep this list in step with `runs` in configs/mot_runs.cfg, benchmark.cfg and make_table.cfg.
DET_RUNS=(yolov8n.pt:640 yolov8s.pt:640 yolov8n.pt:1024 yolov8s.pt:1024 yolo26n.pt:1024 yolo26s.pt:1024)

STEPS=(tests det_to_yolo mot_to_yolo train_det benchmark tables sot mot_finetune mot_track)

step_tests()        { uv run python test_mot_track.py; }                 # MOT scoring checks (seconds)
step_det_to_yolo()  { uv run python det_to_yolo.py; }                    # DET -> data/DET_yolo + visdrone_local.yaml
step_mot_to_yolo()  { uv run python mot_to_yolo.py; }                    # MOT frames -> data/MOT_yolo (needs DET_yolo)
step_train_det()    {
    for spec in "${DET_RUNS[@]}"; do
        echo "===== train.py model=${spec%%:*} imgsz=${spec##*:}  ($(date '+%H:%M'))"
        uv run python train.py "model=${spec%%:*}" "imgsz=${spec##*:}"  # rest from configs/train_params.cfg
    done
}
step_benchmark()    { uv run python benchmark.py; }                      # latency / FPS: keep the GPU otherwise idle
step_tables()       { uv run python make_table.py; }                     # results/experiments.md, per-class table
step_sot()          { uv run python sot_track.py; }                      # results/sot/
step_mot_finetune() { uv run python mot_finetune_runs.py; }              # runs/visdrone_mot/
step_mot_track()    { uv run python mot_track_runs.py; }                 # results/mot/ (DET and fine-tuned models)

start=${1:-${STEPS[0]}}
if [[ ! " ${STEPS[*]} " =~ " ${start} " ]]; then
    echo "Unknown step '$start'. Steps, in order: ${STEPS[*]}"; exit 1
fi

# From scratch only: old results would be mixed in, and mot_finetune_runs.py skips runs it finds finished
if [[ $start == "${STEPS[0]}" ]]; then
    old=$(find runs results -mindepth 1 ! -name .gitkeep -print -quit 2>/dev/null || true)
    if [[ -n $old ]]; then
        echo "runs/ or results/ already holds results (e.g. $old)."
        echo "Move them aside first, e.g.:  mv runs runs_old && mv results results_old && mkdir results && touch results/.gitkeep"
        exit 1
    fi
fi

mkdir -p logs
log="logs/run_all_$(date '+%Y%m%d-%H%M%S').log"
exec > >(tee -a "$log") 2>&1                                             # everything below is logged too
echo "Log: $log"

started=0
t_all=$SECONDS
for s in "${STEPS[@]}"; do
    [[ $s == "$start" ]] && started=1
    (( started )) || continue
    echo; echo "########## $s  (started $(date '+%Y-%m-%d %H:%M'))"
    t=$SECONDS
    "step_$s"
    echo "########## $s done in $(( (SECONDS - t) / 60 )) min"
done
echo; echo "All steps done in $(( (SECONDS - t_all) / 3600 )) h $(( (SECONDS - t_all) % 3600 / 60 )) min. Log: $log"
