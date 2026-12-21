# aerial-yolo: object detection and tracking in drone video with Ultralytics YOLO

Fine-tunes Ultralytics YOLO (YOLOv8 and YOLO26) on the [VisDrone2019](https://github.com/VisDrone/VisDrone-Dataset)
drone dataset, exports to ONNX, and measures accuracy and speed. It then builds two trackers on top of the detectors:

- **Detection (DET):** six runs comparing model size (n, s), image size (640, 1024) and model generation (YOLOv8, YOLO26).
  For each run it reports mAP, per-class AP, latency on GPU and CPU, and the accuracy change from the ONNX export.
- **Single-object tracking (SOT):** follow one given target through a video, using the YOLO detector with ByteTrack.
  Scored with the standard SOT measures (success AUC, precision@20, normalized precision).
- **Multi-object tracking (MOT):** track every object in the scored classes, with each DET model as-is and after fine-tuning on MOT frames.
  Scored with TrackEval (HOTA, MOTA, IDF1).

All numbers below come from the files in [`results/`](results/), which the scripts write. Every run can be
reproduced with one command ([Reproduce](#reproduce)).


<p align="center"><img src="results/mot_demo.gif" width="640" alt="YOLOv8s + ByteTrack tracking vehicles and pedestrians in a VisDrone MOT video"></p>
<p align="center"><sub>Multi-object tracking with the best run by HOTA: YOLOv8s at 1024, fine-tuned on MOT frames, with ByteTrack.
VisDrone2019-MOT val video <code>uav0000086_00000_v</code>, frames 315–414 (its busiest stretch); the training data has no near-duplicates of it.
Each colour is one track ID; grey areas are ignored regions, which are not scored.</sub></p>

## Results

Hardware: NVIDIA GeForce RTX 4090 GPU, AMD Ryzen 9 7950X CPU.

Software: Ultralytics 8.4.244, PyTorch 2.15 (CUDA 13.2), Python 3.12.

### Detection: VisDrone2019-DET val (548 images)

| Run          |   Params (M) |   GFLOPs |     P |     R |   mAP50 |   mAP50-95 |   Best / last epoch |   ONNX Δ mAP50-95 |   GPU ms (PyTorch) |   GPU ms (ONNX) |   CPU ms (ONNX) |   End-to-end ms (GPU) |
|:-------------|-------------:|---------:|------:|------:|--------:|-----------:|--------------------:|------------------:|-------------------:|----------------:|----------------:|----------------------:|
| yolov8n_640  |         3.13 |      8.6 | 0.449 | 0.348 |   0.336 |      0.189 |            80 / 100 |            0.0000 |               1.73 |            1.38 |            19.3 |                  2.92 |
| yolov8s_640  |        11.13 |     28.5 | 0.522 | 0.395 |   0.398 |      0.228 |            68 / 100 |            0.0000 |               1.78 |            1.93 |            52.0 |                  3.06 |
| yolov8n_1024 |         3.13 |     22.1 | 0.566 | 0.440 |   0.456 |      0.270 |            78 / 100 |            0.0000 |               1.74 |            2.25 |            52.8 |                  3.34 |
| yolov8s_1024 |        11.13 |     72.8 | 0.600 | 0.496 |   0.511 |      0.310 |            66 / 100 |            0.0000 |               2.71 |            3.52 |           142.3 |                  3.61 |
| yolo26n_1024 |         2.39 |     14.3 | 0.568 | 0.436 |   0.453 |      0.269 |            89 / 100 |            0.0003 |               2.68 |            2.59 |            33.6 |                  4.74 |
| yolo26s_1024 |         9.47 |     54.2 | 0.612 | 0.488 |   0.509 |      0.308 |            45 / 100 |            0.0001 |               2.99 |            3.72 |           112.5 |                  4.69 |

- GFLOPs at each run's own image size. mAP: best.pt on val (VisDrone2019-DET val, 548 images).
- Latency: batch size 1, mean ms per image; model-only unless marked end-to-end; CPU = ONNX Runtime limited to 4 threads.

What the table shows:

- **Image size matters most.** Going from 640 to 1024 adds about 0.08 mAP50-95 (+43% for YOLOv8n, +36% for
  YOLOv8s): at 640 the median object is only 11 px across (see [Data](#data)). YOLOv8n at 1024 beats YOLOv8s
  at 640 (0.270 vs 0.228) with under a third of the parameters, at the same CPU latency.
- **The cost of 1024 shows on the CPU, not the GPU.** CPU latency rises 2.7×. On the RTX 4090 at batch size 1,
  every model runs in 1.4–3.7 ms (2.9–4.7 ms end to end), so the GPU numbers mostly reflect fixed overhead rather
  than model size.
- **YOLO26 matches YOLOv8's accuracy with less compute.** At 1024, YOLO26 is within 0.002 mAP50-95 of YOLOv8 at
  both sizes, with 24% (n) and 15% (s) fewer parameters, 35% and 26% fewer GFLOPs, and 36% and 21% lower CPU latency.
- **The ONNX export loses nothing measurable:** at most 0.0003 mAP50-95 below the PyTorch model.
- Every run's best epoch came before the last, and `best.pt` is chosen on val, the set reported here, so these
  val numbers are slightly optimistic.

Per-class mAP50-95:

| class           |   yolov8n_640 |   yolov8s_640 |   yolov8n_1024 |   yolov8s_1024 |   yolo26n_1024 |   yolo26s_1024 |
|:----------------|--------------:|--------------:|---------------:|---------------:|---------------:|---------------:|
| pedestrian      |         0.148 |         0.195 |          0.245 |          0.292 |          0.258 |          0.306 |
| people          |         0.101 |         0.122 |          0.164 |          0.199 |          0.165 |          0.194 |
| bicycle         |         0.039 |         0.063 |          0.095 |          0.133 |          0.096 |          0.141 |
| car             |         0.496 |         0.539 |          0.585 |          0.615 |          0.585 |          0.613 |
| van             |         0.259 |         0.294 |          0.353 |          0.389 |          0.338 |          0.374 |
| truck           |         0.194 |         0.240 |          0.271 |          0.315 |          0.256 |          0.303 |
| tricycle        |         0.120 |         0.156 |          0.190 |          0.232 |          0.191 |          0.225 |
| awning-tricycle |         0.079 |         0.088 |          0.123 |          0.130 |          0.103 |          0.133 |
| bus             |         0.297 |         0.387 |          0.424 |          0.507 |          0.439 |          0.499 |
| motor           |         0.153 |         0.196 |          0.245 |          0.291 |          0.258 |          0.288 |

Cars are the easiest class (0.61 at best). Bicycles, awning-tricycles and "people" (people sitting or riding, as
opposed to standing or walking pedestrians) stay below 0.20 even with the best models. They are among the smallest
classes (people: median 7 px at 640) or the rarest (awning-tricycle: 3,246 training boxes, against 144,867 cars), and
easily confused with a neighbouring class (see the confusion matrix below). Every class gains from 1024 over 640.

<p align="center"><img src="results/det/yolov8s_1024/confusion_matrix_normalized.svg" width="560" alt="Normalized confusion matrix, YOLOv8s at 1024, VisDrone2019-DET val"></p>

The confusion matrix of the best DET model (YOLOv8s at 1024; each column is a true class and adds up to 100%) shows
that the weak classes are mostly **mistaken for a similar class**, more than missed:

- 39% of vans are labelled car, and 20% of trucks.
- 26% of awning-tricycles are labelled tricycle, and 27% of bicycles motor.
- 15% of "people" are labelled pedestrian.

Misses (true objects predicted as background) are highest for the smallest classes: people 21%, pedestrian and
bicycle 17%, against 5% for cars. This is also why pooled tracking scores, which ignore class labels, are higher than
the class averages ([MOT](#multi-object-tracking-visdrone2019-mot-val)).

Each run's records are in `results/det/<run>/`: `run_summary.json`, `per_class.csv`, `benchmark.json`, `args.yaml`
(every training setting) and `results.csv` (per-epoch losses and val metrics).

### Single-object tracking: VisDrone2019-SOT val

Detector: `yolo26n_1024`, the smallest and fastest model at 1024 (2.4 M parameters), with ByteTrack.
11 videos, 7,046 frames.

| Success AUC | Precision@20px | Norm. precision | Mean IoU | FPS (end to end) | Frames lost |
|---:|---:|---:|---:|---:|---:|
| 0.307 | 0.491 | 0.371 | 0.310 | 93.0 | 46.1% |

Scores are averaged over the 11 videos; "frames lost" is the share of all frames with no box on the target.

<img src="results/sot/yolo26n_1024_bytetrack_val/curves.png" width="720" alt="SOT success, precision and normalized precision curves">

| Video | Frames | Target (px) | Frame 1 | Frames lost | Success AUC |
|:--|--:|--:|:--|--:|--:|
| uav0000317_00000_s | 529 | 22 | matched | 0.0% | 0.770 |
| uav0000086_00870_s | 697 | 60 | matched | 0.0% | 0.763 |
| uav0000245_00001_s | 768 | 47 | matched | 3.6% | 0.501 |
| uav0000053_00264_s | 167 | 27 | matched | 0.0% | 0.482 |
| uav0000115_00606_s | 388 | 43 | matched | 0.5% | 0.416 |
| uav0000029_01102_s | 568 | 33 | matched | 23.9% | 0.235 |
| uav0000024_00000_s | 1478 | 48 | matched | 59.5% | 0.139 |
| uav0000092_00575_s | 269 | 14 | detected, no track | 99.6% | 0.041 |
| uav0000092_01150_s | 922 | 16 | detected, no track | 97.7% | 0.026 |
| uav0000317_02945_s | 644 | 61 | matched | 96.9% | 0.002 |
| uav0000054_00000_s | 616 | 24 | matched | 66.1% | 0.002 |

What the results show:

- **The tracker either holds the target or loses it.** In the five videos where it lost under 4% of frames,
  success AUC averages 0.59 (0.42–0.77). Four videos fail almost completely (AUC below 0.05). The curves show the
  same split: the success curve starts at 0.50, because about half of all frames have no overlap with the target,
  and the precision curve levels off near 0.5. When the target is followed, the box is usually close: about 40% of
  frames are within 5 px.
- **Two failures start in frame 1.** In both `uav0000092` videos the target is a 14–16 px pedestrian that the
  detector finds only at confidence 0.02, far below the 0.1 that detections need to reach the tracker, so it is
  never followed.
- **Two failures come from losing the target.** The tricycle in `uav0000317_02945_s` (fast motion) is followed only
  briefly near the start (2.5% of frames). In `uav0000054_00000_s` the person leaves the view, and re-finding by
  class and distance then picks other people, none of them the target.
- **So the two limits are tiny targets and re-finding a lost one.** Starting the track from the given first-frame
  box, whatever the detector's confidence, would fix the first. The method has no model of what the target looks
  like, only its class and last position; appearance features (re-identification) would help with the second.

Results by VisDrone attribute (occlusion, fast motion, ...) are in
[`summary.md`](results/sot/yolo26n_1024_bytetrack_val/summary.md). With 1–10 videos per attribute, they mostly
reflect which videos fail.

### Multi-object tracking: VisDrone2019-MOT val

ByteTrack on every DET model, as trained on DET and after fine-tuning on MOT frames. Scored on the five classes
VisDrone's MOT evaluation uses (pedestrian, car, van, truck, bus).

| Detector     | Trained on    |  HOTA |   MOTA |  IDF1 | ID switches |  FPS |
|:-------------|:--------------|------:|-------:|------:|------------:|-----:|
| yolov8n_640  | DET           | 0.338 | -0.004 | 0.384 |        1443 | 75.1 |
| yolov8n_640  | DET + MOT     | 0.328 | -0.017 | 0.370 |        1533 | 75.6 |
| yolov8s_640  | DET           | 0.360 |  0.125 | 0.427 |        1455 | 73.8 |
| yolov8s_640  | DET + MOT     | 0.360 |  0.101 | 0.411 |        1264 | 78.2 |
| yolov8n_1024 | DET           | 0.373 | -0.024 | 0.415 |        1403 | 68.6 |
| yolov8n_1024 | DET + MOT     | 0.382 | -0.005 | 0.426 |        1269 | 73.7 |
| yolov8s_1024 | DET           | 0.403 |  0.098 | 0.476 |        1469 | 66.3 |
| **yolov8s_1024** | **DET + MOT** | **0.408** | **0.125** | **0.480** | **1140** | 69.8 |
| yolo26n_1024 | DET           | 0.378 |  0.090 | 0.446 |        1512 | 63.1 |
| yolo26n_1024 | DET + MOT     | 0.384 |  0.070 | 0.453 |        1206 | 66.3 |
| yolo26s_1024 | DET           | 0.399 |  0.008 | 0.453 |        1480 | 64.5 |
| yolo26s_1024 | DET + MOT     | 0.390 |  0.059 | 0.447 |        1331 | 64.7 |

HOTA, MOTA and IDF1 are averaged over the five classes. "DET + MOT" = fine-tuned on MOT frames after DET training.
FPS covers the whole pipeline: reading the frame, detection and tracking. The full table, with detection mAP on
the MOT frames, is in [`results/mot/experiments.md`](results/mot/experiments.md).

**Why MOTA is low.** MOTA is 1 − (false boxes + misses + ID switches) / true boxes, with boxes matched at IoU 0.5,
so it goes negative when the errors outnumber the true boxes. Take YOLOv8s at 1024 before fine-tuning
([`summary.md`](results/mot/yolov8s_1024_bytetrack_val/summary.md)): its class-averaged MOTA is 0.098, but pooled over
all classes it is 0.267.
- **The average is dragged down by buses.** Buses are only 264 of the 72,690 true boxes, but count as a fifth of the
  average, and their MOTA is −0.125 (110 false boxes, 187 misses). The other four classes average 0.154.
- **Even pooled, false boxes are the largest error:** 29,089, against 23,012 misses and 1,217 ID switches. The
  detector runs at confidence 0.1 so that ByteTrack can use weak detections; raising it would trade false boxes for
  misses (not tuned here). On small objects, a box only a few pixels off also fails IoU 0.5, and then counts as
  both a false box and a miss.

HOTA averages over IoU thresholds from 0.05 to 0.95 and weighs detection and association equally, so it is the
headline measure here.

What the table shows:

- **1024 beats 640 for every model,** by 0.03–0.05 HOTA, as in detection.
- **Fine-tuning on MOT frames mainly steadies identities.** It cut ID switches by 10–22% for five of the six
  models. Its effect on HOTA is small and mixed: +0.004 to +0.009 for three models, no change for YOLOv8s at 640
  (−0.001), and −0.009 and −0.010 for YOLO26s and YOLOv8n at 640.
- **The best run is YOLOv8s at 1024, fine-tuned on MOT** (HOTA 0.408, IDF1 0.480, fewest ID switches).
  YOLO26s, level with it in detection mAP, tracks slightly worse.
- **The tracking pipeline, not the detector, sets the speed:** 63–78 FPS for every model, compared with
  1.4–3.7 ms per image for the detector alone.

## How it works

### Data

VisDrone2019 is not redistributed here. Download DET, MOT and SOT from the
[VisDrone dataset page](https://github.com/VisDrone/VisDrone-Dataset) into:

```
data/DET/VisDrone2019-DET-train, -val, -test-dev     images/, annotations/
data/SOT/VisDrone2019-SOT-val                        sequences/, annotations/, attributes/
data/MOT/VisDrone2019-MOT-train, -val, -test-dev     sequences/, annotations/
```

The three notebooks explore each dataset before it is used: class balance, object sizes, objects per image,
ignored regions, and near-duplicate images that could leak between training and evaluation.

- [`DataExplorer_DET.ipynb`](DataExplorer_DET.ipynb)
- [`DataExplorer_SOT.ipynb`](DataExplorer_SOT.ipynb)
- [`DataExplorer_MOT.ipynb`](DataExplorer_MOT.ipynb)

The finding that shaped the experiments: **objects are tiny.** Resized to 640, the median object is 11 px across and
a third are under 8 px; for pedestrians the median is 8 px. At 1024 the median is 18 px and 14% are under 8 px,
which is why the best runs use 1024. Classes are also very unbalanced: DET train has 144,867 cars but only 3,246
awning-tricycles.

### Detection

- `det_to_yolo.py` converts DET annotations to YOLO labels in `data/DET_yolo/`. It keeps the ten classes and
  drops ignored regions and "others". The labels were checked byte for byte against an earlier conversion.
- `train.py` fine-tunes from COCO weights for 100 epochs, with early stopping off so all runs are comparable.
  Every setting is in [`configs/train_params.cfg`](configs/train_params.cfg).
- After training, `train.py` exports `best.onnx` and evaluates `best.pt` and `best.onnx` with the same settings.
  It saves `run_summary.json` (size, accuracy, training summary, ONNX difference, software versions) and
  `per_class.csv`.
- `benchmark.py` measures latency at batch size 1 on the val images:
  - model-only: PyTorch on GPU, ONNX Runtime on GPU, ONNX Runtime on CPU with 4 threads
  - end-to-end: Ultralytics predict, including preprocessing and NMS
- `make_table.py` collects all of this into `results/det/`.

Ignored regions are left unmasked for DET: they cover 0.34% of training pixels (see the DET notebook).

### Single-object tracking

`sot_track.py` runs the YOLO detector with Ultralytics' ByteTrack and picks one track as the target:

1. **Frame 1:** the track that overlaps the given first-frame box most.
2. **Later frames:** that track's box.
3. **If the track's ID disappears:** the nearest track of the same class within 3 target sizes. If there is
   none, it keeps the last box.

This keeps the whole system YOLO-based. Its limit is that it can only follow objects the detector finds, so
`summary.md` also reports, for each video, whether the detector found the target in frame 1.

Scores: success AUC, precision@20 px, and normalized precision. Normalized precision divides the centre error by
the target's size, so it is fair to tiny targets. Results are also broken down by VisDrone's attributes
(occlusion, scale change, fast motion, ...). FPS covers the whole pipeline.

### Multi-object tracking

- `mot_to_yolo.py` turns MOT videos into YOLO training frames: every 5th train frame and every 10th val frame,
  with ignored regions painted grey.
- `mot_finetune_runs.py` fine-tunes each DET model on these frames plus the DET train images, so it keeps what
  it learned on DET: 30 epochs, SGD, lr0 0.002.
- `mot_track.py` runs YOLO + ByteTrack on every val video and scores the tracks with
  [TrackEval](https://github.com/JonathonLuiten/TrackEval), the reference implementation of HOTA, CLEAR MOT and
  IDF1. Predictions inside ignored regions are dropped first, as the VisDrone toolkit does.
- The headline numbers are averaged over the five scored classes. A pooled score (class labels ignored) shows
  how much class confusion costs.
- `test_mot_track.py` checks the scoring on tiny made-up videos with known answers.

## Reproduce

### Setup

Needs Linux with an NVIDIA GPU and a driver that supports CUDA 13.2 (the PyTorch build in `uv.lock`).
`nvidia-smi` shows the highest CUDA version your driver supports.

1. **Install [uv](https://docs.astral.sh/uv/)**, which manages Python and the packages. No system Python is needed:
   uv downloads the right one.
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. **Clone the repo and create the environment.** `uv sync` makes `.venv/` with Python 3.12 and the exact package
   versions in `uv.lock`. It downloads about 6 GB, mostly PyTorch and its CUDA libraries.
   ```bash
   git clone <repo URL> && cd <repo folder>
   uv sync
   ```
3. **Check that PyTorch sees the GPU.** This should print `True` and the GPU's name:
   ```bash
   uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
4. **Download VisDrone** into `data/`, as described in [Data](#data).

Commands are run with `uv run python ...`, which uses `.venv/` without activating it.

### Run everything

```bash
bash run_all.sh               # all six models, about 9 hours; or bash run_quick.sh, below
```

`run_all.sh` runs each step in turn: the MOT scoring tests, data conversion, the six DET training runs, the
benchmark, the tables, SOT, MOT fine-tuning, and MOT tracking. It stops at the first step that fails, and
`bash run_all.sh <step>` resumes from that step.

Each script can also be run on its own, with its settings in `configs/<script>.cfg`, e.g.:

```bash
uv run python train.py model=yolo26n.pt imgsz=1024   # one DET run
uv run python benchmark.py
uv run python make_table.py
uv run python sot_track.py
uv run python mot_track.py
```

`render_mot.py` makes the demo GIF from saved tracks (`ffmpeg` comes with the `imageio-ffmpeg` dependency).

### Run time

`run_all.sh` takes **9 h 14 min** on the RTX 4090, and ~98% of that is training. Wall-clock time per model, from the
run's log (Note: 3 mins unaccounted for, assuming between expt processes):

| Model        | DET training (100 epochs) | MOT fine-tuning (30 epochs) | MOT tracking, DET model | MOT tracking, fine-tuned |
|:-------------|--------------------------:|----------------------------:|------------------------:|-------------------------:|
| yolov8n_640  |                    22 min |                      11 min |                    45 s |                     45 s |
| yolov8s_640  |                    32 min |                      15 min |                    46 s |                     44 s |
| yolov8n_1024 |                    51 min |                      26 min |                    49 s |                     46 s |
| yolov8s_1024 |                    72 min |                      37 min |                    51 s |                     49 s |
| yolo26n_1024 |                    77 min |                      40 min |                    53 s |                     51 s |
| yolo26s_1024 |                   105 min |                      54 min |                    53 s |                     52 s |
| **Total**    |            **5 h 58 min** |               **3 h 3 min** |               **5 min** |                **5 min** |

Training times include the ONNX export and the final evaluation. The other steps take a minute or less each: the data
conversion, the benchmark, the tables, and SOT (11 videos, 7,046 frames).

### Quick run: one model, about 40 minutes

`run_quick.sh` runs the whole pipeline with the fastest model, YOLOv8n at 640:

```bash
bash run_quick.sh
```

It runs these commands, with settings in [`configs/quick/`](configs/quick/): copies of the full configs with only the
model and output folders changed. Results go to `results/quick/`, leaving the full results alone.

```bash
uv run python test_mot_track.py                                              # MOT scoring tests
uv run python det_to_yolo.py && uv run python mot_to_yolo.py                 # VisDrone -> YOLO datasets
uv run python train.py --config configs/quick/train_params.cfg               # DET training, ~22 min
uv run python benchmark.py --config configs/quick/benchmark.cfg              # speed
uv run python make_table.py --config configs/quick/make_table.cfg            # detection table
uv run python sot_track.py --config configs/quick/sot_params.cfg             # single-object tracking
uv run python mot_finetune_runs.py --config configs/quick/mot_runs.cfg       # MOT fine-tuning, ~11 min
uv run python mot_track_runs.py --config configs/quick/mot_runs.cfg          # MOT tracking, before and after
uv run python render_mot.py --config configs/quick/render_mot.cfg            # demo GIF
```

For a check in a few minutes, `uv run python train.py --smoke` trains one DET model for a single epoch, to test the
paths, the GPU, the ONNX export and the run records.

## Repository layout

```
det_to_yolo.py, mot_to_yolo.py       VisDrone -> YOLO datasets
train.py                             training, ONNX export, evaluation (DET and MOT fine-tuning)
benchmark.py, make_table.py          speed measurements, comparison tables
sot_track.py                         single-object tracking and scoring
mot_track.py, mot_utils.py           multi-object tracking and scoring
mot_finetune_runs.py, mot_track_runs.py   loops over the six DET models
test_mot_track.py                    checks of the MOT scoring
render_mot.py                        demo clip / GIF of saved MOT tracks
run_all.sh                           everything, in order (about 9 hours)
run_quick.sh                         the same with one model (about 40 minutes); settings in configs/quick/
configs/                             one .cfg per script (Ultralytics dataset files keep .yaml)
DataExplorer_*.ipynb                 dataset exploration
results/                             tables, summaries and plots written by the scripts
```

## Next steps

- **SOT:** start the track from the given first-frame box, so tiny targets aren't lost before tracking starts; add
  appearance re-identification to re-find a lost target.
- **MOT:** tiled inference (e.g. SAHI) for high-resolution video. On the 4K val video only 29% of the objects are
  found, against 56–65% on the others.
- **MOT:** tune the detection confidence threshold, which trades false boxes against misses, and give final numbers on
  test-dev (all numbers here are on val).
- **Video in, video out:** run the ONNX model and tracker on a drone video file (FFmpeg / OpenCV).
- **Domain shift:** label a few hundred frames of new drone footage in CVAT and measure how the VisDrone models hold up.
- TensorRT export and latency.

## License

AGPL-3.0, as required by Ultralytics. See [LICENSE](LICENSE). The VisDrone data has its own terms of use.
