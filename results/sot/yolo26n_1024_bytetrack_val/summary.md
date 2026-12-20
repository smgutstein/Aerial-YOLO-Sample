# SOT results: yolo26n_1024_bytetrack_val

Detector `/home/steven/Projects/AerialTracker/aerial-yolo/runs/visdrone/yolo26n_1024/weights/best.pt` at imgsz 1024, tracker `bytetrack.yaml`, 11 videos (7,046 frames) from `VisDrone2019-SOT-val`.

| Success AUC | Precision@20px | Norm. precision | Mean IoU | FPS (end to end) | Frames lost |
|---|---|---|---|---|---|
| 0.307 | 0.491 | 0.371 | 0.310 | 93.0 | 46.1% |

## Success AUC by attribute

| Attribute | Videos | AUC |
|---|---|---|
| out of view | 1 | 0.002 |
| fast motion | 2 | 0.014 |
| aspect ratio change | 3 | 0.055 |
| similar object | 3 | 0.139 |
| low resolution | 3 | 0.189 |
| background clutter | 7 | 0.232 |
| illumination variation | 8 | 0.261 |
| full occlusion | 2 | 0.277 |
| viewpoint change | 5 | 0.311 |
| partial occlusion | 4 | 0.318 |
| camera motion | 10 | 0.333 |
| scale variation | 4 | 0.353 |

## Frame 1: was the target picked up?

detected, no track = YOLO sees the target, but below the tracker's confidence for starting a track; not detected = nothing overlaps it even at confidence 0.01.

| Video | AUC | Diagnosis | Target px | Best detection IoU | Its conf | Its class | Best track IoU | First followed |
|---|---|---|---|---|---|---|---|---|
| uav0000054_00000_s | 0.002 | matched | 24 | 0.68 | 0.34 | people | 0.68 | 2 |
| uav0000317_02945_s | 0.002 | matched | 61 | 0.73 | 0.64 | tricycle | 0.73 | 20 |
| uav0000092_01150_s | 0.026 | detected, no track | 16 | 0.50 | 0.02 | pedestrian | 0.00 | 43 |
| uav0000092_00575_s | 0.041 | detected, no track | 14 | 0.41 | 0.02 | pedestrian | 0.00 | never |
| uav0000024_00000_s | 0.139 | matched | 48 | 0.75 | 0.48 | pedestrian | 0.75 | 2 |
| uav0000029_01102_s | 0.235 | matched | 33 | 0.75 | 0.13 | pedestrian | 0.46 | 2 |
| uav0000115_00606_s | 0.416 | matched | 43 | 0.81 | 0.79 | car | 0.81 | 2 |
| uav0000053_00264_s | 0.482 | matched | 27 | 0.39 | 0.55 | pedestrian | 0.39 | 2 |
| uav0000245_00001_s | 0.501 | matched | 47 | 0.86 | 0.89 | car | 0.86 | 2 |
| uav0000086_00870_s | 0.763 | matched | 60 | 0.79 | 0.79 | pedestrian | 0.79 | 2 |
| uav0000317_00000_s | 0.770 | matched | 22 | 0.75 | 0.61 | motor | 0.75 | 2 |
