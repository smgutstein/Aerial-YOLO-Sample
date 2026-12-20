# MOT results: yolo26n_1024_bytetrack_val

Detector `/home/steven/Projects/AerialTracker/aerial-yolo/runs/visdrone/yolo26n_1024/weights/best.pt` at imgsz 1024, tracker `bytetrack.yaml`, 7 videos (2,846 frames) from `VisDrone2019-MOT-val`.

Weights id `9c6445bb82` (100 epochs, trained 2026-12-20T04:01:01).

Class average over pedestrian, car, van, truck, bus: **HOTA 0.378, MOTA 0.090, IDF1 0.446**, 1512 ID switches. FPS (end to end): 63.1.
Detection on this split's frames: mAP50 0.468, mAP50-95 0.242.

## Per class (TrackEval)

Pooled = all eval classes scored together, class labels ignored. Counts in the class-average row are sums.

| class         |   HOTA |   DetA |   AssA |   MOTA |   MOTP |   IDF1 |   IDSW |   Frag |   MT |   ML |    FP |    FN |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-----:|-----:|------:|------:|
| pedestrian    |  0.355 |  0.354 |  0.361 |  0.249 |  0.717 |  0.431 |    731 |   1005 |   58 |   64 | 10408 | 13206 |
| car           |  0.461 |  0.390 |  0.567 |  0.272 |  0.776 |  0.535 |    533 |    655 |  113 |   46 | 11636 | 10987 |
| van           |  0.338 |  0.278 |  0.414 |  0.016 |  0.787 |  0.364 |    217 |    198 |   12 |   15 |  3047 |  3467 |
| truck         |  0.426 |  0.320 |  0.567 |  0.077 |  0.796 |  0.520 |     23 |     25 |    4 |    2 |   687 |   544 |
| bus           |  0.312 |  0.246 |  0.398 | -0.167 |  0.824 |  0.380 |      8 |      2 |    0 |    0 |   152 |   148 |
| pooled        |  0.428 |  0.391 |  0.488 |  0.307 |  0.752 |  0.502 |   1277 |   1621 |  205 |  113 | 23346 | 25768 |
| class average |  0.378 |  0.317 |  0.461 |  0.090 |  0.780 |  0.446 |   1512 |   1885 |  187 |  127 | 25930 | 28352 |

## Per video (pooled)

| video              |   HOTA |   MOTA |   IDF1 |   IDSW |   fps |
|:-------------------|-------:|-------:|-------:|-------:|------:|
| uav0000268_05773_v |  0.319 |  0.122 |  0.317 |     76 |  46.6 |
| uav0000117_02622_v |  0.371 |  0.243 |  0.423 |    408 |  58.2 |
| uav0000182_00000_v |  0.409 |  0.208 |  0.520 |    116 |  91.1 |
| uav0000339_00001_v |  0.424 |  0.432 |  0.465 |    156 |  86.9 |
| uav0000086_00000_v |  0.445 |  0.410 |  0.559 |    186 | 110.9 |
| uav0000137_00458_v |  0.485 |  0.403 |  0.570 |    302 |  51.0 |
| uav0000305_00000_v |  0.565 |  0.405 |  0.712 |     33 |  83.2 |
