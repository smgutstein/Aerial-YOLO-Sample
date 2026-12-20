# MOT results: yolov8n_1024_bytetrack_val

Detector `/home/steven/Projects/AerialTracker/aerial-yolo/runs/visdrone/yolov8n_1024/weights/best.pt` at imgsz 1024, tracker `bytetrack.yaml`, 7 videos (2,846 frames) from `VisDrone2019-MOT-val`.

Weights id `951d5f6cfd` (100 epochs, trained 2026-12-20T01:31:45).

Class average over pedestrian, car, van, truck, bus: **HOTA 0.373, MOTA -0.024, IDF1 0.415**, 1403 ID switches. FPS (end to end): 68.6.
Detection on this split's frames: mAP50 0.449, mAP50-95 0.229.

## Per class (TrackEval)

Pooled = all eval classes scored together, class labels ignored. Counts in the class-average row are sums.

| class         |   HOTA |   DetA |   AssA |   MOTA |   MOTP |   IDF1 |   IDSW |   Frag |   MT |   ML |    FP |    FN |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-----:|-----:|------:|------:|
| pedestrian    |  0.344 |  0.332 |  0.361 |  0.167 |  0.716 |  0.410 |    730 |   1047 |   55 |   67 | 12906 | 13343 |
| car           |  0.456 |  0.373 |  0.575 |  0.227 |  0.780 |  0.520 |    463 |    605 |  114 |   44 | 12402 | 11729 |
| van           |  0.371 |  0.304 |  0.459 |  0.180 |  0.809 |  0.406 |    202 |    160 |   12 |   19 |  1666 |  3740 |
| truck         |  0.439 |  0.311 |  0.621 | -0.068 |  0.795 |  0.509 |      4 |     15 |    5 |    2 |  1004 |   443 |
| bus           |  0.254 |  0.126 |  0.516 | -0.629 |  0.779 |  0.233 |      4 |      2 |    1 |    1 |   237 |   189 |
| pooled        |  0.423 |  0.374 |  0.496 |  0.260 |  0.754 |  0.489 |   1197 |   1588 |  206 |  117 | 25676 | 26905 |
| class average |  0.373 |  0.289 |  0.506 | -0.024 |  0.776 |  0.415 |   1403 |   1829 |  187 |  133 | 28215 | 29444 |

## Per video (pooled)

| video              |   HOTA |   MOTA |   IDF1 |   IDSW |   fps |
|:-------------------|-------:|-------:|-------:|-------:|------:|
| uav0000268_05773_v |  0.318 |  0.138 |  0.303 |     19 |  49.9 |
| uav0000117_02622_v |  0.368 |  0.216 |  0.417 |    400 |  60.7 |
| uav0000182_00000_v |  0.409 |  0.131 |  0.503 |    122 | 104.5 |
| uav0000339_00001_v |  0.426 |  0.373 |  0.463 |    165 | 101.0 |
| uav0000086_00000_v |  0.426 |  0.326 |  0.526 |    167 | 121.2 |
| uav0000137_00458_v |  0.476 |  0.342 |  0.560 |    277 |  56.5 |
| uav0000305_00000_v |  0.562 |  0.370 |  0.698 |     47 |  93.5 |
