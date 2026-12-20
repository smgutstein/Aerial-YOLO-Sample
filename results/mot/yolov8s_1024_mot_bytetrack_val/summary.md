# MOT results: yolov8s_1024_mot_bytetrack_val

Detector `/home/steven/Projects/AerialTracker/aerial-yolo/runs/visdrone_mot/yolov8s_1024_mot/weights/best.pt` at imgsz 1024, tracker `bytetrack.yaml`, 7 videos (2,846 frames) from `VisDrone2019-MOT-val`.

Weights id `2d01ef237f` (30 epochs, trained 2026-12-20T07:16:40).

Class average over pedestrian, car, van, truck, bus: **HOTA 0.408, MOTA 0.125, IDF1 0.480**, 1140 ID switches. FPS (end to end): 69.8.
Detection on this split's frames: mAP50 0.534, mAP50-95 0.279.

## Per class (TrackEval)

Pooled = all eval classes scored together, class labels ignored. Counts in the class-average row are sums.

| class         |   HOTA |   DetA |   AssA |   MOTA |   MOTP |   IDF1 |   IDSW |   Frag |   MT |   ML |    FP |    FN |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-----:|-----:|------:|------:|
| pedestrian    |  0.396 |  0.383 |  0.413 |  0.302 |  0.729 |  0.489 |    604 |    888 |   72 |   51 | 10421 | 11586 |
| car           |  0.490 |  0.413 |  0.598 |  0.310 |  0.794 |  0.577 |    346 |    474 |  121 |   43 | 11633 |  9981 |
| van           |  0.344 |  0.266 |  0.447 |  0.160 |  0.789 |  0.394 |    184 |    159 |   11 |   19 |  1480 |  4086 |
| truck         |  0.495 |  0.361 |  0.680 |  0.150 |  0.781 |  0.621 |      6 |     14 |    6 |    2 |   774 |   375 |
| bus           |  0.313 |  0.161 |  0.608 | -0.299 |  0.778 |  0.318 |      0 |      2 |    1 |    1 |   159 |   184 |
| pooled        |  0.467 |  0.420 |  0.537 |  0.369 |  0.766 |  0.561 |    972 |   1416 |  227 |  100 | 21582 | 23327 |
| class average |  0.408 |  0.317 |  0.549 |  0.125 |  0.774 |  0.480 |   1140 |   1537 |  211 |  116 | 24467 | 26212 |

## Per video (pooled)

| video              |   HOTA |   MOTA |   IDF1 |   IDSW |   fps |
|:-------------------|-------:|-------:|-------:|-------:|------:|
| uav0000268_05773_v |  0.385 |  0.245 |  0.394 |     25 |  50.0 |
| uav0000117_02622_v |  0.393 |  0.260 |  0.454 |    399 |  62.5 |
| uav0000339_00001_v |  0.448 |  0.461 |  0.494 |    127 | 100.1 |
| uav0000182_00000_v |  0.459 |  0.289 |  0.615 |     65 | 105.4 |
| uav0000086_00000_v |  0.491 |  0.456 |  0.633 |    100 | 127.1 |
| uav0000137_00458_v |  0.530 |  0.502 |  0.639 |    224 |  61.1 |
| uav0000305_00000_v |  0.573 |  0.422 |  0.717 |     32 |  93.3 |
