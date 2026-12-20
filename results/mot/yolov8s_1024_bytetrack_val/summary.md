# MOT results: yolov8s_1024_bytetrack_val

Detector `/home/steven/Projects/AerialTracker/aerial-yolo/runs/visdrone/yolov8s_1024/weights/best.pt` at imgsz 1024, tracker `bytetrack.yaml`, 7 videos (2,846 frames) from `VisDrone2019-MOT-val`.

Weights id `fe1a827bde` (100 epochs, trained 2026-12-20T02:43:49).

Class average over pedestrian, car, van, truck, bus: **HOTA 0.403, MOTA 0.098, IDF1 0.476**, 1469 ID switches. FPS (end to end): 66.3.
Detection on this split's frames: mAP50 0.488, mAP50-95 0.247.

## Per class (TrackEval)

Pooled = all eval classes scored together, class labels ignored. Counts in the class-average row are sums.

| class         |   HOTA |   DetA |   AssA |   MOTA |   MOTP |   IDF1 |   IDSW |   Frag |   MT |   ML |    FP |    FN |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-----:|-----:|------:|------:|
| pedestrian    |  0.374 |  0.356 |  0.397 |  0.172 |  0.717 |  0.446 |    722 |   1028 |   68 |   49 | 14581 | 11515 |
| car           |  0.471 |  0.395 |  0.583 |  0.241 |  0.775 |  0.553 |    522 |    637 |  114 |   39 | 13528 | 10093 |
| van           |  0.367 |  0.292 |  0.468 |  0.089 |  0.786 |  0.435 |    212 |    206 |   12 |   16 |  2617 |  3402 |
| truck         |  0.475 |  0.352 |  0.642 |  0.112 |  0.776 |  0.608 |     13 |     11 |    6 |    2 |   816 |   378 |
| bus           |  0.330 |  0.179 |  0.609 | -0.125 |  0.775 |  0.341 |      0 |      2 |    1 |    1 |   110 |   187 |
| pooled        |  0.444 |  0.395 |  0.521 |  0.267 |  0.751 |  0.526 |   1217 |   1650 |  221 |   92 | 29089 | 23012 |
| class average |  0.403 |  0.315 |  0.540 |  0.098 |  0.766 |  0.476 |   1469 |   1884 |  201 |  107 | 31652 | 25575 |

## Per video (pooled)

| video              |   HOTA |   MOTA |   IDF1 |   IDSW |   fps |
|:-------------------|-------:|-------:|-------:|-------:|------:|
| uav0000268_05773_v |  0.361 |  0.128 |  0.379 |     62 |  49.4 |
| uav0000117_02622_v |  0.373 |  0.206 |  0.423 |    429 |  55.4 |
| uav0000339_00001_v |  0.426 |  0.358 |  0.454 |    173 |  96.3 |
| uav0000182_00000_v |  0.439 |  0.163 |  0.584 |    102 |  95.7 |
| uav0000086_00000_v |  0.470 |  0.344 |  0.590 |    133 | 120.3 |
| uav0000137_00458_v |  0.496 |  0.372 |  0.594 |    280 |  54.6 |
| uav0000305_00000_v |  0.560 |  0.358 |  0.694 |     38 |  90.2 |
