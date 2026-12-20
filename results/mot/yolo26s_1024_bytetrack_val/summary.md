# MOT results: yolo26s_1024_bytetrack_val

Detector `/home/steven/Projects/AerialTracker/aerial-yolo/runs/visdrone/yolo26s_1024/weights/best.pt` at imgsz 1024, tracker `bytetrack.yaml`, 7 videos (2,846 frames) from `VisDrone2019-MOT-val`.

Weights id `b79750097d` (100 epochs, trained 2026-12-20T05:45:56).

Class average over pedestrian, car, van, truck, bus: **HOTA 0.399, MOTA 0.008, IDF1 0.453**, 1480 ID switches. FPS (end to end): 64.5.
Detection on this split's frames: mAP50 0.483, mAP50-95 0.247.

## Per class (TrackEval)

Pooled = all eval classes scored together, class labels ignored. Counts in the class-average row are sums.

| class         |   HOTA |   DetA |   AssA |   MOTA |   MOTP |   IDF1 |   IDSW |   Frag |   MT |   ML |    FP |    FN |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-----:|-----:|------:|------:|
| pedestrian    |  0.377 |  0.355 |  0.404 |  0.185 |  0.719 |  0.462 |    713 |   1021 |   67 |   49 | 14633 | 11075 |
| car           |  0.465 |  0.400 |  0.561 |  0.300 |  0.777 |  0.548 |    521 |    618 |  120 |   43 | 11098 | 10662 |
| van           |  0.377 |  0.278 |  0.519 |  0.023 |  0.795 |  0.423 |    224 |    185 |   13 |   19 |  2998 |  3464 |
| truck         |  0.454 |  0.310 |  0.665 | -0.118 |  0.788 |  0.537 |     22 |     16 |    6 |    2 |  1104 |   393 |
| bus           |  0.322 |  0.159 |  0.651 | -0.348 |  0.787 |  0.296 |      0 |      2 |    1 |    1 |   167 |   189 |
| pooled        |  0.444 |  0.396 |  0.520 |  0.294 |  0.752 |  0.531 |   1171 |   1639 |  226 |   95 | 27194 | 22977 |
| class average |  0.399 |  0.300 |  0.560 |  0.008 |  0.773 |  0.453 |   1480 |   1842 |  207 |  114 | 30000 | 25783 |

## Per video (pooled)

| video              |   HOTA |   MOTA |   IDF1 |   IDSW |   fps |
|:-------------------|-------:|-------:|-------:|-------:|------:|
| uav0000268_05773_v |  0.340 |  0.190 |  0.346 |     42 |  48.1 |
| uav0000117_02622_v |  0.398 |  0.253 |  0.464 |    386 |  60.8 |
| uav0000339_00001_v |  0.408 |  0.298 |  0.432 |    186 |  84.6 |
| uav0000182_00000_v |  0.435 |  0.227 |  0.564 |    109 |  90.7 |
| uav0000086_00000_v |  0.471 |  0.371 |  0.610 |    144 | 108.2 |
| uav0000137_00458_v |  0.494 |  0.392 |  0.589 |    266 |  53.0 |
| uav0000305_00000_v |  0.549 |  0.323 |  0.690 |     38 |  85.3 |
