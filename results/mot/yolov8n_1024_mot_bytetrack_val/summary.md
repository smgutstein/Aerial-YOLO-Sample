# MOT results: yolov8n_1024_mot_bytetrack_val

Detector `/home/steven/Projects/AerialTracker/aerial-yolo/runs/visdrone_mot/yolov8n_1024_mot/weights/best.pt` at imgsz 1024, tracker `bytetrack.yaml`, 7 videos (2,846 frames) from `VisDrone2019-MOT-val`.

Weights id `e8d56f31ed` (30 epochs, trained 2026-12-20T06:39:44).

Class average over pedestrian, car, van, truck, bus: **HOTA 0.382, MOTA -0.005, IDF1 0.426**, 1269 ID switches. FPS (end to end): 73.7.
Detection on this split's frames: mAP50 0.471, mAP50-95 0.246.

## Per class (TrackEval)

Pooled = all eval classes scored together, class labels ignored. Counts in the class-average row are sums.

| class         |   HOTA |   DetA |   AssA |   MOTA |   MOTP |   IDF1 |   IDSW |   Frag |   MT |   ML |    FP |    FN |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-----:|-----:|------:|------:|
| pedestrian    |  0.369 |  0.343 |  0.400 |  0.214 |  0.725 |  0.445 |    623 |    859 |   62 |   73 | 11755 | 13102 |
| car           |  0.460 |  0.387 |  0.564 |  0.284 |  0.785 |  0.524 |    481 |    556 |  108 |   48 | 10423 | 11890 |
| van           |  0.391 |  0.285 |  0.542 |  0.113 |  0.805 |  0.442 |    150 |    142 |   11 |   18 |  2236 |  3685 |
| truck         |  0.394 |  0.294 |  0.529 | -0.148 |  0.784 |  0.432 |     15 |     26 |    5 |    2 |  1095 |   450 |
| bus           |  0.296 |  0.141 |  0.622 | -0.485 |  0.785 |  0.287 |      0 |      2 |    1 |    1 |   207 |   185 |
| pooled        |  0.437 |  0.386 |  0.513 |  0.302 |  0.760 |  0.508 |   1084 |   1344 |  207 |  126 | 23018 | 26614 |
| class average |  0.382 |  0.290 |  0.531 | -0.005 |  0.777 |  0.426 |   1269 |   1585 |  187 |  142 | 25716 | 29312 |

## Per video (pooled)

| video              |   HOTA |   MOTA |   IDF1 |   IDSW |   fps |
|:-------------------|-------:|-------:|-------:|-------:|------:|
| uav0000268_05773_v |  0.349 |  0.172 |  0.336 |     10 |  53.5 |
| uav0000117_02622_v |  0.374 |  0.214 |  0.425 |    387 |  62.5 |
| uav0000182_00000_v |  0.409 |  0.239 |  0.493 |    138 | 117.3 |
| uav0000339_00001_v |  0.437 |  0.454 |  0.479 |    113 | 105.8 |
| uav0000086_00000_v |  0.461 |  0.370 |  0.582 |    144 | 128.9 |
| uav0000137_00458_v |  0.484 |  0.404 |  0.573 |    254 |  63.6 |
| uav0000305_00000_v |  0.552 |  0.330 |  0.683 |     38 | 104.0 |
