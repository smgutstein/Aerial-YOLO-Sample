# MOT results: yolov8s_640_mot_bytetrack_val

Detector `/home/steven/Projects/AerialTracker/aerial-yolo/runs/visdrone_mot/yolov8s_640_mot/weights/best.pt` at imgsz 640, tracker `bytetrack.yaml`, 7 videos (2,846 frames) from `VisDrone2019-MOT-val`.

Weights id `913ca19529` (30 epochs, trained 2026-12-20T06:13:54).

Class average over pedestrian, car, van, truck, bus: **HOTA 0.360, MOTA 0.101, IDF1 0.411**, 1264 ID switches. FPS (end to end): 78.2.
Detection on this split's frames: mAP50 0.443, mAP50-95 0.223.

## Per class (TrackEval)

Pooled = all eval classes scored together, class labels ignored. Counts in the class-average row are sums.

| class         |   HOTA |   DetA |   AssA |   MOTA |   MOTP |   IDF1 |   IDSW |   Frag |   MT |   ML |    FP |    FN |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-----:|-----:|------:|------:|
| pedestrian    |  0.352 |  0.337 |  0.372 |  0.195 |  0.717 |  0.418 |    687 |    966 |   53 |   75 | 11996 | 13395 |
| car           |  0.461 |  0.379 |  0.578 |  0.266 |  0.788 |  0.534 |    471 |    607 |  104 |   45 | 10555 | 12327 |
| van           |  0.330 |  0.229 |  0.477 |  0.092 |  0.789 |  0.388 |     91 |    139 |    8 |   21 |  1693 |  4428 |
| truck         |  0.347 |  0.284 |  0.423 |  0.040 |  0.765 |  0.428 |     13 |     25 |    3 |    2 |   681 |   610 |
| bus           |  0.308 |  0.178 |  0.537 | -0.087 |  0.760 |  0.289 |      2 |      2 |    1 |    1 |    93 |   192 |
| pooled        |  0.435 |  0.385 |  0.512 |  0.310 |  0.757 |  0.510 |   1136 |   1509 |  190 |  127 | 21537 | 27471 |
| class average |  0.360 |  0.281 |  0.477 |  0.101 |  0.764 |  0.411 |   1264 |   1739 |  169 |  144 | 25018 | 30952 |

## Per video (pooled)

| video              |   HOTA |   MOTA |   IDF1 |   IDSW |   fps |
|:-------------------|-------:|-------:|-------:|-------:|------:|
| uav0000268_05773_v |  0.350 |  0.173 |  0.345 |     11 |  55.2 |
| uav0000117_02622_v |  0.367 |  0.248 |  0.418 |    409 |  71.2 |
| uav0000339_00001_v |  0.410 |  0.363 |  0.434 |    135 | 117.4 |
| uav0000086_00000_v |  0.436 |  0.307 |  0.542 |    165 | 138.7 |
| uav0000182_00000_v |  0.443 |  0.341 |  0.564 |    110 | 121.9 |
| uav0000137_00458_v |  0.492 |  0.432 |  0.590 |    269 |  68.1 |
| uav0000305_00000_v |  0.568 |  0.422 |  0.714 |     37 | 109.1 |
