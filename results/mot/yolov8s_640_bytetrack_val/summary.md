# MOT results: yolov8s_640_bytetrack_val

Detector `/home/steven/Projects/AerialTracker/aerial-yolo/runs/visdrone/yolov8s_640/weights/best.pt` at imgsz 640, tracker `bytetrack.yaml`, 7 videos (2,846 frames) from `VisDrone2019-MOT-val`.

Weights id `34c3cbee8f` (100 epochs, trained 2026-12-20T00:40:52).

Class average over pedestrian, car, van, truck, bus: **HOTA 0.360, MOTA 0.125, IDF1 0.427**, 1455 ID switches. FPS (end to end): 73.8.
Detection on this split's frames: mAP50 0.419, mAP50-95 0.204.

## Per class (TrackEval)

Pooled = all eval classes scored together, class labels ignored. Counts in the class-average row are sums.

| class         |   HOTA |   DetA |   AssA |   MOTA |   MOTP |   IDF1 |   IDSW |   Frag |   MT |   ML |    FP |    FN |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-----:|-----:|------:|------:|
| pedestrian    |  0.337 |  0.328 |  0.351 |  0.173 |  0.711 |  0.402 |    782 |   1076 |   47 |   73 | 11858 | 14155 |
| car           |  0.441 |  0.358 |  0.563 |  0.186 |  0.777 |  0.506 |    555 |    654 |  111 |   46 | 13293 | 12063 |
| van           |  0.338 |  0.223 |  0.519 |  0.056 |  0.775 |  0.396 |     89 |    135 |    9 |   20 |  1976 |  4394 |
| truck         |  0.345 |  0.318 |  0.374 |  0.188 |  0.771 |  0.450 |     28 |     26 |    3 |    2 |   468 |   607 |
| bus           |  0.341 |  0.200 |  0.579 |  0.023 |  0.771 |  0.379 |      1 |      3 |    1 |    1 |    73 |   184 |
| pooled        |  0.419 |  0.371 |  0.495 |  0.264 |  0.749 |  0.490 |   1332 |   1723 |  189 |  125 | 24218 | 27953 |
| class average |  0.360 |  0.286 |  0.477 |  0.125 |  0.761 |  0.427 |   1455 |   1894 |  171 |  142 | 27668 | 31403 |

## Per video (pooled)

| video              |   HOTA |   MOTA |   IDF1 |   IDSW |   fps |
|:-------------------|-------:|-------:|-------:|-------:|------:|
| uav0000268_05773_v |  0.330 |  0.121 |  0.325 |     19 |  53.5 |
| uav0000117_02622_v |  0.364 |  0.241 |  0.426 |    413 |  67.3 |
| uav0000339_00001_v |  0.402 |  0.332 |  0.425 |    162 | 105.7 |
| uav0000182_00000_v |  0.417 |  0.215 |  0.524 |    153 | 107.6 |
| uav0000086_00000_v |  0.424 |  0.317 |  0.525 |    200 | 131.9 |
| uav0000137_00458_v |  0.459 |  0.300 |  0.535 |    339 |  61.4 |
| uav0000305_00000_v |  0.560 |  0.421 |  0.712 |     46 | 103.5 |
