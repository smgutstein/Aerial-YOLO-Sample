# MOT results: yolo26n_1024_mot_bytetrack_val

Detector `/home/steven/Projects/AerialTracker/aerial-yolo/runs/visdrone_mot/yolo26n_1024_mot/weights/best.pt` at imgsz 1024, tracker `bytetrack.yaml`, 7 videos (2,846 frames) from `VisDrone2019-MOT-val`.

Weights id `87496ffb3f` (30 epochs, trained 2026-12-20T07:56:24).

Class average over pedestrian, car, van, truck, bus: **HOTA 0.384, MOTA 0.070, IDF1 0.453**, 1206 ID switches. FPS (end to end): 66.3.
Detection on this split's frames: mAP50 0.479, mAP50-95 0.256.

## Per class (TrackEval)

Pooled = all eval classes scored together, class labels ignored. Counts in the class-average row are sums.

| class         |   HOTA |   DetA |   AssA |   MOTA |   MOTP |   IDF1 |   IDSW |   Frag |   MT |   ML |    FP |    FN |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-----:|-----:|------:|------:|
| pedestrian    |  0.358 |  0.352 |  0.366 |  0.302 |  0.728 |  0.444 |    557 |    787 |   45 |   80 |  7743 | 14309 |
| car           |  0.476 |  0.401 |  0.586 |  0.327 |  0.789 |  0.555 |    456 |    550 |  112 |   48 |  9406 | 11545 |
| van           |  0.374 |  0.287 |  0.492 |  0.118 |  0.795 |  0.431 |    166 |    179 |   11 |   18 |  2195 |  3676 |
| truck         |  0.434 |  0.304 |  0.621 | -0.019 |  0.796 |  0.519 |     15 |     20 |    4 |    2 |   845 |   525 |
| bus           |  0.278 |  0.203 |  0.381 | -0.379 |  0.829 |  0.317 |     12 |      4 |    0 |    0 |   193 |   159 |
| pooled        |  0.442 |  0.397 |  0.513 |  0.361 |  0.763 |  0.526 |   1023 |   1316 |  188 |  135 | 17815 | 27647 |
| class average |  0.384 |  0.309 |  0.489 |  0.070 |  0.788 |  0.453 |   1206 |   1540 |  172 |  148 | 20382 | 30214 |

## Per video (pooled)

| video              |   HOTA |   MOTA |   IDF1 |   IDSW |   fps |
|:-------------------|-------:|-------:|-------:|-------:|------:|
| uav0000268_05773_v |  0.360 |  0.151 |  0.356 |     25 |  48.6 |
| uav0000117_02622_v |  0.377 |  0.297 |  0.430 |    360 |  58.8 |
| uav0000339_00001_v |  0.433 |  0.477 |  0.481 |    102 |  94.2 |
| uav0000086_00000_v |  0.441 |  0.428 |  0.567 |    130 | 108.9 |
| uav0000182_00000_v |  0.442 |  0.356 |  0.578 |    121 | 102.6 |
| uav0000137_00458_v |  0.503 |  0.480 |  0.604 |    246 |  56.6 |
| uav0000305_00000_v |  0.564 |  0.415 |  0.711 |     39 |  88.7 |
