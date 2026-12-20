# MOT results: yolo26s_1024_mot_bytetrack_val

Detector `/home/steven/Projects/AerialTracker/aerial-yolo/runs/visdrone_mot/yolo26s_1024_mot/weights/best.pt` at imgsz 1024, tracker `bytetrack.yaml`, 7 videos (2,846 frames) from `VisDrone2019-MOT-val`.

Weights id `7539fe1b38` (30 epochs, trained 2026-12-20T08:50:53).

Class average over pedestrian, car, van, truck, bus: **HOTA 0.390, MOTA 0.059, IDF1 0.447**, 1331 ID switches. FPS (end to end): 64.7.
Detection on this split's frames: mAP50 0.505, mAP50-95 0.262.

## Per class (TrackEval)

Pooled = all eval classes scored together, class labels ignored. Counts in the class-average row are sums.

| class         |   HOTA |   DetA |   AssA |   MOTA |   MOTP |   IDF1 |   IDSW |   Frag |   MT |   ML |    FP |    FN |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-----:|-----:|------:|------:|
| pedestrian    |  0.380 |  0.348 |  0.419 |  0.160 |  0.726 |  0.458 |    691 |    914 |   71 |   53 | 15323 | 11208 |
| car           |  0.480 |  0.399 |  0.594 |  0.290 |  0.783 |  0.566 |    414 |    519 |  120 |   44 | 11647 | 10517 |
| van           |  0.322 |  0.240 |  0.431 |  0.020 |  0.787 |  0.356 |    192 |    135 |   10 |   22 |  2489 |  4027 |
| truck         |  0.448 |  0.332 |  0.605 | -0.002 |  0.782 |  0.528 |     26 |     20 |    6 |    2 |   953 |   383 |
| bus           |  0.320 |  0.214 |  0.480 | -0.174 |  0.770 |  0.329 |      8 |      5 |    1 |    1 |   142 |   160 |
| pooled        |  0.453 |  0.398 |  0.534 |  0.296 |  0.759 |  0.541 |   1110 |   1455 |  229 |   98 | 27148 | 22889 |
| class average |  0.390 |  0.307 |  0.506 |  0.059 |  0.770 |  0.447 |   1331 |   1593 |  208 |  122 | 30554 | 26295 |

## Per video (pooled)

| video              |   HOTA |   MOTA |   IDF1 |   IDSW |   fps |
|:-------------------|-------:|-------:|-------:|-------:|------:|
| uav0000268_05773_v |  0.376 |  0.227 |  0.387 |     28 |  48.0 |
| uav0000117_02622_v |  0.406 |  0.311 |  0.471 |    383 |  60.6 |
| uav0000339_00001_v |  0.408 |  0.286 |  0.434 |    206 |  84.1 |
| uav0000182_00000_v |  0.439 |  0.236 |  0.584 |     98 |  94.2 |
| uav0000086_00000_v |  0.473 |  0.295 |  0.599 |    113 | 108.7 |
| uav0000137_00458_v |  0.502 |  0.393 |  0.602 |    247 |  52.9 |
| uav0000305_00000_v |  0.550 |  0.338 |  0.694 |     35 |  88.8 |
