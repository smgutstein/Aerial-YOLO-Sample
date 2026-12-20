# MOT results: yolov8n_640_mot_bytetrack_val

Detector `/home/steven/Projects/AerialTracker/aerial-yolo/runs/visdrone_mot/yolov8n_640_mot/weights/best.pt` at imgsz 640, tracker `bytetrack.yaml`, 7 videos (2,846 frames) from `VisDrone2019-MOT-val`.

Weights id `c457fe356c` (30 epochs, trained 2026-12-20T05:58:58).

Class average over pedestrian, car, van, truck, bus: **HOTA 0.328, MOTA -0.017, IDF1 0.370**, 1533 ID switches. FPS (end to end): 75.6.
Detection on this split's frames: mAP50 0.427, mAP50-95 0.224.

## Per class (TrackEval)

Pooled = all eval classes scored together, class labels ignored. Counts in the class-average row are sums.

| class         |   HOTA |   DetA |   AssA |   MOTA |   MOTP |   IDF1 |   IDSW |   Frag |   MT |   ML |    FP |    FN |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-----:|-----:|------:|------:|
| pedestrian    |  0.287 |  0.285 |  0.293 |  0.138 |  0.714 |  0.332 |    704 |    880 |   40 |  107 | 10561 | 16663 |
| car           |  0.440 |  0.366 |  0.543 |  0.252 |  0.784 |  0.505 |    575 |    635 |  105 |   49 | 10152 | 13077 |
| van           |  0.281 |  0.246 |  0.322 |  0.122 |  0.815 |  0.320 |    221 |    203 |    7 |   22 |  1404 |  4380 |
| truck         |  0.362 |  0.298 |  0.440 |  0.092 |  0.783 |  0.419 |     24 |     26 |    4 |    2 |   587 |   623 |
| bus           |  0.271 |  0.155 |  0.475 | -0.689 |  0.796 |  0.274 |      9 |      5 |    1 |    1 |   272 |   165 |
| pooled        |  0.390 |  0.348 |  0.455 |  0.261 |  0.757 |  0.443 |   1289 |   1485 |  173 |  164 | 20259 | 32191 |
| class average |  0.328 |  0.270 |  0.415 | -0.017 |  0.779 |  0.370 |   1533 |   1749 |  157 |  181 | 22976 | 34908 |

## Per video (pooled)

| video              |   HOTA |   MOTA |   IDF1 |   IDSW |   fps |
|:-------------------|-------:|-------:|-------:|-------:|------:|
| uav0000117_02622_v |  0.325 |  0.206 |  0.364 |    364 |  75.8 |
| uav0000268_05773_v |  0.329 |  0.159 |  0.320 |     14 |  51.9 |
| uav0000086_00000_v |  0.346 |  0.185 |  0.408 |    311 | 126.2 |
| uav0000339_00001_v |  0.382 |  0.380 |  0.412 |    103 | 120.6 |
| uav0000182_00000_v |  0.394 |  0.261 |  0.479 |    177 | 118.7 |
| uav0000137_00458_v |  0.457 |  0.359 |  0.527 |    279 |  67.5 |
| uav0000305_00000_v |  0.582 |  0.492 |  0.735 |     41 | 106.1 |
