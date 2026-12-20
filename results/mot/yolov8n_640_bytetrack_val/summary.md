# MOT results: yolov8n_640_bytetrack_val

Detector `/home/steven/Projects/AerialTracker/aerial-yolo/runs/visdrone/yolov8n_640/weights/best.pt` at imgsz 640, tracker `bytetrack.yaml`, 7 videos (2,846 frames) from `VisDrone2019-MOT-val`.

Weights id `5aa99d0e3c` (100 epochs, trained 2026-12-20T00:09:27).

Class average over pedestrian, car, van, truck, bus: **HOTA 0.338, MOTA -0.004, IDF1 0.384**, 1443 ID switches. FPS (end to end): 75.1.
Detection on this split's frames: mAP50 0.389, mAP50-95 0.202.

## Per class (TrackEval)

Pooled = all eval classes scored together, class labels ignored. Counts in the class-average row are sums.

| class         |   HOTA |   DetA |   AssA |   MOTA |   MOTP |   IDF1 |   IDSW |   Frag |   MT |   ML |    FP |    FN |
|:--------------|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-------:|-----:|-----:|------:|------:|
| pedestrian    |  0.281 |  0.281 |  0.284 |  0.088 |  0.708 |  0.326 |    717 |    965 |   41 |  102 | 12375 | 16459 |
| car           |  0.437 |  0.356 |  0.554 |  0.214 |  0.775 |  0.498 |    523 |    697 |  102 |   47 | 11488 | 13001 |
| van           |  0.295 |  0.219 |  0.398 |  0.114 |  0.801 |  0.347 |    177 |    185 |    6 |   23 |  1215 |  4669 |
| truck         |  0.378 |  0.266 |  0.537 | -0.116 |  0.798 |  0.441 |     23 |     26 |    3 |    3 |   877 |   617 |
| bus           |  0.299 |  0.166 |  0.538 | -0.322 |  0.788 |  0.307 |      3 |      3 |    1 |    1 |   166 |   180 |
| pooled        |  0.390 |  0.343 |  0.463 |  0.224 |  0.749 |  0.443 |   1261 |   1637 |  170 |  158 | 23174 | 31979 |
| class average |  0.338 |  0.258 |  0.462 | -0.004 |  0.774 |  0.384 |   1443 |   1876 |  153 |  176 | 26121 | 34926 |

## Per video (pooled)

| video              |   HOTA |   MOTA |   IDF1 |   IDSW |   fps |
|:-------------------|-------:|-------:|-------:|-------:|------:|
| uav0000268_05773_v |  0.326 |  0.166 |  0.321 |     16 |  53.1 |
| uav0000086_00000_v |  0.339 |  0.147 |  0.402 |    273 | 130.6 |
| uav0000117_02622_v |  0.346 |  0.202 |  0.393 |    366 |  70.0 |
| uav0000339_00001_v |  0.381 |  0.332 |  0.402 |    126 | 118.0 |
| uav0000182_00000_v |  0.394 |  0.204 |  0.467 |    168 | 111.6 |
| uav0000137_00458_v |  0.444 |  0.270 |  0.522 |    272 |  64.1 |
| uav0000305_00000_v |  0.565 |  0.427 |  0.710 |     40 | 105.8 |
