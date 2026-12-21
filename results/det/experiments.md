| Run          |   Params (M) |   GFLOPs |     P |     R |   mAP50 |   mAP50-95 |   Best / last epoch |   ONNX Δ mAP50-95 |   GPU ms (PyTorch) |   GPU ms (ONNX) |   CPU ms (ONNX) |   End-to-end ms (GPU) |
|:-------------|-------------:|---------:|------:|------:|--------:|-----------:|--------------------:|------------------:|-------------------:|----------------:|----------------:|----------------------:|
| yolov8n_640  |         3.13 |      8.6 | 0.449 | 0.348 |   0.336 |      0.189 |            80 / 100 |            0.0000 |               1.73 |            1.38 |            19.3 |                  2.92 |
| yolov8s_640  |        11.13 |     28.5 | 0.522 | 0.395 |   0.398 |      0.228 |            68 / 100 |            0.0000 |               1.78 |            1.93 |            52.0 |                  3.06 |
| yolov8n_1024 |         3.13 |     22.1 | 0.566 | 0.440 |   0.456 |      0.270 |            78 / 100 |            0.0000 |               1.74 |            2.25 |            52.8 |                  3.34 |
| yolov8s_1024 |        11.13 |     72.8 | 0.600 | 0.496 |   0.511 |      0.310 |            66 / 100 |            0.0000 |               2.71 |            3.52 |           142.3 |                  3.61 |
| yolo26n_1024 |         2.39 |     14.3 | 0.568 | 0.436 |   0.453 |      0.269 |            89 / 100 |            0.0003 |               2.68 |            2.59 |            33.6 |                  4.74 |
| yolo26s_1024 |         9.47 |     54.2 | 0.612 | 0.488 |   0.509 |      0.308 |            45 / 100 |            0.0001 |               2.99 |            3.72 |           112.5 |                  4.69 |

- GFLOPs at each run's own image size. mAP: best.pt on val (VisDrone2019-DET val, 548 images).
- Latency: batch size 1, mean ms per image; model-only unless marked end-to-end; CPU = ONNX Runtime limited to 4 threads.
- Hardware: GPU: NVIDIA GeForce RTX 4090; CPU: AMD Ryzen 9 7950X 16-Core Processor
