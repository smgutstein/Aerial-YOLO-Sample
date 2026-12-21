#!/usr/bin/env python3
"""Benchmark trained YOLO runs: latency (FPS) on GPU and CPU. Results are saved in each run's folder.

Two measurements per run, at batch size 1 and at the image size the run was trained at:

1. Model-only latency: the same preprocessed val image through the network, nothing else.
   One measurement per entry in the config's model_only section, saved under the entry's name, e.g.
     pytorch_gpu  (runtime: pytorch)  best.pt on the GPU (FP32), timed with CUDA synchronization
     onnx_gpu     (runtime: onnx, provider: CUDAExecutionProvider)  best.onnx with ONNX Runtime on the GPU
     onnx_cpu_4t  (runtime: onnx, provider: CPUExecutionProvider, threads: 4)  best.onnx on the CPU,
                  threads capped (rough edge-device stand-in)
2. End-to-end latency: Ultralytics predict on real val images, one at a time, split into
   preprocess / inference / postprocess (postprocess includes NMS), plus wall-clock FPS.
   Timed after untimed passes over the same images (warmup_passes), so the first run measured pays no
   one-off costs that later runs don't: reading the files from disk, first use of each input shape.

Usage:
    python benchmark.py                                  # uses configs/benchmark.cfg
    python benchmark.py --config configs/other.cfg

Writes <run folder>/benchmark.json for each run (read by make_table.py).
Needs best.onnx next to best.pt for the ONNX measurements (train.py exports it).
Accuracy, including ONNX-vs-PyTorch parity, is recorded by train.py, not here.
Run with nothing else using the GPU: shared GPUs give unreliable timings.
"""
import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import yaml
from ultralytics import YOLO

ort.set_default_logger_severity(3)
REPO = Path(__file__).resolve().parent                   # folder containing this script


def repo_path(p) -> Path:
    """Relative paths are taken relative to the repo; absolute paths are kept."""
    p = Path(p)
    return p if p.is_absolute() else (REPO / p).resolve()


def val_images(data_yaml: Path) -> list[Path]:
    """Sorted list of val image paths, read from the dataset yaml (path + val)."""
    d = yaml.safe_load(data_yaml.read_text())
    val_dir = Path(d["path"]) / d["val"]
    return sorted(p for p in val_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def letterbox(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """Resize so the longer side is `size`, pad to a size x size square, and return a 1x3xHxW float32 tensor.

    Same idea as Ultralytics' preprocessing: keep the aspect ratio, pad with gray (114), RGB, scale to 0-1.
    """
    h, w = img_bgr.shape[:2]
    scale = size / max(h, w)
    nh, nw = round(h * scale), round(w * scale)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    x = canvas[:, :, ::-1].transpose(2, 0, 1)            # BGR -> RGB, HWC -> CHW
    return np.ascontiguousarray(x[None], dtype=np.float32) / 255.0


def timing_stats(seconds: list[float]) -> dict:
    """Mean / median / 90th-percentile latency in ms, and FPS from the mean."""
    ms = np.array(seconds) * 1000
    return {"mean_ms": round(float(ms.mean()), 2), "p50_ms": round(float(np.median(ms)), 2),
            "p90_ms": round(float(np.percentile(ms, 90)), 2), "fps": round(1000 / float(ms.mean()), 1)}


# ---------------------------------------------------------------------------------------------
# 1. Model-only latency
# ---------------------------------------------------------------------------------------------
def time_pytorch_gpu(weights: Path, x: np.ndarray, device: int, warmup: int, iters: int) -> dict:
    """best.pt on the GPU, FP32. torch.cuda.synchronize() makes the timer wait for the GPU to finish."""
    import torch
    net = YOLO(weights).model.fuse().eval().to(f"cuda:{device}")
    t = torch.from_numpy(x).to(f"cuda:{device}")
    times = []
    with torch.inference_mode():
        for i in range(warmup + iters):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            net(t)
            torch.cuda.synchronize(device)
            if i >= warmup:                              # discard the warm-up runs
                times.append(time.perf_counter() - start)
    return timing_stats(times)


def time_onnx(onnx_path: Path, x: np.ndarray, provider: str, warmup: int, iters: int,
              threads: int = 0, device: int = 0) -> dict:
    """best.onnx with ONNX Runtime, on the given provider (CUDAExecutionProvider or CPUExecutionProvider)."""
 
    opts = ort.SessionOptions()
    if provider == "CPUExecutionProvider" and threads:
        opts.intra_op_num_threads = threads              # threads used inside one operation
        opts.inter_op_num_threads = 1                    # run operations one after another
    providers = [(provider, {"device_id": device})] if provider == "CUDAExecutionProvider" else [provider]
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    if sess.get_providers()[0] != provider:              # ORT silently falls back to CPU otherwise
        raise RuntimeError(f"{provider} not available (got {sess.get_providers()}); "
                           "is onnxruntime-gpu installed and matching your CUDA version?")
    input_name = sess.get_inputs()[0].name
    times = []
    for i in range(warmup + iters):
        start = time.perf_counter()
        sess.run(None, {input_name: x})                  # run() returns only when the result is ready
        if i >= warmup:
            times.append(time.perf_counter() - start)
    return timing_stats(times)


# ---------------------------------------------------------------------------------------------
# 2. End-to-end latency (Ultralytics predict)
# ---------------------------------------------------------------------------------------------
def time_end_to_end(model_path: Path, images: list[Path], imgsz: int, device, warmup_passes: int = 1) -> dict:
    """Ultralytics predict, one image at a time. Returns Ultralytics' own preprocess / inference /
    postprocess times (ms per image) and wall-clock FPS, which also includes reading the image file.

    Before timing: a few predictions on the first image (start-up), then warmup_passes untimed passes over all
    the images. That puts the files in the OS file cache and runs every input shape once (Ultralytics
    letterboxes each image to its own aspect ratio), so whichever run is measured first isn't slower for it."""
    model = YOLO(model_path, task="detect")
    for _ in range(3):                                   # start-up: model to the GPU, predictor set-up
        model.predict(str(images[0]), imgsz=imgsz, device=device, verbose=False)
    for _ in range(warmup_passes):                       # untimed passes over the same images
        for img in images:
            model.predict(str(img), imgsz=imgsz, device=device, verbose=False)
    parts = {"preprocess": [], "inference": [], "postprocess": []}
    start = time.perf_counter()
    for img in images:
        r = model.predict(str(img), imgsz=imgsz, device=device, verbose=False)[0]
        for k in parts:
            parts[k].append(r.speed[k])                  # ms, measured by Ultralytics
    wall = time.perf_counter() - start
    out = {f"{k}_ms": round(float(np.mean(v)), 2) for k, v in parts.items()}
    out["total_ms"] = round(sum(out.values()), 2)
    out["wall_fps"] = round(len(images) / wall, 1)
    return out


def check_model_only(mo: dict):
    """Stop with a clear message if the config's model_only section isn't one entry per measurement,
    each with runtime: pytorch, or runtime: onnx and a provider. Nothing is skipped silently."""
    if not isinstance(mo, dict) or not all(isinstance(m, dict) for m in mo.values()):
        raise SystemExit("model_only must list one entry per measurement, e.g.\n"
                         "  model_only:\n    onnx_gpu:\n      runtime: onnx\n      provider: CUDAExecutionProvider")
    for name, m in mo.items():
        if m.get("runtime") not in ("pytorch", "onnx"):
            raise SystemExit(f"model_only.{name}: runtime must be pytorch or onnx, not {m.get('runtime')!r}")
        if m["runtime"] == "onnx" and m.get("provider") not in ("CUDAExecutionProvider", "CPUExecutionProvider"):
            raise SystemExit(f"model_only.{name}: provider must be CUDAExecutionProvider or "
                             f"CPUExecutionProvider, not {m.get('provider')!r}")
    if not mo:
        print("Note: no model_only entries in the config; only end-to-end latency will be measured")


def hardware() -> str:
    """GPU and CPU names, for the table caption (benchmark numbers only mean something with these)."""
    gpu = "no GPU"
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return f"GPU: {gpu}; CPU: {cpu}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=REPO / "configs" / "benchmark.cfg", type=Path)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    data_yaml = repo_path(cfg["data"])
    runs_dir = repo_path(cfg["runs_dir"])
    device = cfg.get("device", 0)
    mo, e2e = cfg.get("model_only") or {}, cfg.get("end_to_end") or {}
    check_model_only(mo)                                 # stop now on a config mistake, not after hours of timing

    images = val_images(data_yaml)
    e2e_images = images[: e2e.get("n_images", 100)]
    hw = hardware()
    print(hw)

    for run in cfg["runs"]:
        run_dir = runs_dir / run
        weights_dir = run_dir / "weights"
        pt, onnx_path = weights_dir / "best.pt", weights_dir / "best.onnx"
        if not pt.exists():
            print(f"\nSkipping {run}: {pt} not found")
            continue
        imgsz = int(yaml.safe_load((run_dir / "args.yaml").read_text())["imgsz"])
        x = letterbox(cv2.imread(str(images[0])), imgsz)    # one fixed input for all model-only timings
        print(f"\n=== {run} (imgsz {imgsz})")
        record = {"run": run, "imgsz": imgsz, "hardware": hw,
                  "measured_at": datetime.now().isoformat(timespec="seconds"),
                  "settings": {"model_only": mo, "end_to_end": e2e},
                  "model_only": {}, "end_to_end": {}}

        # 1. Model-only: one measurement per config entry, saved under the entry's name
        for name, m in mo.items():
            if m["runtime"] == "onnx" and not onnx_path.exists():
                print(f"  {name}: skipped, {onnx_path.name} not found")
                continue
            try:
                if m["runtime"] == "pytorch":
                    s = time_pytorch_gpu(pt, x, device, m.get("warmup", 20), m.get("iters", 200))
                else:                                    # onnx (check_model_only allows nothing else)
                    s = time_onnx(onnx_path, x, m["provider"], m.get("warmup", 20), m.get("iters", 200),
                                  threads=m.get("threads", 0), device=device)
            except Exception as e:                       # report and carry on with the other entries
                print(f"  {name}: FAILED ({e})")
                continue
            print(f"  model-only  {name:14s} {s['mean_ms']:8.2f} ms  {s['fps']:8.1f} FPS")
            record["model_only"][name] = s

        # 2. End-to-end
        for backend in e2e.get("backends", []):
            path = pt if backend == "pytorch_gpu" else onnx_path
            if not path.exists():
                print(f"  end-to-end {backend}: skipped, {path.name} not found")
                continue
            dev = "cpu" if backend.endswith("cpu") else device
            try:
                s = time_end_to_end(path, e2e_images, imgsz, dev, e2e.get("warmup_passes", 1))
            except Exception as e:
                print(f"  end-to-end {backend}: FAILED ({e})")
                continue
            print(f"  end-to-end  {backend:14s} {s['total_ms']:8.2f} ms  (pre {s['preprocess_ms']}, "
                  f"infer {s['inference_ms']}, post {s['postprocess_ms']})  {s['wall_fps']} FPS wall-clock")
            record["end_to_end"][backend] = s

        (run_dir / "benchmark.json").write_text(json.dumps(record, indent=2))
        print(f"  saved {run_dir / 'benchmark.json'}")


if __name__ == "__main__":
    main()
