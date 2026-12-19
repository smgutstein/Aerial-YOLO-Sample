#!/usr/bin/env python3
"""Single-object tracking on VisDrone2019-SOT with a fine-tuned Ultralytics YOLO model.

For each video:
  1. Run YOLO with Ultralytics' built-in tracker (ByteTrack or BoT-SORT), frame by frame.
  2. Frame 1: the target is the track whose box overlaps the given first-frame box most.
  3. Later frames: output that track's box. If its ID disappears, switch to the nearest track of the
     same class within `reacquire_dist` target sizes; if there is none, keep the last box ("lost").
Then score every video with the standard SOT measures:
  success AUC   - share of frames whose box overlaps the truth (IoU) above a threshold, averaged over
                  thresholds 0, 0.05, ..., 1 (the area under the success curve)
  precision@20  - share of frames whose box centre is within 20 px of the true centre
and FPS for the whole pipeline (frame decode + detection + tracking).

All settings are in the config file:
    uv run python sot_track.py --config configs/sot_track.yaml

Outputs, in out_dir:
    predictions/<video>.txt   one "x,y,w,h" line per frame (VisDrone's own submission format)
    per_video.csv             scores and FPS per video
    summary.md                overall table, per-attribute table
    curves.png                success and precision curves
    <video>.mp4               for videos listed in save_video
"""
import argparse
import shutil
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Attribute order in VisDrone's <video>_attr.txt (from the VisDrone SOT toolkit, perfPlot.m)
ATTR_NAMES = ["aspect ratio change", "background clutter", "camera motion", "fast motion",
              "full occlusion", "illumination variation", "low resolution", "out of view",
              "partial occlusion", "similar object", "scale variation", "viewpoint change"]
IOU_THRESHOLDS = np.linspace(0, 1, 21)    # 0, 0.05, ..., 1 for the success curve
DIST_THRESHOLDS = np.arange(0, 51)        # 0..50 px for the precision curve


# ------------------------------------------------------------------ box helpers (boxes are x, y, w, h)

def iou(a, b):
    """IoU of each row of a (N x 4) with each row of b (N x 4), row by row."""
    x1, y1 = np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1])
    x2 = np.minimum(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2])
    y2 = np.minimum(a[:, 1] + a[:, 3], b[:, 1] + b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / np.clip(a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter, 1e-9, None)


def centre(b):
    return np.c_[b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2]


# ------------------------------------------------------------------ tracking one video

def track_video(cfg, frames, init_box, video_out=None):
    """Return (boxes: n x 4 array, status: list of str, seconds per frame: list)."""
    model = YOLO(cfg["weights"])                 # a fresh model per video, so tracker state starts empty
    kw = dict(persist=True, tracker=cfg["tracker"], imgsz=cfg["imgsz"], conf=cfg["conf"], iou=cfg["iou"],
              device=cfg["device"], half=cfg["half"], verbose=False)
    target_id, target_cls = None, None
    last = np.array(init_box, float)
    boxes, status, times, writer = [], [], [], None

    for i, f in enumerate(frames):
        t0 = time.perf_counter()
        img = cv2.imread(str(f))
        r = model.track(img, **kw)[0]
        b = r.boxes
        if b is not None and b.id is not None and len(b):
            xyxy = b.xyxy.cpu().numpy()
            dets = np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]]
            ids = b.id.int().cpu().numpy()
            cls = b.cls.int().cpu().numpy()
        else:
            dets, ids, cls = np.zeros((0, 4)), np.zeros(0, int), np.zeros(0, int)

        if i == 0:
            # Frame 1: the target is the given box. Find which track it is.
            if len(dets):
                ov = iou(dets, np.tile(last, (len(dets), 1)))
                k = ov.argmax()
                if ov[k] > 0.3:
                    target_id, target_cls = ids[k], cls[k]
            box, st = last, "init"
        elif target_id is not None and target_id in ids:
            # The target's track is still there: follow it.
            box, st = dets[ids == target_id][0], "tracked"
        else:
            # Lost the ID: nearest track of the same class (any class if never matched) close to the last box.
            size = np.sqrt(last[2] * last[3])
            ok = np.ones(len(dets), bool) if target_cls is None else (cls == target_cls)
            dist = np.hypot(*(centre(dets) - centre(last[None])).T) if len(dets) else np.zeros(0)
            ok &= dist < cfg["reacquire_dist"] * size
            if ok.any():
                k = np.flatnonzero(ok)[dist[ok].argmin()]
                target_id, target_cls = ids[k], cls[k]
                box, st = dets[k], "reacquired"
            else:
                box, st = last, "lost"                       # nothing suitable: hold the last box
        last = np.array(box, float)
        times.append(time.perf_counter() - t0)
        boxes.append(last)
        status.append(st)

        if video_out is not None:
            if writer is None:
                writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), cfg["video_fps"],
                                         (img.shape[1], img.shape[0]))
            colour = {"init": (255, 255, 255), "tracked": (0, 255, 0), "reacquired": (0, 255, 255),
                      "lost": (0, 0, 255)}[st]
            x, y, w, h = last.astype(int)
            lw = max(2, img.shape[1] // 600)
            cv2.rectangle(img, (x, y), (x + w, y + h), colour, lw)
            cv2.putText(img, f"{i + 1}  {st}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2)
            writer.write(img)
    if writer is not None:
        writer.release()
    return np.array(boxes), status, times


# ------------------------------------------------------------------ scoring

def score(pred, gt):
    """Per-frame IoU and centre error, and the video's success curve, AUC and precision@20."""
    ious = iou(pred, gt)
    err = np.hypot(*(centre(pred) - centre(gt)).T)
    success = np.array([(ious > t).mean() for t in IOU_THRESHOLDS])
    precision = np.array([(err <= d).mean() for d in DIST_THRESHOLDS])
    return {"auc": success.mean(), "prec20": (err <= 20).mean(), "mean_iou": ious.mean(),
            "success": success, "precision": precision}


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/sot_params.cfg")
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text())

    data = Path(cfg["data_dir"])
    out = Path(cfg["out_dir"])
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    shutil.copy(ap.parse_args().config, out / "config_used.yaml")      # record of what produced these results
    videos = cfg.get("videos") or sorted(p.name for p in (data / "sequences").iterdir() if p.is_dir())
    save_video = set(cfg.get("save_video") or [])

    rows, curves = [], []
    for video in videos:
        frames = sorted((data / "sequences" / video).glob("*.jpg"))
        gt = pd.read_csv(data / "annotations" / f"{video}.txt", header=None).to_numpy(float)
        pred, status, times = track_video(cfg, frames, gt[0],
                                          out / f"{video}.mp4" if video in save_video else None)
        np.savetxt(out / "predictions" / f"{video}.txt", pred, fmt="%.1f", delimiter=",")

        s = score(pred, gt)
        timed = times[1:]                                           # frame 1 includes model warm-up
        st = pd.Series(status)
        row = {"video": video, "frames": len(frames), "auc": s["auc"], "prec20": s["prec20"],
               "mean_iou": s["mean_iou"], "fps": len(timed) / sum(timed),
               "tracked": (st == "tracked").mean(), "reacquired": (st == "reacquired").sum(),
               "lost": (st == "lost").mean(), "seconds": sum(times)}
        att = data / "attributes" / f"{video}_attr.txt"
        if att.exists():
            row.update(dict(zip(ATTR_NAMES, [int(v) for v in att.read_text().strip().split(",")])))
        rows.append(row)
        curves.append((s["success"], s["precision"]))
        print(f"{video}: AUC {s['auc']:.3f}  prec@20 {s['prec20']:.3f}  {row['fps']:.1f} FPS  "
              f"lost {row['lost']:.0%} of frames, {row['reacquired']} re-acquisitions")

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_video.csv", index=False)

    # Overall = average over videos (the standard one-pass evaluation); FPS over all frames.
    total_fps = (df.frames - 1).sum() / sum(r["seconds"] for r in rows)
    success = np.mean([c[0] for c in curves], axis=0)
    precision = np.mean([c[1] for c in curves], axis=0)
    summary = [f"# SOT results: {out.name}", "",
               f"Detector `{cfg['weights']}` at imgsz {cfg['imgsz']}, tracker `{cfg['tracker']}`, "
               f"{len(df)} videos ({df.frames.sum():,} frames) from `{data.name}`.", "",
               "| Success AUC | Precision@20px | Mean IoU | FPS (end to end) | Frames lost |",
               "|---|---|---|---|---|",
               f"| {df.auc.mean():.3f} | {df.prec20.mean():.3f} | {df.mean_iou.mean():.3f} | {total_fps:.1f} | "
               f"{(df.lost * df.frames).sum() / df.frames.sum():.1%} |"]
    present = [a for a in ATTR_NAMES if a in df]
    if present:
        summary += ["", "## Success AUC by attribute", "", "| Attribute | Videos | AUC |", "|---|---|---|"]
        for a in sorted(present, key=lambda a: df[df[a] == 1].auc.mean() if (df[a] == 1).any() else 9):
            sub = df[df[a] == 1]
            if len(sub):
                summary.append(f"| {a} | {len(sub)} | {sub.auc.mean():.3f} |")
    (out / "summary.md").write_text("\n".join(summary) + "\n")
    print("\n" + "\n".join(summary))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(IOU_THRESHOLDS, success, color="#257de0", lw=2)
    axes[0].set(xlabel="IoU threshold", ylabel="share of frames with IoU above it", ylim=(0, 1),
                title=f"Success (AUC {df.auc.mean():.3f})")
    axes[1].plot(DIST_THRESHOLDS, precision, color="#257de0", lw=2)
    axes[1].axvline(20, color="gray", lw=1, ls="--")
    axes[1].set(xlabel="centre error threshold (px)", ylabel="share of frames within it", ylim=(0, 1),
                title=f"Precision (at 20 px: {df.prec20.mean():.3f})")
    plt.tight_layout()
    plt.savefig(out / "curves.png", dpi=120)
    print(f"\nResults in {out}")


if __name__ == "__main__":
    main()
