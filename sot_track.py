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
  norm. precision - the centre error divided by the true box's size (x error / true width,
                  y error / true height), so 0.5 means "off by half the target"; the score is the
                  area under the curve of "share of frames within the threshold" for thresholds 0-0.5
                  (TrackingNet, LaSOT). Unlike precision@20, it is fair to tiny targets: 18 px off a
                  14 px pedestrian is a miss, 18 px off a 200 px bus is a hit.
and FPS for the whole pipeline (frame decode + detection + tracking).

All settings are in the config file:
    uv run python sot_track.py                                   # uses configs/sot_params.cfg
    uv run python sot_track.py --config configs/other.cfg

Outputs go to <project>/<name>/. With name: null the folder is named automatically, as train.py does:
    <detector run>_<tracker>_<split>      e.g. yolo26n_1024_bytetrack_val
so changing the weights, the tracker or the split gives a new folder instead of overwriting results.
Relative paths in the config are taken relative to this repo, not the folder you run from.

Outputs, in <project>/<name>/:
    predictions/<video>.txt   one "x,y,w,h" line per frame (VisDrone's own submission format)
    per_video.csv             scores, FPS and frame-1 diagnostics per video
    summary.md                overall table, per-attribute table, frame-1 diagnostics
    curves.png                success, precision and normalized precision curves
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
REPO = Path(__file__).resolve().parent     # folder containing this script
IOU_THRESHOLDS = np.linspace(0, 1, 21)    # 0, 0.05, ..., 1 for the success curve
DIST_THRESHOLDS = np.arange(0, 51)        # 0..50 px for the precision curve
NORM_THRESHOLDS = np.linspace(0, 0.5, 51) # 0, 0.01, ..., 0.5 target sizes for the normalized precision curve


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
    """Return (boxes: n x 4 array, status: list of str, seconds per frame: list, frame-1 diagnostics: dict)."""
    model = YOLO(cfg["weights"])                 # a fresh model per video, so tracker state starts empty
    precision = cfg.get("quantize") or (16 if cfg.get("half") else 32)   # quantize: 16 = FP16 (replaces half: true)
    kw = dict(persist=True, 
              tracker=cfg["tracker"], 
              imgsz=cfg["imgsz"], 
              conf=cfg["conf"], 
              iou=cfg["iou"],
              device=cfg["device"], 
              quantize=precision, 
              verbose=False)

    target_id, target_cls = None, None
    last = np.array(init_box, float)

    # --- Frame-1 diagnostics, part 1: does the detector see the target at all?
    # A separate model instance, so this plain detection can't disturb the tracker's state.
    # Very low confidence threshold: we want to know whether the target is there at any confidence.
    img0 = cv2.imread(str(frames[0]))
    r0 = YOLO(cfg["weights"]).predict(img0, 
                                      imgsz=cfg["imgsz"], 
                                      conf=0.01, 
                                      iou=cfg["iou"],
                                      device=cfg["device"], 
                                      quantize=precision, 
                                      verbose=False)[0]
    diag = {"target_px": float(np.sqrt(last[2] * last[3])),
            "det_iou": 0.0, "det_conf": np.nan, "det_class": "",      # best raw detection on the target
            "track_iou": 0.0, "tracks_frame1": 0,                     # best ByteTrack track on the target
            "first_followed": np.nan}                                 # first frame tracked/reacquired
    if len(r0.boxes):
        xyxy = r0.boxes.xyxy.cpu().numpy()
        d0 = np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]]
        ov = iou(d0, np.tile(last, (len(d0), 1)))
        k = ov.argmax()
        diag.update(det_iou=float(ov[k]), det_conf=float(r0.boxes.conf.cpu().numpy()[k]),
                    det_class=r0.names[int(r0.boxes.cls.cpu().numpy()[k])])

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
            diag["tracks_frame1"] = len(dets)                      # frame-1 diagnostics, part 2
            if len(dets):
                ov = iou(dets, np.tile(last, (len(dets), 1)))
                k = ov.argmax()
                diag["track_iou"] = float(ov[k])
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
        if st in ("tracked", "reacquired") and np.isnan(diag["first_followed"]):
            diag["first_followed"] = i + 1                         # frame numbers start at 1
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

    # Diagnosis: why the target was, or wasn't, picked up in frame 1
    if diag["track_iou"] > 0.3:
        diag["frame1"] = "matched"
    elif diag["det_iou"] > 0.3:
        diag["frame1"] = "detected, no track"      # YOLO sees it, but below the tracker's confidence to start a track
    else:
        diag["frame1"] = "not detected"            # nothing overlaps it even at confidence 0.01
    return np.array(boxes), status, times, diag


# ------------------------------------------------------------------ scoring

def score(pred, gt):
    """Per-frame IoU and centre error, and the video's success curve, AUC, precision@20 and normalized precision."""
    ious = iou(pred, gt)
    d = centre(pred) - centre(gt)                       # centre error, x and y, in pixels
    err = np.hypot(d[:, 0], d[:, 1])
    norm_err = np.hypot(d[:, 0] / gt[:, 2], d[:, 1] / gt[:, 3])   # x error / true width, y error / true height
    success = np.array([(ious > t).mean() for t in IOU_THRESHOLDS])
    precision = np.array([(err <= t).mean() for t in DIST_THRESHOLDS])
    norm_precision = np.array([(norm_err <= t).mean() for t in NORM_THRESHOLDS])
    return {"auc": success.mean(), "prec20": (err <= 20).mean(), "norm_prec": norm_precision.mean(),
            "mean_iou": ious.mean(), "success": success, "precision": precision, "norm_precision": norm_precision}


# ------------------------------------------------------------------ paths and run name

def repo_path(p):
    """Absolute path: relative paths are taken relative to the repo, absolute ones are kept."""
    p = Path(p)
    return p if p.is_absolute() else (REPO / p).resolve()


def run_name(cfg):
    """Automatic output-folder name: <detector run>_<tracker>_<split>, e.g. yolo26n_1024_bytetrack_val."""
    w = Path(cfg["weights"])
    # runs/visdrone/yolo26n_1024/weights/best.pt -> yolo26n_1024 (the train.py run); a plain yolo26n.pt -> yolo26n
    detector = w.parent.parent.name if w.parent.name == "weights" else w.stem
    if not detector.endswith(f"_{cfg['imgsz']}"):
        detector += f"_img{cfg['imgsz']}"    # tracking at an image size the run name doesn't already say
    tracker = Path(cfg["tracker"]).stem      # bytetrack.yaml -> bytetrack
    split = Path(cfg["data_dir"]).name.split("-")[-1]    # VisDrone2019-SOT-val -> val
    return f"{detector}_{tracker}_{split}"


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=REPO / "configs" / "sot_params.cfg", type=Path)
    cfg_path = ap.parse_args().config
    cfg = yaml.safe_load(cfg_path.read_text())

    # Relative paths are taken relative to the repo, as in train.py
    cfg["data_dir"], cfg["weights"] = str(repo_path(cfg["data_dir"])), str(repo_path(cfg["weights"]))
    if (REPO / cfg["tracker"]).is_file():                    # a tuned tracker file inside the repo
        cfg["tracker"] = str(REPO / cfg["tracker"])          # (otherwise: an Ultralytics built-in name)

    data = Path(cfg["data_dir"])
    out = repo_path(cfg.get("project", "results/sot")) / (cfg.get("name") or run_name(cfg))
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg_path, out / f"config_used{cfg_path.suffix}")       # record of what produced these results
    print(f"Results folder: {out}")
    videos = cfg.get("videos") or sorted(p.name for p in (data / "sequences").iterdir() if p.is_dir())
    save_video = set(cfg.get("save_video") or [])

    rows, curves = [], []
    for video in videos:
        frames = sorted((data / "sequences" / video).glob("*.jpg"))
        gt = pd.read_csv(data / "annotations" / f"{video}.txt", header=None).to_numpy(float)
        pred, status, times, diag = track_video(cfg, frames, gt[0],
                                          out / f"{video}.mp4" if video in save_video else None)
        np.savetxt(out / "predictions" / f"{video}.txt", pred, fmt="%.1f", delimiter=",")

        s = score(pred, gt)
        timed = times[1:]                                           # frame 1 includes model warm-up
        st = pd.Series(status)
        row = {"video": video, "frames": len(frames), "auc": s["auc"], "prec20": s["prec20"],
               "norm_prec": s["norm_prec"],
               "mean_iou": s["mean_iou"], "fps": len(timed) / sum(timed),
               "tracked": (st == "tracked").mean(), "reacquired": (st == "reacquired").sum(),
               "lost": (st == "lost").mean(), "seconds": sum(times), **diag}
        att = data / "attributes" / f"{video}_attr.txt"
        if att.exists():
            row.update(dict(zip(ATTR_NAMES, [int(v) for v in att.read_text().strip().split(",")])))
        rows.append(row)
        curves.append((s["success"], s["precision"], s["norm_precision"]))
        print(f"{video}: AUC {s['auc']:.3f}  prec@20 {s['prec20']:.3f}  norm.prec {s['norm_prec']:.3f}  "
              f"{row['fps']:.1f} FPS  "
              f"lost {row['lost']:.0%} of frames, {row['reacquired']} re-acquisitions")
        print(f"    frame 1: {diag['frame1']}  (target {diag['target_px']:.0f} px; best detection IoU "
              f"{diag['det_iou']:.2f}, conf {diag['det_conf']:.2f} {diag['det_class']}; best track IoU "
              f"{diag['track_iou']:.2f}; first followed at frame "
              f"{'never' if np.isnan(diag['first_followed']) else int(diag['first_followed'])})")

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_video.csv", index=False)

    # Overall = average over videos (the standard one-pass evaluation); FPS over all frames.
    total_fps = (df.frames - 1).sum() / sum(r["seconds"] for r in rows)
    success = np.mean([c[0] for c in curves], axis=0)
    precision = np.mean([c[1] for c in curves], axis=0)
    norm_precision = np.mean([c[2] for c in curves], axis=0)
    summary = [f"# SOT results: {out.name}", "",
               f"Detector `{cfg['weights']}` at imgsz {cfg['imgsz']}, tracker `{cfg['tracker']}`, "
               f"{len(df)} videos ({df.frames.sum():,} frames) from `{data.name}`.", "",
               "| Success AUC | Precision@20px | Norm. precision | Mean IoU | FPS (end to end) | Frames lost |",
               "|---|---|---|---|---|---|",
               f"| {df.auc.mean():.3f} | {df.prec20.mean():.3f} | {df.norm_prec.mean():.3f} | {df.mean_iou.mean():.3f} "
               f"| {total_fps:.1f} | "
               f"{(df.lost * df.frames).sum() / df.frames.sum():.1%} |"]
    present = [a for a in ATTR_NAMES if a in df]
    if present:
        summary += ["", "## Success AUC by attribute", "", "| Attribute | Videos | AUC |", "|---|---|---|"]
        for a in sorted(present, key=lambda a: df[df[a] == 1].auc.mean() if (df[a] == 1).any() else 9):
            sub = df[df[a] == 1]
            if len(sub):
                summary.append(f"| {a} | {len(sub)} | {sub.auc.mean():.3f} |")
    summary += ["", "## Frame 1: was the target picked up?", "",
                "detected, no track = YOLO sees the target, but below the tracker's confidence for starting a track; "
                "not detected = nothing overlaps it even at confidence 0.01.", "",
                "| Video | AUC | Diagnosis | Target px | Best detection IoU | Its conf | Its class "
                "| Best track IoU | First followed |",
                "|---|---|---|---|---|---|---|---|---|"]
    for r in df.sort_values("auc").itertuples():
        ff = "never" if np.isnan(r.first_followed) else int(r.first_followed)
        conf = "" if np.isnan(r.det_conf) else f"{r.det_conf:.2f}"
        summary.append(f"| {r.video} | {r.auc:.3f} | {r.frame1} | {r.target_px:.0f} | {r.det_iou:.2f} | {conf} "
                       f"| {r.det_class} | {r.track_iou:.2f} | {ff} |")
    (out / "summary.md").write_text("\n".join(summary) + "\n")
    print("\n" + "\n".join(summary))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(IOU_THRESHOLDS, success, color="#257de0", lw=2)
    axes[0].set(xlabel="IoU threshold", ylabel="share of frames with IoU above it", ylim=(0, 1),
                title=f"Success (AUC {df.auc.mean():.3f})")
    axes[1].plot(DIST_THRESHOLDS, precision, color="#257de0", lw=2)
    axes[1].axvline(20, color="gray", lw=1, ls="--")
    axes[1].set(xlabel="centre error threshold (px)", ylabel="share of frames within it", ylim=(0, 1),
                title=f"Precision (at 20 px: {df.prec20.mean():.3f})")
    axes[2].plot(NORM_THRESHOLDS, norm_precision, color="#257de0", lw=2)
    axes[2].set(xlabel="normalized centre error threshold (target sizes)", ylabel="share of frames within it",
                ylim=(0, 1), title=f"Normalized precision (AUC 0-0.5: {df.norm_prec.mean():.3f})")
    plt.tight_layout()
    plt.savefig(out / "curves.png", dpi=120)
    print(f"\nResults in {out}")


if __name__ == "__main__":
    main()
