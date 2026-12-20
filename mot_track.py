#!/usr/bin/env python3
"""Multi-object tracking on VisDrone2019-MOT with an Ultralytics YOLO detector, scored with TrackEval.

For each video:
  1. Run YOLO with Ultralytics' built-in tracker (ByteTrack or BoT-SORT), frame by frame, and save the
     tracks in VisDrone's own format (so the official toolkit can also score them).
  2. Score them with TrackEval (https://github.com/JonathonLuiten/TrackEval, `trackeval` on PyPI), the reference
     implementation of the MOTChallenge metrics:
       HOTA      balances detection (DetA) and keeping identities (AssA); averaged over IoU 0.05..0.95
       MOTA      1 - (misses + false boxes + ID switches) / ground-truth boxes, at IoU 0.5
       IDF1      share of boxes given the right identity, matching whole tracks once
       also MOTP, ID switches, fragmentations, mostly tracked / mostly lost, false positives, misses.
     Scored per class for the classes in eval_classes, then averaged over them (headline numbers), and
     pooled (all eval classes together, class labels ignored: shows how much class confusion costs).
     Predicted boxes inside ignored regions are dropped first, as the VisDrone toolkit does.
Plus FPS for the whole pipeline (frame decode + detection + tracking), and, if det_data is set,
detection mAP of the same weights on this split's frames (from mot_to_yolo.py).

All settings are in the config file:
    uv run python mot_track.py                                   # uses configs/mot_params.cfg
    uv run python mot_track.py --config configs/other.cfg
    uv run python mot_track.py tracker=botsort.yaml              # one-off override

Outputs, in <out_dir>/<run name>/ (run name: <detector run>_<tracker>_<split>, see mot_utils.run_name):
    predictions/<video>.txt   tracks in VisDrone format: frame,id,x,y,w,h,score,category,-1,-1
    per_video.csv             pooled scores and FPS per video
    per_class.csv             scores per class, class average and pooled
    summary.md, summary.json  headline numbers, and the weights' fingerprint (see below)
    config_used.cfg
and one row per experiment in <out_dir>/experiments.csv and experiments.md, for comparing runs.
The fingerprint (weights_id = start of the weights file's SHA-1, plus the epochs and date of its training run)
identifies exactly which model produced a result, even if a retrained model later takes over the same path.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import trackeval
from ultralytics import YOLO

from mot_utils import CAT, NAMES, REPO, SCORE, TID, X, H, drop_in_ignored, ignored_regions, iou_matrix, \
    list_sequences, load_config, read_annotations, resolve, rows_by_frame, run_name, split_dir, \
    update_experiments, weights_fingerprint

# TrackEval metric objects. CLEAR and Identity count a match at IoU >= 0.5 (MOTChallenge standard).
METRICS = {"HOTA": trackeval.metrics.HOTA(),
           "CLEAR": trackeval.metrics.CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
           "Identity": trackeval.metrics.Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False})}
YOLO_SPLIT = {"val": "val", "test-dev": "test"}           # MOT split -> key in the dataset yaml


# ------------------------------------------------------------------ tracking one video

def track_video(cfg, frames):
    """Track one video. Returns (rows in VisDrone format: (n, 10) array, seconds per frame: list)."""
    model = YOLO(cfg["weights"], task="detect")           # a fresh model per video: tracker state starts empty
    precision = cfg.get("quantize") or (16 if cfg.get("half") else 32)    # as in sot_track.py
    kw = dict(persist=True, tracker=cfg["tracker"], imgsz=cfg["imgsz"], conf=cfg["conf"], iou=cfg["iou"],
              max_det=cfg["max_det"], device=cfg["device"], quantize=precision, verbose=False)
    rows, times = [], []
    for f in frames:
        t0 = time.perf_counter()
        r = model.track(cv2.imread(str(f)), **kw)[0]
        b = r.boxes
        if b is not None and b.id is not None and len(b):     # id is None until a track is confirmed
            xyxy = b.xyxy.cpu().numpy()
            frame = int(f.stem)                               # 0000001.jpg -> frame 1
            for (x0, y0, x1, y1), tid, c, s in zip(xyxy, b.id.int().cpu().numpy(),
                                                   b.cls.int().cpu().numpy(), b.conf.cpu().numpy()):
                # VisDrone: frame, id, left, top, width, height, score, category (= YOLO class + 1), -1, -1
                rows.append([frame, tid, x0, y0, x1 - x0, y1 - y0, s, c + 1, -1, -1])
        times.append(time.perf_counter() - t0)
    return np.array(rows, dtype=float).reshape(-1, 10), times


# ------------------------------------------------------------------ scoring with TrackEval

def trackeval_data(gt, pred, n_frames, cats, ignore_ioa):
    """One video and one group of classes -> the per-frame dict TrackEval's metrics take.

    gt:   ground truth rows; only score-1 boxes of the categories in `cats` are scored
    pred: tracker rows; boxes of other categories are dropped, and so are boxes inside ignored regions
    IDs are renumbered 0, 1, 2, ... (TrackEval indexes arrays with them)."""
    g = gt[(gt[:, SCORE] == 1) & np.isin(gt[:, CAT], cats)]
    p = drop_in_ignored(pred[np.isin(pred[:, CAT], cats)], ignored_regions(gt), ignore_ioa)
    g_ids = {v: i for i, v in enumerate(np.unique(g[:, TID]))}
    p_ids = {v: i for i, v in enumerate(np.unique(p[:, TID]))}
    data = {"num_timesteps": n_frames, "num_gt_dets": len(g), "num_tracker_dets": len(p),
            "num_gt_ids": len(g_ids), "num_tracker_ids": len(p_ids),
            "gt_ids": [], "tracker_ids": [], "similarity_scores": []}
    for gf, pf in zip(rows_by_frame(g, n_frames), rows_by_frame(p, n_frames)):
        data["gt_ids"].append(np.array([g_ids[v] for v in gf[:, TID]], dtype=int))
        data["tracker_ids"].append(np.array([p_ids[v] for v in pf[:, TID]], dtype=int))
        data["similarity_scores"].append(iou_matrix(gf[:, X:H + 1], pf[:, X:H + 1]))   # IoU, gt x pred
    return data


def headline(res):
    """TrackEval results {metric family: {field: value}} -> one flat dict of the numbers worth reporting.
    HOTA's fields are arrays over its 19 IoU thresholds; like TrackEval's own summary, report their mean."""
    h, c, i = res["HOTA"], res["CLEAR"], res["Identity"]
    out = {k: float(np.mean(h[k])) for k in ["HOTA", "DetA", "AssA", "LocA", "DetRe", "DetPr", "AssRe", "AssPr"]}
    out.update({k: float(c[k]) for k in ["MOTA", "MOTP"]})
    out.update({k: float(i[k]) for k in ["IDF1", "IDP", "IDR"]})
    out.update({"IDSW": int(c["IDSW"]), "Frag": int(c["Frag"]), "MT": int(c["MT"]), "ML": int(c["ML"]),
                "FP": int(c["CLR_FP"]), "FN": int(c["CLR_FN"]), "GT_dets": int(c["CLR_TP"] + c["CLR_FN"])})
    return out


def score(per_video, cfg):
    """per_video: {video: (gt rows, pred rows, n_frames)}. Returns (per-class table, per-video pooled table)."""
    cats = {name: [NAMES.index(name) + 1] for name in cfg["eval_classes"]}       # class name -> category code
    cats["pooled"] = [c for v in cats.values() for c in v]                       # all eval classes as one
    seq_res = {group: {} for group in cats}                                      # {group: {video: results}}
    for video, (gt, pred, n) in per_video.items():
        for group, cs in cats.items():
            data = trackeval_data(gt, pred, n, cs, cfg["ignore_ioa"])
            seq_res[group][video] = {m: metric.eval_sequence(data) for m, metric in METRICS.items()}

    # Add up over videos (TrackEval sums the raw counts, so long videos weigh more), then average over classes
    combined = {group: {m: metric.combine_sequences({v: r[m] for v, r in seq_res[group].items()})
                        for m, metric in METRICS.items()} for group in cats}
    classes = list(cfg["eval_classes"])
    class_avg = {m: metric.combine_classes_class_averaged({c: combined[c][m] for c in classes},
                                                           ignore_empty_classes=True)
                 for m, metric in METRICS.items()}
    per_class = pd.DataFrame([{"class": g, **headline(combined[g])} for g in classes + ["pooled"]]
                             + [{"class": "class average", **headline(class_avg)}])
    per_video = pd.DataFrame([{"video": v, **headline(r)} for v, r in seq_res["pooled"].items()])
    return per_class, per_video


# ------------------------------------------------------------------ detection mAP on this split's frames

def detection_map(cfg):
    """mAP of the weights on this split's YOLO frames (mot_to_yolo.py), or None if det_data isn't set."""
    if not cfg.get("det_data"):
        return None
    data = resolve(cfg["det_data"])
    # ONNX export has a fixed 1 x 3 x imgsz x imgsz input: one square image at a time (as in train.py's parity check)
    shape = {"batch": 1, "rect": False} if str(cfg["weights"]).endswith(".onnx") else {"batch": cfg.get("det_batch", 8)}
    m = YOLO(cfg["weights"], task="detect").val(
        data=str(data), split=YOLO_SPLIT[cfg["split"]], imgsz=cfg["imgsz"], max_det=cfg["max_det"],
        device=cfg["device"], plots=False, verbose=False, **shape,
        project=str(cfg["out_dir"] / "_det_val"), name=run_name(cfg), exist_ok=True)
    return {"mAP50": round(float(m.box.map50), 4), "mAP50_95": round(float(m.box.map), 4)}


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=REPO / "configs" / "mot_params.cfg", type=Path)
    ap.add_argument("overrides", nargs="*", help="key=value settings that override the config file")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)        # mot_root, weights, out_dir become absolute paths
    if (REPO / cfg["tracker"]).is_file():                 # a tuned tracker file inside the repo
        cfg["tracker"] = str(REPO / cfg["tracker"])       # (otherwise: an Ultralytics built-in name)

    name = run_name(cfg)
    out = Path(cfg["out_dir"]) / name
    fp = weights_fingerprint(cfg["weights"])            # which model exactly (see the module docstring)
    print(f"Weights {cfg['weights']}: id {fp['weights_id']}, {fp['weights_epochs']} epochs, "
          f"trained {fp['weights_trained']}")
    old = out / "summary.json"
    if old.exists():                                     # results already here: from this model, or another?
        old_id = json.loads(old.read_text()).get("weights_id")
        if old_id != fp["weights_id"]:
            print(f"NOTE: replacing results from a different model in {out} "
                  f"(weights id {old_id or 'not recorded'} -> {fp['weights_id']})")
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    shutil.copy(resolve(args.config), out / "config_used.cfg")       # record of what produced these results
    print(f"Results folder: {out}")

    seq_root, videos = list_sequences(cfg)
    per_video_data, fps_rows = {}, []
    for video in videos:
        frames = sorted((seq_root / video).glob("*.jpg"))
        pred, times = track_video(cfg, frames)
        np.savetxt(out / "predictions" / f"{video}.txt", pred, delimiter=",",
                   fmt=["%d", "%d", "%.1f", "%.1f", "%.1f", "%.1f", "%.4f", "%d", "%d", "%d"])
        gt = read_annotations(split_dir(cfg) / "annotations" / f"{video}.txt")
        per_video_data[video] = (gt, pred, len(frames))
        timed = times[1:]                                  # frame 1 includes model warm-up
        fps_rows.append({"video": video, "frames": len(frames), "fps": len(timed) / sum(timed),
                         "seconds": sum(timed)})
        print(f"{video}: {len(frames)} frames, {len(np.unique(pred[:, TID]))} tracks, {fps_rows[-1]['fps']:.1f} FPS")

    per_class, per_video = score(per_video_data, cfg)
    fps = pd.DataFrame(fps_rows)
    per_video = per_video.merge(fps, on="video")
    per_class.to_csv(out / "per_class.csv", index=False)
    per_video.to_csv(out / "per_video.csv", index=False)
    det = detection_map(cfg)

    avg = per_class.set_index("class").loc["class average"]
    pooled = per_class.set_index("class").loc["pooled"]
    total_fps = float((fps.frames - 1).sum() / fps.seconds.sum())
    summary = {"run": name, "weights": str(cfg["weights"]), "weights_id": fp["weights_id"],
               "epochs": fp["weights_epochs"], "weights_trained": fp["weights_trained"],
               "tracker": Path(cfg["tracker"]).stem,
               "split": cfg["split"], "imgsz": cfg["imgsz"], "videos": len(videos), "frames": int(fps.frames.sum()),
               **({k: det[k] for k in det} if det else {"mAP50": None, "mAP50_95": None}),
               **{k: avg[k] for k in ["HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1"]},
               **{k: int(avg[k]) for k in ["IDSW", "Frag", "FP", "FN"]},
               "pooled_HOTA": pooled["HOTA"], "pooled_MOTA": pooled["MOTA"], "pooled_IDF1": pooled["IDF1"],
               "fps": round(total_fps, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    counts = ["IDSW", "Frag", "MT", "ML", "FP", "FN"]
    shown = per_class.set_index("class")[["HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1", *counts]]
    md = [f"# MOT results: {name}", "",
          f"Detector `{cfg['weights']}` at imgsz {cfg['imgsz']}, tracker `{cfg['tracker']}`, "
          f"{len(videos)} videos ({int(fps.frames.sum()):,} frames) from `{split_dir(cfg).name}`.", "",
          f"Weights id `{fp['weights_id']}` ({fp['weights_epochs']} epochs, trained {fp['weights_trained']}).", "",
          f"Class average over {', '.join(cfg['eval_classes'])}: **HOTA {avg['HOTA']:.3f}, MOTA {avg['MOTA']:.3f}, "
          f"IDF1 {avg['IDF1']:.3f}**, {int(avg['IDSW'])} ID switches. FPS (end to end): {total_fps:.1f}.",
          ("" if det is None else f"Detection on this split's frames: mAP50 {det['mAP50']:.3f}, "
                                  f"mAP50-95 {det['mAP50_95']:.3f}."), "",
          "## Per class (TrackEval)", "",
          "Pooled = all eval classes scored together, class labels ignored. Counts in the class-average row are sums.",
          "", shown.to_markdown(floatfmt=("",) + (".3f",) * 6 + (".0f",) * len(counts)), "",   # counts as 4, not 4.000
          "## Per video (pooled)", "",
          per_video.set_index("video")[["HOTA", "MOTA", "IDF1", "IDSW", "fps"]].sort_values("HOTA")
                   .to_markdown(floatfmt=("", ".3f", ".3f", ".3f", ".0f", ".1f"))]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md[:6]))

    # One row per experiment in <out_dir>/experiments.csv / .md (a rerun replaces its own row)
    table = update_experiments(cfg["out_dir"], add=summary)
    print(f"\nResults in {out}; all experiments in {table.with_suffix('.md')}")


if __name__ == "__main__":
    main()
