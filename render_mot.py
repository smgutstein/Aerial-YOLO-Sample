#!/usr/bin/env python3
"""Draw saved multi-object tracking results on a VisDrone MOT video, for a demo clip (MP4, and a GIF for the README).

The run shown is the one named in the config, or by default the best one in results/mot/experiments.csv
(highest HOTA, or whichever measure rank_by names). Reads, from that run's results folder (results/mot/<run name>/):
    predictions/<video>.txt   the tracks: frame, id, x, y, w, h, score, category (1-10), -1, -1
    config_used.cfg           which MOT split (and data folder) the tracks came from
and the video's frames and annotations from the VisDrone data. Nothing is re-run: the clip shows exactly the
tracks that were scored.

Each track gets its own colour, a box with its ID, and a short trail of its recent centres. Ignored regions (from
the annotations) are shaded, and, as in scoring, tracks mostly inside them are left out.

Usage:
    uv run python render_mot.py                                   # uses configs/render_mot.cfg
    uv run python render_mot.py video=uav0000137_00458_v          # one-off override
The GIF needs ffmpeg: the one on the PATH, or else the one bundled with the imageio-ffmpeg package
(uv add imageio-ffmpeg). Without either, only the MP4 is written, and the ffmpeg command is printed.
"""
import argparse
import shutil
import subprocess
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mot_utils import CAT, FRAME, NAMES, REPO, TID, X, H, ignored_regions, ioa, load_config, read_annotations, \
    resolve, split_dir


def find_ffmpeg():
    """ffmpeg on the PATH, or else the binary bundled with the imageio-ffmpeg package; None if neither."""
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


def track_colour(tid):
    """A bright colour per track ID, spread round the hue circle (golden-ratio steps), as BGR."""
    hue = int((tid * 0.618033988749895 % 1.0) * 180)                         # OpenCV hue range: 0-179
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[hue, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def put_label(img, text, org, font, colour, thick):
    """Text with a dark outline, so it stays readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, font, colour, thick, cv2.LINE_AA)


def best_run(cfg):
    """The results folder of the best tracking run in the experiments table (mot_track.py keeps it up to date):
    highest rank_by (HOTA by default), among the runs on rank_split if that is set."""
    table = resolve(cfg["experiments"])
    if not table.exists():
        raise SystemExit(f"{table} not found: run mot_track.py first, or name a run with results=...")
    runs = pd.read_csv(table)
    if cfg.get("rank_split"):
        runs = runs[runs["split"] == cfg["rank_split"]]
    if runs.empty:
        raise SystemExit(f"No runs on split {cfg['rank_split']!r} in {table}")
    best = runs.loc[runs[cfg["rank_by"]].idxmax()]
    print(f"Best run by {cfg['rank_by']}: {best['run']} ({cfg['rank_by']} {best[cfg['rank_by']]:.3f})")
    return table.parent / best["run"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=REPO / "configs" / "render_mot.cfg", type=Path)
    ap.add_argument("overrides", nargs="*", help="key=value settings that override the config file")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    # The tracking run: its predictions, and the split and data folder it was run on
    run_dir = resolve(cfg["results"]) if cfg.get("results") else best_run(cfg)
    if not (run_dir / "config_used.cfg").exists() or not (run_dir / "predictions").is_dir():
        raise SystemExit(f"{run_dir} has no config_used.cfg and predictions/ (written by mot_track.py)")
    run_cfg = load_config(run_dir / "config_used.cfg")                    # makes its mot_root absolute
    video = cfg.get("video") or sorted(p.stem for p in (run_dir / "predictions").glob("*.txt"))[0]
    pred = read_annotations(run_dir / "predictions" / f"{video}.txt")
    frames = sorted((split_dir(run_cfg) / "sequences" / video).glob("*.jpg"))
    regions = ignored_regions(read_annotations(split_dir(run_cfg) / "annotations" / f"{video}.txt"))
    if not frames:
        raise SystemExit(f"No frames found for {video} in {split_dir(run_cfg) / 'sequences'}")

    # Which tracks to draw: the chosen classes, and not mostly inside an ignored region (as scoring drops them)
    keep = [NAMES.index(c) + 1 for c in cfg.get("classes") or NAMES]      # class names -> category codes
    pred = pred[np.isin(pred[:, CAT], keep)]

    first = cfg.get("start_frame", 1)
    last = first + cfg["n_frames"] - 1 if cfg.get("n_frames") else len(frames)
    frames = [f for f in frames if first <= int(f.stem) <= last]           # 0000001.jpg -> frame 1

    out_mp4 = resolve(cfg["out_mp4"])
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h0, w0 = cv2.imread(str(frames[0])).shape[:2]
    scale = cfg["width"] / w0 if cfg.get("width") else 1.0
    size = (round(w0 * scale), round(h0 * scale))
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), cfg["fps"], size)
    thick = max(1, round(2 * scale * w0 / 1360))                          # line width, ~2 px on a 1360 px frame
    font = 0.45 * scale * w0 / 1360 + 0.15
    trails = defaultdict(lambda: deque(maxlen=cfg.get("trail", 0) or 1))   # track ID -> recent centres
    caption = cfg.get("caption") or f"{run_dir.name}  |  {video}"
    drawn = set()                                                          # track IDs shown in the clip

    for f in frames:
        n = int(f.stem)
        img = cv2.imread(str(f))
        reg = regions.get(n, np.zeros((0, 4)))
        rows = pred[pred[:, FRAME] == n]
        rows = rows[ioa(rows[:, X:H + 1], reg) < run_cfg.get("ignore_ioa", 0.5)] if len(reg) else rows

        if cfg.get("shade_ignored", True) and len(reg):                     # grey wash over ignored regions
            shade = img.copy()
            for x, y, w, h in reg:
                cv2.rectangle(shade, (int(x), int(y)), (int(x + w), int(y + h)), (128, 128, 128), -1)
            img = cv2.addWeighted(shade, 0.45, img, 0.55, 0)
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA) if scale != 1.0 else img

        for row in rows:
            tid = int(row[TID])
            drawn.add(tid)
            x, y, w, h = row[X:H + 1] * scale
            colour = track_colour(tid)
            trails[tid].append((int(x + w / 2), int(y + h / 2)))
            if cfg.get("trail"):
                cv2.polylines(img, [np.array(trails[tid], np.int32)], False, colour, thick, cv2.LINE_AA)
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), colour, thick, cv2.LINE_AA)
            label = str(tid) if not cfg.get("show_class") else f"{tid} {NAMES[int(row[CAT]) - 1]}"
            put_label(img, label, (int(x), int(y) - 3), font, colour, thick)

        # Caption bar: run, video, frame, tracks on screen
        text = f"{caption}  |  frame {n}  |  {len(rows)} tracks"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font * 1.2, thick)
        cv2.rectangle(img, (0, 0), (tw + 16, th + 16), (0, 0, 0), -1)
        cv2.putText(img, text, (8, th + 8), cv2.FONT_HERSHEY_SIMPLEX, font * 1.2, (255, 255, 255), thick, cv2.LINE_AA)
        writer.write(img)
    writer.release()
    print(f"Wrote {out_mp4}: {len(frames)} frames ({frames[0].stem}-{frames[-1].stem}) of {video}, "
          f"{len(drawn)} tracks drawn")

    # GIF for the README (git ignores *.mp4): palette made from the clip itself, so colours stay clean
    if cfg.get("out_gif"):
        out_gif = resolve(cfg["out_gif"])
        vf = (f"fps={cfg['gif_fps']},scale={cfg['gif_width']}:-1:flags=lanczos,"
              "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3")
        ffmpeg = find_ffmpeg()
        cmd = [ffmpeg or "ffmpeg", "-y", "-loglevel", "error", "-i", str(out_mp4), "-vf", vf, str(out_gif)]
        if ffmpeg:
            subprocess.run(cmd, check=True)
            print(f"Wrote {out_gif}: {out_gif.stat().st_size / 1e6:.1f} MB"
                  + ("  (over 10 MB: lower gif_width, gif_fps or n_frames)" if out_gif.stat().st_size > 10e6 else ""))
        else:
            print("ffmpeg not found (install it, or: uv add imageio-ffmpeg); or make the GIF with:\n  " + " ".join(f'"{c}"' if " " in c or ";" in c else c
                                                                      for c in cmd))


if __name__ == "__main__":
    main()
