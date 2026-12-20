#!/usr/bin/env python3
"""Turn VisDrone2019-MOT videos into a YOLO detection dataset (for fine-tuning and for detection mAP).

For each split in the config, every Nth frame of every video is written as
    <out_dir>/<split>/images/<video>_<frame>.jpg    (ignored regions painted grey if mask_ignored)
    <out_dir>/<split>/labels/<video>_<frame>.txt    one "class cx cy w h" line per object, relative coordinates
Objects = score 1 and one of the ten classes; ignored regions and "others" get no label.

Then it writes the dataset yaml (data_yaml in the config) that train.py and mot_track.py read:
    train: MOT train frames (+ DET train images)   val: MOT val frames   test: MOT test-dev frames

Usage:
    uv run python mot_to_yolo.py                                   # uses configs/mot_to_yolo.cfg
    uv run python mot_to_yolo.py --config configs/other.cfg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from mot_utils import CAT, FRAME, NAMES, REPO, SCORE, X, Y, W, H, ignored_regions, load_config, read_annotations, \
    resolve, split_dir

GREY = (114, 114, 114)                                  # the grey Ultralytics pads images with
YOLO_SPLIT = {"train": "train", "val": "val", "test-dev": "test"}   # MOT split -> key in the dataset yaml


def convert_split(src, dst, every, mask_ignored, exclude=()):
    """Write every `every`-th frame of each video in src (a VisDrone2019-MOT-<split> folder), with YOLO labels."""
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    n_images = n_boxes = 0
    for video_dir in sorted(d for d in (src / "sequences").iterdir() if d.is_dir()):
        video = video_dir.name
        if video in exclude:
            print(f"  skipping {video} (exclude_videos)")
            continue
        ann = read_annotations(src / "annotations" / f"{video}.txt")
        objects = ann[(ann[:, SCORE] == 1) & (ann[:, CAT] >= 1) & (ann[:, CAT] <= 10)]
        regions = ignored_regions(ann)                   # {frame: boxes of ignored regions}

        for f_path in sorted(video_dir.glob("*.jpg"))[::every]:
            f = int(f_path.stem)
            img = cv2.imread(str(f_path))
            img_h, img_w = img.shape[:2]
            if mask_ignored:
                for x, y, w, h in regions.get(f, []):
                    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), GREY, -1)

            # Labels: clip each box to the image, then YOLO's class + relative centre and size
            lines = []
            for row in objects[objects[:, FRAME] == f]:
                x0, x1 = np.clip([row[X], row[X] + row[W]], 0, img_w)
                y0, y1 = np.clip([row[Y], row[Y] + row[H]], 0, img_h)
                if x1 - x0 < 1 or y1 - y0 < 1:           # nothing left inside the image
                    continue
                lines.append(f"{int(row[CAT]) - 1} {(x0 + x1) / 2 / img_w:.6f} {(y0 + y1) / 2 / img_h:.6f} "
                             f"{(x1 - x0) / img_w:.6f} {(y1 - y0) / img_h:.6f}")

            name = f"{video}_{f:07d}"
            target = dst / "images" / f"{name}.jpg"
            # Remove what an earlier run left first: writing into an old symlink would overwrite the original frame
            if target.is_symlink() or target.exists():
                target.unlink()
            if mask_ignored:
                cv2.imwrite(str(target), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                target.symlink_to(f_path.resolve())      # unchanged frame: link instead of copying
            (dst / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_images += 1
            n_boxes += len(lines)
    print(f"  {src.name} -> {dst}: {n_images:,} images, {n_boxes:,} boxes")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=REPO / "configs" / "mot_to_yolo.cfg", type=Path)
    ap.add_argument("overrides", nargs="*", help="key=value settings that override the config file")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)       # mot_root and out_dir become absolute paths
    out = Path(cfg["out_dir"])

    data = {"path": str(out)}
    for split, s in cfg["splits"].items():
        src = split_dir(cfg, split)
        if not (src / "sequences").is_dir():
            print(f"{split}: {src} not found, skipped")
            continue
        print(f"{split}: every {s['every']}th frame")
        exclude = (cfg.get("exclude_videos") or []) if split == "train" else []   # train only
        convert_split(src, out / split, s["every"], cfg["mask_ignored"], exclude)
        data[YOLO_SPLIT[split]] = f"{split}/images"

    # Dataset yaml (read by Ultralytics, so .yaml). Labels are found by replacing /images/ with /labels/.
    if "train" not in data or "val" not in data:
        raise SystemExit("train and val splits are both needed for the dataset yaml")
    if cfg.get("det_train_images"):
        det = resolve(cfg["det_train_images"])
        if not (det.parent / "labels").is_dir():
            raise SystemExit(f"{det.parent / 'labels'} not found: DET labels are needed to train on DET images")
        data["train"] = [data["train"], str(det)]       # an absolute path stays as is under `path`
    data["names"] = dict(enumerate(NAMES))
    data_yaml = resolve(cfg["data_yaml"])
    data_yaml.write_text("# Written by mot_to_yolo.py from configs/mot_to_yolo.cfg\n"
                         + yaml.safe_dump(data, sort_keys=False))
    print(f"wrote {data_yaml}")


if __name__ == "__main__":
    main()
