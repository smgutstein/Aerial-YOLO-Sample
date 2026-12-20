#!/usr/bin/env python3
"""Turn VisDrone2019-DET into a YOLO detection dataset, as mot_to_yolo.py does for VisDrone2019-MOT.

For each split in the config, every image is written as
    <out_dir>/<split>/images/<image>.jpg    a link to the original, or a copy with ignored regions painted grey
    <out_dir>/<split>/labels/<image>.txt    one "class cx cy w h" line per object, relative coordinates
Objects = score 1 and one of the ten classes; ignored regions (category 0) and "others" (11) get no label.
Boxes are clipped to the image; a box with nothing left inside the image is dropped. Both are counted.
The raw VisDrone folders are only read, never changed.

Then it writes the dataset yaml (data_yaml in the config) that train.py and benchmark.py read:
    train: DET train images   val: DET val images   test: DET test-dev images (if converted)

Usage:
    uv run python det_to_yolo.py                                   # uses configs/det_to_yolo.cfg
    uv run python det_to_yolo.py --config configs/other.cfg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from mot_utils import NAMES, REPO, load_config, resolve

GREY = (114, 114, 114)                                  # the grey Ultralytics pads images with
YOLO_SPLIT = {"train": "train", "val": "val", "test-dev": "test"}   # DET split -> key in the dataset yaml

# Columns of a VisDrone-DET annotation line (one object in one image; no frame or track ID, unlike MOT):
#     left, top, width, height, score, category, truncation, occlusion
# score: 1 = evaluated, 0 = ignored.  category: 0 = ignored region, 1-10 = the ten classes, 11 = others
X, Y, W, H, SCORE, CAT = range(6)


def read_det_annotations(txt):
    """Parse a VisDrone-DET annotation file into an (N, 8) float array. Tolerates trailing commas."""
    rows = []
    for line in Path(txt).read_text().splitlines():
        vals = [v for v in line.strip().split(",") if v.strip() != ""]
        if len(vals) >= 8:
            rows.append([float(v) for v in vals[:8]])
    return np.asarray(rows, dtype=float).reshape(-1, 8)


def convert_split(src, dst, mask_ignored):
    """Write every image of src (a VisDrone2019-DET-<split> folder) with YOLO labels to dst."""
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    n_images = n_boxes = n_clipped = n_dropped = 0
    for img_path in sorted((src / "images").glob("*.jpg")):
        ann = read_det_annotations(src / "annotations" / f"{img_path.stem}.txt")
        objects = ann[(ann[:, SCORE] == 1) & (ann[:, CAT] >= 1) & (ann[:, CAT] <= 10)]
        regions = ann[ann[:, CAT] == 0]

        if mask_ignored:
            img = cv2.imread(str(img_path))
            img_h, img_w = img.shape[:2]
            for x, y, w, h in regions[:, X:H + 1]:
                cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), GREY, -1)
        else:
            img_w, img_h = Image.open(img_path).size       # reads the header only: no need to decode the image

        # Labels: clip each box to the image, then YOLO's class + relative centre and size
        lines = []
        for row in objects:
            x0, x1 = np.clip([row[X], row[X] + row[W]], 0, img_w)
            y0, y1 = np.clip([row[Y], row[Y] + row[H]], 0, img_h)
            left, top, w, h = x0, y0, x1 - x0, y1 - y0
            if (w, h) != (row[W], row[H]):                # part of the box was outside the image
                n_clipped += 1
                if w < 1 or h < 1:                        # nothing left inside the image
                    n_dropped += 1
                    continue
            lines.append(f"{int(row[CAT]) - 1} {(left + w / 2) / img_w:.6f} {(top + h / 2) / img_h:.6f} "
                         f"{w / img_w:.6f} {h / img_h:.6f}")

        target = dst / "images" / img_path.name
        # Remove what an earlier run left first: writing into an old symlink would overwrite the original image
        if target.is_symlink() or target.exists():
            target.unlink()
        if mask_ignored:
            cv2.imwrite(str(target), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            target.symlink_to(img_path.resolve())         # unchanged image: link instead of copying
        (dst / "labels" / f"{img_path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_images += 1
        n_boxes += len(lines)
    print(f"  {src.name} -> {dst}: {n_images:,} images, {n_boxes:,} boxes "
          f"({n_clipped:,} clipped to the image, {n_dropped:,} of them dropped: nothing left inside)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=REPO / "configs" / "det_to_yolo.cfg", type=Path)
    ap.add_argument("overrides", nargs="*", help="key=value settings that override the config file")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)       # out_dir becomes an absolute path
    det_root, out = resolve(cfg["det_root"]), Path(cfg["out_dir"])

    data = {"path": str(out)}
    for split in cfg["splits"]:
        src = det_root / f"VisDrone2019-DET-{split}"
        if not (src / "images").is_dir() or not (src / "annotations").is_dir():
            print(f"{split}: {src} (images/ and annotations/) not found, skipped")
            continue
        print(f"{split}:")
        convert_split(src, out / split, cfg["mask_ignored"])
        data[YOLO_SPLIT[split]] = f"{split}/images"

    # Dataset yaml (read by Ultralytics, so .yaml). Labels are found by replacing /images/ with /labels/.
    if "train" not in data or "val" not in data:
        raise SystemExit("train and val splits are both needed for the dataset yaml")
    data["names"] = dict(enumerate(NAMES))
    data_yaml = resolve(cfg["data_yaml"])
    data_yaml.write_text("# Written by det_to_yolo.py from configs/det_to_yolo.cfg\n"
                         + yaml.safe_dump(data, sort_keys=False))
    print(f"wrote {data_yaml}")


if __name__ == "__main__":
    main()
