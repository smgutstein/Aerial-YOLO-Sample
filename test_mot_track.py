#!/usr/bin/env python3
"""Checks of mot_track.py's scoring (our data handling + TrackEval) on tiny made-up videos whose answers
can be worked out by hand. Run after installing trackeval, and after changing the scoring code:
    uv run python test_mot_track.py
"""
import numpy as np

from mot_track import score
from mot_utils import NAMES

CAR, VAN = NAMES.index("car") + 1, NAMES.index("van") + 1      # VisDrone category codes (4, 5)
CFG = {"eval_classes": ["car"], "ignore_ioa": 0.5}


def rows(boxes):
    """[(frame, id, x, y, w, h, score, category), ...] -> (n, 10) annotation array (truncation, occlusion = 0)."""
    return np.array([[*b, 0, 0] for b in boxes], dtype=float).reshape(-1, 10)


def run(gt, pred, n=10, cfg=CFG, group="car"):
    per_class, _ = score({"video": (rows(gt), rows(pred), n)}, cfg)
    return per_class.set_index("class").loc[group]


def close(a, b):
    assert abs(a - b) < 1e-6, (a, b)


# One car, 10 frames, a 10x10 box at (100, 100)
one = [(f, 1, 100, 100, 10, 10, 1, CAR) for f in range(1, 11)]
two = one + [(f, 2, 300, 300, 10, 10, 1, CAR) for f in range(1, 11)]

# 1. Perfect tracker
m = run(two, two)
for k in ["HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1"]:
    close(m[k], 1.0)
assert m.IDSW == 0 and m.MT == 2 and m.ML == 0 and m.FP == 0 and m.FN == 0

# 2. The car gets a new ID halfway (frames 6-10): one ID switch
switched = [(f, 7 if f <= 5 else 8, 100, 100, 10, 10, 1, CAR) for f in range(1, 11)]
m = run(one, switched)
close(m.MOTA, 0.9)                 # (10 matched - 0 false - 1 switch) / 10
close(m.IDF1, 0.5)                 # the best whole-track pairing covers 5 of the 10 frames
close(m.AssA, 0.5)                 # each predicted track covers half of the true track
close(m.HOTA, np.sqrt(0.5))        # DetA 1 x AssA 0.5
assert m.IDSW == 1 and m.Frag == 0

# 3. Car missed in frames 4-5, with a stray false box elsewhere in those frames
missed = [(f, 7, 100, 100, 10, 10, 1, CAR) for f in range(1, 11) if f not in (4, 5)] + \
         [(f, 9, 500, 500, 10, 10, 1, CAR) for f in (4, 5)]
m = run(one, missed)
close(m.MOTA, 0.6)                 # (8 - 2 false - 0) / 10
close(m.IDF1, 8 / (8 + 0.5 * 2 + 0.5 * 2))
assert m.FN == 2 and m.FP == 2 and m.Frag == 1 and m.IDSW == 0

# 4. Boxes shifted 4 px: IoU = 60 / 140 = 0.43 in every frame
shifted = [(f, 7, 104, 100, 10, 10, 1, CAR) for f in range(1, 11)]
m = run(one, shifted)
close(m.MOTA, -1.0)                # below IoU 0.5: no matches, 10 misses and 10 false boxes
close(m.IDF1, 0.0)
close(m.HOTA, 8 / 19)              # matched at the 8 thresholds 0.05 .. 0.40 of HOTA's 19, not above

# 5. A predicted box inside an ignored region is dropped, not counted as a false box
ignored = one + [(f, -1, 400, 400, 50, 50, 0, 0) for f in range(1, 11)]
extra = one + [(f, 5, 410, 410, 10, 10, 1, CAR) for f in range(1, 11)]
m = run(ignored, extra)
assert m.FP == 0
close(m.MOTA, 1.0)

# 6. A car tracked as a van: missed for 'car', false for 'van', fine when pooled (class ignored)
as_van = [(f, 7, 100, 100, 10, 10, 1, VAN) for f in range(1, 11)]
cfg2 = {"eval_classes": ["car", "van"], "ignore_ioa": 0.5}
assert run(one, as_van, cfg=cfg2, group="car").FN == 10
assert run(one, as_van, cfg=cfg2, group="van").FP == 10
close(run(one, as_van, cfg=cfg2, group="pooled").MOTA, 1.0)

# 7. Two videos: the second has the ID switch, so the total is 1 switch over 20 true boxes
per_class, per_video = score({"a": (rows(one), rows(one), 10), "b": (rows(one), rows(switched), 10)}, CFG)
m = per_class.set_index("class").loc["car"]
close(m.MOTA, 19 / 20)
close(m.IDF1, 15 / 20)             # 10 + 5 boxes with the right identity, out of 20 true and 20 predicted
assert list(per_video.IDSW) == [0, 1]

print("all scoring checks passed")
