"""Multi-object tracking metrics: HOTA, CLEAR MOT (MOTA, MOTP, ID switches, MT/ML, Frag) and Identity (IDF1).

The algorithms follow TrackEval (https://github.com/JonathonLuiten/TrackEval), the reference implementation
used by MOTChallenge, written out here so that nothing beyond numpy and scipy is needed. It's worth running
TrackEval once on one sequence and checking the numbers agree before quoting them.

Usage:
    seq = build_sequence(gt_df, pred_df, n_frames, cls="car")        # one video, one class (or cls=None: pooled)
    counts = evaluate_sequence(seq)                                    # raw counts for that video
    total = combine([counts_video1, counts_video2, ...])               # sum over videos
    summary(total)                                                     # final metrics, as a dict
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from visdrone_mot import EVAL_CLASSES

EPS = np.finfo("float").eps
ALPHAS = np.arange(0.05, 0.99, 0.05)     # HOTA's 19 IoU thresholds: 0.05, 0.10, ..., 0.95
MATCH_IOU = 0.5                          # CLEAR MOT and IDF1 count a match at IoU >= 0.5
IGNORE_IOA = 0.5                         # a prediction more than half inside an ignored region is dropped


# ------------------------------------------------------------------ boxes

def iou_matrix(a, b):
    """IoU between every box in a and every box in b. Boxes are rows of (x, y, w, h). -> (len(a), len(b))"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax0, ay0, ax1, ay1 = a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx0, by0, bx1, by1 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax1[:, None], bx1[None]) - np.maximum(ax0[:, None], bx0[None]), 0, None)
    ih = np.clip(np.minimum(ay1[:, None], by1[None]) - np.maximum(ay0[:, None], by0[None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, EPS)


def ioa_matrix(a, b):
    """Intersection over the area of a (how much of each box in a lies inside each box in b)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    iw = np.clip(np.minimum(a[:, 0, None] + a[:, 2, None], b[None, :, 0] + b[None, :, 2])
                 - np.maximum(a[:, 0, None], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, 1, None] + a[:, 3, None], b[None, :, 1] + b[None, :, 3])
                 - np.maximum(a[:, 1, None], b[None, :, 1]), 0, None)
    return iw * ih / np.maximum(a[:, 2:3] * a[:, 3:4], EPS)


# ------------------------------------------------------------------ preparing one sequence

def build_sequence(gt, pred, n_frames, cls=None):
    """Turn one video's ground truth and tracker output into per-frame arrays for the metrics.

    gt, pred: DataFrames as read by visdrone_mot.read_annotations (pred: the tracker's result file).
    cls:      a class name to evaluate that class only, or None to pool EVAL_CLASSES (class labels ignored).

    Ground truth kept: score 1 boxes of the chosen class(es).
    Predictions kept:  boxes of the chosen class(es), minus any lying mostly inside an ignored region
                       (ignored regions and 'others' boxes are the areas nobody is scored on).
    IDs are renumbered 0, 1, 2, ... separately for gt and predictions, as the metrics need.
    """
    classes = [cls] if cls is not None else EVAL_CLASSES
    g = gt[(gt.score == 1) & gt.cls.isin(classes)]
    ign = gt[gt.cls.isin(["ignored", "others"])]
    p = pred[pred.cls.isin(classes)]

    gt_ids = {v: i for i, v in enumerate(sorted(g.id.unique()))}
    pr_ids = {v: i for i, v in enumerate(sorted(p.id.unique()))}

    g_by_f, p_by_f, i_by_f = (dict(tuple(d.groupby("frame"))) for d in (g, p, ign))
    empty = gt.iloc[:0]
    frames = []
    for f in range(1, n_frames + 1):
        gf, pf, igf = g_by_f.get(f, empty), p_by_f.get(f, empty), i_by_f.get(f, empty)
        p_boxes = pf[["x", "y", "w", "h"]].to_numpy(float)
        if len(igf) and len(pf):
            keep = ioa_matrix(p_boxes, igf[["x", "y", "w", "h"]].to_numpy(float)).max(axis=1) <= IGNORE_IOA
            pf, p_boxes = pf[keep], p_boxes[keep]
        g_boxes = gf[["x", "y", "w", "h"]].to_numpy(float)
        frames.append({
            "gt_ids": np.array([gt_ids[v] for v in gf.id], dtype=int),
            "pr_ids": np.array([pr_ids[v] for v in pf.id], dtype=int),
            "sim": iou_matrix(g_boxes, p_boxes),          # (gt boxes, predicted boxes) IoU in this frame
        })
    return {"frames": frames, "n_gt_ids": len(gt_ids), "n_pr_ids": len(pr_ids)}


# ------------------------------------------------------------------ the three metric families, per sequence

def hota_counts(seq):
    """HOTA raw counts for one sequence, at each of the 19 IoU thresholds (Luiten et al., IJCV 2021)."""
    frames, n_gt, n_pr = seq["frames"], seq["n_gt_ids"], seq["n_pr_ids"]
    A = len(ALPHAS)
    TP, FN, FP, LocA = np.zeros(A), np.zeros(A), np.zeros(A), np.zeros(A)

    # 1. How strongly each gt ID and predicted ID go together over the whole video (soft, IoU-weighted)
    potential = np.zeros((n_gt, n_pr))
    gt_count, pr_count = np.zeros((n_gt, 1)), np.zeros((1, n_pr))
    for fr in frames:
        g, p, s = fr["gt_ids"], fr["pr_ids"], fr["sim"]
        if len(g) and len(p):
            denom = s.sum(0)[None, :] + s.sum(1)[:, None] - s
            s_iou = np.where(denom > EPS, s / np.maximum(denom, EPS), 0)
            potential[g[:, None], p[None, :]] += s_iou
        gt_count[g, 0] += 1
        pr_count[0, p] += 1
    global_align = potential / np.maximum(gt_count + pr_count - potential, EPS)

    # 2. Match frame by frame, preferring pairs that belong together over the whole video
    matches = [np.zeros((n_gt, n_pr)) for _ in ALPHAS]
    for fr in frames:
        g, p, s = fr["gt_ids"], fr["pr_ids"], fr["sim"]
        if len(g) == 0:
            FP += len(p)
            continue
        if len(p) == 0:
            FN += len(g)
            continue
        rows, cols = linear_sum_assignment(-(global_align[g[:, None], p[None, :]] * s))
        for a, alpha in enumerate(ALPHAS):
            ok = s[rows, cols] >= alpha - EPS
            r, c = rows[ok], cols[ok]
            TP[a] += len(r)
            FN[a] += len(g) - len(r)
            FP[a] += len(p) - len(r)
            if len(r):
                LocA[a] += s[r, c].sum()
                matches[a][g[r], p[c]] += 1

    # 3. Association accuracy: for each matched pair, how much their whole tracks overlap
    AssA, AssRe, AssPr = np.zeros(A), np.zeros(A), np.zeros(A)
    for a in range(A):
        m = matches[a]
        AssA[a] = (m * m / np.maximum(1, gt_count + pr_count - m)).sum() / max(1, TP[a])
        AssRe[a] = (m * m / np.maximum(1, gt_count)).sum() / max(1, TP[a])
        AssPr[a] = (m * m / np.maximum(1, pr_count)).sum() / max(1, TP[a])
    # Stored multiplied by TP so that sequences can be added together (TP-weighted average)
    return {"HOTA_TP": TP, "HOTA_FN": FN, "HOTA_FP": FP, "LocA_sum": LocA,
            "AssA_TPw": AssA * TP, "AssRe_TPw": AssRe * TP, "AssPr_TPw": AssPr * TP}


def clear_counts(seq):
    """CLEAR MOT raw counts (Bernardin & Stiefelhagen 2008), matching at IoU >= 0.5."""
    frames, n_gt = seq["frames"], seq["n_gt_ids"]
    TP = FN = FP = IDSW = 0
    MOTP_sum = 0.0
    gt_count, gt_matched = np.zeros(n_gt), np.zeros(n_gt)
    prev_id = np.full(n_gt, np.nan)          # last predicted ID each gt object was matched to (ever)
    prev_step_id = np.full(n_gt, np.nan)     # ... in the previous frame only
    frag_count = np.zeros(n_gt)              # number of times each gt track starts being tracked
    for fr in frames:
        g, p, s = fr["gt_ids"], fr["pr_ids"], fr["sim"]
        if len(g) == 0:
            FP += len(p)
            continue
        if len(p) == 0:
            FN += len(g)
            gt_count[g] += 1
            continue
        # Keep last frame's pairing if it still overlaps enough (the 1000 bonus), else best IoU
        score = 1000 * (p[None, :] == prev_step_id[g][:, None]) + s
        score[s < MATCH_IOU - EPS] = 0
        rows, cols = linear_sum_assignment(-score)
        ok = score[rows, cols] > EPS
        rows, cols = rows[ok], cols[ok]
        mg, mp = g[rows], p[cols]
        prev = prev_id[mg]
        IDSW += int(np.sum(~np.isnan(prev) & (mp != prev)))
        gt_count[g] += 1
        gt_matched[mg] += 1
        not_tracked_before = np.isnan(prev_step_id)
        prev_id[mg] = mp
        prev_step_id[:] = np.nan
        prev_step_id[mg] = mp
        frag_count += not_tracked_before & ~np.isnan(prev_step_id)
        TP += len(mg)
        FN += len(g) - len(mg)
        FP += len(p) - len(mg)
        MOTP_sum += s[rows, cols].sum()
    seen = gt_count > 0
    ratio = gt_matched[seen] / gt_count[seen]
    MT = int(np.sum(ratio > 0.8))                      # mostly tracked: matched in > 80% of its frames
    PT = int(np.sum(ratio >= 0.2)) - MT                # partly tracked
    ML = int(seen.sum()) - MT - PT                     # mostly lost: matched in < 20%
    Frag = int(np.sum(frag_count[frag_count > 0] - 1))
    return {"CLR_TP": TP, "CLR_FN": FN, "CLR_FP": FP, "IDSW": IDSW, "MOTP_sum": MOTP_sum,
            "MT": MT, "PT": PT, "ML": ML, "Frag": Frag, "GT_IDs": int(seen.sum())}


def identity_counts(seq):
    """IDF1 raw counts (Ristani et al. 2016): one-to-one matching of whole tracks, at IoU >= 0.5."""
    frames, n_gt, n_pr = seq["frames"], seq["n_gt_ids"], seq["n_pr_ids"]
    potential = np.zeros((n_gt, n_pr))
    gt_count, pr_count = np.zeros(n_gt), np.zeros(n_pr)
    for fr in frames:
        g, p, s = fr["gt_ids"], fr["pr_ids"], fr["sim"]
        r, c = np.nonzero(s >= MATCH_IOU - EPS)
        np.add.at(potential, (g[r], p[c]), 1)
        gt_count[g] += 1
        pr_count[p] += 1
    # Cost of pairing gt track i with predicted track j = frames where they don't coincide (FN + FP).
    # The extra rows/columns let a track stay unpaired (then all its frames are FN, or FP).
    n = n_gt + n_pr
    fp_mat, fn_mat = np.zeros((n, n)), np.zeros((n, n))
    fp_mat[n_gt:, :n_pr] = 1e10
    fn_mat[:n_gt, n_pr:] = 1e10
    for i in range(n_gt):
        fn_mat[i, :n_pr] = gt_count[i]
        fn_mat[i, n_pr + i] = gt_count[i]
    for j in range(n_pr):
        fp_mat[:n_gt, j] = pr_count[j]
        fp_mat[j + n_gt, j] = pr_count[j]
    fn_mat[:n_gt, :n_pr] -= potential
    fp_mat[:n_gt, :n_pr] -= potential
    rows, cols = linear_sum_assignment(fn_mat + fp_mat)
    IDFN, IDFP = fn_mat[rows, cols].sum(), fp_mat[rows, cols].sum()
    return {"IDTP": gt_count.sum() - IDFN, "IDFN": IDFN, "IDFP": IDFP}


def evaluate_sequence(seq):
    """All raw counts for one sequence."""
    return {**hota_counts(seq), **clear_counts(seq), **identity_counts(seq)}


# ------------------------------------------------------------------ adding up and final numbers

def combine(counts_list):
    """Add raw counts over sequences (arrays add element-wise)."""
    total = {}
    for c in counts_list:
        for k, v in c.items():
            total[k] = total.get(k, 0) + v
    return total


def summary(c):
    """Final metrics from (combined) raw counts. HOTA family values are averaged over the 19 thresholds."""
    TP, FN, FP = c["HOTA_TP"], c["HOTA_FN"], c["HOTA_FP"]
    DetA = TP / np.maximum(1, TP + FN + FP)
    AssA = c["AssA_TPw"] / np.maximum(1, TP)
    HOTA = np.sqrt(DetA * AssA)
    out = {
        "HOTA": HOTA.mean(), "DetA": DetA.mean(), "AssA": AssA.mean(),
        "DetRe": (TP / np.maximum(1, TP + FN)).mean(), "DetPr": (TP / np.maximum(1, TP + FP)).mean(),
        "AssRe": (c["AssRe_TPw"] / np.maximum(1, TP)).mean(), "AssPr": (c["AssPr_TPw"] / np.maximum(1, TP)).mean(),
        "LocA": (np.maximum(1e-10, c["LocA_sum"]) / np.maximum(1e-10, TP)).mean(),
        "HOTA(0.5)": HOTA[np.argmin(np.abs(ALPHAS - 0.5))],
    }
    gt_dets = c["CLR_TP"] + c["CLR_FN"]
    out.update({
        "MOTA": (c["CLR_TP"] - c["CLR_FP"] - c["IDSW"]) / max(1, gt_dets),
        "MOTP": c["MOTP_sum"] / max(1, c["CLR_TP"]),
        "IDF1": c["IDTP"] / max(1, c["IDTP"] + 0.5 * c["IDFP"] + 0.5 * c["IDFN"]),
        "IDP": c["IDTP"] / max(1, c["IDTP"] + c["IDFP"]),
        "IDR": c["IDTP"] / max(1, c["IDTP"] + c["IDFN"]),
        "IDSW": c["IDSW"], "Frag": c["Frag"], "FP": c["CLR_FP"], "FN": c["CLR_FN"],
        "MT": c["MT"], "PT": c["PT"], "ML": c["ML"], "GT_IDs": c["GT_IDs"], "GT_dets": gt_dets,
    })
    return out
