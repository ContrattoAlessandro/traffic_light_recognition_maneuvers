"""Matching detections to labelled lights, average precision, and the cluster bootstraps behind every CI.

Frames of one drive are correlated, so every confidence interval resamples whole clusters: OpenLane-V2 segments,
DTLD sessions, VZC-TLD recordings, blocks of 100 consecutive frames on the video datasets (LISA, S2TLD), single
images where frames are independent (ATLAS, BDD100K).
"""

import warnings

import numpy as np
import torch
from torchvision.ops import box_iou


# ------------------------------------------------------------------ matching
def pair_ok(boxes, gt_boxes, criterion):
    """[n_pred, n_gt] IoU and whether each pair may match. "center": each box's center lies inside the other box
    (robust to the box conventions of different datasets); "iou0.5": IoU >= 0.5."""
    iou = box_iou(boxes, gt_boxes)
    if criterion == "center":

        def inside(a, b):
            cx, cy = ((a[:, 0] + a[:, 2]) / 2)[:, None], ((a[:, 1] + a[:, 3]) / 2)[:, None]
            return (cx >= b[None, :, 0]) & (cx <= b[None, :, 2]) & (cy >= b[None, :, 1]) & (cy <= b[None, :, 3])

        return iou, inside(boxes, gt_boxes) & inside(gt_boxes, boxes).T
    return iou, iou >= float(criterion[len("iou") :])


def match(boxes, scores, gt_boxes, ignore, criterion="center"):
    """Greedy by score; ties between labelled lights go to the higher IoU. Per prediction: the matched label index,
    -1 = false positive, -2 = on an ignore box (neither a hit nor a false positive)."""
    m = torch.full((len(scores),), -1, dtype=torch.long)
    if not len(scores) or not len(gt_boxes):
        return m
    iou, ok = pair_ok(boxes, gt_boxes, criterion)
    taken = set()
    for p in torch.argsort(scores, descending=True).tolist():
        cand = [(iou[p, g].item(), g) for g in range(len(gt_boxes)) if g not in taken and not ignore[g] and ok[p, g]]
        if cand:
            g = max(cand)[1]
            m[p] = g
            taken.add(g)
        elif ignore.any() and ok[p, ignore].any():
            m[p] = -2
    return m


def ignore_mask(item):
    return torch.tensor([c is None for c in item["color"]], dtype=torch.bool)


# ------------------------------------------------------------------ average precision (center matching)
def det_table(items, preds):
    """Every detection (score-sorted) with its image and whether it is a hit, plus the labelled lights per image."""
    im, sc, tp, n = [], [], [], np.zeros(len(items))
    for i, (it, (_, s, b)) in enumerate(zip(items, preds, strict=True)):
        ign = ignore_mask(it)
        m = match(b, s, it["boxes"], ign, "center")
        v = m != -2
        im.append(np.full(int(v.sum()), i))
        sc.append(s[v].numpy())
        tp.append((m[v] >= 0).numpy().astype(float))
        n[i] = int((~ign).sum())
    im, sc, tp = np.concatenate(im), np.concatenate(sc), np.concatenate(tp)
    order = np.argsort(-sc, kind="stable")
    return im[order], tp[order], n


def weighted_ap(table, w):
    """All-point AP with per-image weights w (ones = the plain AP; bootstrap counts = one resample)."""
    im, tp, n = table
    ws = w[im]
    ctp, cfp = np.cumsum(ws * tp), np.cumsum(ws * (1 - tp))
    rec, prec = ctp / (w * n).sum(), ctp / np.maximum(ctp + cfp, 1e-9)
    env = np.maximum.accumulate(np.concatenate([prec, [0]])[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], rec])) * env[:-1]))


def cluster_weights(n_clusters, draws, rng):
    """[draws, n_clusters] how often each cluster is drawn in each bootstrap resample."""
    w = np.zeros((draws, n_clusters))
    np.add.at(w, (np.arange(draws)[:, None], rng.integers(0, n_clusters, (draws, n_clusters))), 1)
    return w


# ------------------------------------------------------------------ intervals and bootstraps
def ci95(draws):
    """[2.5%, 97.5%] percentiles of bootstrap or posterior draws; draws without a value (NaN) are left out."""
    return [float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))]


def over_runs(values):
    """One metric over the runs of a model: each value, their mean and their sample standard deviation (ddof 1; 0 with
    a single run)."""
    values = [float(v) for v in values]
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return {"runs": values, "mean": float(np.mean(values)), "std": std}


def wilson(k, n, z=1.96):
    """Wilson score 95% interval of k successes out of n (None when n = 0)."""
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, c - hw)), float(min(1.0, c + hw))]


def paired_frames(a, b, segments, draws=10000, seed=0):
    """Per-frame (TSS contribution, False-Go numerator, False-Go denominator) of models a and b on the same frames
    -> TSS and False-Go of each, and a - b with a segment-cluster bootstrap 95% CI."""
    uniq, inv = np.unique(segments, return_inverse=True)

    def sums(x):
        return np.bincount(inv, weights=np.asarray(x, float), minlength=len(uniq))

    n = np.bincount(inv, minlength=len(uniq)).astype(float)
    ds, fa, fb, den = sums(a[0] - b[0]), sums(a[1]), sums(b[1]), sums(a[2])
    w = cluster_weights(len(uniq), draws, np.random.default_rng(seed))
    d_tss = (w @ ds) / (w @ n)
    d_fg = (w @ fa - w @ fb) / np.maximum(w @ den, 1)
    return {
        "a_tss": float(a[0].mean()),
        "b_tss": float(b[0].mean()),
        "d_tss": float(ds.sum() / n.sum()),
        "d_tss_ci95": ci95(d_tss),
        "a_false_go": float(a[1].sum() / max(a[2].sum(), 1)),
        "b_false_go": float(b[1].sum() / max(b[2].sum(), 1)),
        "d_false_go": float((fa.sum() - fb.sum()) / max(den.sum(), 1)),
        "d_false_go_ci95": ci95(d_fg),
        "frames": len(a[0]),
    }


def paired_rates(clusters, groups, ok_a, ok_b, draws=2000, seed=0):
    """Macro mean over groups of per-group success rates (a group with no row is left out) for models a and b on
    the same rows, and a - b with a cluster bootstrap 95% CI. groups: int per row, -1 = row not counted."""
    n_g = int(groups.max()) + 1 if len(groups) and groups.max() >= 0 else 0
    if n_g == 0:
        return None
    uniq, cl = np.unique(clusters, return_inverse=True)
    use = groups >= 0
    shape = (len(uniq), n_g)
    n, a, b = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    np.add.at(n, (cl[use], groups[use]), 1)
    np.add.at(a, (cl[use], groups[use]), ok_a[use])
    np.add.at(b, (cl[use], groups[use]), ok_b[use])

    def rate(w):
        nn, aa, bb = w @ n, w @ a, w @ b
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a resample can miss every row of a group
            ra, rb = aa / nn, bb / nn
            return np.nanmean(ra, -1), np.nanmean(rb, -1)

    va, vb = rate(np.ones(len(uniq)))
    ba, bb = rate(cluster_weights(len(uniq), draws, np.random.default_rng(seed)))
    return {
        "a": float(va),
        "b": float(vb),
        "d": float(va - vb),
        "d_ci95": ci95(ba - bb),
        "n": int(n.sum()),
        "n_by_group": n.sum(0).astype(int).tolist(),
    }


def image_weights(clusters, draws, rng):
    """Per bootstrap draw, how often each image counts when whole clusters (an int per image) are resampled."""
    nb = int(clusters.max()) + 1
    for _ in range(draws):
        yield np.bincount(rng.integers(0, nb, nb), minlength=nb)[clusters].astype(float)


def paired_ap(table_a, table_b, clusters, draws=2000, seed=0):
    """AP of a and b and a - b, resampling clusters (an int per image). A table paired with itself differs by zero on
    every resample, so none is drawn."""
    diff = [0.0]
    if table_a is not table_b:
        diff = [
            weighted_ap(table_a, w) - weighted_ap(table_b, w)
            for w in image_weights(clusters, draws, np.random.default_rng(seed))
        ]
    full = np.ones(len(clusters))
    a, b = weighted_ap(table_a, full), weighted_ap(table_b, full)
    return {"a_AP": a, "b_AP": b, "d_AP": a - b, "d_AP_ci95": ci95(diff), "clusters": int(clusters.max()) + 1}
