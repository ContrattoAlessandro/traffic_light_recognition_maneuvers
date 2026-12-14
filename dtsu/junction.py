"""How good is the junction attribute? An oracle on R's detections and the scoring of a blind audit of the labels.

Oracle (``oracle_frame``): R's detections of one frame after its threshold and NMS, with the predicted junction flag of
every detection that matches a labelled light (center criterion) replaced by the label. Modes:
- ``fix_missed``: only labelled-J lights are set to J (the junction recall errors are removed);
- ``fix_false``: only labelled-N lights are set to N (the junction precision errors are removed);
- ``matched``: both;
- ``matched_drop_unmatched``: both, and every detection that matches no labelled light is set to N.
The decoders and the ground truth are those of ``dtsu.evaluation``, so the oracle measures how much of R's maneuver
error the junction prediction explains, against the same (heuristic) labels.

Audit (``audit_estimates``): per stratum, the share of sampled labels a blind annotator confirms (Wilson 95% CI), and
per dataset the stratum-weighted precision and recall of the labels, with a Beta-posterior interval.
"""
import numpy as np
import torch
from torchvision.ops import box_convert

from .stats import match

ORACLE_MODES = ("fix_missed", "fix_false", "matched", "matched_drop_unmatched")


def oracle_frame(d, gt_boxes, gt_junction, size, mode):
    """d: detections of one frame already through ``evaluation.kept`` (normalized cxcywh boxes); gt_boxes: [n, 4]
    xyxy pixels; gt_junction: n bools; size: (w, h) of the image. -> d with the junction flag replaced as the mode says,
    and the match of every detection (labelled-light index, -1 = none)."""
    n = len(d["score"])
    j = (d["junction"] > 0.5).float()
    if not n:
        return dict(d, junction=j), torch.zeros(0, dtype=torch.long)
    w, h = size
    boxes = box_convert(d["box"], "cxcywh", "xyxy") * torch.tensor([w, h, w, h], dtype=torch.float32)
    gt = torch.as_tensor(gt_boxes, dtype=torch.float32).reshape(-1, 4)
    m = match(boxes, d["score"], gt, torch.zeros(len(gt), dtype=torch.bool), "center")
    hit = m >= 0
    label = torch.zeros(n)
    if hit.any():
        label[hit] = torch.tensor([float(gt_junction[i]) for i in m[hit].tolist()])
    if mode in ("matched", "matched_drop_unmatched"):
        j[hit] = label[hit]
    elif mode == "fix_missed":
        j[hit & (label == 1)] = 1.0
    elif mode == "fix_false":
        j[hit & (label == 0)] = 0.0
    else:
        raise ValueError(mode)
    if mode == "matched_drop_unmatched":
        j[~hit] = 0.0
    return dict(d, junction=j), m


def junction_confusion(d, m, gt_junction):
    """Counts of matched detections by (label, prediction): {"JJ", "JN", "NJ", "NN"} (first letter = label)."""
    out = {"JJ": 0, "JN": 0, "NJ": 0, "NN": 0}
    for q, g in enumerate(m.tolist()):
        if g >= 0:
            out[("J" if gt_junction[g] else "N") + ("J" if d["junction"][q] > 0.5 else "N")] += 1
    return out


# ------------------------------------------------------------------ audit
def wilson(k, n, z=1.96):
    """Wilson score 95% interval of k successes out of n (None when n = 0)."""
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, c - hw)), float(min(1.0, c + hw))]


def stratum_rates(items, answers):
    """items: the pool key (id, stratum, label, qc_of); answers: id -> "J" / "N" / "unclear".
    -> per stratum: sampled, answered, unclear, confirmed (annotator agrees with the label), rate and Wilson CI."""
    out = {}
    for it in items:
        if it.get("qc_of"):
            continue
        s = out.setdefault(it["stratum"], {"label": it["label"], "sampled": 0, "answered": 0, "unclear": 0, "confirmed": 0})
        s["sampled"] += 1
        a = answers.get(it["id"])
        if a is None:
            continue
        s["answered"] += 1
        if a == "unclear":
            s["unclear"] += 1
        elif a == it["label"]:
            s["confirmed"] += 1
    for s in out.values():
        n = s["answered"] - s["unclear"]
        s["rate"] = s["confirmed"] / n if n else None
        s["ci95"] = wilson(s["confirmed"], n)
    return out


def audit_estimates(rates, population, draws=20000, seed=0):
    """Stratum-weighted label precision / recall of one dataset.

    rates: ``stratum_rates`` output restricted to the dataset's label strata; population: stratum -> number of labelled
    lights it holds. Every stratum's confirmed share gets a Beta(1 + k, 1 + n - k) posterior; precision of J =
    true J among labelled J, precision of N = true N among labelled N, recall of J = labelled J among true J."""
    rng = np.random.default_rng(seed)
    true_j = np.zeros(draws)
    lab_j = lab_n = 0.0
    true_j_in_j = np.zeros(draws)
    true_n_in_n = np.zeros(draws)
    for name, s in rates.items():
        n = s["answered"] - s["unclear"]
        p = rng.beta(1 + s["confirmed"], 1 + n - s["confirmed"], draws)
        size = population[name]
        if s["label"] == "J":
            lab_j += size
            true_j_in_j += size * p
            true_j += size * p
        else:
            lab_n += size
            true_n_in_n += size * p
            true_j += size * (1 - p)

    def summary(x):
        return {"estimate": float(np.median(x)), "ci95": [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]}

    out = {"labelled_J": int(lab_j), "labelled_N": int(lab_n)}
    if lab_j:
        out["precision_J"] = summary(true_j_in_j / lab_j)
        out["recall_J"] = summary(true_j_in_j / np.maximum(true_j, 1e-9))
    if lab_n:
        out["precision_N"] = summary(true_n_in_n / lab_n)
    return out


def self_agreement(items, answers):
    """Agreement of the repeated items with their first answer (both answered), and Cohen's kappa."""
    pairs = [(answers[it["qc_of"]], answers[it["id"]]) for it in items
             if it.get("qc_of") and it["id"] in answers and it["qc_of"] in answers]
    if not pairs:
        return None
    a, b = np.array(pairs).T
    po = float((a == b).mean())
    cats = sorted(set(a) | set(b))
    pe = float(sum((a == c).mean() * (b == c).mean() for c in cats))
    return {"pairs": len(pairs), "agreement": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else 1.0}
