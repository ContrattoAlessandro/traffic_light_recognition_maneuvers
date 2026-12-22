"""R against M out of domain over several runs of each: the secondary comparison of the publication protocol
(docs/EXPERIMENT_LOG.md, "Secondary comparison: perception out of domain").

Each run enters through its result file (as in ``scripts/compare_runs.py``), at its own selected epoch and threshold,
with the box detections of its cache (written by ``scripts/evaluate.py`` / ``scripts/evaluate_moves.py``).
- Per perception cell of ``dtsu.evaluation.CELLS``: center AP of each model = the mean of its runs' APs; R - M with a
  95% CI from a cluster bootstrap (2,000 draws, seed 0) that recomputes every run's AP in each draw, with the same
  resampled clusters for all runs: blocks of 100 consecutive frames on LISA and S2TLD, sessions on VZC-TLD, images
  elsewhere. Recall, precision and color accuracy at each run's threshold, averaged over runs.
- The claim: mean center AP over the out-of-domain cells (``dtsu.experiments.OOD_AP``), R - M with the CI of the same
  draws (one draw per dataset, shared by the cells of that dataset). ``mean_ood_AP_by_dataset`` gives each dataset the
  same weight instead of each cell (descriptive).
- BDD100K val and ATLAS test are in R's training domain: reported and marked, never part of the claim.
- VZC-TLD image decision (the VZC section of the log): the highest-scoring detection above the run's threshold that
  the model calls relevant (R: junction attribute; M: a relevant class); red or yellow -> stop, green -> go, nothing
  -> no relevant light (acts as go). 3-way accuracy, False-Go = P(not stop | RR), False-Stop = P(stop | RG), averaged
  over runs, R - M with a session bootstrap.

The steps of the recipe ablation are compared in the same way, on single runs and without a claim: ``--names`` says
which models of ``dtsu.experiments`` stand in for R and M (either side may hold runs of either head).

Examples:
  python scripts/compare_runs_ood.py --out results/seeds/R_vs_M_ood.json
  python scripts/compare_runs_ood.py --names F0 M --min-runs 1 --r results/ablation_recipe/F0.json --m results/M.json \
      --out results/ablation_recipe/F0_vs_M_ood.json
"""

import argparse
import json

import numpy as np

from dtsu import sources
from dtsu.cli import compared_runs, comparison_options
from dtsu.evaluation import CELLS, cell_items, clusters_of, operating_point
from dtsu.experiments import OOD_AP, OOD_DATASETS
from dtsu.jsonio import write_json
from dtsu.model import decode_code
from dtsu.moves_evaluation import open_run
from dtsu.rules import LAMP_COLORS
from dtsu.stats import ci95, cluster_weights, det_table, image_weights, over_runs, weighted_ap

IN_R_DOMAIN = ("bdd_night", "bdd_day", "bdd_all", "bdd_horizontal", "atlas_test")
STOP, GO, NO_LIGHT = 0, 1, 2  # the decision on a VZC-TLD image
LABELS = {"RR": STOP, "RG": GO, "NoR": NO_LIGHT}


# ------------------------------------------------------------------ detection
def mean_operating_point(ops):
    out = {k: float(np.mean([o[k] for o in ops])) for k in ("recall", "precision", "color_acc")}
    colors = {c: [o["color_recall"][c] for o in ops] for c in LAMP_COLORS}
    return {**out, "color_recall": {c: None if None in v else float(np.mean(v)) for c, v in colors.items()}}


def model_cell(items, preds, thresholds, weights):
    """One model on one cell: its metrics averaged over runs, and its run-averaged AP in every bootstrap draw.
    preds: per run the detections of ``items``; weights: [draws, images]."""
    tables = [det_table(items, p) for p in preds]
    ap = over_runs([weighted_ap(t, np.ones(len(items))) for t in tables])
    draws = np.mean([[weighted_ap(t, w) for w in weights] for t in tables], 0)
    ops = [operating_point(items, p, thr) for p, thr in zip(preds, thresholds, strict=True)]
    return {"AP": ap["mean"], "AP_runs": ap["runs"], "AP_std": ap["std"], **mean_operating_point(ops)}, draws


def mean_ap(groups, cells, draws, a, b):
    """Mean AP over the groups of cells, each group averaged first, for both models; a - b with its 95% CI."""
    mean = {n: float(np.mean([np.mean([cells[c][n]["AP"] for c in g]) for g in groups])) for n in (a, b)}
    diff = np.mean([np.mean([draws[c][a] - draws[c][b] for c in g], 0) for g in groups], 0)
    return {**mean, "d": mean[a] - mean[b], "d_ci95": ci95(diff)}


# ------------------------------------------------------------------ the decision on VZC-TLD
def decisions(preds, thr):
    """Per image STOP, GO or NO_LIGHT, from the highest-scoring relevant detection above the threshold."""
    out = []
    for code, score, _ in preds:
        _, color, relevant = decode_code(code)
        use = (score > thr) & (relevant == 1)
        if not use.any():
            out.append(NO_LIGHT)
        else:
            out.append(GO if LAMP_COLORS[int(color[use][score[use].argmax()])] == "green" else STOP)
    return np.array(out)


def decision_rates(gt, pred):
    """(numerator, denominator) per image of accuracy, False-Go, False-Stop."""
    return {
        "accuracy": ((pred == gt).astype(float), np.ones(len(gt))),
        "false_go": (((gt == STOP) & (pred != STOP)).astype(float), (gt == STOP).astype(float)),
        "false_stop": (((gt == GO) & (pred == STOP)).astype(float), (gt == GO).astype(float)),
    }


def compare_decisions(items, preds, thresholds, a, b, draws):
    """preds, thresholds: {model: per run}. Each rate averaged over runs, and a - b with a session bootstrap."""
    gt = np.array([LABELS[it["label"]] for it in items])
    sessions = clusters_of("vzc", items)
    n = int(sessions.max()) + 1
    w = cluster_weights(n, draws, np.random.default_rng(1))
    rates = {
        m: [decision_rates(gt, decisions(p, t)) for p, t in zip(preds[m], thresholds[m], strict=True)] for m in (a, b)
    }
    out = {}
    for k in ("accuracy", "false_go", "false_stop"):
        runs = {m: [float(r[k][0].sum() / r[k][1].sum()) for r in rates[m]] for m in (a, b)}
        boot = {
            m: np.mean(
                [
                    (w @ np.bincount(sessions, r[k][0], n)) / np.maximum(w @ np.bincount(sessions, r[k][1], n), 1)
                    for r in rates[m]
                ],
                0,
            )
            for m in (a, b)
        }
        mean = {m: float(np.mean(runs[m])) for m in (a, b)}
        out[k] = {
            **mean,
            "d": mean[a] - mean[b],
            "d_ci95": ci95(boot[a] - boot[b]),
            f"{a}_runs": runs[a],
            f"{b}_runs": runs[b],
        }
    return {**out, "images": len(items), "sessions": n}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    comparison_options(ap)
    ap.add_argument(
        "--names", nargs=2, default=["R", "M"], metavar=("A", "B"), help="the models the --r and --m files hold"
    )
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    a, b = args.names
    runs = dict(zip((a, b), compared_runs(args).values(), strict=True))
    thresholds = {m: [r["selection"]["threshold"] for r in rs] for m, rs in runs.items()}

    raw = {ds: sources.PERCEPTION[ds]() for ds in sorted({c[1] for c in CELLS})}
    preds = {m: [] for m in runs}
    for m, rs in runs.items():
        for i, r in enumerate(rs):
            run = open_run(f"{m}{i}", r, args.workers, args.device)
            preds[m].append({ds: run.boxes(r["selection"]["epoch"], ds, items) for ds, items in raw.items()})
            print("detections of", run.run, flush=True)

    # one set of resampled clusters per dataset and draw, shared by every run and every cell of the dataset
    rng = np.random.default_rng(0)
    weights = {ds: np.stack(list(image_weights(clusters_of(ds, items), args.draws, rng))) for ds, items in raw.items()}
    cells, draws = {}, {}
    for name, ds, group, wide in CELLS:
        idx, sub = cell_items(raw[ds], group, wide)
        n_lights = sum(c is not None for it in sub for c in it["color"])
        if not n_lights:
            cells[name] = None
            continue
        cell, draws[name] = {"images": len(sub), "lights": n_lights, "in_R_training_domain": name in IN_R_DOMAIN}, {}
        for m in (a, b):
            cell[m], draws[name][m] = model_cell(
                sub, [[p[ds][i] for i in idx] for p in preds[m]], thresholds[m], weights[ds][:, idx]
            )
        cell["d_AP"], cell["d_AP_ci95"] = cell[a]["AP"] - cell[b]["AP"], ci95(draws[name][a] - draws[name][b])
        cells[name] = cell
        print(
            f"{name}: {a} {cell[a]['AP']:.4f} {b} {cell[b]['AP']:.4f} d {cell['d_AP']:+.4f} {cell['d_AP_ci95']}",
            flush=True,
        )

    ood = {"cells": list(OOD_AP), **mean_ap([(c,) for c in OOD_AP], cells, draws, a, b)}
    vzc = compare_decisions(
        raw["vzc"], {m: [p["vzc"] for p in ps] for m, ps in preds.items()}, thresholds, a, b, args.draws
    )
    flat = {
        m: [{**{k: r[k] for k in ("result", "run", "cache")}, **r["selection"]} for r in rs] for m, rs in runs.items()
    }
    out = {
        "a": a,
        "b": b,
        "draws": args.draws,
        f"{a.lower()}_runs": flat[a],
        f"{b.lower()}_runs": flat[b],
        "mean_ood_AP": ood,
        "mean_ood_AP_by_dataset": {
            "datasets": list(OOD_DATASETS),
            **mean_ap(OOD_DATASETS.values(), cells, draws, a, b),
        },
        "cells": cells,
        "vzc_decision": vzc,
    }
    if (a, b) == ("R", "M"):
        out["claims"] = {"better_detection_out_of_domain": ood["d_ci95"][0] > 0}
    write_json(args.out, out)
    print("mean OOD AP:", json.dumps(ood))
    print("VZC decision:", json.dumps({k: vzc[k] for k in ("accuracy", "false_go", "false_stop")}))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
