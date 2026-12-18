"""R against M out of domain over several runs of each: the secondary comparison of the publication protocol
(docs/EXPERIMENT_LOG.md, "Secondary comparison: perception out of domain").

Each run enters through its result file (as in ``scripts/compare_runs.py``), at its own selected epoch and threshold,
with the box detections of its cache (written by ``scripts/evaluate.py`` / ``scripts/evaluate_moves.py``).
- Per perception cell of ``dtsu.evaluation.CELLS``: center AP of each model = the mean of its runs' APs; R - M with a
  95% CI from a cluster bootstrap (2,000 draws, seed 0) that recomputes every run's AP in each draw, with the same
  resampled clusters for all runs: blocks of 100 consecutive frames on LISA and S2TLD, sessions on VZC-TLD, images
  elsewhere. Recall, precision and color accuracy at each run's threshold, averaged over runs.
- The claim: mean center AP over the out-of-domain cells (OOD_AP, as in ``scripts/make_tables.py``), R - M with the
  CI of the same draws (one draw per dataset, shared by the cells of that dataset).
- BDD100K val and ATLAS test are in R's training domain: reported and marked, never part of the claim.
- VZC-TLD image decision (the VZC section of the log): the highest-scoring detection above the run's threshold that
  the model calls relevant (R: junction attribute; M: a relevant class); red or yellow -> stop, green -> go, nothing
  -> no relevant light (acts as go). 3-way accuracy, False-Go = P(not stop | RR), False-Stop = P(stop | RG), averaged
  over runs, R - M with a session bootstrap.

The --m side may also hold factorized runs (the F7 - F0 comparison of the recipe ablation); "M" then names that side.

Example:
  python scripts/compare_runs_ood.py --r results/R.json results/seeds/R_seed1.json results/seeds/R_seed2.json \
      --m results/M.json results/seeds/M_seed1.json results/seeds/M_seed2.json --out results/seeds/R_vs_M_ood.json \
      --r-cache runs/exp10_eval/R runs/R_seed1/eval runs/R_seed2/eval
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dtsu import sources  # noqa: E402
from dtsu.evaluation import CELLS, Run, clusters_of, horizontal_only, operating_point  # noqa: E402
from dtsu.jsonio import read_json  # noqa: E402
from dtsu.model import decode_code  # noqa: E402
from dtsu.moves import is_moves_run  # noqa: E402
from dtsu.moves_evaluation import MovesRun  # noqa: E402
from dtsu.rules import LAMP_COLORS  # noqa: E402
from dtsu.stats import det_table, weighted_ap  # noqa: E402

OOD_AP = ("lisa_day", "lisa_night", "s2tld_720p", "s2tld_1080p", "vzc_all")  # in no training set of R or M
IN_R_DOMAIN = ("bdd_night", "bdd_day", "bdd_all", "bdd_horizontal", "atlas_test")
LABELS = {"RR": 0, "RG": 1, "NoR": 2}


def runs_of(results, caches, cls, kind, workers, device):
    if caches and len(caches) != len(results):
        sys.exit(f"--{kind.lower()}-cache needs one folder per result file")
    out = []
    for i, path in enumerate(results):
        res = read_json(path)
        sel = res["selection"]
        cache = caches[i] if caches else res.get("cache")
        out.append({"result": path, "run": res["run"], "epoch": sel["epoch"], "threshold": sel["threshold"], "cache": cache,
                    "obj": (cls if cls is Run or is_moves_run(res["run"]) else Run)(f"{kind}{i}", res["run"], cache, workers, device)})
    return out


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def mean_op(ops):
    keys = ("recall", "precision", "color_acc")
    out = {k: float(np.mean([o[k] for o in ops])) for k in keys}
    out["color_recall"] = {c: (float(np.mean(v)) if all(x is not None for x in v) else None)
                           for c in LAMP_COLORS for v in [[o["color_recall"][c] for o in ops]]}
    return out


def vzc_decisions(items, preds, thr):
    """Per image: 0 stop, 1 go, 2 no relevant light, from the top-scoring relevant detection above thr."""
    out = []
    for c, s, _ in preds:
        best, best_s = 2, -1.0
        for code, sc in zip(c.tolist(), s.tolist()):
            if sc > thr and sc > best_s:
                _, color, rel = decode_code(code)
                if rel:
                    best, best_s = (1 if LAMP_COLORS[color] == "green" else 0), sc
        out.append(best)
    return np.array(out)


def decision_rates(gt, pred):
    """(numerator, denominator) per image of accuracy, False-Go, False-Stop."""
    return {"accuracy": ((pred == gt).astype(float), np.ones(len(gt))),
            "false_go": (((gt == 0) & (pred != 0)).astype(float), (gt == 0).astype(float)),
            "false_stop": (((gt == 1) & (pred == 0)).astype(float), (gt == 1).astype(float))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--r", nargs="+", required=True, help="result files of the runs of R (scripts/evaluate.py)")
    ap.add_argument("--m", nargs="+", required=True, help="result files of the runs of M (scripts/evaluate_moves.py)")
    ap.add_argument("--r-cache", nargs="+", help="detection caches of the R runs (default: the result file's, else <run>/eval)")
    ap.add_argument("--m-cache", nargs="+", help="detection caches of the M runs")
    ap.add_argument("--min-runs", type=int, default=3, help="runs required per model (lower only for checks)")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda", help="device of the inference, if a cache is missing")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = {"R": runs_of(args.r, args.r_cache, Run, "R", args.workers, args.device),
            "M": runs_of(args.m, args.m_cache, MovesRun, "M", args.workers, args.device)}
    if min(len(v) for v in runs.values()) < args.min_runs:
        sys.exit(f"{len(runs['R'])} runs of R and {len(runs['M'])} of M: the protocol compares the models once every run "
                 f"exists (--min-runs {args.min_runs})")

    rng = np.random.default_rng(0)
    raw, weights, preds = {}, {}, {}
    for ds in sorted({c[1] for c in CELLS}):
        raw[ds] = sources.PERCEPTION[ds]()
        cl = clusters_of(ds, raw[ds])
        nb = int(cl.max()) + 1
        # one set of resampled clusters per dataset and draw, shared by every run and every cell of the dataset
        weights[ds] = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb)[cl].astype(float) for _ in range(args.draws)])
        for side, rs in runs.items():
            for r in rs:
                preds[(r["obj"].name, ds)] = r["obj"].boxes(r["epoch"], ds, raw[ds])
        print("predictions of", ds, flush=True)

    cells, draws_ap = {}, {}
    for name, ds, group, wide in CELLS:
        items = raw[ds]
        idx = [i for i, it in enumerate(items) if group is None or it["group"] == group]
        sub = [items[i] for i in idx]
        sub = horizontal_only(sub) if wide else sub
        n_lights = sum(c is not None for it in sub for c in it["color"])
        if not n_lights:
            cells[name] = None
            continue
        w_draws = weights[ds][:, idx]
        cell = {"images": len(sub), "lights": n_lights, "in_R_training_domain": name in IN_R_DOMAIN}
        boot = {}
        for side, rs in runs.items():
            aps, bs, ops = [], [], []
            for r in rs:
                p = [preds[(r["obj"].name, ds)][i] for i in idx]
                table = det_table(sub, p)
                aps.append(weighted_ap(table, np.ones(len(sub))))
                bs.append([weighted_ap(table, w) for w in w_draws])
                ops.append(operating_point(sub, p, r["threshold"]))
            boot[side] = np.mean(bs, 0)
            cell[side] = {"AP": float(np.mean(aps)), "AP_runs": aps, "AP_std": float(np.std(aps)), **mean_op(ops)}
        cell["d_AP"] = cell["R"]["AP"] - cell["M"]["AP"]
        cell["d_AP_ci95"] = ci(boot["R"] - boot["M"])
        cells[name], draws_ap[name] = cell, boot
        print(f"{name}: R {cell['R']['AP']:.4f} M {cell['M']['AP']:.4f} d {cell['d_AP']:+.4f} {cell['d_AP_ci95']}", flush=True)

    mean = {side: float(np.mean([cells[c][side]["AP"] for c in OOD_AP])) for side in runs}
    d_draws = np.mean([draws_ap[c]["R"] - draws_ap[c]["M"] for c in OOD_AP], 0)
    ood = {"cells": list(OOD_AP), "R": mean["R"], "M": mean["M"], "d": mean["R"] - mean["M"], "d_ci95": ci(d_draws)}

    items = raw["vzc"]
    gt = np.array([LABELS[it["label"]] for it in items])
    _, sess = np.unique([it["session"] for it in items], return_inverse=True)
    ns = int(sess.max()) + 1
    w = np.zeros((args.draws, ns))
    np.add.at(w, (np.arange(args.draws)[:, None], np.random.default_rng(1).integers(0, ns, (args.draws, ns))), 1)
    sums = lambda x: np.bincount(sess, weights=x, minlength=ns)
    vzc = {}
    per = {side: [decision_rates(gt, vzc_decisions(items, preds[(r["obj"].name, "vzc")], r["threshold"])) for r in rs]
           for side, rs in runs.items()}
    for k in ("accuracy", "false_go", "false_stop"):
        val, bt = {}, {}
        for side in runs:
            val[side] = float(np.mean([p[k][0].sum() / p[k][1].sum() for p in per[side]]))
            bt[side] = np.mean([(w @ sums(p[k][0])) / np.maximum(w @ sums(p[k][1]), 1) for p in per[side]], 0)
        vzc[k] = {"R": val["R"], "M": val["M"], "d": val["R"] - val["M"], "d_ci95": ci(bt["R"] - bt["M"]),
                  "R_runs": [float(p[k][0].sum() / p[k][1].sum()) for p in per["R"]],
                  "M_runs": [float(p[k][0].sum() / p[k][1].sum()) for p in per["M"]]}
    vzc["images"], vzc["sessions"] = len(items), ns

    out = {"a": "R", "b": "M", "draws": args.draws,
           "r_runs": [{k: r[k] for k in ("result", "run", "cache", "epoch", "threshold")} for r in runs["R"]],
           "m_runs": [{k: r[k] for k in ("result", "run", "cache", "epoch", "threshold")} for r in runs["M"]],
           "mean_ood_AP": ood, "cells": cells, "vzc_decision": vzc,
           "claims": {"better_detection_out_of_domain": ood["d_ci95"][0] > 0}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("mean OOD AP:", json.dumps(ood))
    print("VZC decision:", json.dumps({k: vzc[k] for k in ("accuracy", "false_go", "false_stop")}))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
