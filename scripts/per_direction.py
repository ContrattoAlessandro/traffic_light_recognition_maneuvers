"""R and M maneuver by maneuver (straight, left, right), over several runs of each.

Same runs, selections, detections and decoders as ``scripts/compare_runs.py``, on its primary cells: A val and B val
camera only, and DTLD test against the route labels on the common frames. Per maneuver: color and passability
accuracy, False-Go and False-Stop of every run, with mean and sample standard deviation; the number of red labels
(the denominator of False-Go) and the share of the most frequent color (the accuracy of always answering it).
Descriptive, no test. The mean over maneuvers is checked against results/seeds/R_vs_M.json, run by run.

Example:
  python scripts/per_direction.py --r results/R.json results/seeds/R_seed1.json results/seeds/R_seed2.json \
      --m results/M.json results/seeds/M_seed1.json results/seeds/M_seed2.json --out results/seeds/per_direction.json \
      --r-cache runs/exp10_eval/R runs/R_seed1/eval runs/R_seed2/eval
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compare_runs import runs_of  # noqa: E402

from dtsu import COLORS, DIRECTIONS, evaluation  # noqa: E402
from dtsu import moves_evaluation as me  # noqa: E402
from dtsu.evaluation import GO, STOP, junction_lights, kept, openlane_set, to_arrays  # noqa: E402
from dtsu.jsonio import read_json  # noqa: E402
from dtsu.moves import frame_colors  # noqa: E402
from dtsu.rules import junction_rule, us_rule  # noqa: E402

CELLS = {"A_val": "A_val_camera_only", "B_val": "B_val_camera_only", "DTLD_route": "DTLD_route_test_common"}
METRICS = ("acc_color", "acc_pass", "false_go", "false_stop")


def by_direction(pc, pp, gc, gp):
    """{maneuver: {metric: value}} of one run; pc, gc color indices and pp, gp stop / go indices, [N, maneuvers]."""
    out = {}
    for i, d in enumerate(DIRECTIONS):
        stop, go = gp[:, i] == STOP, gp[:, i] == GO
        out[d] = {"acc_color": float((pc[:, i] == gc[:, i]).mean()), "acc_pass": float((pp[:, i] == gp[:, i]).mean()),
                  "false_go": float((pp[stop, i] == GO).mean()) if stop.any() else None,
                  "false_stop": float((pp[go, i] == STOP).mean()) if go.any() else None}
    return out


def label_side(gc, gp):
    out = {}
    for i, d in enumerate(DIRECTIONS):
        n = np.bincount(gc[:, i], minlength=len(COLORS))
        out[d] = {"stop": int((gp[:, i] == STOP).sum()), "majority_color": COLORS[int(n.argmax())], "majority_share": float(n.max() / n.sum())}
    return out


def spread(values):
    if any(v is None for v in values):
        return None
    return {"runs": values, "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--r", nargs="+", required=True, help="result files of the runs of R (scripts/evaluate.py)")
    ap.add_argument("--m", nargs="+", required=True, help="result files of the runs of M (scripts/evaluate_moves.py)")
    ap.add_argument("--r-cache", nargs="+", help="detection caches of the R runs (default: the result file's, else <run>/eval)")
    ap.add_argument("--m-cache", nargs="+", help="detection caches of the M runs")
    ap.add_argument("--published", default="results/seeds/R_vs_M.json", help="comparison the means over maneuvers must equal")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda", help="device of the inference, if a cache is missing")
    ap.add_argument("--out", default="results/seeds/per_direction.json")
    args = ap.parse_args()
    runs = {"R": runs_of(args.r, args.r_cache, "r"), "M": runs_of(args.m, args.m_cache, "m")}
    ol = {n: openlane_set(n) for n in ("A_val", "B_val")}
    route_all, junction = me.dtld_sets()[1], evaluation.dtld_set("test")
    idx = me.common_dtld_frames(route_all, junction)
    gt = {**{n: ol[n][2] for n in ol}, "DTLD_route": to_arrays([route_all[i]["color"] for i in idx])}

    def predictions(model, i, r):
        e, t = r["selection"]["epoch"], r["selection"]["threshold"]
        if model == "R":
            run = evaluation.Run(f"R{i}", r["run"], r["cache"], args.workers, args.device)
            out = {n: [us_rule(junction_lights(kept(d, t)), x["traffic_side"]) for d, x in zip(run.frames(e, n, ol[n][0]), ol[n][0])] for n in ol}
            dets = run.frames(e, "dtld_test", junction)
            return {**out, "DTLD_route": [junction_rule(junction_lights(kept(dets[j], t))) for j in idx]}
        run = me.MovesRun(f"M{i}", r["run"], r["cache"], args.workers, args.device)
        dets = run.frames(e, "DTLD_route_test_all", route_all)
        return {**{n: me.colors_of(run, e, n, ol[n][0], t) for n in ol},
                "DTLD_route": [frame_colors(dets[j], run.names, t, "right", "signal") for j in idx]}

    published = read_json(args.published)["cells"]
    out = {"runs": runs, "labels": {c: label_side(*gt[c]) for c in CELLS}, "R": {}, "M": {}}
    for model, side in (("R", "a_runs"), ("M", "b_runs")):
        per_run = []
        for i, r in enumerate(runs[model]):
            p = predictions(model, i, r)
            per_run.append({c: by_direction(*to_arrays(p[c]), *gt[c]) for c in CELLS})
            for c, key in CELLS.items():
                mean = np.mean([per_run[-1][c][d]["acc_color"] for d in DIRECTIONS])
                assert abs(mean - published[key][side]["acc_color"]["runs"][i]) < 1e-9, (model, i, c)
        out[model] = {c: {d: {k: spread([x[c][d][k] for x in per_run]) for k in METRICS} for d in DIRECTIONS} for c in CELLS}
    for c in CELLS:
        for d in DIRECTIONS:
            lab = out["labels"][c][d]
            print(f"{c} {d:8s} stop {lab['stop']:5d} majority {lab['majority_share']:.3f}  " + "  ".join(
                f"{m}: " + " ".join(f"{k} {out[m][c][d][k]['mean']:.3f}±{out[m][c][d][k]['std']:.3f}" for k in METRICS) for m in ("M", "R")))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
