"""R and M maneuver by maneuver (straight, left, right), over several runs of each.

Same runs, selections, detections and decoders as ``scripts/compare_runs.py``, on its primary cells: A val and B val
camera only, and DTLD test against the route labels on the common frames. Per maneuver: color and passability
accuracy, False-Go and False-Stop of every run, with mean and sample standard deviation; the number of red labels
(the denominator of False-Go) and the share of the most frequent color (the accuracy of always answering it).
Descriptive, no test. The mean over maneuvers is checked against results/seeds/R_vs_M.json, run by run.

Example, on the three published runs of each model: python scripts/per_direction.py
"""

import argparse

import numpy as np

from dtsu import COLORS, DIRECTIONS
from dtsu.cli import compared_runs, comparison_options
from dtsu.evaluation import dtld_set, openlane_set, to_arrays
from dtsu.jsonio import read_json, write_json
from dtsu.metrics import GO, STOP
from dtsu.moves_evaluation import PRIMARY_CELLS, common_dtld_frames, dtld_sets, open_run
from dtsu.stats import over_runs

METRICS = ("acc_color", "acc_pass", "false_go", "false_stop")


def by_direction(pc, pp, gc, gp):
    """{maneuver: {metric: value}} of one run; pc, gc color indices and pp, gp stop / go indices, [N, maneuvers]."""
    out = {}
    for i, d in enumerate(DIRECTIONS):
        stop, go = gp[:, i] == STOP, gp[:, i] == GO
        out[d] = {
            "acc_color": float((pc[:, i] == gc[:, i]).mean()),
            "acc_pass": float((pp[:, i] == gp[:, i]).mean()),
            "false_go": float((pp[stop, i] == GO).mean()) if stop.any() else None,
            "false_stop": float((pp[go, i] == STOP).mean()) if go.any() else None,
        }
    return out


def label_side(gc, gp):
    """{maneuver: number of red labels, most frequent color and its share}."""
    out = {}
    for i, d in enumerate(DIRECTIONS):
        n = np.bincount(gc[:, i], minlength=len(COLORS))
        out[d] = {
            "stop": int((gp[:, i] == STOP).sum()),
            "majority_color": COLORS[int(n.argmax())],
            "majority_share": float(n.max() / n.sum()),
        }
    return out


def spread(values):
    """``stats.over_runs``, or None where the metric is undefined (a maneuver with no red or no go label)."""
    return None if None in values else over_runs(values)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    comparison_options(ap)
    ap.add_argument(
        "--published", default="results/seeds/R_vs_M.json", help="comparison the means over maneuvers must equal"
    )
    ap.add_argument("--out", default="results/seeds/per_direction.json")
    args = ap.parse_args()
    runs = compared_runs(args)
    published = read_json(args.published)["cells"]

    ol = {n: openlane_set(n) for n in ("A_val", "B_val")}
    route_all, junction = dtld_sets()[1], dtld_set("test")
    common = common_dtld_frames(route_all, junction)
    truth = {**{n: ol[n][2] for n in ol}, "DTLD_route": to_arrays([route_all[i]["color"] for i in common])}

    def predictions(run, sel):
        dtld = run.dtld_colors(sel, junction)
        return {
            **{n: run.openlane_colors(sel, n, recs) for n, (recs, _, _) in ol.items()},
            "DTLD_route": [dtld[i] for i in common],
        }

    out = {"runs": runs, "labels": {c: label_side(*truth[c]) for c in PRIMARY_CELLS}}
    for model, side in (("R", "a_runs"), ("M", "b_runs")):
        per_run = []
        for i, r in enumerate(runs[model]):
            colors = predictions(open_run(f"{model}{i}", r, args.workers, args.device), r["selection"])
            per_run.append({c: by_direction(*to_arrays(colors[c]), *truth[c]) for c in PRIMARY_CELLS})
            for c, key in PRIMARY_CELLS.items():
                mean = np.mean([per_run[-1][c][d]["acc_color"] for d in DIRECTIONS])
                assert abs(mean - published[key][side]["acc_color"]["runs"][i]) < 1e-9, (model, i, c)
        out[model] = {
            c: {d: {k: spread([x[c][d][k] for x in per_run]) for k in METRICS} for d in DIRECTIONS}
            for c in PRIMARY_CELLS
        }
    for c in PRIMARY_CELLS:
        for d in DIRECTIONS:
            lab = out["labels"][c][d]
            print(
                f"{c} {d:8s} stop {lab['stop']:5d} majority {lab['majority_share']:.3f}  "
                + "  ".join(
                    f"{m}: "
                    + " ".join(f"{k} {out[m][c][d][k]['mean']:.3f}±{out[m][c][d][k]['std']:.3f}" for k in METRICS)
                    for m in ("M", "R")
                )
            )
    write_json(args.out, out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
