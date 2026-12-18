"""R and M over four maneuvers, the rows shown next to the numbers published by Zou et al. (publication protocol,
docs/EXPERIMENT_LOG.md, "Comparison with Zou et al.").

Same runs, selections, detections and decoders as the camera-only cells of ``scripts/compare_runs.py``. The fourth
maneuver, the U-turn, takes the left turn's signal in the labels and in the predictions, so left counts twice in
Acc_color, Acc_pass, False-Go and False-Stop; EM does not change. Sets: A val, and A val and B val pooled. Each
metric is the mean over the model's runs. Descriptive, with no test: Zou et al.'s labels and split are not released.

Example:
  python scripts/four_maneuver_rows.py --r results/R.json results/seeds/R_seed1.json results/seeds/R_seed2.json \
      --m results/M.json results/seeds/M_seed1.json results/seeds/M_seed2.json --out results/seeds/four_maneuvers.json \
      --r-cache runs/exp10_eval/R runs/R_seed1/eval runs/R_seed2/eval
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compare_runs import runs_of  # noqa: E402

from dtsu import DIRECTIONS  # noqa: E402
from dtsu import moves_evaluation as me  # noqa: E402
from dtsu.evaluation import Run, frame_stats, junction_lights, kept, openlane_set, to_arrays  # noqa: E402
from dtsu.rules import us_rule  # noqa: E402

SETS = {"A_val": ("A_val",), "A+B_val": ("A_val", "B_val")}


def with_uturn(x):
    """[N, 3] maneuver states -> [N, 4], the U-turn being a copy of left."""
    return np.concatenate([x, x[:, [DIRECTIONS.index("left")]]], 1)


def r_colors(run, sel, name, recs):
    dets = run.frames(sel["epoch"], name, recs)
    return [us_rule(junction_lights(kept(d, sel["threshold"])), r["traffic_side"]) for d, r in zip(dets, recs)]


def m_colors(run, sel, name, recs):
    return me.colors_of(run, sel["epoch"], name, recs, sel["threshold"])


def rows(run, sel, colors, ol):
    """{set: {"three": metrics, "four": metrics}} of one run, camera only."""
    arrays = {n: (*to_arrays(colors(run, sel, n, ol[n][0])), *ol[n][2]) for n in ol}
    out = {}
    for name, parts in SETS.items():
        x = [np.concatenate([arrays[p][i] for p in parts]) for i in range(4)]
        out[name] = {"three": frame_stats(*x), "four": frame_stats(*map(with_uturn, x))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--r", nargs="+", required=True, help="result files of the runs of R (scripts/evaluate.py)")
    ap.add_argument("--m", nargs="+", required=True, help="result files of the runs of M (scripts/evaluate_moves.py)")
    ap.add_argument("--r-cache", nargs="+", help="detection caches of the R runs (default: the result file's, else <run>/eval)")
    ap.add_argument("--m-cache", nargs="+", help="detection caches of the M runs")
    ap.add_argument("--min-runs", type=int, default=3, help="runs required per model (lower only for checks)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda", help="device of the inference, if a cache is missing")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = {"R": runs_of(args.r, args.r_cache, "r"), "M": runs_of(args.m, args.m_cache, "m")}
    if min(map(len, runs.values())) < args.min_runs:
        sys.exit(f"{len(runs['R'])} runs of R and {len(runs['M'])} of M: --min-runs {args.min_runs}")

    ol = {n: openlane_set(n) for n in ("A_val", "B_val")}
    out = {"maneuvers": [*DIRECTIONS, "uturn (= left)"], "input": "camera only", "runs": runs,
           "frames": {s: sum(len(ol[p][0]) for p in parts) for s, parts in SETS.items()}}
    for model, cls, colors in (("R", Run, r_colors), ("M", me.MovesRun, m_colors)):
        per_run = [rows(cls(f"{model}{i}", r["run"], r["cache"], args.workers, args.device), r["selection"], colors, ol)
                   for i, r in enumerate(runs[model])]
        out[model] = {s: {k: me.spread([p[s][k] for p in per_run]) for k in ("three", "four")} for s in SETS}
        for s in SETS:
            print(f"{model} {s}:", " ".join(f"{k}={v['mean']:.4f}±{v['std']:.4f}" for k, v in out[model][s]["four"].items()))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
