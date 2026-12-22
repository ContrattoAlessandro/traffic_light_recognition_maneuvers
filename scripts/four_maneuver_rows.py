"""R and M over four maneuvers, the rows shown next to the numbers published by Zou et al. (publication protocol,
docs/EXPERIMENT_LOG.md, "Comparison with Zou et al.").

Same runs, selections, detections and decoders as the camera-only cells of ``scripts/compare_runs.py``. The fourth
maneuver, the U-turn, takes the left turn's signal in the labels and in the predictions, so left counts twice in
Acc_color, Acc_pass, False-Go and False-Stop; EM does not change. Sets: A val, and A val and B val pooled. Each
metric is the mean over the model's runs. Descriptive, with no test: Zou et al.'s labels and split are not released.

Example, on the three published runs of each model: python scripts/four_maneuver_rows.py
"""

import argparse

import numpy as np

from dtsu import DIRECTIONS
from dtsu.cli import compared_runs, comparison_options
from dtsu.evaluation import frame_stats, openlane_set, to_arrays
from dtsu.jsonio import write_json
from dtsu.moves_evaluation import open_run, spread

SETS = {"A_val": ("A_val",), "A+B_val": ("A_val", "B_val")}


def with_uturn(x):
    """[N, 3] maneuver states -> [N, 4], the U-turn being a copy of left."""
    return np.concatenate([x, x[:, [DIRECTIONS.index("left")]]], 1)


def rows(run, sel, ol):
    """{set: {"three": frame_stats, "four": frame_stats}} of one run, camera only."""
    arrays = {n: (*to_arrays(run.openlane_colors(sel, n, recs)), *truth) for n, (recs, _, truth) in ol.items()}
    out = {}
    for name, parts in SETS.items():
        x = [np.concatenate(columns) for columns in zip(*(arrays[p] for p in parts), strict=True)]
        out[name] = {"three": frame_stats(*x), "four": frame_stats(*map(with_uturn, x))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    comparison_options(ap)
    ap.add_argument("--out", default="results/seeds/four_maneuvers.json")
    args = ap.parse_args()
    runs = compared_runs(args)

    ol = {n: openlane_set(n) for n in ("A_val", "B_val")}
    out = {
        "maneuvers": [*DIRECTIONS, "uturn (= left)"],
        "input": "camera only",
        "runs": runs,
        "frames": {s: sum(len(ol[p][0]) for p in parts) for s, parts in SETS.items()},
    }
    for model, rs in runs.items():
        per_run = [
            rows(open_run(f"{model}{i}", r, args.workers, args.device), r["selection"], ol) for i, r in enumerate(rs)
        ]
        out[model] = {s: {k: spread([p[s][k] for p in per_run]) for k in ("three", "four")} for s in SETS}
        for s in SETS:
            print(
                f"{model} {s}:",
                " ".join(f"{k}={v['mean']:.4f}±{v['std']:.4f}" for k, v in out[model][s]["four"].items()),
            )
    write_json(args.out, out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
