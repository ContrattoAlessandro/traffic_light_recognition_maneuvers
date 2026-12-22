"""R against M over several runs of each: the primary comparison of the publication protocol (docs/EXPERIMENT_LOG.md).

Each run enters through its result file, which gives the run folder and its selection (epoch and threshold, chosen on
the tune splits): ``scripts/evaluate.py`` for the runs of R, ``scripts/evaluate_moves.py`` for the runs of M. Per frame,
each model's scores are averaged over its runs, and R - M is paired on the same frames with a cluster bootstrap 95% CI
(10,000 draws, seed 0; segments on OpenLane-V2, sessions on DTLD):
- primary: A val and B val camera only (R: US rule; M: its own decoder) and DTLD test against the route labels
  (R: junction rule; M: German rule), on the frames both labelings score;
- secondary: A val and B val with the lane-topology mask, and DTLD test against the junction-rule labels (R's target).
The file also holds each model's mean and standard deviation over its runs and the protocol's claims.

By the protocol, the scores are read only when all runs exist: fewer than --min-runs runs per model is refused.

Example, on the three published runs of each model: python scripts/compare_runs.py --out results/seeds/R_vs_M.json
"""

import argparse

from dtsu import evaluation
from dtsu import moves_evaluation as me
from dtsu.cli import compared_runs, comparison_options
from dtsu.jsonio import write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    comparison_options(ap)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = compared_runs(args)

    ol, _, route_all = me.evaluation_sets()
    dtld_test = evaluation.dtld_set("test")
    stats = {
        model: [
            me.publication_cells(
                me.open_run(f"{model}{i}", r, args.workers, args.device), r["selection"], ol, route_all, dtld_test
            )
            for i, r in enumerate(rs)
        ]
        for model, rs in runs.items()
    }
    cells = me.compare_runs(stats["R"], stats["M"])
    write_json(
        args.out,
        {
            "a": "R",
            "b": "M",
            "r_runs": runs["R"],
            "m_runs": runs["M"],
            "primary": list(me.PRIMARY),
            "secondary": list(me.SECONDARY),
            "cells": cells,
            "claims": me.claims(cells),
        },
    )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
