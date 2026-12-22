"""Select and evaluate the baseline M (``dtsu.moves_evaluation``), optionally paired with a factorized run such as R.

The epoch and score threshold are chosen on the tune splits (the rule of Exp 5) unless given with ``--epoch`` and
``--threshold`` or ``--selection``. With ``--reference`` (a factorized run) the publication cells are also paired frame
by frame: "a" = the reference, "b" = M, "d" = a - b with its segment-bootstrap 95% CI.

Examples:
  python scripts/evaluate_moves.py --run runs/M --out results/reproduced/M.json
  python scripts/evaluate_moves.py --run runs/M --selection results/M.json --reference runs/R \
      --reference-selection results/R.json --no-detection --out results/reproduced/R_vs_M.json
"""

import argparse

from dtsu import evaluation, moves_evaluation
from dtsu.cli import evaluation_options, given_selection
from dtsu.jsonio import write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    evaluation_options(ap)
    args = ap.parse_args()

    ol, dt, route_all = moves_evaluation.evaluation_sets()
    run = moves_evaluation.MovesRun("M", args.run, args.cache, args.workers, args.device)
    sel = given_selection(args) or moves_evaluation.select(run, ol, dt)
    out = {"run": args.run, "cache": run.cache, "resolution": run.resolution, "selection": sel}
    out.update(moves_evaluation.report(run, sel, ol, dt, route_all, detection=not args.no_detection))
    if args.reference:
        ref = evaluation.Run("a", args.reference, args.reference_cache, args.workers, args.device)
        ref_sel = given_selection(args, "reference_") or evaluation.select(ref, ol, evaluation.dtld_set("tune"))
        dtld_test = evaluation.dtld_set("test")
        a, b = (
            moves_evaluation.publication_cells(r, s, ol, route_all, dtld_test) for r, s in ((ref, ref_sel), (run, sel))
        )
        out.update(
            reference=args.reference,
            reference_selection=ref_sel,
            paired=evaluation.compare_maneuvers(a, b),
            paired_metrics={"a": {k: v[0][3] for k, v in a.items()}, "b": {k: v[0][3] for k, v in b.items()}},
        )
    write_json(args.out, out)
    print(
        "TSS / False-Go:",
        {k: (round(v["tss"], 4), round(v["false_go"], 4)) for k, v in out["maneuver_metrics"].items()},
    )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
