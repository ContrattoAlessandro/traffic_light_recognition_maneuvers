"""Select and evaluate a trained factorized run, optionally against a reference run (``dtsu.evaluation``).

The run's epoch and score threshold are chosen on the tune splits unless given (``--epoch`` and ``--threshold``,
or ``--selection`` pointing at an earlier result file). With ``--reference`` every metric is paired with the
reference run: "a" is the run, "b" the reference, "d" = a - b with its 95% CI.

Examples:
  python scripts/evaluate.py --run runs/R --out results/reproduced/R.json
  python scripts/evaluate.py --run runs/exp10_R --reference runs/exp9_WF --out results/reproduced/R_vs_WF.json
"""

import argparse

from dtsu import evaluation
from dtsu.cli import evaluation_options, given_selection
from dtsu.jsonio import write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    evaluation_options(ap)
    args = ap.parse_args()

    sets, dtld_tune, dtld_test = evaluation.evaluation_sets()
    ra = rb = evaluation.Run("a", args.run, args.cache, args.workers, args.device)
    sa = sb = given_selection(args) or evaluation.select(ra, sets, dtld_tune)
    out = {"run": args.run, "cache": ra.cache, "resolution": ra.resolution, "selection": sa}
    if args.reference:
        rb = evaluation.Run("b", args.reference, args.reference_cache, args.workers, args.device)
        sb = given_selection(args, "reference_") or evaluation.select(rb, sets, dtld_tune)
        out.update(reference=args.reference, reference_resolution=rb.resolution, reference_selection=sb)
    out.update(evaluation.report(ra, sa, rb, sb, sets, dtld_test, detection=not args.no_detection))
    write_json(args.out, out)
    print(
        "TSS / False-Go:",
        {k: (round(v["tss"], 4), round(v["false_go"], 4)) for k, v in out["maneuver_metrics"]["a"].items()},
    )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
