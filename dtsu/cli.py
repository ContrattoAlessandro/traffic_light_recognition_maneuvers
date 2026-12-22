"""Command-line options shared by the evaluation scripts, and the result files they start from.

A result file (``results/*.json``) names the run it was computed from, its detection cache and its selection (epoch and
threshold, chosen on the tune splits), so the scripts that compare runs take result files as arguments.
"""

import sys

from .jsonio import read_json

PUBLISHED = {
    "R": ["results/R.json", "results/seeds/R_seed1.json", "results/seeds/R_seed2.json"],
    "M": ["results/M.json", "results/seeds/M_seed1.json", "results/seeds/M_seed2.json"],
}


def inference_options(ap):
    ap.add_argument("--workers", type=int, default=6, help="image loading processes")
    ap.add_argument("--device", default="cuda", help="device of the inference, used only when a cache is missing")


# ------------------------------------------------------------------ several runs of R and of M
def comparison_options(ap):
    """The runs of R and M to compare; by default the three published runs of each."""
    for model, script in (("R", "evaluate.py"), ("M", "evaluate_moves.py")):
        m = model.lower()
        ap.add_argument(
            f"--{m}",
            nargs="+",
            default=PUBLISHED[model],
            metavar="FILE",
            help=f"result files of the runs of {model}, written by scripts/{script}, the published run first",
        )
        ap.add_argument(
            f"--{m}-cache", nargs="+", metavar="FOLDER", help="their detection caches, if not those of the files"
        )
    ap.add_argument("--min-runs", type=int, default=3, help="runs required per model (lower only for checks)")
    inference_options(ap)


def read_run(path, cache=None):
    """One result file -> {"result", "run", "cache", "selection": {"epoch", "threshold"}}."""
    res = read_json(path)
    sel = {k: res["selection"][k] for k in ("epoch", "threshold")}
    return {"result": path, "run": res["run"], "cache": cache or res.get("cache"), "selection": sel}


def compared_runs(args):
    """The runs named by ``comparison_options`` -> {"R": [``read_run``, ...], "M": [...]}."""
    out = {}
    for model in ("R", "M"):
        files, caches = getattr(args, model.lower()), getattr(args, f"{model.lower()}_cache")
        if caches and len(caches) != len(files):
            sys.exit(f"--{model.lower()}-cache needs one folder per result file")
        if len(files) < args.min_runs:
            sys.exit(
                f"{len(files)} runs of {model}: the protocol compares the models once every run exists "
                f"(--min-runs {args.min_runs})"
            )
        out[model] = [read_run(f, c) for f, c in zip(files, caches or [None] * len(files), strict=True)]
    return out


# ------------------------------------------------------------------ one run, with an optional reference
def evaluation_options(ap):
    """A run to evaluate, the run to pair it with, and how the epoch and threshold of each are chosen."""
    for side, prefix in (("run", ""), ("reference", "reference-")):
        ap.add_argument(f"--{side}", required=side == "run", metavar="FOLDER", help=f"the {side}'s training folder")
        ap.add_argument(f"--{prefix}cache", metavar="FOLDER", help=f"detection cache (default <{side}>/eval)")
        ap.add_argument(f"--{prefix}selection", metavar="FILE", help="a result file whose epoch and threshold to reuse")
        ap.add_argument(f"--{prefix}epoch", type=int, help="with the threshold: skip the selection on the tune splits")
        ap.add_argument(f"--{prefix}threshold", type=float)
    ap.add_argument("--no-detection", action="store_true", help="skip the detection cells (the longest part)")
    ap.add_argument("--out", required=True)
    inference_options(ap)


def given_selection(args, prefix=""):
    """The selection the command line gives, or None: it is then made on the tune splits."""
    path, epoch, threshold = (getattr(args, prefix + k) for k in ("selection", "epoch", "threshold"))
    if path:
        sel = read_json(path)["selection"]
        return {"epoch": sel["epoch"], "threshold": sel["threshold"], "tune": sel.get("tune"), "from": path}
    if (epoch is None) != (threshold is None):
        sys.exit("an epoch and a threshold can only be given together")
    return None if epoch is None else {"epoch": epoch, "threshold": threshold}
