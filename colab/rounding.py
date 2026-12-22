"""What rounding alone does to the probe's losses on the reference machine (colab/reference/rounding.json).

For each of the three trainings (R from scratch, M from scratch, R seed 1 resumed), colab/probe.py runs once unchanged,
which must reproduce the reference fingerprint, and 8 times with every parameter multiplied by 1 + 2e-7 * N(0, 1), about
the rounding of float32. The largest loss difference of each perturbed run, in the units of colab/compare.py, is what a
machine with another arithmetic may show; colab/compare.py requires a Colab session to stay within the largest of the 8.

    python colab/rounding.py --code-r <R's code at 963205d> --code-m <M's code at pre-cleanup> --work <tmp>
"""

import argparse
import json
import os
import subprocess
import sys

from compare import fresh_factorized, loss_differences
from package import read_json

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE = os.path.join(REPO, "colab", "reference")
EPS, DRAWS = 2e-7, 8


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--code-r", "--code-m", "--work"):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    scripts = {
        "R": os.path.join(args.code_r, "scripts", "train.py"),
        "M": os.path.join(args.code_m, "tools", "train_rfdetr.py"),
    }
    out = {}
    for name in ("R", "M", "R1resume"):
        ref = read_json(os.path.join(REFERENCE, f"{name}.json"))
        train_args = list(ref["train_args"])
        train_args[train_args.index("--out-dir") + 1] = os.path.join(args.work, f"run_{name}")
        worst = []
        for seed in range(DRAWS + 1):  # 0: unchanged
            path = os.path.join(args.work, f"{name}_{seed}.json")
            if not os.path.exists(path):
                command = [sys.executable, "-W", "ignore", os.path.join(REPO, "colab", "probe.py")]
                command += ["--script", scripts[name[0]], "--out", path]
                command += ["--perturb", str(EPS if seed else 0), "--perturb-seed", str(seed), "--", *train_args]
                with open(path[:-5] + ".log", "w", encoding="utf-8") as log:
                    subprocess.run(command, cwd=REPO, stdout=log, stderr=log, check=True)
            new = read_json(path)
            largest = max(d[4] for d in loss_differences(ref, new))
            if seed:
                worst.append(round(largest, 4))
            else:
                fresh = ("class_embed.attrs",) if fresh_factorized(ref) else ()
                same = all(new["parameters"][g] == h for g, h in ref["parameters"].items() if g not in fresh)
                if not same or new["pipeline"] != ref["pipeline"] or largest > 0:
                    sys.exit(
                        f"{name}: the unchanged probe does not reproduce the reference (loss difference {largest})"
                    )
                position = new["position_embedding"]
            print(f"{name} draw {seed}: largest loss difference {largest:.2f} x its tolerance", flush=True)
        out[name] = {"perturbation": EPS, "largest_loss_differences": worst, "position_embedding": position}
    with open(os.path.join(REFERENCE, "rounding.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
