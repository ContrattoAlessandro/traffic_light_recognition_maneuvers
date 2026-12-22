"""Compare two fingerprints of colab/probe.py, the reference machine's and another one: PASS if both train the same run.

Required equal: the packages and their versions (except the installer and the CUDA runtime wheels that only Linux
installs), the rfdetr sources, the settings in args.json (except paths), the model structure, every parameter group
(except, for a fresh R, the attribute heads, which differ on every launch even on one machine), the training pipeline on
the 16 fixed images, and the training set's length. The backbone's position embedding, resized on the CPU at launch, may
differ by rounding only (relative difference at most 1e-6); every other tensor of its module must be equal.
The losses must agree within the arithmetic of a different GPU. Each component's difference is measured in units of 3 x
the reference machine's own bf16-vs-float32 difference (or 0.5 %, if larger), and the largest one may not exceed the
largest that rounding alone gives on the reference machine (its parameters perturbed by 2e-7 relative, 8 draws:
colab/rounding.py, reference/rounding.json). The attribute losses of a fresh R are not compared (their heads are new
random draws). A different CUDA build of the same torch version, or a different Python patch release, is reported but
does not fail the check.

    python colab/compare.py <reference.json> <other.json>
"""

import math
import os
import sys

from package import read_json

LINUX_ONLY = ("nvidia-", "triton", "cuda-")
INSTALLERS = ("pip", "uv")  # the installer itself, not used by training
PROJECT = "dtsu"  # this repository's package: its code is fixed by the commit of the archive, not by a version
PATH_ARGS = ("dataset_dir", "out_dir", "resume")
ATTR_LOSSES = ("loss_picto", "loss_color", "loss_junction")
POSITION_TOLERANCE = 1e-6


def fresh_factorized(record):
    return record["args_json"].get("factorized", False) and "--resume" not in record["train_args"]


def loss_differences(ref, new):
    """(batch, component, reference, other, difference in units of its tolerance) of every compared component."""
    fresh_r = fresh_factorized(ref)
    out = []
    for i, (lr, ln) in enumerate(zip(ref["losses"], new["losses"], strict=True)):
        for k, v in lr["train"].items():
            if fresh_r and (k.startswith(ATTR_LOSSES) or k == "total"):
                continue
            tol = max(3 * abs(v - lr["fp32"][k]), 0.005 * abs(v))
            d = abs(ln["train"][k] - v)
            out.append((i, k, v, ln["train"][k], d / tol if tol else (0.0 if d == 0 else math.inf)))
    return out


def position_difference(a, b):
    """Relative difference of two position embeddings, from their projections (colab/probe.py)."""
    sq = [(x - y) ** 2 for x, y in zip(a["projections"], b["projections"], strict=True)]
    return math.sqrt(sum(sq) / len(sq)) / a["norm"]


def compare_environment(ref, new, fail, warn):
    """The software of the two machines: what differs goes to ``fail``, or to ``warn`` if it cannot change a run."""

    def without_build(version):
        return version.split("+")[0]

    def python_minor(version):
        return version.rsplit(".", 1)[0]

    def packages(env):
        skipped = ("torch", "torchvision", *INSTALLERS, PROJECT)
        return {k: v for k, v in env["packages"].items() if not k.startswith(LINUX_ONLY) and k not in skipped}

    for name, same in (("python", python_minor), ("torch", without_build)):
        if ref[name] != new[name]:
            (warn if same(ref[name]) == same(new[name]) else fail).append(f"{name} {ref[name]} vs {new[name]}")
    if len({without_build(env["packages"].get("torchvision", "")) for env in (ref, new)}) > 1:
        fail.append("torchvision version")
    fail += differing("package", packages(ref), packages(new))
    if ref["rfdetr_sources"] != new["rfdetr_sources"]:
        fail.append("rfdetr sources differ")


def differing(what, a, b):
    return [f"{what} {k}: {a.get(k)} vs {b.get(k)}" for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)]


def main(ref_path, new_path):
    ref, new = read_json(ref_path), read_json(new_path)
    name = os.path.splitext(os.path.basename(ref_path))[0]
    rounding = read_json(os.path.join(os.path.dirname(os.path.abspath(ref_path)), "rounding.json"))[name]
    fail, warn, info = [], [], []
    fresh_r = fresh_factorized(ref)

    compare_environment(ref["environment"], new["environment"], fail, warn)
    if ref["script"] != new["script"]:
        fail.append(f"script {ref['script']} vs {new['script']}")
    fail += differing(
        "args.json", *({k: v for k, v in x["args_json"].items() if k not in PATH_ARGS} for x in (ref, new))
    )
    if (ref["start_epoch"], ref["start_step"]) != (new["start_epoch"], new["start_step"]):
        fail.append(f"start {ref['start_epoch']}/{ref['start_step']} vs {new['start_epoch']}/{new['start_step']}")
    if ref["structure"] != new["structure"]:
        fail.append("model structure differs")
    random_groups = ("class_embed.attrs",) if fresh_r else ()
    for g in sorted(set(ref["parameters"]) | set(new["parameters"])):
        if g in random_groups or ref["parameters"].get(g) == new["parameters"].get(g):
            continue
        pos_ref, pos_new = rounding["position_embedding"], new["position_embedding"]
        if g == pos_ref["group"] == pos_new["group"] and pos_ref["rest"] == pos_new["rest"]:
            d = position_difference(pos_ref, pos_new)
            info.append(f"parameters {g}: equal, except the position embedding (relative difference {d:.1e})")
            if d <= POSITION_TOLERANCE:
                continue
        fail.append(f"parameters {g} differ")
    if ref["pipeline"]["len"] != new["pipeline"]["len"]:
        fail.append(f"training set length {ref['pipeline']['len']} vs {new['pipeline']['len']}")
    bad = [a["index"] for a, b in zip(ref["pipeline"]["images"], new["pipeline"]["images"], strict=True) if a != b]
    if bad:
        fail.append(f"pipeline differs on images {bad}")

    diffs = loss_differences(ref, new)
    worst, limit = max(d[4] for d in diffs), max(rounding["largest_loss_differences"])
    if not worst <= limit:
        fail.append(
            f"losses: largest difference {worst:.2f} x its tolerance, more than rounding alone gives ({limit:.2f})"
        )

    print(f"{ref_path} ({ref['environment']['gpu']}) vs {new_path} ({new['environment']['gpu']})")
    for i, (lr, ln) in enumerate(zip(ref["losses"], new["losses"], strict=True)):
        print(f"  batch {i}: total {lr['train']['total']:.4f} vs {ln['train']['total']:.4f}")
    for line in info:
        print(line)
    over = sum(d[4] > 1 for d in diffs)
    print(
        f"largest loss difference: {worst:.2f} x its tolerance, {over} of {len(diffs)} components above 1 x; "
        f"rounding alone on the reference machine: {min(rounding['largest_loss_differences']):.2f}-{limit:.2f} x"
        + (" (attribute losses of a fresh R not compared)" if fresh_r else "")
    )
    for line in warn:
        print("WARN", line)
    for line in fail:
        print("FAIL", line)
    print("FAIL" if fail else "PASS")
    return not fail


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:3]) else 1)
