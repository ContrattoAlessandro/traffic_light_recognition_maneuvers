"""Compare two fingerprints of colab/probe.py (the reference machine and another one): PASS when both train the same run.

Required equal: the packages and their versions (except the installer and the CUDA runtime wheels that only Linux installs), the rfdetr
sources, the settings in args.json (except paths), the model structure, every parameter group (except, for a fresh R,
the attribute heads, which differ on every launch even on one machine), the training pipeline on the 16 fixed images,
and the training set's length. The losses must agree within the arithmetic of a different GPU: per component, within
3 x the reference machine's own bf16-vs-float32 difference, or 0.5 %. The attribute losses of a fresh R are not compared
(their heads are new random draws). A different CUDA build of the same torch version, or a different Python patch
release, is reported but does not fail the check.

    python colab/compare.py <reference.json> <other.json>
"""
import json
import sys

LINUX_ONLY = ("nvidia-", "triton", "cuda-")
INSTALLERS = ("pip", "uv")  # the installer itself, not used by training
PATH_ARGS = ("dataset_dir", "out_dir", "resume")
ATTR_LOSSES = ("loss_picto", "loss_color", "loss_junction")


def main(ref_path, new_path):
    ref, new = (json.load(open(p, encoding="utf-8")) for p in (ref_path, new_path))
    fail, warn = [], []
    er, en = ref["environment"], new["environment"]
    fresh_r = ref["args_json"].get("factorized", False) and "--resume" not in ref["train_args"]

    if er["python"] != en["python"]:
        (fail if er["python"].rsplit(".", 1)[0] != en["python"].rsplit(".", 1)[0] else warn).append(
            f"python {er['python']} vs {en['python']}")
    if er["torch"] != en["torch"]:
        (fail if er["torch"].split("+")[0] != en["torch"].split("+")[0] else warn).append(f"torch {er['torch']} vs {en['torch']}")
    pr = {k: v for k, v in er["packages"].items() if not k.startswith(LINUX_ONLY) and k not in ("torch", "torchvision", *INSTALLERS)}
    pn = {k: v for k, v in en["packages"].items() if not k.startswith(LINUX_ONLY) and k not in ("torch", "torchvision", *INSTALLERS)}
    for k in sorted(set(pr) | set(pn)):
        if pr.get(k) != pn.get(k):
            fail.append(f"package {k}: {pr.get(k)} vs {pn.get(k)}")
    if er["packages"].get("torchvision", "").split("+")[0] != en["packages"].get("torchvision", "").split("+")[0]:
        fail.append("torchvision version")
    if er["rfdetr_sources"] != en["rfdetr_sources"]:
        fail.append("rfdetr sources differ")

    if ref["script"] != new["script"]:
        fail.append(f"script {ref['script']} vs {new['script']}")
    ar = {k: v for k, v in ref["args_json"].items() if k not in PATH_ARGS}
    an = {k: v for k, v in new["args_json"].items() if k not in PATH_ARGS}
    for k in sorted(set(ar) | set(an)):
        if ar.get(k) != an.get(k):
            fail.append(f"args.json {k}: {ar.get(k)} vs {an.get(k)}")
    if (ref["start_epoch"], ref["start_step"]) != (new["start_epoch"], new["start_step"]):
        fail.append(f"start {ref['start_epoch']}/{ref['start_step']} vs {new['start_epoch']}/{new['start_step']}")
    if ref["structure"] != new["structure"]:
        fail.append("model structure differs")
    random_groups = ("class_embed.attrs",) if fresh_r else ()
    for g in sorted(set(ref["parameters"]) | set(new["parameters"])):
        if g not in random_groups and ref["parameters"].get(g) != new["parameters"].get(g):
            fail.append(f"parameters {g} differ")
    if ref["pipeline"]["len"] != new["pipeline"]["len"]:
        fail.append(f"training set length {ref['pipeline']['len']} vs {new['pipeline']['len']}")
    bad = [a["index"] for a, b in zip(ref["pipeline"]["images"], new["pipeline"]["images"]) if a != b]
    if bad:
        fail.append(f"pipeline differs on images {bad}")

    worst = 0.0
    rows = []
    for i, (lr, ln) in enumerate(zip(ref["losses"], new["losses"])):
        for k, v in lr["train"].items():
            if fresh_r and k.startswith(ATTR_LOSSES) or k == "total" and fresh_r:
                continue
            tol = max(3 * abs(v - lr["fp32"][k]), 0.005 * abs(v))
            d = abs(ln["train"][k] - v)
            worst = max(worst, d / tol if tol else 0.0)
            if d > tol:
                fail.append(f"loss batch {i} {k}: {v:.5f} vs {ln['train'][k]:.5f} (tolerance {tol:.5f})")
        rows.append(f"  batch {i}: total {lr['train']['total']:.4f} vs {ln['train']['total']:.4f}")

    print(f"{ref_path} ({er['gpu']}) vs {new_path} ({en['gpu']})")
    print("\n".join(rows))
    print(f"largest loss difference: {worst:.2f} x its tolerance" + (" (attribute losses of a fresh R not compared)" if fresh_r else ""))
    for w in warn:
        print("WARN", w)
    for f in fail:
        print("FAIL", f)
    print("PASS" if not fail else "FAIL")
    return not fail


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:3]) else 1)
