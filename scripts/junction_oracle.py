"""Junction oracle: how much of R's maneuver error does its junction prediction explain?

On R's cached detections at its selection (epoch 2, threshold 0.35), the predicted junction flag of every detection
matching a labelled light is replaced by the label (``dtsu.junction``, four modes), then the maneuvers are decoded and
scored as in ``dtsu.evaluation``: A val and B val (US rule, camera only and with the lane-topology prior) and DTLD test
(junction rule). Each mode is paired with R on the same frames (segment-cluster bootstrap, ``dtsu.stats``).

The oracle uses the same labels the metrics are computed from, so it bounds what a better junction head could give
against those labels; whether the labels are right is the question of the audit (``scripts/make_junction_pool.py``).

    python scripts/junction_oracle.py                      # R, from runs/exp10_eval/R
    python scripts/junction_oracle.py --out results/junction_oracle.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dtsu import evaluation, sources  # noqa: E402
from dtsu.evaluation import frame_stats, junction_lights, kept, to_arrays  # noqa: E402
from dtsu.experiments import EXPERIMENTS  # noqa: E402
from dtsu.junction import ORACLE_MODES, junction_confusion, oracle_frame  # noqa: E402
from dtsu.rules import apply_topology, junction_rule, us_rule  # noqa: E402
from dtsu.stats import paired_frames  # noqa: E402


def load(cache, epoch, tag, n):
    x = torch.load(os.path.join(cache, f"e{epoch}_{tag}.pt"), weights_only=False)
    assert len(x) == n, f"{tag}: cache has {len(x)} frames, the set {n}"
    return x


def decode(frames, mode):
    """frames: (d, gt boxes, gt junction, size, rule) per frame -> per-frame colors and the junction confusion."""
    colors, conf = [], {"JJ": 0, "JN": 0, "NJ": 0, "NN": 0}
    for d, gb, gj, size, rule in frames:
        if mode is not None:
            d, m = oracle_frame(d, gb, gj, size, mode)
        else:
            _, m = oracle_frame(d, gb, gj, size, "matched")  # only for the confusion of R itself
        for k, v in junction_confusion(d, m, gj).items():
            conf[k] += v
        colors.append(rule(junction_lights(d)))
    return colors, conf


def cells(sets, dtld_test, cache, epoch, thr):
    """name -> (frames for ``decode``, post-processing of the colors, ground-truth arrays, segments)."""
    out = {}
    for name in ("A_val", "B_val"):
        recs, masks, gt = sets[name]
        dets = load(cache, epoch, name, len(recs))
        size = evaluation._image_size(recs[0]["image"])
        frames = [(kept(d, thr), [b["box"] for b in r["boxes"]], [bool(b["relevant"]) for b in r["boxes"]], size,
                   lambda lights, side=r["traffic_side"]: us_rule(lights, side)) for d, r in zip(dets, recs)]
        seg = np.array([r["segment_id"] for r in recs])
        out[name + "_camera_only"] = (frames, None, gt, seg)
        out[name] = (frames, masks, gt, seg)
    dets = load(cache, epoch, "dtld_test", len(dtld_test))
    idx = [i for i, r in enumerate(dtld_test) if r["excluded"] is None]
    frames = [(kept(dets[i], thr), [b["box"] for b in dtld_test[i]["boxes"]], [bool(b["junction"]) for b in dtld_test[i]["boxes"]],
               sources.DTLD_SIZE, junction_rule) for i in idx]
    out["DTLD_test"] = (frames, None, to_arrays([dtld_test[i]["color"] for i in idx]), np.array([dtld_test[i]["segment_id"] for i in idx]))
    return out


def score(frames, masks, gt, mode):
    colors, conf = decode(frames, mode)
    if masks is not None:
        colors = [apply_topology(c, m) for c, m in zip(colors, masks)]
    return frame_stats(*to_arrays(colors), *gt), conf


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="R", help="a model of dtsu.experiments (its published run and selection)")
    ap.add_argument("--cache", default=None, help="detection cache (default runs/exp10_eval/<model> for R)")
    ap.add_argument("--out", default="results/junction_oracle.json")
    args = ap.parse_args()
    exp = EXPERIMENTS[args.model]
    epoch, thr = exp.selection
    cache = args.cache or os.path.join("runs", "exp10_eval", args.model)

    sets, _, dtld_test = evaluation.evaluation_sets()
    out = {"model": args.model, "run": exp.run, "cache": cache, "epoch": epoch, "threshold": thr, "cells": {}}
    for name, (frames, masks, gt, seg) in cells(sets, dtld_test, cache, epoch, thr).items():
        base, conf = score(frames, masks, gt, None)
        cell = {"frames": len(frames), "R": {**base[3], "junction_confusion": conf}}
        for mode in ORACLE_MODES:
            st, _ = score(frames, masks, gt, mode)
            cell[mode] = {**st[3], "vs_R": paired_frames(st[:3], base[:3], seg)}
        out["cells"][name] = cell
        print(f"{name}: R TSS {base[3]['tss']:.4f} FG {base[3]['false_go']:.4f} | " + " | ".join(
            f"{m} {cell[m]['tss']:.4f} / {cell[m]['false_go']:.4f}" for m in ORACLE_MODES) + f" | confusion {conf}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
