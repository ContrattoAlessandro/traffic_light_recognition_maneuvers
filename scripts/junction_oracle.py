"""Junction oracle: how much of R's maneuver error does its junction prediction explain?

On R's cached detections at its selection (epoch 2, threshold 0.35), the predicted junction flag of every detection
matching a labelled light is replaced by the label (``dtsu.junction``, four modes), then the maneuvers are decoded and
scored as in ``dtsu.evaluation``: A val and B val (US rule, camera only and with the lane-topology prior) and DTLD test
(junction rule). Each mode is paired with R on the same frames (segment-cluster bootstrap, ``dtsu.stats``).

The oracle uses the same labels the metrics are computed from, so it bounds what a better junction head could give
against those labels; whether the labels are right is the question of the audit (``scripts/make_junction_pool.py``).

    python scripts/junction_oracle.py
"""

import argparse
from collections import Counter

import numpy as np

from dtsu import sources
from dtsu.cli import PUBLISHED, inference_options, read_run
from dtsu.evaluation import (
    dtld_set,
    frame_stats,
    junction_lights,
    kept,
    openlane_set,
    settled_frames,
    to_arrays,
    with_topology,
)
from dtsu.jsonio import write_json
from dtsu.junction import ORACLE_MODES, junction_confusion, oracle_frame
from dtsu.moves_evaluation import open_run
from dtsu.rules import junction_rule, us_rule
from dtsu.stats import paired_frames


def decode(frames, mode):
    """frames: (d, gt boxes, gt junction, size, rule) per frame -> per-frame colors and the junction confusion.
    mode None: R itself."""
    colors, confusion = [], Counter(JJ=0, JN=0, NJ=0, NN=0)
    for d, boxes, junction, size, rule in frames:
        fixed, m = oracle_frame(d, boxes, junction, size, mode or "matched")
        used = d if mode is None else fixed
        confusion.update(junction_confusion(used, m, junction))
        colors.append(rule(junction_lights(used)))
    return colors, dict(confusion)


def oracle_cells(run, sel, sets, dtld_test):
    """name -> (frames for ``decode``, topology masks or None, ground-truth arrays, segments)."""
    epoch, thr = sel["epoch"], sel["threshold"]
    out = {}
    for name in ("A_val", "B_val"):
        recs, masks, truth = sets[name]
        size = sources.image_size(recs[0]["image"])
        frames = [
            (
                kept(d, thr),
                [b["box"] for b in r["boxes"]],
                [bool(b["relevant"]) for b in r["boxes"]],
                size,
                lambda lights, side=r["traffic_side"]: us_rule(lights, side),
            )
            for d, r in zip(run.frames(epoch, name, recs), recs, strict=True)
        ]
        segments = np.array([r["segment_id"] for r in recs])
        out[name + "_camera_only"] = (frames, None, truth, segments)
        out[name] = (frames, masks, truth, segments)
    dets = run.frames(epoch, run.dtld_tag, dtld_test)
    idx, truth = settled_frames(dtld_test)
    frames = [
        (
            kept(dets[i], thr),
            [b["box"] for b in dtld_test[i]["boxes"]],
            [bool(b["junction"]) for b in dtld_test[i]["boxes"]],
            sources.DTLD_SIZE,
            junction_rule,
        )
        for i in idx
    ]
    out["DTLD_test"] = (frames, None, truth, np.array([dtld_test[i]["segment_id"] for i in idx]))
    return out


def score(frames, masks, truth, mode):
    colors, confusion = decode(frames, mode)
    return frame_stats(*to_arrays(colors if masks is None else with_topology(colors, masks)), *truth), confusion


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--result", default=PUBLISHED["R"][0], help="result file of a factorized run")
    ap.add_argument("--out", default="results/junction_oracle.json")
    inference_options(ap)
    args = ap.parse_args()
    r = read_run(args.result)

    sets = {n: openlane_set(n) for n in ("A_val", "B_val")}
    cells = oracle_cells(open_run("R", r, args.workers, args.device), r["selection"], sets, dtld_set("test"))
    out = {"model": "R", "run": r["run"], "cache": r["cache"], **r["selection"], "cells": {}}
    for name, (frames, masks, gt, seg) in cells.items():
        base, conf = score(frames, masks, gt, None)
        cell = {"frames": len(frames), "R": {**base[3], "junction_confusion": conf}}
        for mode in ORACLE_MODES:
            st, _ = score(frames, masks, gt, mode)
            cell[mode] = {**st[3], "vs_R": paired_frames(st[:3], base[:3], seg)}
        out["cells"][name] = cell
        print(
            f"{name}: R TSS {base[3]['tss']:.4f} FG {base[3]['false_go']:.4f} | "
            + " | ".join(f"{m} {cell[m]['tss']:.4f} / {cell[m]['false_go']:.4f}" for m in ORACLE_MODES)
            + f" | confusion {conf}",
            flush=True,
        )
    write_json(args.out, out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
