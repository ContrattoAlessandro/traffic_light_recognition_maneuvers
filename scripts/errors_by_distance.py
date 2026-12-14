"""Where do R's maneuver errors happen: near the junction or far from it? (issue #10, exploratory)

R at its selection (epoch 2, threshold 0.35), from its cached detections, decoded as in ``dtsu.evaluation``
(A val and B val camera only, US rule; DTLD test, junction rule). Every frame is binned:
- OpenLane-V2 A / B val: by the distance in metres to the stop line of the junction ahead, from the frame's lane
  topology (the start of the nearest connector of an ego-direction lane, ``dtsu.labels``); frames already in the
  junction form their own bin;
- every set: by the height in pixels of the largest labelled junction light of the frame (a distance proxy).
Per bin: maneuver cells, False-Go (label red, prediction not red), the part of it where R predicts green or yellow
("active": a missed light gives "none", which the benchmark counts as go but the Autoware node publishes as UNKNOWN,
i.e. stop), False-Stop, and the share of all False-Go cells the bin holds. Wilson 95% intervals over cells
(descriptive: cells of one frame and of one drive are correlated).

    python scripts/errors_by_distance.py
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dtsu import DIRECTIONS, evaluation, sources  # noqa: E402
from dtsu.evaluation import junction_lights, kept  # noqa: E402
from dtsu.experiments import EXPERIMENTS  # noqa: E402
from dtsu.labels import AHEAD_X, ALIGNED_DEG, _heading, _wrap, lane_movements  # noqa: E402
from dtsu.rules import junction_rule, us_rule  # noqa: E402
from dtsu.topology import info_path  # noqa: E402

METRE_BINS = ((0, 15), (15, 30), (30, 50), (50, 80), (80, 1e9))
PX_BINS = ((0, 15), (15, 20), (20, 30), (30, 50), (50, 1e9))


def wilson(k, n, z=1.96):
    """Wilson score 95% interval of k out of n (None when n = 0)."""
    if n == 0:
        return None
    p, den = k / n, 1 + z * z / n
    c, hw = (p + z * z / (2 * n)) / den, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(max(0.0, c - hw)), float(min(1.0, c + hw))]


def stop_distance(path):
    """Metres from the ego origin to the nearest junction ahead (start of the first connector of a lane heading the
    ego's way), or None when no junction is ahead (the ego is in it)."""
    ann = json.load(open(path))["annotation"]
    lanes = [{"pts": np.asarray(l["points"], dtype=np.float64), "connector": bool(l.get("is_intersection_or_connector", False))}
             for l in ann["lane_centerline"]]
    n = len(lanes)
    lclc = np.asarray(ann["topology_lclc"], dtype=np.int64).reshape(n, n) if n else np.zeros((0, 0), int)
    stops = []
    for i, l in enumerate(lanes):
        if abs(_wrap(_heading(l["pts"], at_end=not l["connector"]))) < ALIGNED_DEG and l["pts"][-1, 0] > AHEAD_X:
            moves, stop = lane_movements(i, lanes, lclc)
            if moves and stop is not None:
                stops.append(stop)
    return max(0.0, min(stops)) if stops else None


def cells(pred, gt):
    """Per maneuver of one frame: (label stop, predicted go, predicted green or yellow, label go, predicted stop)."""
    out = []
    for d in DIRECTIONS:
        g, p = gt[d], pred[d]
        out.append((g == "red", p != "red", p in ("green", "yellow"), g != "red", p == "red"))
    return out


def summarise(rows, bins, key):
    """rows: (bin value or None, cells of a frame). -> per bin rates and shares."""
    total_fg = sum(s and g for _, cs in rows for s, g, _, _, _ in cs)
    out = {}
    labels = [(f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}", lo, hi) for lo, hi in bins] + [("in_junction", None, None)]
    for name, lo, hi in labels:
        sel = [cs for v, cs in rows if (v is None if lo is None else v is not None and lo <= v < hi)]
        if not sel:
            continue
        flat = [c for cs in sel for c in cs]
        n_stop = sum(c[0] for c in flat)
        fg = sum(c[0] and c[1] for c in flat)
        afg = sum(c[0] and c[2] for c in flat)
        n_go = sum(c[3] for c in flat)
        fs = sum(c[3] and c[4] for c in flat)
        out[name] = {"frames": len(sel), "stop_cells": n_stop, "false_go": fg / n_stop if n_stop else None,
                     "false_go_ci95": wilson(fg, n_stop), "active_false_go": afg / n_stop if n_stop else None,
                     "active_false_go_ci95": wilson(afg, n_stop), "false_stop": fs / n_go if n_go else None,
                     "false_stop_ci95": wilson(fs, n_go), "share_of_false_go": fg / total_fg if total_fg else None,
                     "share_of_active_false_go": afg}
    total_afg = sum(v["share_of_active_false_go"] for v in out.values())
    for v in out.values():
        v["share_of_active_false_go"] = v["share_of_active_false_go"] / total_afg if total_afg else None
    return {"by": key, "false_go_cells": total_fg, "active_false_go_cells": total_afg, "bins": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default="runs/exp10_eval/R")
    ap.add_argument("--out", default="results/errors_by_distance.json")
    args = ap.parse_args()
    epoch, thr = EXPERIMENTS["R"].selection
    out = {"model": "R", "epoch": epoch, "threshold": thr, "sets": {}}

    for name in ("A_val", "B_val"):
        raw = sources.load_records(*sources.openlane_sets()[name])
        dets = torch.load(os.path.join(args.cache, f"e{epoch}_{name}.pt"), weights_only=False)
        assert len(raw) == len(dets)
        by_m, by_px = [], []
        for r, d in zip(raw, dets):
            pred = us_rule(junction_lights(kept(d, thr)), r["traffic_side"])
            cs = cells(pred, r["color"])
            by_m.append((stop_distance(info_path(r)), cs))
            hs = [b["box"][3] - b["box"][1] for b in r["boxes"] if b["relevant"]]
            by_px.append((max(hs) if hs else 0.0, cs))
        out["sets"][name] = {"by_metres": summarise(by_m, METRE_BINS, "metres to the stop line"),
                             "by_pixels": summarise(by_px, PX_BINS, "height of the largest junction light (px)")}

    dt = evaluation.dtld_set("test")
    dets = torch.load(os.path.join(args.cache, f"e{epoch}_dtld_test.pt"), weights_only=False)
    by_px = []
    for r, d in zip(dt, dets):
        if r["excluded"] is not None:
            continue
        cs = cells(junction_rule(junction_lights(kept(d, thr))), r["color"])
        by_px.append((max(b["box"][3] - b["box"][1] for b in r["boxes"] if b["junction"]), cs))
    out["sets"]["DTLD_test"] = {"by_pixels": summarise(by_px, PX_BINS, "height of the largest junction light (px)")}

    for s, v in out["sets"].items():
        for k, t in v.items():
            print(f"{s} {t['by']}: {t['false_go_cells']} False-Go cells ({t['active_false_go_cells']} active)")
            for b, x in t["bins"].items():
                print(f"  {b:>12s} frames {x['frames']:5d} FG {x['false_go']:.3f} active {x['active_false_go']:.3f} "
                      f"FS {x['false_stop'] if x['false_stop'] is not None else float('nan'):.3f} "
                      f"share FG {x['share_of_false_go']:.2f} active {x['share_of_active_false_go'] or 0:.2f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
