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
import math

from dtsu import DIRECTIONS
from dtsu.cli import PUBLISHED, inference_options, read_run
from dtsu.evaluation import dtld_set
from dtsu.jsonio import write_json
from dtsu.moves_evaluation import open_run
from dtsu.sources import load_records, openlane_sets
from dtsu.stats import wilson
from dtsu.topology import approach, info_path

METRE_BINS = ((0, 15), (15, 30), (30, 50), (50, 80), (80, 1e9))
PX_BINS = ((0, 15), (15, 20), (20, 30), (30, 50), (50, 1e9))


def stop_distance(path):
    """Metres from the ego origin to the nearest junction ahead (start of the first connector of a lane heading the
    ego's way), or None when no junction is ahead (the ego is in it)."""
    stop = approach(path)[1]
    return None if stop is None else max(0.0, stop)


def cells(pred, gt):
    """Per maneuver of one frame: (label stop, predicted go, predicted green or yellow, label go, predicted stop)."""
    return [
        (gt[d] == "red", pred[d] != "red", pred[d] in ("green", "yellow"), gt[d] != "red", pred[d] == "red")
        for d in DIRECTIONS
    ]


def ratio(k, n):
    return k / n if n else None


def summarise(rows, bins, key):
    """rows: (bin value or None, cells of a frame). -> per bin rates and shares."""
    total_fg = sum(stop and go for _, cs in rows for stop, go, *_ in cs)
    total_active = sum(stop and active for _, cs in rows for stop, _, active, *_ in cs)
    out = {}
    labels = [(f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}", lo, hi) for lo, hi in bins] + [
        ("in_junction", None, None)
    ]
    for name, lo, hi in labels:
        sel = [cs for v, cs in rows if (v is None if lo is None else v is not None and lo <= v < hi)]
        if not sel:
            continue
        flat = [c for cs in sel for c in cs]
        n_stop, n_go = sum(c[0] for c in flat), sum(c[3] for c in flat)
        fg, active, fs = (
            sum(c[0] and c[1] for c in flat),
            sum(c[0] and c[2] for c in flat),
            sum(c[3] and c[4] for c in flat),
        )
        out[name] = {
            "frames": len(sel),
            "stop_cells": n_stop,
            "false_go": ratio(fg, n_stop),
            "false_go_ci95": wilson(fg, n_stop),
            "active_false_go": ratio(active, n_stop),
            "active_false_go_ci95": wilson(active, n_stop),
            "false_stop": ratio(fs, n_go),
            "false_stop_ci95": wilson(fs, n_go),
            "share_of_false_go": ratio(fg, total_fg),
            "share_of_active_false_go": ratio(active, total_active),
        }
    return {"by": key, "false_go_cells": total_fg, "active_false_go_cells": total_active, "bins": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--result", default=PUBLISHED["R"][0], help="result file of the run")
    ap.add_argument("--out", default="results/errors_by_distance.json")
    inference_options(ap)
    args = ap.parse_args()
    r = read_run(args.result)
    run, sel = open_run("R", r, args.workers, args.device), r["selection"]
    out = {"model": "R", **sel, "sets": {}}

    for name in ("A_val", "B_val"):
        records = load_records(*openlane_sets()[name])
        by_m, by_px = [], []
        for r, pred in zip(records, run.openlane_colors(sel, name, records), strict=True):
            cs = cells(pred, r["color"])
            by_m.append((stop_distance(info_path(r)), cs))
            hs = [b["box"][3] - b["box"][1] for b in r["boxes"] if b["relevant"]]
            by_px.append((max(hs) if hs else 0.0, cs))
        out["sets"][name] = {
            "by_metres": summarise(by_m, METRE_BINS, "metres to the stop line"),
            "by_pixels": summarise(by_px, PX_BINS, "height of the largest junction light (px)"),
        }

    records = dtld_set("test")
    by_px = [
        (max(b["box"][3] - b["box"][1] for b in r["boxes"] if b["junction"]), cells(pred, r["color"]))
        for r, pred in zip(records, run.dtld_colors(sel, records), strict=True)
        if r["excluded"] is None
    ]
    out["sets"]["DTLD_test"] = {"by_pixels": summarise(by_px, PX_BINS, "height of the largest junction light (px)")}

    for s, v in out["sets"].items():
        for t in v.values():
            print(f"{s} {t['by']}: {t['false_go_cells']} False-Go cells ({t['active_false_go_cells']} active)")
            for b, x in t["bins"].items():
                print(
                    f"  {b:>12s} frames {x['frames']:5d} FG {x['false_go']:.3f} active {x['active_false_go']:.3f} "
                    f"FS {x['false_stop'] if x['false_stop'] is not None else math.nan:.3f} "
                    f"share FG {x['share_of_false_go']:.2f} active {x['share_of_active_false_go'] or 0:.2f}"
                )
    write_json(args.out, out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
