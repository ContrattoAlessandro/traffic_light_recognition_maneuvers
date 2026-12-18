"""Why do R and M let a maneuver go on red? The cause of every False-Go of the publication cells (exploratory).

Same runs, selections, detections and decoders as ``scripts/compare_runs.py``, on its primary cells: A val and B val
camera only, and DTLD test against the route labels on the common frames. For every False-Go (label red, prediction
not red) the frame's labelled red lights that count for the ego vehicle are matched to the model's detections above
its threshold (center criterion, ``dtsu.stats.match``), and the first condition that holds is the cause:
- no_red_label_box: no such labelled light in the frame (the label comes from a light without a box);
- not_found: no detection on any of them;
- decoder_chose_another: one was detected, kept for the ego vehicle and read as red, but the rule gave the maneuver
  to another light or to none (for R this includes a wrong pictogram);
- wrong_color: one was detected and kept for the ego vehicle, none of them as red;
- called_not_relevant: the detected ones were all judged not for the ego vehicle (R: junction <= 0.5; M: irrelevant).
The causes are per frame, shared by the frame's False-Go maneuvers: M's classes and R's pictograms do not name the
maneuver in the same way, so a per-maneuver cause would not be comparable.
Every cause is also split into active (green or yellow predicted) and missed (none predicted) False-Go.
For R on DTLD, ``not_red_from_labels`` counts the False-Go where R's junction rule gives no red even from the labelled
lights: there the rule and the route labels disagree, and no detector could avoid the error.

The main reading is the published pair (the first run of each model); the other runs show the variation over seeds.
``examples`` holds one frame per cell and cause, drawn at random (seed 0) from the published run of R, for
``scripts/make_examples.py --false-go``.
The False-Go totals are checked against results/seeds/R_vs_M.json, run by run.

Example:
  python scripts/false_go_causes.py --r results/R.json results/seeds/R_seed1.json results/seeds/R_seed2.json \
      --m results/M.json results/seeds/M_seed1.json results/seeds/M_seed2.json \
      --r-cache runs/exp10_eval/R runs/R_seed1/eval runs/R_seed2/eval
"""
import argparse
import collections
import json
import os
import random
import sys

import torch
from PIL import Image
from torchvision.ops import box_convert, nms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from compare_runs import runs_of  # noqa: E402

from dtsu import DIRECTIONS, evaluation  # noqa: E402
from dtsu import moves_evaluation as me  # noqa: E402
from dtsu.evaluation import junction_lights, kept  # noqa: E402
from dtsu.jsonio import read_json  # noqa: E402
from dtsu.model import NMS_IOU  # noqa: E402
from dtsu.moves import frame_colors, parse_class  # noqa: E402
from dtsu.rules import LAMP_COLORS, junction_rule, us_rule  # noqa: E402
from dtsu.stats import match  # noqa: E402

CAUSES = ("not_found", "called_not_relevant", "wrong_color", "decoder_chose_another", "no_red_label_box")
CELLS = {"A_val": "A_val_camera_only", "B_val": "B_val_camera_only", "DTLD_route": "DTLD_route_test_common"}


def cause(gt_boxes, boxes, scores, ego, red):
    """gt_boxes: the frame's labelled red lights for the ego vehicle among all labelled lights, as
    [(xyxy, is an ego red light)]. boxes, scores, ego, red: the model's detections, the last two per detection."""
    if not any(r for _, r in gt_boxes):
        return "no_red_label_box"
    gt = torch.tensor([b for b, _ in gt_boxes], dtype=torch.float32)
    m = match(boxes, scores, gt, torch.zeros(len(gt), dtype=torch.bool), "center").tolist()
    hits = [p for p, g in enumerate(m) if g >= 0 and gt_boxes[g][1]]
    if not hits:
        return "not_found"
    if any(ego[p] and red[p] for p in hits):
        return "decoder_chose_another"
    return "wrong_color" if any(ego[p] for p in hits) else "called_not_relevant"


def r_detections(d, thr):
    d = kept(d, thr)
    return d["box"], d["score"], (d["junction"] > 0.5).tolist(), [LAMP_COLORS[int(c)] == "red" for c in d["color"]]


def m_detections(det, names, thr):
    """M's detections above the threshold after NMS, as ``dtsu.moves.frame_colors`` keeps them."""
    cls, score, boxes = (x[det[1] > thr] for x in det)
    if len(score):
        k = nms(box_convert(boxes, "cxcywh", "xyxy"), score, NMS_IOU)
        cls, score, boxes = cls[k], score[k], boxes[k]
    parsed = [parse_class(names[c]) for c in cls.tolist()]
    return boxes, score, [m is not None for m, _ in parsed], [c == "red" for _, c in parsed]


def count(recs, preds, dets, sizes, directions=DIRECTIONS, from_labels=None):
    """recs: labels (color, boxes with "relevant" or "junction"); preds: per frame {maneuver: color}; dets: per frame
    (normalized cxcywh boxes, scores, ego, red); sizes: per frame (width, height); from_labels: per frame, the
    {maneuver: color} the model's rule gives from the labelled lights."""
    n, unavoidable = 0, 0
    by_cause, by_color, by_maneuver = collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter()
    frames = collections.defaultdict(list)
    for i, (r, p, (boxes, scores, ego, red), (w, h)) in enumerate(zip(recs, preds, dets, sizes)):
        reds = [d for d in directions if r["color"][d] == "red"]
        n += len(reds)
        wrong = [d for d in reds if p[d] != "red"]
        if not wrong:
            continue
        gt = [(b["box"], bool(b.get("relevant", b.get("junction"))) and b["color"] == "red") for b in r["boxes"]]
        xyxy = box_convert(boxes, "cxcywh", "xyxy") * torch.tensor([w, h, w, h], dtype=torch.float32)
        c = cause(gt, xyxy, scores, ego, red)
        frames[c].append(i)
        for d in wrong:
            by_cause[c]["active" if p[d] in ("green", "yellow") else "missed"] += 1
            by_color[p[d]] += 1
            by_maneuver[d] += 1
            unavoidable += from_labels is not None and from_labels[i][d] != "red"
    total = sum(by_color.values())
    extra = {} if from_labels is None else {"not_red_from_labels": unavoidable}
    return {"red_maneuvers": n, "false_go": total, **extra, "false_go_rate": total / n,
            "active": by_color["green"] + by_color["yellow"], "missed": by_color["none"],
            "predicted": dict(by_color), "by_maneuver": dict(by_maneuver),
            "causes": {c: {"count": sum(by_cause[c].values()), "share": sum(by_cause[c].values()) / total,
                           "active": by_cause[c]["active"], "missed": by_cause[c]["missed"]} for c in CAUSES},
            "frames": dict(frames)}


def pick_examples(run, cells, seed=0):
    """{cell: {cause: image file name}}: one random False-Go frame per cause."""
    rng = random.Random(seed)
    return {cell: {c: os.path.basename(cells[cell][0][rng.choice(run[cell]["frames"][c])]["image"])
                   for c in CAUSES if run[cell]["frames"].get(c)} for cell in cells}


def image_sizes(recs):
    out = []
    for r in recs:
        with Image.open(r["image"]) as im:
            out.append(im.size)
    return out


def load_cells():
    """{cell: (records, image sizes)}, plus what the DTLD detections need: the junction records, whose caches R's runs
    hold, every route record, and the indices of the common frames."""
    ol = {n: evaluation.openlane_set(n)[0] for n in ("A_val", "B_val")}
    route_all, junction = me.dtld_sets()[1], evaluation.dtld_set("test")
    idx = me.common_dtld_frames(route_all, junction)
    cells = {**ol, "DTLD_route": [route_all[i] for i in idx]}
    return {n: (r, image_sizes(r)) for n, r in cells.items()}, route_all, junction, idx


def r_run(run, sel, cells, junction, idx):
    e, t = sel["epoch"], sel["threshold"]
    out = {}
    for name, (recs, sizes) in cells.items():
        from_labels = None
        if name == "DTLD_route":
            from_labels = [junction[i]["color"] for i in idx]
            all_dets = run.frames(e, "dtld_test", junction)
            dets = [all_dets[i] for i in idx]
            preds = [junction_rule(junction_lights(kept(d, t))) for d in dets]
        else:
            dets = run.frames(e, name, recs)
            preds = [us_rule(junction_lights(kept(d, t)), r["traffic_side"]) for d, r in zip(dets, recs)]
        out[name] = count(recs, preds, [r_detections(d, t) for d in dets], sizes, from_labels=from_labels)
    return out


def m_run(run, sel, cells, route_all, idx):
    e, t = sel["epoch"], sel["threshold"]
    out = {}
    for name, (recs, sizes) in cells.items():
        if name == "DTLD_route":
            all_dets = run.frames(e, "DTLD_route_test_all", route_all)
            dets = [all_dets[i] for i in idx]
            preds = [frame_colors(d, run.names, t, "right", "signal") for d in dets]
        else:
            dets = run.frames(e, name, recs)
            preds = me.colors_of(run, e, name, recs, t)
        out[name] = count(recs, preds, [m_detections(d, run.names, t) for d in dets], sizes)
    return out


def check_totals(out, published):
    """Every run's False-Go rate is the one of the protocol's comparison."""
    for model, side in (("R", "a_runs"), ("M", "b_runs")):
        for cell, key in CELLS.items():
            for i, run in enumerate(out[model]):
                want = published["cells"][key][side]["false_go"]["runs"][i]
                assert abs(run[cell]["false_go_rate"] - want) < 1e-9, (model, i, cell, run[cell]["false_go_rate"], want)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--r", nargs="+", required=True, help="result files of the runs of R, the published one first")
    ap.add_argument("--m", nargs="+", required=True, help="result files of the runs of M, the published one first")
    ap.add_argument("--r-cache", nargs="+", help="detection caches of the R runs (default: the result file's, else <run>/eval)")
    ap.add_argument("--m-cache", nargs="+", help="detection caches of the M runs")
    ap.add_argument("--published", default="results/seeds/R_vs_M.json", help="comparison whose False-Go the totals must equal")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda", help="device of the inference, if a cache is missing")
    ap.add_argument("--out", default="results/false_go_causes.json")
    args = ap.parse_args()
    runs = {"R": runs_of(args.r, args.r_cache, "r"), "M": runs_of(args.m, args.m_cache, "m")}
    cells, route_all, junction, idx = load_cells()
    out = {"cells": CELLS, "frames": {n: len(r) for n, (r, _) in cells.items()}, "runs": runs,
           "R": [r_run(evaluation.Run(f"R{i}", r["run"], r["cache"], args.workers, args.device), r["selection"], cells, junction, idx)
                 for i, r in enumerate(runs["R"])],
           "M": [m_run(me.MovesRun(f"M{i}", r["run"], r["cache"], args.workers, args.device), r["selection"], cells, route_all, idx)
                 for i, r in enumerate(runs["M"])]}
    check_totals(out, read_json(args.published))
    out["examples"] = pick_examples(out["R"][0], cells)
    for run in out["R"] + out["M"]:
        for c in run.values():
            del c["frames"]
    for cell in CELLS:
        for model in ("R", "M"):
            for i, run in enumerate(out[model]):
                c = run[cell]
                print(f"{cell} {model}{i}: {c['false_go']:4d} / {c['red_maneuvers']} (active {c['active']}, missed {c['missed']})  "
                      + "  ".join(f"{k} {v['share']:.0%}" for k, v in c["causes"].items()))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
