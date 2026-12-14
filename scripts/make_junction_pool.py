"""Blinded pool for the audit of the junction labels (protocol: docs/EXPERIMENT_LOG.md, "Junction oracle and label audit").

Strata (seed 0), each a simple random sample of labelled lights with at most one light per frame:
- DTLD test (all frames; "other" pictograms left out, they are never junction by definition):
  ``DTLD_J_route`` junction because DTLD marks the lamp relevant to the driven route;
  ``DTLD_J_size`` junction only through the size heuristic (>= 0.6 x the median route-lamp height);
  ``DTLD_N`` not junction, in a frame with route lamps; ``DTLD_N_noroute`` not junction, in a frame without any;
- OpenLane-V2 A val and B val (kept frames): ``A_J``, ``A_N``, ``B_J``, ``B_N`` (relevant or not, from the lane topology);
- ``R_unlabelled_J``: R's detections called junction (epoch 2, threshold 0.35) that match no labelled light, on the
  three sets (not a label: reported on its own);
- QC: 5% of the items again under new ids, for the annotator's self-agreement.

Writes to --out (under data/, git-ignored: the crops are dataset images):
- ``key.jsonl``     id, stratum, label (J / N), dataset, frame, box, R's junction call on it; never shown;
- ``population.json``  number of labelled lights in every stratum, for the stratum weights;
- ``crops/<id>_{f,c,t}.jpg``  the whole frame, a context crop and a close-up, the light outlined;
- ``annotator.html``  open it in a browser: keyboard labelling, autosave, export of the answers as JSON.
The annotator sees only the images, in shuffled order: never the label, the stratum or the dataset.

    DATASETS=../traffic-light-detection/datasets python scripts/make_junction_pool.py
"""
import argparse
import collections
import json
import os
import random
import statistics
import sys

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torchvision.ops import box_convert  # noqa: E402

from dtsu import evaluation, sources  # noqa: E402
from dtsu.evaluation import kept  # noqa: E402
from dtsu.jsonio import read_json  # noqa: E402
from dtsu.junction import oracle_frame  # noqa: E402
from dtsu.paths import DATASETS  # noqa: E402

QUOTA = {"DTLD_J_route": 35, "DTLD_J_size": 40, "DTLD_N": 35, "DTLD_N_noroute": 25,
         "A_J": 35, "A_N": 35, "B_J": 35, "B_N": 40, "R_unlabelled_J": 20}
ANSWERS = ["J", "N", "not_vehicle_signal", "unclear"]
OUTLINE = (255, 0, 255)
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "junction_annotator.html")


def dtld_route_boxes():
    """DTLD test image basename -> set of route-relevant vehicle lamp boxes (xyxy), from the raw annotation."""
    raw = read_json(os.path.join(DATASETS, "DTLD", "v2.0", "DTLD_test.json"))["images"]
    out = {}
    for im in raw:
        name = os.path.basename(im["image_path"].replace("\\", "/")).rsplit(".", 1)[0]
        out[name] = {(l["x"], l["y"], l["x"] + l["w"], l["y"] + l["h"]) for l in im["labels"]
                     if l["attributes"]["direction"] == "front" and l["attributes"]["relevance"] == "relevant"
                     and l["attributes"]["pictogram"] in sources.DTLD_VEHICLE}
    return out


def candidates(sets, dtld_test, cache, epoch, thr):
    """stratum -> list of candidate lights (one dict per labelled light or unlabelled R detection), and the
    population of every label stratum."""
    cand = collections.defaultdict(list)
    route = dtld_route_boxes()

    def r_call(frame_dets, size, gt_boxes, gt_j):
        """R's junction call on every labelled light (J, N or missed) and its unlabelled junction detections."""
        d, m = oracle_frame(frame_dets, gt_boxes, gt_j, size, "matched")
        raw = (frame_dets["junction"] > 0.5).tolist()
        calls = {int(g): ("J" if raw[q] else "N") for q, g in enumerate(m.tolist()) if g >= 0}
        w, h = size
        boxes = box_convert(frame_dets["box"], "cxcywh", "xyxy") * torch.tensor([w, h, w, h])
        extra = [[round(v, 1) for v in boxes[q].tolist()] for q, g in enumerate(m.tolist()) if g < 0 and raw[q]]
        return calls, extra

    for name in ("A_val", "B_val"):
        recs = sets[name][0]
        dets = torch.load(os.path.join(cache, f"e{epoch}_{name}.pt"), weights_only=False)
        size = evaluation._image_size(recs[0]["image"])
        for fi, (r, d) in enumerate(zip(recs, dets)):
            gb, gj = [b["box"] for b in r["boxes"]], [bool(b["relevant"]) for b in r["boxes"]]
            calls, extra = r_call(kept(d, thr), size, gb, gj)
            frame = {"dataset": name, "frame": f"{name}/{fi}", "segment_id": r["segment_id"], "image": r["image"]}
            for bi, b in enumerate(r["boxes"]):
                cand[f"{name[0]}_{'J' if b['relevant'] else 'N'}"].append(
                    {**frame, "box_index": bi, "box": b["box"], "color": b["color"], "label": "J" if b["relevant"] else "N",
                     "r_call": calls.get(bi, "missed")})
            for box in extra:
                cand["R_unlabelled_J"].append({**frame, "box_index": None, "box": box, "color": None, "label": "N", "r_call": "J"})

    dets = torch.load(os.path.join(cache, f"e{epoch}_dtld_test.pt"), weights_only=False)
    for fi, (r, d) in enumerate(zip(dtld_test, dets)):
        gb, gj = [b["box"] for b in r["boxes"]], [bool(b["junction"]) for b in r["boxes"]]
        calls, extra = r_call(kept(d, thr), sources.DTLD_SIZE, gb, gj)
        rb = route[os.path.basename(r["image"]).rsplit(".", 1)[0]]
        frame = {"dataset": "DTLD_test", "frame": f"DTLD_test/{fi}", "segment_id": r["segment_id"], "image": r["image"]}
        for bi, b in enumerate(r["boxes"]):
            if b["picto"] == "other":
                continue
            if b["junction"]:
                stratum = "DTLD_J_route" if tuple(b["box"]) in rb else "DTLD_J_size"
            else:
                stratum = "DTLD_N" if rb else "DTLD_N_noroute"
            cand[stratum].append({**frame, "box_index": bi, "box": b["box"], "color": b["color"],
                                  "label": "J" if b["junction"] else "N", "r_call": calls.get(bi, "missed")})
        for box in extra:
            cand["R_unlabelled_J"].append({**frame, "box_index": None, "box": box, "color": None, "label": "N", "r_call": "J"})
    return cand, {k: len(v) for k, v in cand.items()}


def sample(cands, n, rng):
    """n lights, at most one per frame."""
    order = cands[:]
    rng.shuffle(order)
    seen, out = set(), []
    for c in order:
        if c["frame"] not in seen:
            seen.add(c["frame"])
            out.append(c)
            if len(out) == n:
                break
    return out


def crop(img, box, factor, min_side, out_side):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(factor * max(x2 - x1, y2 - y1), min_side)
    left, top = cx - side / 2, cy - side / 2
    c = img.crop((round(left), round(top), round(left + side), round(top + side))).resize((out_side, out_side), Image.BICUBIC)
    s, pad = out_side / side, 3
    ImageDraw.Draw(c).rectangle([(x1 - left) * s - pad, (y1 - top) * s - pad, (x2 - left) * s + pad, (y2 - top) * s + pad],
                                outline=OUTLINE, width=2)
    return c


def whole_frame(img, box, width):
    """The frame scaled to ``width``, the light outlined and marked by a ring that stays visible when it is tiny."""
    s = width / img.width
    f = img.resize((width, round(img.height * s)), Image.BICUBIC)
    x1, y1, x2, y2 = (v * s for v in box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    dr = ImageDraw.Draw(f)
    dr.rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], outline=OUTLINE, width=2)
    dr.ellipse([cx - 28, cy - 28, cx + 28, cy + 28], outline=OUTLINE, width=3)
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/annotation/junction_v1")
    ap.add_argument("--cache", default="runs/exp10_eval/R")
    ap.add_argument("--epoch", type=int, default=2)
    ap.add_argument("--threshold", type=float, default=0.35)
    ap.add_argument("--qc", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    sets, _, dtld_test = evaluation.evaluation_sets()
    cand, population = candidates(sets, dtld_test, args.cache, args.epoch, args.threshold)

    items = []
    for stratum, n in QUOTA.items():
        items += [{**c, "stratum": stratum, "qc_of": None} for c in sample(cand[stratum], n, rng)]
    for it in rng.sample(items, round(args.qc * len(items))):
        items.append({**it, "_src": it})
    rng.shuffle(items)
    used = set()
    for it in items:
        while (i := f"{rng.getrandbits(32):08x}") in used:
            pass
        used.add(i)
        it["id"] = i
    for it in items:
        if "_src" in it:
            it["qc_of"] = it.pop("_src")["id"]

    os.makedirs(os.path.join(args.out, "crops"), exist_ok=True)
    for k, it in enumerate(sorted(items, key=lambda x: x["image"])):
        img = Image.open(it["image"]).convert("RGB")
        whole_frame(img, it["box"], 1400).save(os.path.join(args.out, "crops", f"{it['id']}_f.jpg"), quality=88)
        crop(img, it["box"], 14, 300, 460).save(os.path.join(args.out, "crops", f"{it['id']}_c.jpg"), quality=90)
        crop(img, it["box"], 3, 40, 240).save(os.path.join(args.out, "crops", f"{it['id']}_t.jpg"), quality=92)
        if k % 50 == 0:
            print(f"crops {k}/{len(items)}", flush=True)
    with open(os.path.join(args.out, "key.jsonl"), "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    with open(os.path.join(args.out, "population.json"), "w") as f:
        json.dump(population, f, indent=1)

    template = open(TEMPLATE, encoding="utf-8").read()
    html = template.replace("/*ITEMS*/[]", json.dumps([{"id": it["id"]} for it in items])).replace("/*ANSWERS*/[]", json.dumps(ANSWERS))
    with open(os.path.join(args.out, "annotator.html"), "w", encoding="utf-8") as f:
        f.write(html)

    by = collections.Counter((it["stratum"], "qc" if it["qc_of"] else "main") for it in items)
    for key in sorted(by):
        print(key, by[key], "of", population.get(key[0]))
    print(f"{len(items)} items, {len({it['frame'] for it in items})} frames; median light height "
          f"{statistics.median(it['box'][3] - it['box'][1] for it in items):.1f} px")


if __name__ == "__main__":
    main()
