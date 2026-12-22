"""Blinded pool for the audit of the junction labels (docs/EXPERIMENT_LOG.md, "Junction oracle and label audit").

Strata (seed 0), each a simple random sample of labelled lights with at most one light per frame:
- DTLD test (all frames; "other" pictograms left out, they are never junction by definition):
  ``DTLD_J_route`` junction because DTLD marks the lamp relevant to the driven route;
  ``DTLD_J_size`` junction only through the size heuristic (>= 0.6 x the median route-lamp height);
  ``DTLD_N`` not junction, in a frame with route lamps; ``DTLD_N_noroute`` not junction, in a frame without any;
- OpenLane-V2 A val and B val (kept frames): ``A_J``, ``A_N``, ``B_J``, ``B_N`` (relevant or not, by lane topology);
- ``R_unlabelled_J``: R's detections called junction (epoch 2, threshold 0.35) that match no labelled light, on the
  three sets (not a label: reported on its own);
- QC: 5% of the items again under new ids, for the annotator's self-agreement.

Writes to --out (under data/, git-ignored: the crops are dataset images):
- ``key.jsonl``     id, stratum, label (J / N), dataset, frame, box, R's junction call on it; never shown;
- ``population.json``  number of labelled lights in every stratum, for the stratum weights;
- ``crops/<id>_{f,c,t}.jpg``  the whole frame, a context crop and a close-up, the light outlined;
- ``annotator.html``  open it in a browser: keyboard labelling, autosave, export of the answers as JSON.
The annotator sees only the images, in shuffled order: never the label, the stratum or the dataset.

    python scripts/make_junction_pool.py
"""

import argparse
import collections
import json
import os
import random
import statistics
from pathlib import Path

from PIL import Image, ImageDraw

from dtsu import sources
from dtsu.boxes import to_xyxy
from dtsu.cli import PUBLISHED, inference_options, read_run
from dtsu.evaluation import dtld_set, kept
from dtsu.jsonio import read_json, write_json, write_jsonl
from dtsu.junction import oracle_frame
from dtsu.moves_evaluation import open_run
from dtsu.paths import DATASETS

QUOTA = {
    "DTLD_J_route": 35,
    "DTLD_J_size": 40,
    "DTLD_N": 35,
    "DTLD_N_noroute": 25,
    "A_J": 35,
    "A_N": 35,
    "B_J": 35,
    "B_N": 40,
    "R_unlabelled_J": 20,
}
ANSWERS = ["J", "N", "not_vehicle_signal", "unclear"]
OUTLINE = (255, 0, 255)
TEMPLATE = Path(__file__).with_name("junction_annotator.html")


def dtld_route_boxes():
    """DTLD test image basename -> set of route-relevant vehicle lamp boxes (xyxy), from the raw annotation."""
    raw = read_json(os.path.join(DATASETS, "DTLD", "v2.0", "DTLD_test.json"))["images"]
    out = {}
    for im in raw:
        name = os.path.basename(im["image_path"].replace("\\", "/")).rsplit(".", 1)[0]
        out[name] = {
            (lamp["x"], lamp["y"], lamp["x"] + lamp["w"], lamp["y"] + lamp["h"])
            for lamp in im["labels"]
            if lamp["attributes"]["direction"] == "front"
            and lamp["attributes"]["relevance"] == "relevant"
            and lamp["attributes"]["pictogram"] in sources.DTLD_VEHICLE
        }
    return out


def r_calls(dets, size, gt_boxes, gt_junction):
    """R's junction call on every labelled light it finds (J or N), and its junction detections without a label."""
    _, m = oracle_frame(dets, gt_boxes, gt_junction, size, "matched")
    junction = (dets["junction"] > 0.5).tolist()
    boxes = to_xyxy(dets["box"], size)
    calls = {g: "J" if junction[q] else "N" for q, g in enumerate(m.tolist()) if g >= 0}
    extra = [[round(v, 1) for v in boxes[q].tolist()] for q, g in enumerate(m.tolist()) if g < 0 and junction[q]]
    return calls, extra


def candidates(run, sel):
    """stratum -> list of candidate lights (one dict per labelled light or unlabelled R detection), and the
    population of every label stratum."""
    epoch, thr = sel["epoch"], sel["threshold"]
    cand = collections.defaultdict(list)
    for name in ("A_val", "B_val"):
        recs = sources.load_records(*sources.openlane_sets()[name])
        size = sources.image_size(recs[0]["image"])
        for fi, (r, d) in enumerate(zip(recs, run.frames(epoch, name, recs), strict=True)):
            gb, gj = [b["box"] for b in r["boxes"]], [bool(b["relevant"]) for b in r["boxes"]]
            calls, extra = r_calls(kept(d, thr), size, gb, gj)
            frame = {"dataset": name, "frame": f"{name}/{fi}", "segment_id": r["segment_id"], "image": r["image"]}
            for bi, b in enumerate(r["boxes"]):
                cand[f"{name[0]}_{'J' if b['relevant'] else 'N'}"].append(
                    {
                        **frame,
                        "box_index": bi,
                        "box": b["box"],
                        "color": b["color"],
                        "label": "J" if b["relevant"] else "N",
                        "r_call": calls.get(bi, "missed"),
                    }
                )
            for box in extra:
                cand["R_unlabelled_J"].append(
                    {**frame, "box_index": None, "box": box, "color": None, "label": "N", "r_call": "J"}
                )

    route = dtld_route_boxes()
    recs = dtld_set("test")
    for fi, (r, d) in enumerate(zip(recs, run.frames(epoch, run.dtld_tag, recs), strict=True)):
        gb, gj = [b["box"] for b in r["boxes"]], [bool(b["junction"]) for b in r["boxes"]]
        calls, extra = r_calls(kept(d, thr), sources.DTLD_SIZE, gb, gj)
        rb = route[os.path.basename(r["image"]).rsplit(".", 1)[0]]
        frame = {"dataset": "DTLD_test", "frame": f"DTLD_test/{fi}", "segment_id": r["segment_id"], "image": r["image"]}
        for bi, b in enumerate(r["boxes"]):
            if b["picto"] == "other":
                continue
            if b["junction"]:
                stratum = "DTLD_J_route" if tuple(b["box"]) in rb else "DTLD_J_size"
            else:
                stratum = "DTLD_N" if rb else "DTLD_N_noroute"
            cand[stratum].append(
                {
                    **frame,
                    "box_index": bi,
                    "box": b["box"],
                    "color": b["color"],
                    "label": "J" if b["junction"] else "N",
                    "r_call": calls.get(bi, "missed"),
                }
            )
        for box in extra:
            cand["R_unlabelled_J"].append(
                {**frame, "box_index": None, "box": box, "color": None, "label": "N", "r_call": "J"}
            )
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
    """A square around the light, ``factor`` x its longer side (at least ``min_side`` px), with the light outlined."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(factor * max(x2 - x1, y2 - y1), min_side)
    left, top = cx - side / 2, cy - side / 2
    c = img.crop((round(left), round(top), round(left + side), round(top + side))).resize(
        (out_side, out_side), Image.BICUBIC
    )
    s, pad = out_side / side, 3
    ImageDraw.Draw(c).rectangle(
        [(x1 - left) * s - pad, (y1 - top) * s - pad, (x2 - left) * s + pad, (y2 - top) * s + pad],
        outline=OUTLINE,
        width=2,
    )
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


def draw_items(cand, qc_share, rng):
    """The lights to label: QUOTA per stratum, ``qc_share`` of them twice, shuffled under random ids."""
    items = []
    for stratum, n in QUOTA.items():
        items += [{**c, "stratum": stratum, "qc_of": None} for c in sample(cand[stratum], n, rng)]
    for it in rng.sample(items, round(qc_share * len(items))):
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
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/annotation/junction_v1")
    ap.add_argument(
        "--result", default=PUBLISHED["R"][0], help="result file of the run whose junction calls are recorded"
    )
    ap.add_argument("--qc", type=float, default=0.05, help="share of the lights shown twice")
    ap.add_argument("--seed", type=int, default=0)
    inference_options(ap)
    args = ap.parse_args()

    r = read_run(args.result)
    cand, population = candidates(open_run("R", r, args.workers, args.device), r["selection"])
    items = draw_items(cand, args.qc, random.Random(args.seed))

    os.makedirs(os.path.join(args.out, "crops"), exist_ok=True)
    for k, it in enumerate(sorted(items, key=lambda x: x["image"])):
        img = Image.open(it["image"]).convert("RGB")
        whole_frame(img, it["box"], 1400).save(os.path.join(args.out, "crops", f"{it['id']}_f.jpg"), quality=88)
        crop(img, it["box"], 14, 300, 460).save(os.path.join(args.out, "crops", f"{it['id']}_c.jpg"), quality=90)
        crop(img, it["box"], 3, 40, 240).save(os.path.join(args.out, "crops", f"{it['id']}_t.jpg"), quality=92)
        if k % 50 == 0:
            print(f"crops {k}/{len(items)}", flush=True)
    write_jsonl(os.path.join(args.out, "key.jsonl"), items)
    write_json(os.path.join(args.out, "population.json"), population)
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("/*ITEMS*/[]", json.dumps([{"id": it["id"]} for it in items])).replace(
        "/*ANSWERS*/[]", json.dumps(ANSWERS)
    )
    Path(args.out, "annotator.html").write_text(html, encoding="utf-8", newline="\n")

    by = collections.Counter((it["stratum"], "qc" if it["qc_of"] else "main") for it in items)
    for key in sorted(by):
        print(key, by[key], "of", population.get(key[0]))
    print(
        f"{len(items)} items, {len({it['frame'] for it in items})} frames; median light height "
        f"{statistics.median(it['box'][3] - it['box'][1] for it in items):.1f} px"
    )


if __name__ == "__main__":
    main()
