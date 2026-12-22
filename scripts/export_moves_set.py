"""Export the training set of the baseline M (Exp 5): joint "<moves>|<color>" light classes (``dtsu.moves``).

train/ = OpenLane-V2 A fit + B fit (kept frames) plus a random sample (seed 0) of the same number of kept D*_US fit
frames, so both domains weigh equally; valid/ = OpenLane-V2 A tune + B tune + D*_US tune (only RF-DETR's own per-epoch
log reads it). Classes are those of train/. Images are referenced by absolute path; nothing is copied. Ground-truth
boxes through ``dtsu.moves.assign_scored`` must reproduce every label of every folder (the oracle check, TSS 1).

Usage (after scripts/build_labels.py): python scripts/export_moves_set.py --out data/train_moves
"""

import argparse
import os
import random

from dtsu import coco, labels_dtld, sources
from dtsu.evaluation import to_arrays
from dtsu.jsonio import read_jsonl, write_json
from dtsu.metrics import evaluate
from dtsu.moves import assign_scored, box_class, parse_class


def openlane(part):
    return [r for s in ("A", "B") for r in sources.load_records(*sources.openlane_sets()[f"{s}_{part}"])]


def dtld_us(part):
    return [r for r in read_jsonl(labels_dtld.label_path("us", part)) if r["kept"]]


def coco_frames(records):
    """The records as ``dtsu.coco`` frames. Every OpenLane-V2 subset and DTLD has one image size."""
    sizes, out = {}, []
    for r in records:
        camera = r.get("root", "DTLD")
        if camera not in sizes:
            sizes[camera] = sources.image_size(r["image"])
        out.append(
            {
                "image": os.path.abspath(r["image"]),
                "size": sizes[camera],
                "boxes": [(b["box"], box_class(b)) for b in r["boxes"]],
            }
        )
    return out


def oracle(records, class_names):
    """TSS of the ground-truth boxes decoded as M's detections are."""
    colors = []
    for r in records:
        parsed = [parse_class(c) for c in map(box_class, r["boxes"]) if c in class_names]
        dets = [(moves, color, 1.0) for moves, color in parsed if moves is not None]
        colors.append(assign_scored(dets, r["traffic_side"], r.get("near_turn", "dedicated")))
    return evaluate(*to_arrays(colors), *to_arrays([r["color"] for r in records]))["tss"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    fit = openlane("fit")
    splits = {
        "train": fit + random.Random(0).sample(dtld_us("fit"), len(fit)),
        "valid": openlane("tune") + dtld_us("tune"),
    }
    class_names = sorted({box_class(b) for r in splits["train"] for b in r["boxes"]})
    print(f"{len(class_names)} classes")
    for split, records in splits.items():
        coco.write_split(args.out, split, coco_frames(records), class_names)
        boxes, tss = sum(len(r["boxes"]) for r in records), oracle(records, class_names)
        print(f"{split}: {len(records)} images, {boxes} boxes, oracle TSS {tss:.4f}", flush=True)
    coco.write_class_names(args.out, class_names)
    write_json(
        os.path.join(args.out, "export.json"),
        {"kind": "moves", **{split: len(records) for split, records in splits.items()}},
    )


if __name__ == "__main__":
    main()
