"""Export the training set as an RF-DETR COCO dataset with partial labels.

Every box gets the class ``"<pictogram>|<J|N|?>|<color>"`` (``dtsu.rules``); "?" marks an attribute the source does
not label, which the factorized loss ignores. Sources (``--sources``, default all four):
- dtld: DTLD fit sessions, every frame (data/labels/dtld_junction_fit.jsonl): pictogram, junction, color;
- atlas: ATLAS train minus the held-out sessions (splits/atlas_heldout_sessions.json): pictogram and color;
  "off" lamps are left out, red-yellow counts as red;
- openlane: OpenLane-V2 A fit + B fit, kept frames: junction (the label builder's "relevant") and color;
- bdd: BDD100K train frames with at least one light where every light has a color: color only.
valid/ (RF-DETR's own per-epoch log; model selection reads the tune label files directly) holds DTLD tune and
OpenLane-V2 A tune + B tune. Images are referenced by absolute path, not copied.

Usage: python scripts/export_training_set.py --out data/train_full [--sources dtld atlas openlane bdd]
"""

import argparse
import os
from collections import Counter

from dtsu import coco, sources
from dtsu.jsonio import read_jsonl, write_json
from dtsu.rules import PICTOGRAMS, STATE, UNKNOWN, class_name, parse

SOURCES = ("dtld", "atlas", "openlane", "bdd")


# ------------------------------------------------------------------ every source as frames {source, image, size, boxes}
def dtld(part):
    return [
        {
            "source": "dtld",
            "image": r["image"],
            "size": sources.DTLD_SIZE,
            "boxes": [(b["box"], class_name(b["picto"], b["junction"], b["color"])) for b in r["boxes"]],
        }
        for r in read_jsonl(sources.dtld_junction_path(part))
    ]


def atlas():
    held_out = sources.atlas_heldout_sessions()
    return [
        {
            "source": "atlas",
            "image": r["image"],
            "size": r["size"],
            "boxes": [
                (lamp["box"], class_name(lamp["pictogram"], None, STATE[lamp["state"]]))
                for lamp in r["lamps"]
                if lamp["pictogram"] in PICTOGRAMS and lamp["state"] in STATE
            ],
        }
        for r in sources.atlas_train_frames()
        if r["session"] not in held_out
    ]


def openlane(part):
    out = []
    for s in ("A", "B"):
        records = sources.load_records(*sources.openlane_sets()[f"{s}_{part}"])
        size = sources.image_size(records[0]["image"])
        out += [
            {
                "source": f"openlane_{s}",
                "image": r["image"],
                "size": size,
                "boxes": [(b["box"], class_name(UNKNOWN, b["relevant"], b["color"])) for b in r["boxes"]],
            }
            for r in records
        ]
    return out


def bdd():
    return [
        {
            "source": "bdd",
            "image": r["image"],
            "size": r["size"],
            "boxes": [(lamp["box"], class_name(UNKNOWN, None, STATE[lamp["state"]])) for lamp in r["lamps"]],
        }
        for r in sources.bdd_train_frames()
        if r["lamps"] and all(lamp["state"] in STATE for lamp in r["lamps"])
    ]


def summary(frames):
    """Frames and boxes per source, and how many boxes have a pictogram and a junction label."""
    names = [name for f in frames for _, name in f["boxes"]]
    labelled = {
        "pictogram": sum(parse(n)[0] != UNKNOWN for n in names),
        "junction": sum(parse(n)[1] is not None for n in names),
    }
    return (
        f"{len(frames)} images {dict(Counter(f['source'] for f in frames))}, "
        f"{len(names)} boxes {dict(Counter(f['source'] for f in frames for _ in f['boxes']))}, labelled {labelled}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    ap.add_argument("--limit", type=int, help="first N frames per source and folder (smoke tests)")
    args = ap.parse_args()

    readers = {"dtld": lambda: dtld("fit"), "atlas": atlas, "openlane": lambda: openlane("fit"), "bdd": bdd}
    splits = {
        "train": [readers[s]()[: args.limit] for s in SOURCES if s in args.sources],
        "valid": [dtld("tune")[: args.limit], openlane("tune")[: args.limit]],
    }
    splits = {split: [f for frames in parts for f in frames] for split, parts in splits.items()}
    class_names = sorted({name for frames in splits.values() for f in frames for _, name in f["boxes"]})
    print(f"sources {args.sources}: {len(class_names)} classes")
    for split, frames in splits.items():
        coco.write_split(args.out, split, frames, class_names)
        print(f"{split}: {summary(frames)}")
    coco.write_class_names(args.out, class_names)
    write_json(os.path.join(args.out, "export.json"), {"sources": args.sources, "limit": args.limit})


if __name__ == "__main__":
    main()
