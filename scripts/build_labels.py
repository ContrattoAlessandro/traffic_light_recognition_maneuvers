"""Build every label file the training export and the evaluation read, under data/labels/.

1. OpenLane-V2 maneuver labels (``dtsu.labels``) for subset A and B, train and val, US rules everywhere (the
   convention that reproduces the label distribution of Zou et al.). Train is then split by segment into a fit
   split (training) and a tune split (model selection) with ``splits/openlane_tune_segments.json``.
2. DTLD junction-rule records (``dtsu.sources.dtld_records``): fit and tune from DTLD train, split by session with
   ``splits/dtld_tune_sessions.json``, and test.
3. For the baseline M: DTLD route labels under German rules and D*_US, the same frames under the OpenLane-V2 protocol
   (``dtsu.labels_dtld``), with the same fit / tune / test split.

Usage: python scripts/build_labels.py [--skip-openlane] [--skip-dtld] [--skip-dtld-routes]
"""

import argparse
import os

from dtsu import labels_dtld, sources
from dtsu.jsonio import read_json, write_jsonl
from dtsu.labels import label_split
from dtsu.paths import LABELS, OPENLANE, SPLITS


def by_segment(records, tune):
    """The records of the official train split -> {"fit": training, "tune": model selection}, by segment or session."""
    return {
        "fit": [r for r in records if r["segment_id"] not in tune],
        "tune": [r for r in records if r["segment_id"] in tune],
    }


def openlane():
    tune = read_json(os.path.join(SPLITS, "openlane_tune_segments.json"))
    for s in ("A", "B"):
        root = os.path.join(OPENLANE, f"subset_{s}")
        data_dict = os.path.join(root, f"data_dict_subset_{s}.json")
        records = {
            split: label_split(root, split, data_dict if os.path.exists(data_dict) else None)
            for split in ("train", "val")
        }
        records.update(
            {f"train_{part}": recs for part, recs in by_segment(records["train"], set(tune[f"subset_{s}"])).items()}
        )
        for split, recs in records.items():
            write_jsonl(os.path.join(LABELS, f"subset_{s}_{split}.jsonl"), recs)
            print(
                f"subset_{s} {split}: {len(recs)} frames of {len({r['segment_id'] for r in recs})} segments", flush=True
            )


def dtld():
    parts = {
        **by_segment(sources.dtld_records("train"), sources.dtld_tune_sessions()),
        "test": sources.dtld_records("test"),
    }
    for part, recs in parts.items():
        write_jsonl(sources.dtld_junction_path(part), recs)
        print(f"DTLD {part}: {len(recs)} frames of {len({r['segment_id'] for r in recs})} sessions", flush=True)


def dtld_routes():
    parts = {
        **by_segment(labels_dtld.route_records("train"), sources.dtld_tune_sessions()),
        "test": labels_dtld.route_records("test"),
    }
    for part, recs in parts.items():
        us = [labels_dtld.to_openlane_protocol(r) for r in recs]
        write_jsonl(labels_dtld.label_path("route", part), recs)
        write_jsonl(labels_dtld.label_path("us", part), us)
        print(
            f"DTLD routes {part}: {len(recs)} frames, kept {sum(r['kept'] for r in recs)} (German rules), "
            f"{sum(r['kept'] for r in us)} (D*_US)",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-openlane", action="store_true", help="skip the maneuver labels of OpenLane-V2")
    ap.add_argument("--skip-dtld", action="store_true", help="skip the junction-rule records of DTLD")
    ap.add_argument("--skip-dtld-routes", action="store_true", help="skip the route labels of the baseline M")
    args = ap.parse_args()
    if not args.skip_openlane:
        openlane()
    if not args.skip_dtld:
        dtld()
    if not args.skip_dtld_routes:
        dtld_routes()


if __name__ == "__main__":
    main()
