"""Build the HTML page on which the inferred routes are reviewed, one session per screen (README.md).

By default it holds the sessions where the route changes the label of at least one frame (``--all``: every session), the
least certain first. The page loads the images from ../DTLD_jpg/<split>/, so it is written next to the route labels.

    python annotations/route_labels_20261023/make_review.py
    then open datasets/DTLD_route/review.html in a browser
"""

import argparse
import json
import os
from pathlib import Path

from route_labels import ROUTES, is_relevant, read_sessions, stem, vehicle_group

from dtsu.jsonio import read_json
from dtsu.paths import DATASETS

PICTOGRAMS = [
    "circle",
    "arrow_left",
    "arrow_straight",
    "arrow_right",
    "arrow_straight_left",
    "pedestrian",
    "bicycle",
    "pedestrian_bicycle",
    "tram",
    "unknown",
]
STATES = ["red", "yellow", "red_yellow", "green", "off", "unknown"]
CONFIDENCE = {"conflict": 0, "low": 1, "medium": 2, "high": 3, "manual": 4}
NEXT_FRAMES = 8  # frames shown of the session that follows


def position(frame):
    return [frame["latitude"], frame["longitude"]]


def frame_entry(frame, record):
    """One frame as the page reads it: its lamps, and the relevant ones under every route."""
    group = {x["unique_id"] for lamps in vehicle_group(frame["labels"]) for x in lamps}
    boxes = [
        [
            x["x"],
            x["y"],
            x["w"],
            x["h"],
            PICTOGRAMS.index(x["attributes"]["pictogram"]),
            STATES.index(x["attributes"]["state"]),
            int(is_relevant(x)),
            int(x["attributes"]["direction"] == "front"),
            x["unique_id"],
            int(x["unique_id"] in group),
        ]
        for x in frame["labels"]
    ]
    by_route = {r: c and [c["cls"], c["rel_ids"]] for r in ROUTES for c in [record["counterfactual"][r]]}
    return {
        "stem": stem(frame["image_path"]),
        "ll": position(frame),
        "v": round(frame["velocity"], 1),
        "b": boxes,
        "cls": record["orig_cls"],
        "cf": by_route,
        "m": int(record["route_matters"]),
        "ok": record["rule_ok"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--labels", default=os.path.join(DATASETS, "DTLD", "v2.0"), help="folder of DTLD_train.json and DTLD_test.json"
    )
    ap.add_argument("--routes", default=os.path.join(DATASETS, "DTLD_route"), help="folder written by route_labels.py")
    ap.add_argument("--all", action="store_true", help="include the sessions where the route changes no label")
    args = ap.parse_args()

    records = read_json(os.path.join(args.routes, "route_frames.json"))["frames"]
    routes = read_json(os.path.join(args.routes, "route_sessions.json"))["sessions"]
    sessions, _ = read_sessions(args.labels)

    def order(session):
        return CONFIDENCE[routes[session]["confidence"]], -routes[session]["frames_route_matters"], session

    entries = []
    for session in sorted((s for s, r in routes.items() if args.all or r["frames_route_matters"] > 0), key=order):
        r = routes[session]
        following = sessions[r["next_session"]][:NEXT_FRAMES] if r["next_session"] else None
        entries.append(
            {
                "id": session,
                "split": r["split"],
                "route": r["route"],
                "conf": r["confidence"],
                "allowed": r["pictogram_allowed"],
                "excl": r["pictogram_exclusions"],
                "informative": r["pictogram_informative_frames"],
                "gps": r["gps_route"],
                "turn": r["gps_turn_deg"],
                "frames": [frame_entry(f, records[stem(f["image_path"])]) for f in sessions[session]],
                "next": following
                and {
                    "id": r["next_session"],
                    "split": routes[r["next_session"]]["split"],
                    "stems": [stem(f["image_path"]) for f in following],
                    "ll": [position(f) for f in following],
                },
            }
        )

    data = json.dumps({"pics": PICTOGRAMS, "states": STATES, "sessions": entries}, separators=(",", ":"))
    template = Path(__file__).with_name("review_template.html").read_text(encoding="utf-8")
    page = Path(args.routes) / "review.html"
    page.write_text(template.replace("/*__DATA__*/null", data), encoding="utf-8")
    print(f"wrote {page} ({len(entries)} sessions, {page.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
