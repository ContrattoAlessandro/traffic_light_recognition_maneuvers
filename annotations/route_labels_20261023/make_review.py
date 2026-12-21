"""Build a self-contained HTML page to review inferred routes, one session per screen.

Only sessions where the route changes at least one frame's RR/RG/NoR label are
included by default (`--all` for every session), ordered conflict > low > medium > high.
The page reads images from ../DTLD_jpg/<split>/ relative to its own location, so
it is written next to the route labels under datasets/DTLD_route/ (not in Git).

  python experiments/route_labels_20261023/make_review.py
  then open datasets/DTLD_route/review.html in a browser
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from route_labels import REPO, ROUTES, seq_of, stem, vehicle_group  # noqa: E402

PICS = ["circle", "arrow_left", "arrow_straight", "arrow_right", "arrow_straight_left",
        "pedestrian", "bicycle", "pedestrian_bicycle", "tram", "unknown"]
STATES = ["red", "yellow", "red_yellow", "green", "off", "unknown"]
CONF_ORDER = {"conflict": 0, "low": 1, "medium": 2, "high": 3, "manual": 4}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=REPO / "datasets/DTLD/v2.0")
    ap.add_argument("--routes", type=Path, default=REPO / "datasets/DTLD_route")
    ap.add_argument("--all", action="store_true", help="include sessions where the route does not change any label")
    args = ap.parse_args()

    frames_rt = json.load(open(args.routes / "route_frames.json"))["frames"]
    sess_rt = json.load(open(args.routes / "route_sessions.json"))["sessions"]
    sessions = collections.defaultdict(list)
    for split in ("train", "test"):
        for im in json.load(open(args.labels / f"DTLD_{split}.json"))["images"]:
            sessions[seq_of(im["image_path"])].append(im)
    for v in sessions.values():
        v.sort(key=lambda f: f["time_stamp"])

    keep = [s for s, v in sess_rt.items() if args.all or v["frames_route_matters"] > 0]
    keep.sort(key=lambda s: (CONF_ORDER[sess_rt[s]["confidence"]], -sess_rt[s]["frames_route_matters"], s))

    out = []
    for s in keep:
        meta = sess_rt[s]
        frames = []
        for f in sessions[s]:
            rel, nrel = vehicle_group(f["labels"])
            group = {l["unique_id"] for l in rel + nrel}
            rt = frames_rt[stem(f["image_path"])]
            boxes = [[l["x"], l["y"], l["w"], l["h"],
                      PICS.index(l["attributes"]["pictogram"]), STATES.index(l["attributes"]["state"]),
                      int(l["attributes"]["relevance"] == "relevant"), int(l["attributes"]["direction"] == "front"),
                      l["unique_id"], int(l["unique_id"] in group)] for l in f["labels"]]
            cf = {r: (None if rt["counterfactual"][r] is None else [rt["counterfactual"][r]["cls"], rt["counterfactual"][r]["rel_ids"]])
                  for r in ROUTES}
            frames.append({"stem": stem(f["image_path"]), "ll": [f["latitude"], f["longitude"]], "v": round(f["velocity"], 1),
                           "b": boxes, "cls": rt["orig_cls"], "cf": cf, "m": int(rt["route_matters"]),
                           "ok": rt["rule_ok"]})
        nxt = meta["next_session"]
        nxt_frames = sessions.get(nxt, [])[:8] if nxt else []
        out.append({
            "id": s, "split": meta["split"], "route": meta["route"], "conf": meta["confidence"],
            "allowed": meta["pictogram_allowed"], "excl": meta["pictogram_exclusions"],
            "informative": meta["pictogram_informative_frames"],
            "gps": meta["gps_route"], "turn": meta["gps_turn_deg"],
            "frames": frames,
            "next": None if not nxt_frames else {
                "id": nxt, "split": sess_rt[nxt]["split"], "stems": [stem(f["image_path"]) for f in nxt_frames],
                "ll": [[f["latitude"], f["longitude"]] for f in nxt_frames]},
        })

    data = json.dumps({"pics": PICS, "states": STATES, "sessions": out}, separators=(",", ":"))
    html = (Path(__file__).parent / "review_template.html").read_text(encoding="utf-8").replace("/*__DATA__*/null", data)
    path = args.routes / "review.html"
    path.write_text(html, encoding="utf-8")
    print(f"wrote {path} ({len(out)} sessions, {path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
