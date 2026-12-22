"""Planned-route labels for DTLD: the route each session drives, and the lamps the other routes would follow.

DTLD marks a lamp ``relevant`` when it serves the planned route, but does not say which route that is. A session is one
approach to one intersection, so its route is constant, and two independent cues tell it (README.md):
- pictograms: a relevant arrow names the route, a non-relevant arrow of comparable size excludes its route; the votes
  are pooled over the frames of the session;
- GPS: the bearing of the approach against the bearing from its last frame to the next session of the same drive.

For every frame and every route the relevant lamps are then derived again with the rule of German intersections: the
lamps with an arrow for that route or, without one, the circles. For the route driven the rule must give the
annotator's lamps (``rule_ok``), otherwise the lamps derived for the other routes are not trusted.

    python annotations/route_labels_20261023/route_labels.py
    python annotations/route_labels_20261023/route_labels.py --overrides <the review, e.g. route_review_export.json>
"""

import argparse
import math
import os
import statistics
from collections import Counter, defaultdict
from itertools import zip_longest

from dtsu.jsonio import read_json, write_json
from dtsu.paths import DATASETS

SPLITS = ("train", "test")
ROUTES = ("left", "straight", "right")
ARROW_ROUTES = {
    "arrow_left": {"left"},
    "arrow_right": {"right"},
    "arrow_straight": {"straight"},
    "arrow_straight_left": {"straight", "left"},
}
VEHICLE_PICTOGRAMS = {*ARROW_ROUTES, "circle"}
RED = {"red", "yellow", "red_yellow"}
SIZE_RATIO = 0.6  # a non-relevant lamp this tall, relative to the relevant ones, stands at the same intersection
EXCLUDED_SHARE = 0.2  # a route is excluded if more than this share of the session's informative frames exclude it
GPS_MAX_GAP_S, GPS_MAX_GAP_M = 20.0, 150.0  # between two sessions of one drive
APPROACH_M = 40.0  # stretch of the session that gives the approach bearing
STRAIGHT_DEG, TURN_DEG = 25.0, (45.0, 150.0)


# ------------------------------------------------------------------ frames
def session_of(image_path):
    """The folder of an image: ./Berlin/Berlin1/<session>/<image>.tiff -> Berlin/Berlin1/<session>"""
    return "/".join(image_path.replace("\\", "/").lstrip("./").split("/")[:-1])


def stem(image_path):
    return os.path.splitext(os.path.basename(image_path))[0]


def read_sessions(folder):
    """The DTLD v2.0 label files -> ({session: its frames in time order}, {session: split})."""
    sessions, split_of = defaultdict(list), {}
    for split in SPLITS:
        for frame in read_json(os.path.join(folder, f"DTLD_{split}.json"))["images"]:
            session = session_of(frame["image_path"])
            sessions[session].append(frame)
            split_of[session] = split
    for frames in sessions.values():
        frames.sort(key=lambda f: f["time_stamp"])
    return sessions, split_of


def is_relevant(lamp):
    return lamp["attributes"]["relevance"] == "relevant"


def pictogram(lamp):
    return lamp["attributes"]["pictogram"]


def vehicle_group(lamps):
    """The front-facing vehicle lamps at the intersection ahead: (relevant, not relevant)."""
    front = [x for x in lamps if x["attributes"]["direction"] == "front" and pictogram(x) in VEHICLE_PICTOGRAMS]
    relevant = [x for x in front if is_relevant(x)]
    if not relevant:
        return [], []
    height = statistics.median(x["h"] for x in relevant)
    return relevant, [x for x in front if not is_relevant(x) and x["h"] >= SIZE_RATIO * height]


# ------------------------------------------------------------------ the route driven
def pictogram_votes(relevant, others):
    """The routes one frame's arrows allow, or None if they say nothing."""
    allowed, named, informative = set(ROUTES), set(), False
    for lamp in relevant:
        if pictogram(lamp) in ARROW_ROUTES:
            allowed &= ARROW_ROUTES[pictogram(lamp)]
            named |= ARROW_ROUTES[pictogram(lamp)]
            informative = True
    for lamp in others:
        excluded = ARROW_ROUTES.get(pictogram(lamp), set()) - named
        if excluded:
            allowed -= excluded
            informative = True
    return allowed if informative else None


def bearing(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (a["latitude"], a["longitude"], b["latitude"], b["longitude"]))
    y = math.sin(lon2 - lon1) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(lon2 - lon1)
    return math.degrees(math.atan2(y, x))


def metres(a, b):
    dy = math.radians(b["latitude"] - a["latitude"])
    dx = math.radians(b["longitude"] - a["longitude"]) * math.cos(math.radians(a["latitude"]))
    return 6371000.0 * math.hypot(dx, dy)


def turn(frames, following):
    """Degrees (right positive) from the approach to the start of the next session, or None if the two are too far
    apart, or too close for a bearing."""
    last, departure = frames[-1], following[0]
    if departure["time_stamp"] - last["time_stamp"] > GPS_MAX_GAP_S or metres(last, departure) > GPS_MAX_GAP_M:
        return None
    start = next((f for f in frames if metres(f, last) < APPROACH_M), frames[0])
    if metres(start, last) < 8.0 or metres(last, departure) < 5.0:
        return None
    return (bearing(last, departure) - bearing(start, last) + 540.0) % 360.0 - 180.0


def gps_cues(sessions):
    """{session: {"next_session", "turn_deg", "gps_route"}}"""
    drives = defaultdict(list)
    for session, frames in sessions.items():
        drives[session.rsplit("/", 1)[0]].append((frames[0]["time_stamp"], session))
    out = {}
    for drive in drives.values():
        ordered = [session for _, session in sorted(drive)]
        for session, following in zip_longest(ordered, ordered[1:]):
            degrees = turn(sessions[session], sessions[following]) if following else None
            route = None
            if degrees is not None:
                if abs(degrees) <= STRAIGHT_DEG:
                    route = "straight"
                elif TURN_DEG[0] <= abs(degrees) <= TURN_DEG[1]:
                    route = "right" if degrees > 0 else "left"
            out[session] = {
                "next_session": following,
                "turn_deg": None if degrees is None else round(degrees, 1),
                "gps_route": route,
            }
    return out


def decide(allowed, gps):
    """The routes the pictograms allow and the route of the GPS cue -> (route or None, confidence)."""
    if len(allowed) == 1:
        (route,) = allowed
        return route, "medium" if gps is None else "high" if gps == route else "conflict"
    if not allowed:
        return gps, "conflict"
    if gps in allowed:
        return gps, "medium" if len(allowed) < 3 else "low"
    if gps is not None:
        return None, "conflict"
    return ("straight" if "straight" in allowed else None), "low"


# ------------------------------------------------------------------ the lamps of every route
def image_class(lamps):
    """DTLD's frame label: RR (a relevant light is red or yellow), RG (green), NoR (none)."""
    states = {x["attributes"]["state"] for x in lamps}
    return "RR" if states & RED else "RG" if "green" in states else "NoR"


def lamps_for(route, relevant, others):
    """The lamps of the vehicle group that serve ``route``, or None if the group has none."""
    group = relevant + others
    arrows = [x for x in group if route in ARROW_ROUTES.get(pictogram(x), ())]
    arrows = [
        x for x in arrows if x in relevant
    ] or arrows  # keep the annotator's lane where one of their arrows serves the route
    circles = [x for x in group if pictogram(x) == "circle"]
    kept = [x for x in circles if x in relevant]
    if not arrows:
        circles = kept or circles
    elif any(x in relevant for x in arrows):
        circles = kept  # DTLD often marks an arrow and its circle
    else:
        circles = []  # the route has a head the annotator did not use: the circles serve another route
    return (arrows + circles) or None


def counterfactuals(lamps, relevant, others):
    """{route: {"rel_ids", "cls"} or None}: the relevant lamps and the frame label if the vehicle drove each route.
    Relevant lamps outside the vehicle group (pedestrian, unknown pictogram, ...) stay as annotated."""
    outside = [x for x in lamps if is_relevant(x) and x not in relevant]
    out = {}
    for route in ROUTES:
        serving = lamps_for(route, relevant, others) if relevant else None
        out[route] = (
            None
            if serving is None
            else {"rel_ids": sorted({x["unique_id"] for x in serving + outside}), "cls": image_class(serving + outside)}
        )
    return out


# ------------------------------------------------------------------ every session
def label_session(frames, split, gps, route_given):
    """One session -> ({image stem: frame record}, session record). route_given: the reviewed route, or None."""
    groups = [vehicle_group(f["labels"]) for f in frames]
    votes = [v for g in groups if (v := pictogram_votes(*g)) is not None]
    exclusions = Counter(route for v in votes for route in set(ROUTES) - v)
    allowed = {r for r in ROUTES if exclusions[r] <= EXCLUDED_SHARE * len(votes)}
    route, confidence = (route_given, "manual") if route_given else decide(allowed, gps["gps_route"])
    records = {}
    for frame, group in zip(frames, groups, strict=True):
        annotated = [x for x in frame["labels"] if is_relevant(x)]
        by_route = counterfactuals(frame["labels"], *group)
        label = image_class(annotated)
        driven = by_route.get(route)
        records[stem(frame["image_path"])] = {
            "split": split,
            "session": session_of(frame["image_path"]),
            "route": route,
            "confidence": confidence,
            "orig_cls": label,
            "rule_ok": None if driven is None else set(driven["rel_ids"]) == {x["unique_id"] for x in annotated},
            "route_matters": len({label} | {c["cls"] for c in by_route.values() if c}) > 1,
            "counterfactual": by_route,
        }
    session = {
        "split": split,
        "route": route,
        "confidence": confidence,
        "pictogram_allowed": sorted(allowed),
        "pictogram_informative_frames": len(votes),
        "pictogram_exclusions": dict(exclusions),
        "gps_turn_deg": gps["turn_deg"],
        "gps_route": gps["gps_route"],
        "next_session": gps["next_session"],
        "n_frames": len(frames),
        "frames_route_matters": sum(r["route_matters"] for r in records.values()),
        "frames_rule_mismatch": sum(r["rule_ok"] is False for r in records.values()),
    }
    return records, session


def summary(sessions, frames):
    for split in SPLITS:
        ss = [s for s in sessions.values() if s["split"] == split]
        ff = [f for f in frames.values() if f["split"] == split]
        both = [s for s in ss if len(s["pictogram_allowed"]) == 1 and s["gps_route"]]
        print(f"[{split}] {len(ss)} sessions, {len(ff)} frames")
        print("  route:", dict(Counter(s["route"] for s in ss)))
        print("  confidence:", dict(Counter(s["confidence"] for s in ss)))
        print("  sessions where the route changes a label:", sum(s["frames_route_matters"] > 0 for s in ss))
        print("  frames where the route changes the label:", sum(f["route_matters"] for f in ff))
        print("  rule_ok:", dict(Counter(f["rule_ok"] for f in ff)))
        agree = sum(s["pictogram_allowed"][0] == s["gps_route"] for s in both)
        print(f"  pictograms and GPS agree: {agree} / {len(both)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--labels", default=os.path.join(DATASETS, "DTLD", "v2.0"), help="folder of DTLD_train.json and DTLD_test.json"
    )
    ap.add_argument("--out", default=os.path.join(DATASETS, "DTLD_route"))
    ap.add_argument("--overrides", help="exported review: its routes replace the inferred ones")
    args = ap.parse_args()

    reviews = read_json(args.overrides)["reviews"] if args.overrides else {}
    sessions, split_of = read_sessions(args.labels)
    gps = gps_cues(sessions)
    frame_records, session_records = {}, {}
    for session, frames in sessions.items():
        reviewed = reviews.get(session, {}).get("route")
        records, session_records[session] = label_session(
            frames, split_of[session], gps[session], reviewed if reviewed in ROUTES else None
        )
        frame_records.update(records)
    write_json(os.path.join(args.out, "route_frames.json"), {"frames": frame_records}, indent=None)
    write_json(os.path.join(args.out, "route_sessions.json"), {"sessions": session_records})
    summary(session_records, frame_records)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
