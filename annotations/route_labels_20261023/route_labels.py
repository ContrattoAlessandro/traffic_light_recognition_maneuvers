"""Infer the planned route for DTLD frames and derive counterfactual relevance labels.

Two independent cues:
  A. pictograms: a relevant arrow names the route; a comparable-size non-relevant
     arrow excludes its route. Votes are pooled over the session (one session =
     one intersection approach, so the route is constant).
  B. GPS: bearing of the approach vs. bearing from the last frame to the start of
     the next session in the same route folder (the departure direction).

For every frame and every route in (left, straight, right) the relevant lamp set is
re-derived with a simple German-intersection rule: lamps with an arrow for that
route are relevant; with no such arrow, the circles serve it. Applying the rule to
the inferred route must reproduce the annotator's set (`rule_ok`), otherwise the
frame's counterfactuals are not trusted.

Usage:
  python experiments/route_labels_20261023/route_labels.py
  python experiments/route_labels_20261023/route_labels.py --overrides review_export.json
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROUTES = ("left", "straight", "right")
ARROW_ROUTES = {
    "arrow_left": {"left"},
    "arrow_right": {"right"},
    "arrow_straight": {"straight"},
    "arrow_straight_left": {"straight", "left"},
}
VEHICLE_PICS = set(ARROW_ROUTES) | {"circle"}
RED = {"red", "yellow", "red_yellow"}
SIZE_RATIO = 0.6  # non-relevant lamp counts as "same intersection" if h >= ratio * median relevant h
EXCLUDE_FRAC = 0.2  # route is excluded for a session if > this fraction of informative frames exclude it
GPS_MAX_GAP_S = 20.0
GPS_MAX_JUMP_M = 150.0


def seq_of(p: str) -> str:
    return "/".join(p.replace("\\", "/").lstrip("./").split("/")[:-1])


def stem(p: str) -> str:
    return os.path.basename(p).rsplit(".", 1)[0]


def image_class(states: set[str]) -> str:
    if states & RED:
        return "RR"
    if "green" in states:
        return "RG"
    return "NoR"


def bearing(a: dict, b: dict) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a["latitude"], a["longitude"], b["latitude"], b["longitude"]))
    y = math.sin(lo2 - lo1) * math.cos(la2)
    x = math.cos(la1) * math.sin(la2) - math.sin(la1) * math.cos(la2) * math.cos(lo2 - lo1)
    return math.degrees(math.atan2(y, x))


def metres(a: dict, b: dict) -> float:
    dy = math.radians(b["latitude"] - a["latitude"])
    dx = math.radians(b["longitude"] - a["longitude"]) * math.cos(math.radians(a["latitude"]))
    return 6371000.0 * math.hypot(dx, dy)


def vehicle_group(labels: list[dict]) -> tuple[list[dict], list[dict]]:
    """Front-facing vehicle lamps at the ego intersection: (relevant, non-relevant)."""
    front = [l for l in labels if l["attributes"]["direction"] == "front" and l["attributes"]["pictogram"] in VEHICLE_PICS]
    rel = [l for l in front if l["attributes"]["relevance"] == "relevant"]
    if not rel:
        return [], []
    h_ref = statistics.median(l["h"] for l in rel)
    nrel = [l for l in front if l["attributes"]["relevance"] != "relevant" and l["h"] >= SIZE_RATIO * h_ref]
    return rel, nrel


def pictogram_cue(rel: list[dict], nrel: list[dict]) -> tuple[set[str], bool]:
    """Routes allowed by this frame, and whether the frame was informative."""
    allowed, informative = set(ROUTES), False
    rel_arrows = set()
    for l in rel:
        pic = l["attributes"]["pictogram"]
        if pic in ARROW_ROUTES:
            allowed &= ARROW_ROUTES[pic]
            rel_arrows |= ARROW_ROUTES[pic]
            informative = True
    for l in nrel:
        pic = l["attributes"]["pictogram"]
        if pic in ARROW_ROUTES:
            excluded = ARROW_ROUTES[pic] - rel_arrows
            if excluded:
                allowed -= excluded
                informative = True
    return allowed, informative


def relevant_for(route: str, rel: list[dict], nrel: list[dict]) -> list[dict] | None:
    group = rel + nrel
    arrows = [l for l in group if route in ARROW_ROUTES.get(l["attributes"]["pictogram"], ())]
    # keep the annotator's lane choice when one of their arrows already serves the route
    arrows = [l for l in arrows if l in rel] or arrows
    circles = [l for l in group if l["attributes"]["pictogram"] == "circle"]
    if arrows:
        # an arrow the annotator used: circles keep their annotation (DTLD often marks both relevant).
        # a dedicated head the annotator did not use: the circles serve another route.
        circles = [l for l in circles if l in rel] if any(l in rel for l in arrows) else []
    else:
        circles = [l for l in circles if l in rel] or circles
    return (arrows + circles) or None


def gps_turn(sessions: dict[str, list[dict]]) -> dict[str, dict]:
    by_route = collections.defaultdict(list)
    for s, frames in sessions.items():
        by_route[s.rsplit("/", 1)[0]].append((frames[0]["time_stamp"], s))
    out = {}
    for items in by_route.values():
        items.sort()
        for (_, s), (_, s_next) in zip(items, items[1:] + [(None, None)]):
            v = sessions[s]
            rec = {"next_session": s_next, "turn_deg": None, "gps_route": None}
            out[s] = rec
            if s_next is None:
                continue
            w = sessions[s_next]
            gap = w[0]["time_stamp"] - v[-1]["time_stamp"]
            if gap > GPS_MAX_GAP_S or metres(v[-1], w[0]) > GPS_MAX_JUMP_M:
                continue
            start = next((f for f in v if metres(f, v[-1]) < 40.0), v[0])
            if metres(start, v[-1]) < 8.0 or metres(v[-1], w[0]) < 5.0:
                continue
            dl = (bearing(v[-1], w[0]) - bearing(start, v[-1]) + 540.0) % 360.0 - 180.0
            rec["turn_deg"] = round(dl, 1)
            if abs(dl) <= 25.0:
                rec["gps_route"] = "straight"
            elif 45.0 <= abs(dl) <= 150.0:
                rec["gps_route"] = "right" if dl > 0 else "left"
    return out


def decide(allowed: set[str], gps: str | None) -> tuple[str | None, str]:
    if len(allowed) == 1:
        (r,) = allowed
        if gps is None:
            return r, "medium"
        return (r, "high") if gps == r else (r, "conflict")
    if not allowed:
        return gps, "conflict"
    if gps in allowed:
        return gps, "medium" if len(allowed) < 3 else "low"
    if gps is not None:
        return None, "conflict"
    return ("straight" if "straight" in allowed else None), "low"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=REPO / "datasets/DTLD/v2.0")
    ap.add_argument("--out", type=Path, default=REPO / "datasets/DTLD_route")
    ap.add_argument("--overrides", type=Path, help="review export JSON; its route verdicts replace inferred routes")
    args = ap.parse_args()

    split_of, frames_all = {}, []
    for split in ("train", "test"):
        for im in json.load(open(args.labels / f"DTLD_{split}.json"))["images"]:
            split_of[im["image_path"]] = split
            frames_all.append(im)
    sessions = collections.defaultdict(list)
    for im in frames_all:
        sessions[seq_of(im["image_path"])].append(im)
    for v in sessions.values():
        v.sort(key=lambda f: f["time_stamp"])
    gps = gps_turn(sessions)

    overrides = {}
    if args.overrides:
        for s, rv in json.load(open(args.overrides)).get("reviews", {}).items():
            if rv.get("route") in ROUTES:
                overrides[s] = rv["route"]

    frame_out, session_out = {}, {}
    for s, frames in sessions.items():
        groups = [vehicle_group(f["labels"]) for f in frames]
        excl, informative = collections.Counter(), 0
        for rel, nrel in groups:
            allowed, inf = pictogram_cue(rel, nrel)
            if inf:
                informative += 1
                excl.update(set(ROUTES) - allowed)
        allowed = {r for r in ROUTES if excl[r] <= EXCLUDE_FRAC * informative} if informative else set(ROUTES)
        g = gps[s]
        route, conf = decide(allowed, g["gps_route"])
        if s in overrides:
            route, conf = overrides[s], "manual"

        matters, rule_bad = 0, 0
        for f, (rel, nrel) in zip(frames, groups):
            orig = image_class({l["attributes"]["state"] for l in f["labels"] if l["attributes"]["relevance"] == "relevant"})
            cf = {}
            for r in ROUTES:
                lamps = relevant_for(r, rel, nrel) if rel else None
                if lamps is None:
                    cf[r] = None
                    continue
                ids = {l["unique_id"] for l in lamps}
                # relevant lamps outside the vehicle group (pedestrian, unknown pictogram, ...) are kept as annotated
                other = [l for l in f["labels"] if l["attributes"]["relevance"] == "relevant" and l not in rel]
                states = {l["attributes"]["state"] for l in lamps + other}
                cf[r] = {"rel_ids": sorted(ids | {l["unique_id"] for l in other}), "cls": image_class(states)}
            rule_ok = None
            if route and cf.get(route):
                rule_ok = set(cf[route]["rel_ids"]) == {l["unique_id"] for l in f["labels"] if l["attributes"]["relevance"] == "relevant"}
            classes = {c["cls"] for c in cf.values() if c}
            route_matters = len(classes | {orig}) > 1
            matters += route_matters
            rule_bad += rule_ok is False
            frame_out[stem(f["image_path"])] = {
                "split": split_of[f["image_path"]],
                "session": s,
                "route": route,
                "confidence": conf,
                "orig_cls": orig,
                "rule_ok": rule_ok,
                "route_matters": route_matters,
                "counterfactual": cf,
            }
        session_out[s] = {
            "split": split_of[frames[0]["image_path"]],
            "route": route,
            "confidence": conf,
            "pictogram_allowed": sorted(allowed),
            "pictogram_informative_frames": informative,
            "pictogram_exclusions": dict(excl),
            "gps_turn_deg": g["turn_deg"],
            "gps_route": g["gps_route"],
            "next_session": g["next_session"],
            "n_frames": len(frames),
            "frames_route_matters": matters,
            "frames_rule_mismatch": rule_bad,
        }

    args.out.mkdir(parents=True, exist_ok=True)
    json.dump({"frames": frame_out}, open(args.out / "route_frames.json", "w"))
    json.dump({"sessions": session_out}, open(args.out / "route_sessions.json", "w"), indent=1)

    for split in ("train", "test"):
        ss = [v for v in session_out.values() if v["split"] == split]
        ff = [v for v in frame_out.values() if v["split"] == split]
        print(f"[{split}] sessions={len(ss)} frames={len(ff)}")
        print("  route:", dict(collections.Counter(v["route"] for v in ss)))
        print("  confidence:", dict(collections.Counter(v["confidence"] for v in ss)))
        print("  sessions where route changes a label:", sum(v["frames_route_matters"] > 0 for v in ss))
        print("  frames where route changes a label:", sum(v["route_matters"] for v in ff))
        print("  frames rule_ok True/False/None:", dict(collections.Counter(v["rule_ok"] for v in ff)))
        both = [v for v in ss if len(v["pictogram_allowed"]) == 1 and v["gps_route"]]
        agree = sum(v["pictogram_allowed"][0] == v["gps_route"] for v in both)
        print(f"  pictogram vs GPS agreement: {agree}/{len(both)}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
