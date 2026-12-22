"""Maneuvers the ego approach allows, from the OpenLane-V2 lane topology (HD map), without any traffic light.

This is a map prior: it uses the annotated lane centerlines of the frame, which a camera-only system does not
have. ``dtsu.rules.apply_topology`` blanks the maneuvers no lane of the ego approach leads to.
"""

from pathlib import Path

import numpy as np

from .jsonio import read_json
from .labels import AHEAD_X, ALIGNED_DEG, SAME_JUNCTION_M, heading, lane_movements, wrap_deg


def info_path(record):
    """The OpenLane-V2 annotation of a frame: <segment>/info/<time>.json for <segment>/image/<camera>/<time>.jpg."""
    image = Path(record["image"])
    return image.parents[2] / "info" / f"{image.stem}.json"


def approach(path):
    """(maneuvers reachable from the ego approach at the nearest junction, x of that junction's start in metres), or
    (None, None) if no junction is ahead."""
    ann = read_json(path)["annotation"]
    lanes = [
        {
            "pts": np.asarray(lane["points"], dtype=np.float64),
            "connector": bool(lane.get("is_intersection_or_connector", False)),
        }
        for lane in ann["lane_centerline"]
    ]
    n = len(lanes)
    lclc = np.asarray(ann["topology_lclc"], dtype=np.int64).reshape(n, n) if n else np.zeros((0, 0), int)
    cands = []
    for i, lane in enumerate(lanes):
        if (
            abs(wrap_deg(heading(lane["pts"], at_end=not lane["connector"]))) < ALIGNED_DEG
            and lane["pts"][-1, 0] > AHEAD_X
        ):
            moves, stop = lane_movements(i, lanes, lclc)
            if moves:
                cands.append((stop, moves))
    if not cands:
        return None, None
    near = min(s for s, _ in cands)
    return set().union(*(m for s, m in cands if s <= near + SAME_JUNCTION_M)), near


def approach_moves(path):
    """Maneuvers reachable from the ego approach at the nearest junction; None if no junction is ahead."""
    return approach(path)[0]


def topology_masks(records):
    """Per OpenLane-V2 label record: the allowed maneuvers (or None)."""
    return [approach_moves(info_path(r)) for r in records]
