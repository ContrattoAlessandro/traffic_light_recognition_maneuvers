"""A second pass of R on a fixed window of the native image, for small lights.

R squeezes the whole frame to its square input (1280 px), so a small lamp keeps only a few pixels. The crop pass cuts
a window of the frame with the frame's aspect ratio (``ZOOM`` x smaller on each side, the lamp shape distorted as in
training) where small lights usually are, runs R on it, maps its boxes back to the frame and merges them with the
full-frame pass. The window is chosen once per camera from the labelled lights of a tune split (``choose_window``).
"""

import numpy as np
import torch

from .boxes import to_xyxy

ZOOM = 2.0
SMALL_PX = 20  # lamp height below which a light counts as small (as the "under 20 px" pictogram metric)
EDGE = 0.01  # crop detections within this fraction of an inner window edge are cut off by the window: dropped


def choose_window(boxes, size, zoom=ZOOM, small_px=SMALL_PX, step=0.01):
    """The window (normalized x0, y0, x1, y1) of 1/zoom of the frame on each side that holds the most small labelled
    lights entirely. boxes: xyxy pixel boxes of a tune split; size: (w, h). Ties go to the window nearest the center.
    -> (window, share of the small lights it holds, number of small lights)."""
    w, h = size
    b = np.asarray([x for x in boxes if x[3] - x[1] < small_px], dtype=float).reshape(-1, 4) / [w, h, w, h]
    side = 1.0 / zoom
    best = None
    for x0 in np.arange(0.0, 1.0 - side + 1e-9, step):
        for y0 in np.arange(0.0, 1.0 - side + 1e-9, step):
            inside = ((b[:, 0] >= x0) & (b[:, 2] <= x0 + side) & (b[:, 1] >= y0) & (b[:, 3] <= y0 + side)).sum()
            key = (int(inside), -abs(x0 + side / 2 - 0.5) - abs(y0 + side / 2 - 0.5))
            if best is None or key > best[0]:
                best = (
                    key,
                    (round(float(x0), 4), round(float(y0), 4), round(float(x0 + side), 4), round(float(y0 + side), 4)),
                )
    (inside, _), window = best
    return window, inside / max(len(b), 1), len(b)


def inside_window(d, window, edge=EDGE):
    """Detections of the crop pass (frame coordinates) that are not cut by an inner edge of the window."""
    x0, y0, x1, y1 = window
    cx, cy, bw, bh = d["box"].unbind(-1)
    ex, ey = edge * (x1 - x0), edge * (y1 - y0)
    ok = torch.ones(len(cx), dtype=torch.bool)
    if x0 > 0:
        ok &= cx - bw / 2 > x0 + ex
    if x1 < 1:
        ok &= cx + bw / 2 < x1 - ex
    if y0 > 0:
        ok &= cy - bh / 2 > y0 + ey
    if y1 < 1:
        ok &= cy + bh / 2 < y1 - ey
    return ok


def _centers_inside(a, b):
    """[len(a), len(b)]: each box's center lies inside the other box (normalized cxcywh)."""
    xa, xb = to_xyxy(a), to_xyxy(b)

    def inside(c, box):
        return (
            (c[:, None, 0] >= box[None, :, 0])
            & (c[:, None, 0] <= box[None, :, 2])
            & (c[:, None, 1] >= box[None, :, 1])
            & (c[:, None, 1] <= box[None, :, 3])
        )

    return inside(a, xb) & inside(b, xa).T


def merge(full, crop, window, mode="union", thr=None):
    """Full-frame and crop detections of one image in one list.
    - "union": every crop detection is added, and ``dtsu.evaluation.kept`` (threshold + class-agnostic NMS) resolves
      the lights both passes see, so the higher score wins;
    - "add": the full pass keeps every light it finds above ``thr``, with its attributes; a crop detection above
      ``thr`` is added only if no such full-pass detection overlaps it (center criterion)."""
    k = inside_window(crop, window)
    crop = {a: v[k] for a, v in crop.items()}
    if mode == "add":
        c = crop["score"] > thr
        crop = {a: v[c] for a, v in crop.items()}
        f = full["score"] > thr
        if f.any() and len(crop["score"]):
            new = ~_centers_inside(crop["box"], full["box"][f]).any(1)
            crop = {a: v[new] for a, v in crop.items()}
    elif mode != "union":
        raise ValueError(mode)
    return {a: torch.cat([full[a], crop[a]]) for a in full}
