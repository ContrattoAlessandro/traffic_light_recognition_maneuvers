"""Run a trained model on a video and write a copy with its predictions drawn (qualitative: videos have no labels).

Per frame, as in the evaluation: squeeze to the model's square input, score threshold, class-agnostic NMS 0.5, then
a traffic rule on the lights the model assigns to the junction (``--rule junction``, German convention, or ``us``).
Nothing is smoothed over time. Junction lights get a box in their color, labelled "pictogram | color score";
other lights (another junction, pedestrian / bicycle / tram signals) a thin grey box. A side panel shows the
per-maneuver colors and zooms on up to 6 junction lights. Also writes <out>.jsonl with every frame's detections.

For the baseline M (a run trained with ``--moves``) each light is labelled with the maneuvers M assigns it (S, L, R,
G = generic, U = U-turn), "relevant" plays the role of "junction", and M's own decoder (``dtsu.moves.assign_scored``)
gives the per-maneuver colors: German convention for the right turn under ``--rule junction``, US under ``--rule us``.

Example: python scripts/run_video.py clip.mp4 --run runs/R --epoch 2 --threshold 0.35 --out runs/R/clip.mp4
         python scripts/run_video.py clip.mp4 --run runs/M --epoch 1 --threshold 0.25 --device cpu --out runs/M/clip.mp4
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from dtsu import DIRECTIONS
from dtsu.predictor import Predictor

BGR = {"red": (60, 60, 235), "yellow": (0, 200, 245), "green": (80, 200, 40), "none": (110, 110, 110)}
PICTO_TEXT = {
    "circle": "circle",
    "arrow_left": "left arrow",
    "arrow_right": "right arrow",
    "arrow_straight": "straight arrow",
    "arrow_straight_left": "straight+left arrow",
    "arrow_straight_right": "straight+right arrow",
    "unknown": "unknown",
    "other": "ped/bike/tram",
}
PANEL, ZOOM = 300, 132


# ------------------------------------------------------------------ drawing
def put(img, s, org, color, scale=0.5):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def label(img, s, org, color, scale):
    """Text on a black background."""
    (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 2, y - h - 4), (x + w + 2, y + 3), (0, 0, 0), -1)
    put(img, s, org, color, scale)


def light_text(light):
    return PICTO_TEXT[light.picto] if light.picto is not None else light.letters()


def draw_lights(frame, lights):
    img = frame.copy()
    for light in sorted(lights, key=lambda x: x.used):
        x1, y1, x2, y2 = map(int, light.box)
        if not light.used:
            cv2.rectangle(img, (x1, y1), (x2, y2), (170, 170, 170), 1)
            continue
        cv2.rectangle(img, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), BGR[light.color], 2)
        label(
            img, f"{light_text(light)} | {light.color} {light.score:.2f}", (x1, max(y1 - 6, 14)), BGR[light.color], 0.42
        )
    return img


def draw_panel(frame, lights, colors, t, caption):
    """The side panel: time, per-maneuver colors, number of lights, and close-ups of the six best junction lights."""
    h, w = frame.shape[:2]
    panel = np.full((h, PANEL, 3), 24, np.uint8)
    put(panel, f"t = {t:6.2f} s", (12, 26), (220, 220, 220), 0.55)
    put(panel, caption, (12, 48), (160, 160, 160), 0.42)
    for n, d in enumerate(DIRECTIONS):
        y = 66 + n * 38
        cv2.rectangle(panel, (12, y), (PANEL - 12, y + 30), BGR[colors[d]], -1)
        put(
            panel,
            f"{d}: {colors[d]}",
            (22, y + 21),
            (0, 0, 0) if colors[d] in ("yellow", "green") else (255, 255, 255),
            0.6,
        )
    used = [x for x in lights if x.used]
    put(panel, f"junction {len(used)}, other {len(lights) - len(used)}", (12, 236), (200, 200, 200), 0.45)
    for n, light in enumerate(sorted(used, key=lambda x: -x.score)[:6]):
        x1, y1, x2, y2 = light.box
        cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1, 6) * 2.4
        left, top = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
        crop = frame[top : int(min(cy + side / 2, h)), left : int(min(cx + side / 2, w))]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (ZOOM, ZOOM), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(crop, (0, 0), (ZOOM - 1, ZOOM - 1), BGR[light.color], 3)
        px, py = 12 + (n % 2) * (ZOOM + 12), 250 + (n // 2) * (ZOOM + 24)
        if py + ZOOM + 20 > h:
            break
        panel[py : py + ZOOM, px : px + ZOOM] = crop
        put(panel, light_text(light), (px, py + ZOOM + 15), (220, 220, 220), 0.42)
    return panel


# ------------------------------------------------------------------ reading and writing
def light_record(light):
    """A light as ``scripts/compare_videos.py`` reads it from the .jsonl file."""
    own = (
        {"moves": None if light.moves is None else sorted(light.moves), "relevant": light.used}
        if light.picto is None
        else {"picto": light.picto, "junction": light.used}
    )
    return {**own, "color": light.color, "score": round(light.score, 3), "box": [round(v, 1) for v in light.box]}


def read_batches(capture, size):
    """The video's frames (BGR arrays), ``size`` at a time."""
    while True:
        frames = []
        while len(frames) < size:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        if not frames:
            return
        yield frames


def open_writer(path, fps, size):
    """An H.264 writer where OpenCV has one, else MPEG-4."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
    raise SystemExit(f"cannot write {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video")
    ap.add_argument("--run", required=True, help="training folder of R or of M")
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--rule", choices=("junction", "us"), default="junction")
    ap.add_argument("--out", required=True, help="the annotated video; the detections go next to it, as .jsonl")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    model = Predictor(args.run, args.epoch, args.threshold, args.device)
    capture = cv2.VideoCapture(args.video)
    fps = capture.get(cv2.CAP_PROP_FPS)
    width, height, total = (
        int(capture.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT)
    )
    caption = f"{Path(args.run).name}, {args.rule} rule, thr {args.threshold}"
    print(f"{width}x{height} @ {fps} fps, {total} frames, {caption}", flush=True)
    writer = open_writer(args.out, fps, (width + PANEL, height))
    n = 0
    with open(Path(args.out).with_suffix(".jsonl"), "w", encoding="utf-8", newline="\n") as log:
        for frames in read_batches(capture, args.batch):
            images = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
            for frame, lights in zip(frames, model.lights(images), strict=True):
                colors = model.maneuvers(lights, args.rule)
                writer.write(
                    np.hstack([draw_lights(frame, lights), draw_panel(frame, lights, colors, n / fps, caption)])
                )
                log.write(
                    json.dumps(
                        {
                            "frame": n,
                            "t": round(n / fps, 3),
                            "directions": colors,
                            "detections": [light_record(x) for x in lights],
                        }
                    )
                    + "\n"
                )
                n += 1
            if n % 600 < args.batch:
                print(f"{n}/{total}", flush=True)
    writer.release()
    print("wrote", args.out, n, "frames")


if __name__ == "__main__":
    main()
