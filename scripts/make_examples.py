"""Qualitative examples: R and the baseline M side by side on the same frames, in and out of distribution.

Frames are drawn at random (seed 0) from each set, without looking at either model's output:
- in distribution: OpenLane-V2 A val and B val (US rule), DTLD test (route labels, German rule);
- out of distribution: LISA test (day, night), S2TLD 1920x1080, VZC-TLD (US rule; no per-maneuver labels, VZC has
  an image label: relevant red/yellow = stop, relevant green = go).
Each row shows the same crop around the labelled lights twice: R (pictogram, junction flag and color per light, then
the traffic rule) and M (the maneuvers it assigns to each light, then its decoder). Thick boxes are lights the model
uses for the decision (R: junction lights; M: relevant lights), thin ones are lights it ignores; thin white boxes are
the labelled lights. Under each panel: the per-maneuver colors of the model and of the ground truth.

Runs on the CPU by default, so it can run while the GPU trains.
  python scripts/make_examples.py --without-dtld --out docs/examples    # DTLD images may not be redistributed
  python scripts/make_examples.py --columns 2 --text-scale 2.3 --out Paper/figures    # text readable in print
  python scripts/make_examples.py --false-go results/false_go_causes.json --text-scale 2.3 --out Thesis/figures
"""

import argparse
import os
import random

import torch
from PIL import Image, ImageDraw, ImageFont

from dtsu import DIRECTIONS, sources
from dtsu.cli import PUBLISHED, read_run
from dtsu.evaluation import dtld_set
from dtsu.jsonio import read_json
from dtsu.moves_evaluation import common_dtld_frames, dtld_sets
from dtsu.predictor import Predictor

RGB = {"red": (230, 40, 40), "yellow": (250, 200, 0), "green": (40, 200, 70), "none": (120, 120, 120)}
PICTO_SHORT = {
    "circle": "O",
    "arrow_left": "←",
    "arrow_right": "→",
    "arrow_straight": "↑",
    "arrow_straight_left": "↑←",
    "arrow_straight_right": "↑→",
    "unknown": "?",
    "other": "ped",
}
IN, OUT = "in distribution", "out of distribution"
DTLD_TEST = "DTLD test"
PANEL_W, GAP = 720, 12

# the errors drawn with --false-go: (cell, cause, caption)
CAUSE_ROWS = (
    ("A_val", "not_found", "light not found"),
    ("A_val", "called_not_relevant", "light judged not for the ego vehicle"),
    ("B_val", "not_found", "light not found"),
    ("DTLD_route", "decoder_chose_another", "the rule chooses otherwise"),
)


# ------------------------------------------------------------------ the frames
def openlane_frame(subset, r):
    return {
        "set": f"OpenLane-V2 {subset} val",
        "domain": IN,
        "rule": "us",
        "side": r["traffic_side"],
        "path": r["image"],
        "truth": r["color"],
        "boxes": [b["box"] for b in r["boxes"] if b["relevant"]],
        "id": f"{r['segment_id']} {r['timestamp']}",
    }


def dtld_frame(r):
    return {
        "set": DTLD_TEST,
        "domain": IN,
        "rule": "junction",
        "side": "right",
        "path": r["image"],
        "truth": r["color"],
        "boxes": [b["box"] for b in r["boxes"] if b["relevant"]],
        "id": os.path.basename(r["image"]),
    }


def ood_frame(it, name, note="no per-maneuver labels"):
    return {
        "set": name,
        "domain": OUT,
        "rule": "us",
        "side": "right",
        "path": it["path"],
        "truth": None,
        "note": note,
        "boxes": [b for b, c in zip(it["boxes"].tolist(), it["color"], strict=True) if c],
        "id": os.path.basename(it["path"]),
    }


def in_domain_records():
    """The kept frames of A val and B val, and the DTLD test frames R and M are compared on."""
    openlane, route = sources.openlane_sets(), dtld_sets()[1]
    return {
        **{n: sources.load_records(*openlane[n]) for n in ("A_val", "B_val")},
        "DTLD_route": [route[i] for i in common_dtld_frames(route, dtld_set("test"))],
    }


def random_frames(seed):
    rng = random.Random(seed)
    records = in_domain_records()
    out = [openlane_frame(s, r) for s in ("A", "B") for r in rng.sample(records[f"{s}_val"], 2)]
    out += [dtld_frame(r) for r in rng.sample(records["DTLD_route"], 2)]
    lisa = sources.lisa_test()
    for group in ("day", "night"):
        out.append(
            ood_frame(
                rng.choice([it for it in lisa if it["group"] == group and any(it["color"])]), f"LISA test ({group})"
            )
        )
    out.append(
        ood_frame(
            rng.choice([it for it in sources.s2tld() if it["group"] == "1920x1080" and any(it["color"])]),
            "S2TLD 1920x1080",
        )
    )
    notes = {"RR": "relevant light red / yellow: stop", "RG": "relevant light green: go"}
    vzc = rng.choice([it for it in sources.vzc() if it["label"] in notes])
    return [*out, ood_frame(vzc, "VZC-TLD", notes[vzc["label"]])]


def false_go_frames(path):
    """The frames of ``scripts/false_go_causes.py``'s examples, titled with the cause of R's error."""
    examples, records = read_json(path)["examples"], in_domain_records()
    out = []
    for cell, cause, caption in CAUSE_ROWS:
        (r,) = (r for r in records[cell] if os.path.basename(r["image"]) == examples[cell][cause])
        frame = dtld_frame(r) if cell == "DTLD_route" else openlane_frame(cell[0], r)
        out.append({**frame, "title": f"{frame['set']}  |  {caption}"})
    return out


# ------------------------------------------------------------------ drawing
def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def crop_box(boxes, size):
    """The part of an image of ``size`` to show: its labelled lights with a margin, at least 45% of the width."""
    w, h = size
    boxes = boxes or [[w * 0.4, h * 0.2, w * 0.6, h * 0.4]]
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    cw = min(w, max((x2 - x1) * 2.5, 0.45 * w, 320))
    ch = min(h, cw * 0.62)
    left = min(max((x1 + x2) / 2 - cw / 2, 0), w - cw)
    top = min(max((y1 + y2) / 2 - ch / 2, 0), h - ch)
    return left, top, left + cw, top + ch


def light_text(light):
    if light.picto is not None:
        return PICTO_SHORT[light.picto]
    return light.letters() if light.used else "x"


def fitted_font(draw, text, size, width):
    """The font of a size, or the largest smaller one that keeps the text within ``width`` pixels."""
    while draw.textlength(text, font=font(size)) > width:
        size -= 1
    return font(size)


def chips(draw, y, label, colors, k):
    """One line of the caption: the color of every maneuver."""
    draw.text((60 * k, y), label, fill=(20, 20, 20), font=font(14 * k))
    x = 116 * k
    step = min(110 * k, (PANEL_W - x) / len(DIRECTIONS))
    for d in DIRECTIONS:
        c = colors[d]
        draw.rectangle([x, y + k, x + step - 6, y + 21 * k], fill=RGB[c])
        ink = (255, 255, 255) if c != "yellow" else (0, 0, 0)
        draw.text((x + 5, y + 2 * k), f"{d[0].upper()}: {c}", fill=ink, font=font(14 * k))
        x += step


def panel(img, frame, model, lights, decision, window, k):
    """The crop with one model's lights, over its maneuver colors and those of the ground truth; k: text scale."""
    left, top, right, bottom = window
    s = PANEL_W / (right - left)
    crop = img.crop((int(left), int(top), int(right), int(bottom))).resize((PANEL_W, int((bottom - top) * s)))
    draw, f = ImageDraw.Draw(crop), font(15 * k)

    def scaled(b):
        return [(b[0] - left) * s, (b[1] - top) * s, (b[2] - left) * s, (b[3] - top) * s]

    for b in frame["boxes"]:
        draw.rectangle(scaled(b), outline=(255, 255, 255), width=1)
    for light in lights:
        b, color, text = scaled(light.box), RGB[light.color], light_text(light)
        if b[2] < 0 or b[0] > PANEL_W or b[3] < 0 or b[1] > crop.height:
            continue
        draw.rectangle([b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2], outline=color, width=4 if light.used else 1)
        y = b[1] - 3 - 19 * k  # the text goes above the box, or below it at the top of the crop
        if y < 0:
            y = b[3] + 4
        draw.rectangle([b[0] - 2, y, b[0] + draw.textlength(text, font=f) + 4, y + 19 * k], fill=(0, 0, 0))
        draw.text((b[0] + 1, y + 1), text, fill=color, font=f)
    strip = Image.new("RGB", (PANEL_W, round(62 * k)), (245, 245, 245))
    draw = ImageDraw.Draw(strip)
    draw.text((8, 4), model, fill=(20, 20, 20), font=font(16 * k))
    chips(draw, 4 * k, "model", decision, k)
    if frame["truth"] is not None:
        chips(draw, 33 * k, "truth", frame["truth"], k)
    else:
        note, f = "truth: " + frame["note"], font(14 * k)
        x = min(116 * k, PANEL_W - 8 - draw.textlength(note, font=f))
        draw.text((x, 35 * k), note, fill=(60, 60, 60), font=f)
    out = Image.new("RGB", (PANEL_W, crop.height + strip.height), (255, 255, 255))
    out.paste(crop, (0, 0))
    out.paste(strip, (0, crop.height))
    return out


def example(frame, models, k=1):
    """One example: a title over the panels of the models; k: text scale."""
    head = round(34 * k)
    with Image.open(frame["path"]) as im:
        img = im.convert("RGB")
    window = crop_box(frame["boxes"], img.size)
    panels = []
    for name, model in models.items():
        (lights,) = model.lights([img])
        decision = model.maneuvers(lights, frame["rule"], frame["side"])
        panels.append(panel(img, frame, name, lights, decision, window, k))
    out = Image.new("RGB", (len(panels) * (PANEL_W + GAP) - GAP, max(p.height for p in panels) + head), (255, 255, 255))
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, 0, out.width, head - 4], fill=(40, 60, 110) if frame["domain"] == IN else (120, 50, 30))
    title = frame.get("title", f"{frame['set']}  |  {frame['domain']}  |  {frame['id']}")
    draw.text((8, 6 * k), title, fill=(255, 255, 255), font=fitted_font(draw, title, 17 * k, out.width - 16))
    for i, p in enumerate(panels):
        out.paste(p, (i * (PANEL_W + GAP), head))
    return out


def sheet(examples, columns, gap=10, column_gap=24):
    """The examples on one image, in columns filled from the top."""
    rows = -(-len(examples) // columns)
    stacks = [examples[i : i + rows] for i in range(0, len(examples), rows)]
    width = examples[0].width + column_gap
    out = Image.new(
        "RGB",
        (len(stacks) * width - column_gap, max(sum(e.height + gap for e in stack) for stack in stacks)),
        (255, 255, 255),
    )
    for i, stack in enumerate(stacks):
        y = 0
        for e in stack:
            out.paste(e, (i * width, y))
            y += e.height + gap
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--r", default=PUBLISHED["R"][0], metavar="FILE", help="result file of the run of R")
    ap.add_argument("--m", default=PUBLISHED["M"][0], metavar="FILE", help="result file of the run of M")
    ap.add_argument(
        "--false-go",
        metavar="FILE",
        help="draw the example errors of scripts/false_go_causes.py instead, as examples_false_go.jpg",
    )
    ap.add_argument(
        "--without-dtld", action="store_true", help="leave out the DTLD frames (the images published in docs/examples)"
    )
    ap.add_argument(
        "--columns", type=int, default=1, help="examples side by side on a sheet (the paper's figure uses 2)"
    )
    ap.add_argument(
        "--text-scale",
        type=float,
        default=1,
        help="size of the text: 1 to read on a screen (docs/examples), about 2 for a printed figure",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    models = {
        name: Predictor(r["run"], **r["selection"], device=args.device)
        for name, r in (("R", read_run(args.r)), ("M", read_run(args.m)))
    }
    frames = false_go_frames(args.false_go) if args.false_go else random_frames(args.seed)
    if args.without_dtld:
        frames = [f for f in frames if f["set"] != DTLD_TEST]
    drawn = {IN: [], OUT: []}
    for i, frame in enumerate(frames):
        e = example(frame, models, args.text_scale)
        drawn[frame["domain"]].append(e)
        if not args.false_go:
            e.save(os.path.join(args.out, f"{i:02d}.jpg"), quality=90)
        print(f"{i:02d} {frame['set']}: {frame['id']}", flush=True)
    for domain, examples in drawn.items():
        if examples:
            name = "false_go" if args.false_go else {IN: "in_distribution", OUT: "out_distribution"}[domain]
            sheet(examples, args.columns).save(os.path.join(args.out, f"examples_{name}.jpg"), quality=88)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
