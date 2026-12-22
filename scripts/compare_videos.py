"""Compare two models on the same video (outputs of ``scripts/run_video.py``).

Writes the frame counts, where their straight color disagrees, a sheet of sample frames side by side and, optionally, a
side-by-side video. Qualitative: videos have no labels.

Works for R (factorized, "junction" lights) and M ("relevant" lights) alike. Sample frames are the middles of the
longest runs of disagreement on the straight maneuver, plus one frame where both agree on a color.

Usage: python scripts/compare_videos.py runs/awsim/AWSIM_cam_picto_R runs/awsim/AWSIM_cam_M --names R M \\
           --out runs/awsim/AWSIM_cam_R_vs_M [--video]
(each input is a path without extension: <path>.mp4 and <path>.jsonl)
"""

import argparse
from collections import Counter

import cv2
import numpy as np

from dtsu import DIRECTIONS
from dtsu.jsonio import read_jsonl, write_json


def used(d):
    """Whether the decoder reads this detection: a junction light (R) or a relevant one (M)."""
    return d.get("junction", d.get("relevant", False))


def counts(frames):
    lights = [[d for d in f["detections"] if used(d)] for f in frames]
    return {
        "frames": len(frames),
        "frames_with_any_detection": sum(bool(f["detections"]) for f in frames),
        "frames_with_used_light": sum(map(bool, lights)),
        "detections": sum(len(f["detections"]) for f in frames),
        "used_detections": sum(map(len, lights)),
        "used_by_color": dict(Counter(d["color"] for ls in lights for d in ls)),
        **{m: dict(Counter(f["directions"][m] for f in frames)) for m in DIRECTIONS},
    }


def consecutive(indices):
    """Sorted frame indices -> their runs of consecutive frames."""
    runs = []
    for i in indices:
        if runs and i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def compare(a, b, names, samples):
    """The counts of both models, their disagreements per maneuver, and the frames to show."""
    out = {name: counts(frames) for name, frames in zip(names, (a, b), strict=True)}
    differ = {
        m: [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x["directions"][m] != y["directions"][m]]
        for m in DIRECTIONS
    }
    for m, frames in differ.items():
        out[f"{m}_disagree"] = len(frames)
        pairs = Counter((a[i]["directions"][m], b[i]["directions"][m]) for i in frames)
        out[f"{m}_disagree_pairs ({names[0]}->{names[1]})"] = {f"{x}->{y}": n for (x, y), n in pairs.most_common()}
    runs = sorted(consecutive(differ["straight"]), key=len, reverse=True)
    agree = [
        i
        for i in range(len(a) // 2, len(a))
        if a[i]["directions"]["straight"] == b[i]["directions"]["straight"] != "none"
    ]
    out["sample_frames"] = sorted(r[len(r) // 2] for r in runs[: samples - 1]) + agree[:1]
    out["longest_disagreement_runs (frames)"] = [len(r) for r in runs[:10]]
    return out


def titled_frame(video, i, title):
    video.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, im = video.read()
    if not ok:
        raise SystemExit(f"cannot read frame {i}")
    cv2.rectangle(im, (0, 0), (260, 34), (0, 0, 0), -1)
    cv2.putText(im, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return im


def write_sheet(path, videos, names, frames):
    rows = [
        np.hstack([titled_frame(v, i, f"{name}  frame {i}") for v, name in zip(videos, names, strict=True)])
        for i in frames
    ]
    width = min(r.shape[1] for r in rows)
    sheet = cv2.resize(np.vstack([r[:, :width] for r in rows]), None, fx=0.6, fy=0.6)
    cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def write_side_by_side(path, videos, n):
    """The two videos next to each other, at 3/4 of their size (even sides, as the codec needs)."""
    writer = None
    for v in videos:
        v.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for _ in range(n):
        images = [v.read()[1] for v in videos]
        if any(im is None for im in images):
            break
        h = min(im.shape[0] for im in images)
        row = np.hstack([cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h)) for im in images])
        row = cv2.resize(row, (int(row.shape[1] * 0.75) // 2 * 2, int(row.shape[0] * 0.75) // 2 * 2))
        if writer is None:
            fps = videos[0].get(cv2.CAP_PROP_FPS)
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (row.shape[1], row.shape[0]))
        writer.write(row)
    if writer is not None:
        writer.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", help="output of scripts/run_video.py for the first model, without extension")
    ap.add_argument("b", help="the same for the second model")
    ap.add_argument("--names", nargs=2, default=("A", "B"))
    ap.add_argument("--out", required=True, help="prefix of <out>_counts.json, <out>_sample.jpg and <out>.mp4")
    ap.add_argument("--samples", type=int, default=5, help="frames of the sheet")
    ap.add_argument("--video", action="store_true", help="also write the two videos side by side")
    args = ap.parse_args()

    a, b = (read_jsonl(p + ".jsonl") for p in (args.a, args.b))
    n = min(len(a), len(b))
    out = compare(a[:n], b[:n], args.names, args.samples)
    for k, v in out.items():
        print(k, v)
    write_json(args.out + "_counts.json", out)
    videos = [cv2.VideoCapture(p + ".mp4") for p in (args.a, args.b)]
    write_sheet(args.out + "_sample.jpg", videos, args.names, out["sample_frames"])
    if args.video:
        write_side_by_side(args.out + ".mp4", videos, n)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
