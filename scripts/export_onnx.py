"""Export R to ONNX and build a self-contained hand-off package for Autoware / AWSIM.

    python scripts/export_onnx.py --out runs/onnx_R            # export, golden frames, parity, checksums
    python scripts/export_onnx.py --out runs/onnx_R --no-parity

The package (``--out``) holds:
- ``r_1280_opset17.onnx``: R (the run and epoch of ``results/R.json``) in float32, static input 1x3x1280x1280,
  opset 17 (TensorRT 8.6 and 10.x). Outputs per query, no threshold and no NMS:
  boxes [1,300,4] cxcywh normalized, score [1,300], picto [1,300,8], color [1,300,3], junction [1,300];
- ``model_config.json``: the I/O contract and every constant of the pre- and post-processing;
- ``reference_infer.py``, ``README.md``, ``MODEL.md`` (from ``deploy/``): the torch-free reference pipeline,
  the hand-off notes and how the model works;
- ``golden/``: frames with their exact input tensor, raw ONNX outputs and expected maneuver colors;
- ``parity.json``: ONNX + reference pipeline against the evaluated PyTorch model (bf16, the repository decoder) on
  AWSIM and DTLD test frames, and float32 raw-output differences on the golden frames;
- ``SHA256SUMS.txt``.

The AWSIM recording (``--video``) and R's detections on it (``--video-log``, written by ``scripts/run_video.py``) are
not part of the repository.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from dtsu import DIRECTIONS, sources
from dtsu.boxes import NMS_IOU
from dtsu.cli import PUBLISHED, read_run
from dtsu.jsonio import read_jsonl, write_json
from dtsu.model import MEAN, STD, load_model, run_args
from dtsu.paths import REPO
from dtsu.predictor import Predictor
from dtsu.rules import LAMP_COLORS, PICTOGRAMS

DEPLOY = os.path.join(REPO, "deploy")
sys.path.insert(0, DEPLOY)  # the reference pipeline is one standalone file, not a module of the package
import reference_infer as ref  # noqa: E402

JUNCTION_THRESHOLD = 0.5
RESIZE_METHODS = ("pil", "cv2-area", "cv2-linear")
OUTPUTS = {
    "boxes": "cx, cy, w, h normalized to the input image (0-1)",
    "score": "light probability (sigmoid)",
    "picto": "pictogram probabilities (softmax), order of 'pictograms'",
    "color": "color probabilities (softmax), order of 'colors'",
    "junction": "probability that the light belongs to the junction ahead (sigmoid)",
}


# ------------------------------------------------------------------ the network
class Export(nn.Module):
    """RF-DETR's export graph plus the factorized heads of the last decoder layer, as probabilities."""

    def __init__(self, net):
        super().__init__()
        net.float().eval().export()
        self.net = net

    def forward(self, x):
        boxes, logits = self.net.forward_export(x)[:2]
        attrs = self.net.class_embed.last
        self.net.class_embed.last = None

        def last(t):  # of every decoder layer, or already the last one
            return t[-1] if t.dim() == 4 else t

        return (
            last(boxes),
            last(logits)[..., 0].sigmoid(),
            last(attrs["picto"]).softmax(-1),
            last(attrs["color"]).softmax(-1),
            last(attrs["junction"])[..., 0].sigmoid(),
        )


def export(net, resolution, path, opset):
    """Writes the ONNX file -> the shape of every output."""
    import onnx

    model, x = Export(net).eval(), torch.zeros(1, 3, resolution, resolution, device="cuda")
    with torch.no_grad():
        shapes = [list(t.shape) for t in model(x)]
    torch.onnx.export(
        model,
        (x,),
        path,
        input_names=["image"],
        output_names=list(ref.OUTPUTS),
        export_params=True,
        do_constant_folding=True,
        opset_version=opset,
        dynamo=False,
    )
    onnx.checker.check_model(path)
    print("wrote", path, round(os.path.getsize(path) / 1e6, 1), "MB, output shapes", shapes, flush=True)
    return shapes


def model_config(run, resolution, onnx_name, opset, shapes):
    """The I/O contract and every pre- and post-processing constant, as read by ``deploy/reference_infer.py``."""
    epoch, threshold = run["selection"]["epoch"], run["selection"]["threshold"]
    return {
        "model": "R: factorized RF-DETR Medium, input 1280, trained on DTLD + ATLAS + OpenLane-V2 A/B + BDD100K",
        "onnx": onnx_name,
        "opset": opset,
        "precision": "float32",
        "source_run": run["run"],
        "epoch": epoch,
        "checkpoint_sha256": sha256(os.path.join(run["run"], f"epoch_{epoch}_ema.pth")),
        "resolution": resolution,
        "input": {
            "name": "image",
            "shape": [1, 3, resolution, resolution],
            "dtype": "float32",
            "layout": "NCHW, RGB",
            "preprocessing": "squeeze the whole image to resolution x resolution (no crop, no padding; bilinear with "
            "antialias), scale to 0-1, subtract mean, divide by std",
        },
        "mean": MEAN.flatten().tolist(),
        "std": STD.flatten().tolist(),
        "outputs": {
            name: {"shape": shape, "meaning": meaning}
            for (name, meaning), shape in zip(OUTPUTS.items(), shapes, strict=True)
        },
        "pictograms": PICTOGRAMS,
        "colors": LAMP_COLORS,
        "threshold": threshold,
        "nms_iou": NMS_IOU,
        "junction_threshold": JUNCTION_THRESHOLD,
        "maneuvers": list(DIRECTIONS),
        "rule": "junction rule (German convention): per maneuver the highest-scoring junction arrow pointing that way, "
        "else the highest-scoring junction round light (circle or unknown), else none; 'other' never sets a maneuver",
        "selection": "epoch and threshold chosen on the tune splits (results/R.json), never on a test set",
    }


# ------------------------------------------------------------------ golden frames
def video_frames(path, indices):
    """{frame index: RGB array} of a video."""
    video, out = cv2.VideoCapture(path), {}
    for i in sorted(indices):
        video.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, bgr = video.read()
        if ok:
            out[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return out


def golden_frames(video, video_log):
    """A few AWSIM frames (R's own log picks red / yellow / green / arrow / nothing) plus a DTLD and an OpenLane-V2
    frame -> {name: RGB array}, {AWSIM name: frame index}."""
    log = read_jsonl(video_log)
    picked = {
        f"awsim_straight_{color}": next(e["frame"] for e in log[200:] if e["directions"]["straight"] == color)
        for color in ("red", "yellow", "green")
    }
    picked["awsim_arrow"] = next(
        e["frame"] for e in log if any(d["picto"].startswith("arrow") and d["junction"] for d in e["detections"])
    )
    picked["awsim_none"] = next(e["frame"] for e in log[100:] if e["directions"]["straight"] == "none")
    awsim = video_frames(video, picked.values())
    dtld = [r for r in sources.dtld_records("test") if r["color"]]
    openlane = sources.load_records(*sources.openlane_sets()["A_val"])
    return {
        **{name: awsim[i] for name, i in picked.items()},
        "dtld_test": ref.read_rgb(dtld[len(dtld) // 2]["image"]),
        "openlane_A_val": ref.read_rgb(openlane[100]["image"]),
    }, picked


def write_golden(folder, frames, torch_model, onnx_model, cfg):
    """Every frame with its input tensor, raw outputs and decoded result -> the raw differences ONNX - PyTorch."""
    os.makedirs(folder, exist_ok=True)
    differences = {}
    for name, rgb in frames.items():
        x = ref.preprocess(rgb, cfg, "pil")
        result, outputs = onnx_model(rgb)
        Image.fromarray(rgb).save(os.path.join(folder, name + ".png"))
        np.savez_compressed(os.path.join(folder, name + ".input.npz"), image=x)
        np.savez_compressed(os.path.join(folder, name + ".outputs.npz"), **outputs)
        write_json(
            os.path.join(folder, name + ".json"),
            {
                "image": name + ".png",
                "input": name + ".input.npz",
                "outputs": name + ".outputs.npz",
                "size_wh": [rgb.shape[1], rgb.shape[0]],
                **result,
            },
        )
        with torch.no_grad():
            expected = [t.numpy() for t in torch_model(torch.from_numpy(x))]
        differences[name] = ref.compare_raw(outputs, dict(zip(ref.OUTPUTS, expected, strict=True)), cfg)
        print(name, result["maneuvers"], "| float32 ONNX vs PyTorch:", differences[name], flush=True)
    return differences


# ------------------------------------------------------------------ parity with the evaluated model
def parity(reference, onnx_model, frames):
    """How often the ONNX pipeline gives the maneuver colors of the evaluated model, per resize method.
    frames: pairs (index, RGB array)."""
    agree = {m: dict.fromkeys(DIRECTIONS, 0) for m in RESIZE_METHODS}
    differ = {m: [] for m in RESIZE_METHODS}
    other_count = dict.fromkeys(RESIZE_METHODS, 0)
    n = 0
    for i, rgb in frames:
        n += 1
        (lights,) = reference.lights([Image.fromarray(rgb)])
        expected, n_junction = reference.maneuvers(lights, "junction"), sum(x.used for x in lights)
        for m in RESIZE_METHODS:
            result, _ = onnx_model(rgb, m)
            for d in DIRECTIONS:
                agree[m][d] += result["maneuvers"][d] == expected[d]
            if result["maneuvers"] != expected:
                differ[m].append(i)
            other_count[m] += sum(x["junction"] > JUNCTION_THRESHOLD for x in result["lights"]) != n_junction
    return {
        "frames": n,
        **{
            f"resize_{m}": {
                "agreement_per_maneuver": {d: agree[m][d] / n for d in DIRECTIONS},
                "frames_with_any_maneuver_difference": len(differ[m]),
                "frames_with_different_junction_light_count": other_count[m],
                "differing_frames_first_20": differ[m][:20],
            }
            for m in RESIZE_METHODS
        },
    }


# ------------------------------------------------------------------ checksums
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_checksums(folder, name="SHA256SUMS.txt"):
    """In the format of ``sha256sum -c`` (LF line endings also on Windows)."""
    paths = [os.path.join(d, f) for d, _, files in sorted(os.walk(folder)) for f in sorted(files) if f != name]
    with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(f"{sha256(p)}  {os.path.relpath(p, folder).replace(os.sep, '/')}\n" for p in paths)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="runs/onnx_R")
    ap.add_argument("--result", default=PUBLISHED["R"][0], help="result file of the run to export")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--video", default="data/awsim/AWSIM_cam.mp4", help="AWSIM camera recording")
    ap.add_argument(
        "--video-log", default="runs/awsim/AWSIM_cam_picto_R.jsonl", help="R on it, from scripts/run_video.py"
    )
    ap.add_argument(
        "--no-parity", action="store_true", help="skip the comparison with the evaluated model (the longest part)"
    )
    ap.add_argument("--awsim-stride", type=int, default=16)
    ap.add_argument("--dtld-stride", type=int, default=24)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    run = read_run(args.result)
    epoch, resolution = run["selection"]["epoch"], run_args(run["run"])["resolution"]
    onnx_name = f"r_{resolution}_opset{args.opset}.onnx"
    onnx_path = os.path.join(args.out, onnx_name)
    shapes = export(load_model(run["run"], epoch), resolution, onnx_path, args.opset)
    cfg = model_config(run, resolution, onnx_name, args.opset, shapes)
    write_json(os.path.join(args.out, "model_config.json"), cfg)
    for name in ("reference_infer.py", "README.md", "MODEL.md"):
        shutil.copy(os.path.join(DEPLOY, name), os.path.join(args.out, name))

    onnx_model = ref.Model(onnx_path, cfg, ["CPUExecutionProvider"])
    # float32 PyTorch on the CPU: on the GPU, TF32 convolutions alone change scores by up to ~0.08 on these frames
    torch_model = Export(load_model(run["run"], epoch, "cpu")).eval()
    frames, picked = golden_frames(args.video, args.video_log)
    report = {
        "golden_float32_onnx_vs_pytorch_cpu_same_input": write_golden(
            os.path.join(args.out, "golden"), frames, torch_model, onnx_model, cfg
        ),
        "golden_awsim_frames": picked,
    }
    if not args.no_parity:
        reference = Predictor(run["run"], epoch, run["selection"]["threshold"])
        n = int(cv2.VideoCapture(args.video).get(cv2.CAP_PROP_FRAME_COUNT))
        dtld = sources.dtld_records("test")[:: args.dtld_stride]
        report["reference"] = "PyTorch R in bf16 (as evaluated), torchvision preprocessing, repository decoder"
        report["candidate"] = "ONNX float32 on onnxruntime CPU, reference_infer.py preprocessing and decoder"
        report["sets"] = {}
        for name, images in (
            (
                f"AWSIM_cam.mp4 (920x900), every {args.awsim_stride}th frame",
                video_frames(args.video, range(0, n, args.awsim_stride)).items(),
            ),
            (
                f"DTLD test (2048x1024), every {args.dtld_stride}th image",
                ((i, ref.read_rgb(r["image"])) for i, r in enumerate(dtld)),
            ),
        ):
            report["sets"][name] = parity(reference, onnx_model, images)
            print(name, json.dumps(report["sets"][name]), flush=True)
    write_json(os.path.join(args.out, "parity.json"), report)
    write_checksums(args.out)
    print("done", args.out, flush=True)


if __name__ == "__main__":
    main()
