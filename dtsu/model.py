"""A trained factorized RF-DETR run: its settings, its weights, and its detections on images.

Images are squeezed to the run's square input resolution (torchvision bilinear + antialias, as RF-DETR's own
validation transform), in bf16. Two detection formats are produced, both cached by ``dtsu.evaluation``:
- ``frame_detections``: per image every query scoring above MIN_SCORE, with its pictogram, color, junction probability
  and normalized cxcywh box; thresholding and NMS happen at decoding time;
- ``box_detections``: per image the queries above MIN_SCORE after class-agnostic NMS, as (attribute code, score,
  xyxy pixel box), with code = pictogram * 6 + junction * 3 + color.
"""

import glob
import os
import re

import torch
import torchvision.transforms.v2.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from . import factorized
from .boxes import suppress, to_xyxy
from .jsonio import read_json

MIN_SCORE = 0.05
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# ------------------------------------------------------------------ the run folder
def run_args(run):
    """The settings the run was trained with (``<run>/args.json``, written by ``scripts/train.py``)."""
    return read_json(os.path.join(run, "args.json"))


def saved_epochs(run):
    return sorted(
        int(re.search(r"epoch_(\d+)_ema", p).group(1)) for p in glob.glob(os.path.join(run, "epoch_*_ema.pth"))
    )


def build_network(run, **kwargs):
    """RF-DETR with the run's variant and input resolution, before its weights are loaded."""
    import rfdetr  # slow to import, and not needed to read cached detections

    args = run_args(run)
    return getattr(rfdetr, args["variant"])(resolution=args["resolution"], pretrain_weights=None, **kwargs).model.model


def ema_weights(run, epoch):
    """The EMA weights saved after ``epoch`` (``<run>/epoch_<n>_ema.pth``)."""
    return torch.load(os.path.join(run, f"epoch_{epoch}_ema.pth"), map_location="cpu", weights_only=True)["model"]


def load_model(run, epoch, device="cuda"):
    """The factorized model with the EMA weights of one epoch, on ``device``, in eval mode."""
    net, state = build_network(run), ema_weights(run, epoch)
    factorized.factorize(net, factorized.n_picto_of(state))
    net.load_state_dict(state)
    return net.to(device).eval()


# ------------------------------------------------------------------ images
def to_input(image, resolution):
    """An RGB image (PIL or uint8 array) as the network sees it: squeezed to ``resolution`` squared, normalized."""
    img = TF.resize(TF.to_image(image), [resolution, resolution], antialias=True)
    return (TF.to_dtype(img, torch.float32, scale=True) - MEAN) / STD


class Frames(Dataset):
    """Image files -> (network input, (width, height) of the file). The image can be downscaled by ``scale`` first (a
    sensor with fewer pixels and the same field of view) and cut to ``window`` (normalized x0, y0, x1, y1)."""

    def __init__(self, paths, resolution, window=None, scale=1.0):
        self.paths, self.resolution, self.window, self.scale = paths, resolution, window, scale

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        size = torch.tensor(im.size, dtype=torch.float32)
        if self.scale != 1.0:
            im = im.resize((round(im.width * self.scale), round(im.height * self.scale)), Image.BICUBIC)
        if self.window is not None:
            x0, y0, x1, y1 = self.window
            im = im.crop((round(x0 * im.width), round(y0 * im.height), round(x1 * im.width), round(y1 * im.height)))
        return to_input(im, self.resolution), size


# ------------------------------------------------------------------ detections
@torch.no_grad()
def frame_detections(net, paths, resolution, window=None, scale=1.0, workers=6, batch_size=8, device="cuda"):
    """Per image every query scoring above MIN_SCORE: score, pictogram, color, junction probability and normalized
    cxcywh box, in the coordinates of the whole frame also when only a ``window`` of it is read."""
    x0, y0, x1, y1 = window or (0.0, 0.0, 1.0, 1.0)
    to_frame, offset = torch.tensor([x1 - x0, y1 - y0, x1 - x0, y1 - y0]), torch.tensor([x0, y0, 0.0, 0.0])
    out = []
    for images, _ in DataLoader(Frames(paths, resolution, window, scale), batch_size=batch_size, num_workers=workers):
        score, probs, boxes = factorized.detect(net, images.to(device, non_blocking=True))
        queries = {
            "score": score,
            "picto": probs["picto"].argmax(-1),
            "color": probs["color"].argmax(-1),
            "junction": probs["junction"],
            "box": boxes * to_frame + offset,
        }
        for i, s in enumerate(score):
            out.append({k: v[i][s > MIN_SCORE] for k, v in queries.items()})
    return out


@torch.no_grad()
def suppressed_boxes(predict, paths, resolution, workers=6, batch_size=8, device="cuda"):
    """Per image, after class-agnostic NMS: (attribute code, score, xyxy pixel box) of the queries above MIN_SCORE.
    ``predict`` maps a batch of images to (attribute codes, scores, normalized cxcywh boxes) per query."""
    out = []
    for images, sizes in DataLoader(Frames(paths, resolution), batch_size=batch_size, num_workers=workers):
        for code, score, box, size in zip(*predict(images.to(device, non_blocking=True)), sizes, strict=True):
            k = score > MIN_SCORE
            xyxy = to_xyxy(box[k], size)
            keep = suppress(xyxy, score[k])
            out.append((code[k][keep], score[k][keep], xyxy[keep]))
    return out


def box_detections(net, paths, resolution, **kwargs):
    """``suppressed_boxes`` of the factorized model."""

    def predict(images):
        score, probs, boxes = factorized.detect(net, images)
        return (
            encode_code(probs["picto"].argmax(-1), (probs["junction"] > 0.5).long(), probs["color"].argmax(-1)),
            score,
            boxes,
        )

    return suppressed_boxes(predict, paths, resolution, **kwargs)


def encode_code(picto, junction, color):
    """(pictogram index, junction 0/1, color index) -> the attribute code of ``box_detections``."""
    return picto * 6 + junction * 3 + color


def decode_code(code):
    """Attribute code of ``box_detections`` -> (pictogram index, color index, junction 0/1)."""
    return code // 6, code % 3, (code // 3) % 2
