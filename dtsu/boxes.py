"""Boxes shared by the two detectors and every decoder: pixel coordinates and class-agnostic suppression."""

import torch
from torchvision.ops import box_convert, nms

NMS_IOU = 0.5


def to_xyxy(boxes, size=(1, 1)):
    """Normalized cxcywh boxes [N, 4] -> xyxy boxes in the pixels of an image of ``size`` (width, height)."""
    w, h = size
    return box_convert(boxes, "cxcywh", "xyxy") * torch.tensor([w, h, w, h], dtype=torch.float32)


def suppress(xyxy, scores):
    """Indices of the boxes class-agnostic NMS keeps (IoU NMS_IOU), highest score first."""
    return nms(xyxy, scores, NMS_IOU)
