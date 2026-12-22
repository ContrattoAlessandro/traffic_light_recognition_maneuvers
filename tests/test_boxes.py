"""Box conversion and the class-agnostic suppression shared by both detectors."""

import pytest
import torch

from dtsu.boxes import suppress, to_xyxy


def test_normalized_boxes_become_pixel_corners():
    assert to_xyxy(torch.tensor([[0.5, 0.5, 0.2, 0.4]]), (200, 100))[0].tolist() == pytest.approx([80, 30, 120, 70])
    assert to_xyxy(torch.zeros(0, 4), (200, 100)).shape == (0, 4)


def test_suppression_keeps_the_best_of_two_overlapping_boxes():
    boxes = torch.tensor([[0, 0, 10, 20], [0, 0, 10, 19], [50, 0, 60, 20]], dtype=torch.float32)
    assert suppress(boxes, torch.tensor([0.5, 0.9, 0.7])).tolist() == [1, 2]  # highest score first
