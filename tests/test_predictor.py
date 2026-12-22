"""Predictions on single images: the detections of each model, read into lights and maneuver colors."""

import pytest
import torch
from PIL import Image

from dtsu import factorized, model, moves
from dtsu.predictor import Predictor
from dtsu.rules import LAMP_COLORS, PICTOGRAMS

# four queries on an image of 200 x 100 pixels: a light, the same light again, a second light, one below the threshold
BOXES = torch.tensor([[[0.5, 0.5, 0.1, 0.2], [0.5, 0.5, 0.1, 0.2], [0.2, 0.5, 0.1, 0.2], [0.8, 0.5, 0.1, 0.2]]])
SCORES = torch.tensor([[0.8, 0.9, 0.7, 0.1]])
IMAGE = Image.new("RGB", (200, 100))
CLASSES = ["left+straight|green", "irrelevant|red", "generic|red"]


def one_hot(names, name):
    return torch.eye(len(names))[names.index(name)]


@pytest.fixture
def predictor(monkeypatch):
    """A Predictor whose network is replaced by fixed detections; ``is_m`` chooses the model."""

    def build(is_m, detections):
        monkeypatch.setattr(model, "run_args", lambda run: {"resolution": 32})
        monkeypatch.setattr(moves, "is_moves_run", lambda run: is_m)
        monkeypatch.setattr(moves, "class_names", lambda run: CLASSES)
        for module in (model, moves):
            monkeypatch.setattr(module, "load_model", lambda run, epoch, device: None)
        monkeypatch.setattr(moves if is_m else factorized, "detect", lambda *args: detections)
        return Predictor("run", 0, 0.35, "cpu")

    return build


def test_factorized_model(predictor):
    pictos, colors = ("circle", "circle", "arrow_left", "circle"), ("red", "red", "green", "green")
    probs = {
        "picto": torch.stack([one_hot(PICTOGRAMS, p) for p in pictos])[None],
        "color": torch.stack([one_hot(LAMP_COLORS, c) for c in colors])[None],
        "junction": torch.tensor([[0.9, 0.9, 0.8, 0.9]]),
    }
    p = predictor(False, (SCORES, probs, BOXES))
    (lights,) = p.lights([IMAGE])
    assert [(x.picto, x.color, x.used) for x in lights] == [("circle", "red", True), ("arrow_left", "green", True)]
    assert [round(x.score, 2) for x in lights] == [0.9, 0.7] and lights[0].box == pytest.approx([90, 40, 110, 60])
    assert p.maneuvers(lights, "us") == {"straight": "red", "left": "green", "right": "none"}
    assert p.maneuvers(lights, "junction") == {"straight": "red", "left": "green", "right": "red"}


def test_a_light_of_another_junction_is_not_used(predictor):
    probs = {
        "picto": one_hot(PICTOGRAMS, "circle").expand(1, 4, -1),
        "color": one_hot(LAMP_COLORS, "red").expand(1, 4, -1),
        "junction": torch.full((1, 4), 0.2),
    }
    p = predictor(False, (SCORES, probs, BOXES))
    (lights,) = p.lights([IMAGE])
    assert len(lights) == 2 and not any(x.used for x in lights)
    assert set(p.maneuvers(lights, "us").values()) == {"none"}


def test_moves_model(predictor):
    p = predictor(True, (torch.tensor([[1, 0, 1, 2]]), SCORES, BOXES))
    (lights,) = p.lights([IMAGE])
    assert [(x.moves, x.color, x.used) for x in lights] == [({"left", "straight"}, "green", True), (None, "red", False)]
    assert lights[0].letters() == "L+S"
    assert p.maneuvers(lights, "us") == {"straight": "green", "left": "green", "right": "none"}
