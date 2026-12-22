"""The cause given to a False-Go: the first broken link between the labelled red light and the maneuver."""

import pytest
import torch
from false_go_causes import cause, count, m_detections

RED = ([100, 100, 120, 150], True)
OTHER = ([400, 100, 420, 150], False)
ON_RED, ON_OTHER = [101, 101, 121, 151], [401, 101, 421, 151]


def run(boxes, ego, red, gt=(OTHER, RED)):
    return cause(
        list(gt),
        torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        torch.linspace(0.9, 0.5, len(boxes)),
        ego,
        red,
    )


@pytest.mark.parametrize(
    "boxes, ego, red, want",
    [
        ([], [], [], "not_found"),
        ([ON_OTHER], [True], [True], "not_found"),
        ([ON_RED], [False], [True], "called_not_relevant"),
        ([ON_RED], [True], [False], "wrong_color"),
        ([ON_OTHER, ON_RED], [True, True], [False, True], "decoder_chose_another"),
    ],
)
def test_cause(boxes, ego, red, want):
    assert run(boxes, ego, red) == want


def test_no_labelled_red_light():
    assert run([ON_OTHER], [True], [True], gt=(OTHER,)) == "no_red_label_box"


def test_count_splits_active_and_missed():
    rec = {
        "color": {"straight": "red", "left": "red", "right": "none"},
        "boxes": [{"box": RED[0], "color": "red", "relevant": True}],
    }
    none = (torch.zeros(0, 4), torch.zeros(0), [], [])
    out = count(
        [rec, rec],
        [{"straight": "green", "left": "none", "right": "none"}, {"straight": "red", "left": "red", "right": "none"}],
        [none, none],
        [(1000, 1000)] * 2,
    )
    assert (out["red_maneuvers"], out["false_go"], out["active"], out["missed"]) == (4, 2, 1, 1)
    assert out["causes"]["not_found"] == {"count": 2, "share": 1.0, "active": 1, "missed": 1}


def test_m_detections_read_relevance_and_color():
    det = (
        torch.tensor([0, 1, 1]),
        torch.tensor([0.9, 0.8, 0.1]),
        torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.6, 0.6, 0.1, 0.1], [0.9, 0.9, 0.1, 0.1]]),
    )
    _, score, ego, red = m_detections(det, ["irrelevant|red", "left|green"], 0.25)
    assert len(score) == 2 and ego == [False, True] and red == [True, False]
