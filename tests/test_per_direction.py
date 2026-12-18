"""Per-maneuver metrics: each maneuver is scored on its own column."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from per_direction import by_direction, label_side, spread  # noqa: E402

from dtsu.evaluation import to_arrays  # noqa: E402

GT = [{"straight": "red", "left": "red", "right": "none"}, {"straight": "green", "left": "red", "right": "none"}]
PRED = [{"straight": "red", "left": "none", "right": "none"}, {"straight": "red", "left": "red", "right": "red"}]


def test_by_direction():
    out = by_direction(*to_arrays(PRED), *to_arrays(GT))
    assert out["straight"] == {"acc_color": 0.5, "acc_pass": 0.5, "false_go": 0.0, "false_stop": 1.0}
    assert out["left"] == {"acc_color": 0.5, "acc_pass": 0.5, "false_go": 0.5, "false_stop": None}
    assert out["right"] == {"acc_color": 0.5, "acc_pass": 0.5, "false_go": None, "false_stop": 0.5}


def test_label_side():
    lab = label_side(*to_arrays(GT))
    assert lab["left"] == {"stop": 2, "majority_color": "red", "majority_share": 1.0}
    assert lab["right"]["stop"] == 0 and lab["right"]["majority_color"] == "none"


def test_spread():
    s = spread([0.1, 0.3])
    assert s["mean"] == pytest.approx(0.2) and s["std"] == pytest.approx(0.1414, abs=1e-4)
    assert spread([0.1, None]) is None
