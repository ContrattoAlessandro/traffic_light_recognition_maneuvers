"""Junction oracle and the scoring of the junction-label audit, on synthetic detections and answers."""
import os
import random
import sys

import torch

from dtsu.junction import audit_estimates, junction_confusion, oracle_frame, self_agreement, stratum_rates, wilson

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from score_junction_audit import score  # noqa: E402

SIZE = (100, 100)
GT_BOXES = [[10, 10, 20, 20], [50, 50, 60, 60]]  # label J, label N
GT_J = [True, False]


def dets(junction):
    """Three detections: on the J light, on the N light, and on nothing (cxcywh normalized)."""
    return {"score": torch.tensor([0.9, 0.8, 0.7]), "junction": torch.tensor(junction),
            "box": torch.tensor([[0.15, 0.15, 0.1, 0.1], [0.55, 0.55, 0.1, 0.1], [0.85, 0.85, 0.1, 0.1]])}


def flags(mode, junction=(0.1, 0.9, 0.9)):
    d, _ = oracle_frame(dets(list(junction)), GT_BOXES, GT_J, SIZE, mode)
    return d["junction"].tolist()


def test_oracle_modes_fix_only_what_they_say():
    # R: J light called N (missed), N light called J (false), unlabelled detection called J
    assert flags("fix_missed") == [1.0, 1.0, 1.0]
    assert flags("fix_false") == [0.0, 0.0, 1.0]
    assert flags("matched") == [1.0, 0.0, 1.0]
    assert flags("matched_drop_unmatched") == [1.0, 0.0, 0.0]


def test_oracle_match_and_confusion():
    d, m = oracle_frame(dets([0.1, 0.9, 0.9]), GT_BOXES, GT_J, SIZE, "matched")
    assert m.tolist() == [0, 1, -1]
    assert junction_confusion(dets([0.1, 0.9, 0.9]), m, GT_J) == {"JJ": 0, "JN": 1, "NJ": 1, "NN": 0}
    assert junction_confusion(d, m, GT_J) == {"JJ": 1, "JN": 0, "NJ": 0, "NN": 1}


def test_oracle_on_empty_frame_and_no_labels():
    empty = {"score": torch.zeros(0), "junction": torch.zeros(0), "box": torch.zeros(0, 4)}
    d, m = oracle_frame(empty, [], [], SIZE, "matched")
    assert len(d["junction"]) == 0 and len(m) == 0
    d, m = oracle_frame(dets([0.9, 0.9, 0.1]), [], [], SIZE, "matched_drop_unmatched")
    assert d["junction"].tolist() == [0.0, 0.0, 0.0] and m.tolist() == [-1, -1, -1]


def test_wilson_interval():
    assert wilson(0, 0) is None
    lo, hi = wilson(30, 35)
    assert 0.70 < lo < 0.71 and 0.93 < hi < 0.94  # 30 / 35: [0.706, 0.937]
    assert wilson(35, 35)[1] == 1.0


def synthetic(rates, n, seed=0):
    """Pool key and answers where the annotator confirms the label of stratum s with probability rates[s]."""
    rng = random.Random(seed)
    items, answers = [], {}
    for s, (label, p) in rates.items():
        for k in range(n):
            i = f"{s}{k}"
            items.append({"id": i, "stratum": s, "label": label, "qc_of": None, "r_call": label})
            other = "N" if label == "J" else "J"
            answers[i] = label if rng.random() < p else other
    return items, answers


def test_audit_recovers_known_label_quality():
    # DTLD-like: 30,000 J labels 95% right, 10,000 N labels 80% right
    items, answers = synthetic({"J": ("J", 0.95), "N": ("N", 0.80)}, 4000)
    est = audit_estimates(stratum_rates(items, answers), {"J": 30000, "N": 10000})
    true_j = 30000 * 0.95 + 10000 * 0.20
    assert abs(est["precision_J"]["estimate"] - 0.95) < 0.015
    assert abs(est["precision_N"]["estimate"] - 0.80) < 0.02
    assert abs(est["recall_J"]["estimate"] - 30000 * 0.95 / true_j) < 0.015
    lo, hi = est["precision_J"]["ci95"]
    assert lo < 0.95 < hi


def test_unclear_answers_are_left_out_and_qc_is_scored():
    items = [{"id": "a", "stratum": "A_J", "label": "J", "qc_of": None, "r_call": "N"},
             {"id": "b", "stratum": "A_J", "label": "J", "qc_of": None, "r_call": "missed"},
             {"id": "c", "stratum": "A_J", "label": "J", "qc_of": "a", "r_call": "N"}]
    r = stratum_rates(items, {"a": "J", "b": "unclear", "c": "J"})["A_J"]
    assert (r["sampled"], r["answered"], r["unclear"], r["confirmed"], r["rate"]) == (2, 2, 1, 1, 1.0)
    assert self_agreement(items, {"a": "J", "c": "J"}) == {"pairs": 1, "agreement": 1.0, "kappa": 1.0}


def test_score_counts_not_vehicle_signal_as_n_and_compares_r():
    items = [{"id": "a", "stratum": "B_N", "label": "N", "qc_of": None, "r_call": "J"},
             {"id": "b", "stratum": "B_N", "label": "N", "qc_of": None, "r_call": "N"},
             {"id": "c", "stratum": "B_J", "label": "J", "qc_of": None, "r_call": "J"},
             {"id": "d", "stratum": "R_unlabelled_J", "label": "N", "qc_of": None, "r_call": "J"},
             {"id": "e", "stratum": "R_unlabelled_J", "label": "N", "qc_of": None, "r_call": "J"}]
    out = score(items, {"B_N": 100, "B_J": 100, "R_unlabelled_J": 10},
                {"a": "J", "b": "not_vehicle_signal", "c": "J", "d": "J", "e": "N"})
    assert out["strata"]["B_N"]["confirmed"] == 1 and out["not_vehicle_signal"]["B_N"] == 1
    assert out["R_vs_annotator"]["B_N"] == {"detected": 2, "agree": 2, "rate": 1.0, "ci95": wilson(2, 2)}
    assert out["datasets"]["B_val"]["label_accuracy_weighted"] == 0.75
    assert out["datasets"]["B_val"]["R_accuracy_weighted"] == 1.0
    assert out["R_unlabelled_J"]["annotator_J"] == 1 and out["R_unlabelled_J"]["share_J"] == 0.5
