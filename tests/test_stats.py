"""Matching, average precision, intervals and the paired bootstraps."""

import numpy as np
import pytest
import torch

from dtsu.stats import ci95, det_table, match, over_runs, paired_ap, paired_frames, paired_rates, weighted_ap, wilson


def test_match_greedy_by_score_with_ignore_boxes():
    gt = torch.tensor([[0, 0, 10, 20], [50, 0, 60, 20], [100, 0, 110, 20]], dtype=torch.float32)
    ignore = torch.tensor([False, False, True])
    pred = torch.tensor([[1, 1, 9, 19], [0, 0, 11, 21], [101, 1, 109, 19], [200, 0, 210, 20]], dtype=torch.float32)
    score = torch.tensor([0.5, 0.9, 0.8, 0.7])
    # the higher score takes gt 0; the other duplicate is a false positive; the ignore box is neither
    assert match(pred, score, gt, ignore, "center").tolist() == [-1, 0, -2, -1]


def test_center_matching_accepts_wider_boxes():
    gt = torch.tensor([[0, 0, 20, 20]], dtype=torch.float32)
    pred = torch.tensor([[5, 0, 15, 20]], dtype=torch.float32)  # IoU 0.5 but centers inside each other
    assert match(pred, torch.tensor([0.9]), gt, torch.tensor([False]), "center").tolist() == [0]


def test_ap_is_one_for_perfect_detections():
    items = [{"boxes": torch.tensor([[0, 0, 10, 20]], dtype=torch.float32), "color": ["red"]} for _ in range(3)]
    preds = [(None, torch.tensor([0.9]), torch.tensor([[0, 0, 10, 20]], dtype=torch.float32)) for _ in range(3)]
    assert weighted_ap(det_table(items, preds), np.ones(3)) == 1.0


def test_ap_of_a_hand_computed_case():
    """Three lights in three images; 0.9 hit, 0.8 false, 0.7 hit: precision 1, 1/2, 2/3 at recall 1/3, 1/3, 2/3."""
    light = torch.tensor([[0, 0, 10, 20]], dtype=torch.float32)
    away = light + 100
    items = [{"boxes": light, "color": ["red"]} for _ in range(3)]
    preds = [(None, torch.tensor([s]), b) for s, b in ((0.9, light), (0.8, away), (0.7, light))]
    table = det_table(items, preds)
    assert weighted_ap(table, np.ones(3)) == pytest.approx(1 / 3 * 1 + 1 / 3 * 2 / 3)
    assert weighted_ap(table, np.array([1.0, 0.0, 1.0])) == pytest.approx(1.0)  # a resample without the false positive


def test_paired_ap_of_a_better_model():
    light = torch.tensor([[0, 0, 10, 20]], dtype=torch.float32)
    items = [{"boxes": light, "color": ["red"]} for _ in range(8)]
    found, missed = (None, torch.tensor([0.9]), light), (None, torch.tensor([0.9]), light + 100)
    r = paired_ap(det_table(items, [found] * 8), det_table(items, [missed] * 8), np.repeat(np.arange(4), 2), draws=50)
    assert (r["a_AP"], r["b_AP"], r["d_AP"], r["d_AP_ci95"], r["clusters"]) == (1.0, 0.0, 1.0, [1.0, 1.0], 4)


def test_paired_ap_of_a_model_with_itself_needs_no_resampling():
    light = torch.tensor([[0, 0, 10, 20]], dtype=torch.float32)
    items = [{"boxes": light, "color": ["red"]} for _ in range(8)]
    preds = [(None, torch.tensor([0.9]), light + 100 * (i % 3 == 0)) for i in range(8)]
    table, twin, clusters = det_table(items, preds), det_table(items, preds), np.repeat(np.arange(4), 2)
    alone = paired_ap(table, table, clusters)
    assert alone["d_AP_ci95"] == [0.0, 0.0] and 0 < alone["a_AP"] < 1
    assert alone == paired_ap(table, twin, clusters, draws=50)  # the resampled answer


def test_intervals_and_run_summaries():
    lo, hi = ci95(np.append(np.linspace(0, 1, 1001), np.nan))  # a draw without a value is left out
    assert lo == pytest.approx(0.025) and hi == pytest.approx(0.975)
    assert over_runs([0.1, 0.3]) == {"runs": [0.1, 0.3], "mean": pytest.approx(0.2), "std": pytest.approx(0.02**0.5)}
    assert over_runs([0.4])["std"] == 0.0
    assert wilson(0, 0) is None
    lo, hi = wilson(30, 35)
    assert 0.70 < lo < 0.71 and 0.93 < hi < 0.94  # 30 / 35: [0.706, 0.937]
    assert wilson(35, 35)[1] == 1.0


def test_paired_bootstrap_of_identical_models_is_zero():
    rng = np.random.default_rng(0)
    s = rng.random(50)
    a = (s, rng.integers(0, 2, 50), np.ones(50))
    r = paired_frames(a, a, np.repeat(np.arange(10), 5), draws=200)
    assert r["d_tss"] == 0 and r["d_tss_ci95"] == [0.0, 0.0] and r["a_tss"] == r["b_tss"]
    ok = rng.random(50) > 0.5
    r = paired_rates(np.repeat(np.arange(10), 5), np.zeros(50, int), ok, ok, draws=200)
    assert r["d"] == 0 and r["a"] == ok.mean()
