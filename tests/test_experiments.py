"""The registry of the paper's models: every ablation step changes exactly what it claims, and the commands built
from it are those that produced the published runs."""

import os
from itertools import pairwise

import pytest

from dtsu.experiments import EXPERIMENTS, RESULTS, SOURCES, STEPS, differences, step_command, train_command
from dtsu.jsonio import read_json
from dtsu.paths import REPO


@pytest.mark.parametrize("step", STEPS, ids=lambda s: f"{s.new}-{s.old}")
def test_each_step_changes_what_it_claims(step):
    assert differences(step.new, step.old) == step.changes


def test_main_chain_reaches_R_one_change_at_a_time():
    chain, name = [], "R"
    while True:
        chain.append(name)
        prev = [s.old for s in STEPS if s.new == name]
        if not prev:
            break
        name = prev[0]
    assert chain[::-1] == ["M", "F0", "F7", "F8", "W", "WF", "R"]
    assert all(len(differences(new, old)) == 1 for new, old in pairwise(chain[:-1]))  # all but M -> F0


def test_flip_without_weights_closes_the_square():
    """F8F is the other order of the two long-tail steps: F8 -> F8F -> WF next to F8 -> W -> WF."""
    assert differences("F8F", "F8") == differences("WF", "W") == ("flip_swap",)
    assert differences("WF", "F8F") == differences("W", "F8") == ("class_weights",)


def test_R_is_the_documented_recipe():
    r = EXPERIMENTS["R"]
    assert (r.sources, r.resolution, r.epochs, r.class_weights, r.flip_swap, r.seeds) == (
        SOURCES,
        1280,
        5,
        0.5,
        True,
        (0, 1, 2),
    )
    assert r.selection == (2, 0.35)


def test_train_command_matches_the_seed_runs():
    """The command of runs/seeds_queue.sh (publication protocol) for R seed 1."""
    cmd = train_command(EXPERIMENTS["R"], 1)
    assert cmd == [
        "scripts/train.py",
        "--dataset-dir",
        "data/train_full",
        "--out-dir",
        "runs/R_seed1",
        "--variant",
        "RFDETRMedium",
        "--resolution",
        "1280",
        "--epochs",
        "5",
        "--batch-size",
        "4",
        "--grad-accum",
        "4",
        "--lr",
        "1e-4",
        "--lr-encoder",
        "1.5e-4",
        "--class-weights",
        "0.5",
        "--flip-swap",
        "--seed",
        "1",
    ]


def test_new_runs_never_overwrite_published_ones():
    for e in EXPERIMENTS.values():
        for seed in e.seeds:
            assert train_command(e, seed)[4] not in {x.run for x in EXPERIMENTS.values()}


@pytest.mark.parametrize("name", [n for n, e in EXPERIMENTS.items() if e.run is not None])
def test_published_results_match_the_registry(name):
    """The selection stored in each published result file is the registry's (skipped where the file is not there)."""
    file, side = RESULTS[name]
    path = os.path.join(REPO, "results", file)
    if not os.path.exists(path):
        pytest.skip(f"{file} not written yet")
    r = read_json(path)
    sel = r["selection"] if side == "a" else r["reference_selection"]
    assert (sel["epoch"], sel["threshold"]) == EXPERIMENTS[name].selection


def test_step_commands_pair_the_right_runs():
    cmds = {s.file: step_command(s) for s in STEPS}
    f7_m = cmds["ablation_recipe/F7_vs_M.json"]
    assert f7_m[0] == "scripts/evaluate_moves.py" and f7_m[f7_m.index("--run") + 1] == "runs/rfdetr_m_mix"
    assert f7_m[f7_m.index("--reference") + 1] == "runs/exp7_multi_F"
    new = cmds["ablation_recipe/F8F_vs_F8.json"]
    assert new[new.index("--run") + 1] == "runs/exp12_F8F" and new[new.index("--epoch") + 1] == "4"
    assert new[new.index("--reference") + 1] == "runs/exp8_bdd_F"
