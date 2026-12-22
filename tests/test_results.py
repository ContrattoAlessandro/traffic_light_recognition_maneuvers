"""The published result files (results/) hold what the tables read, and agree with each other."""

import pytest

from dtsu.experiments import OOD_AP, RESULTS, STEPS
from dtsu.results import ORDER, exists, load, mean_ood_runs, model_row


@pytest.mark.parametrize("name", ORDER)
def test_every_model_of_the_ablation_has_its_metrics(name):
    row = model_row(name)
    file, side = RESULTS[name]
    detection = load(file)["detection"]
    assert {"A_val_camera_only", "B_val_camera_only"} <= row["maneuvers"].keys()
    assert row["ood"] == pytest.approx(sum(detection[cell][f"{side}_AP"] for cell in OOD_AP) / len(OOD_AP))
    assert (row["picto"] is None) == (row["dtld"] is None) == (name == "M")


def test_every_step_is_published():
    assert all(exists(step.file) for step in STEPS)


def test_mean_ood_ap_of_the_three_runs():
    ood = load("seeds/R_vs_M_ood.json")
    mean = {model: sum(runs) / len(runs) for model in "RM" for runs in [mean_ood_runs(ood["cells"], model)]}
    assert mean["R"] == pytest.approx(ood["mean_ood_AP"]["R"]) and mean["M"] == pytest.approx(ood["mean_ood_AP"]["M"])
    assert mean["R"] - mean["M"] == pytest.approx(ood["mean_ood_AP"]["d"])


def test_the_first_run_of_each_model_is_the_published_one():
    seeds = load("seeds/R_vs_M.json")
    for model, side in (("R", "a_runs"), ("M", "b_runs")):
        published = model_row(model)["maneuvers"]
        for cell in ("A_val_camera_only", "B_val_camera_only"):
            for metric in ("tss", "false_go"):
                assert seeds["cells"][cell][side][metric]["runs"][0] == pytest.approx(published[cell][metric])
