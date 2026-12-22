"""The evaluation files in ``results/``, as the tables and figures of the README, the thesis and the paper read them."""

import os

import numpy as np

from .experiments import EXPERIMENTS, OOD_AP, RESULTS
from .jsonio import read_json
from .paths import REPO

FOLDER = os.path.join(REPO, "results")
ORDER = ("M", "F0", "F7", "F8", "W", "F8F", "WF", "R", "S")  # rows of the ablation table


def exists(name):
    return os.path.exists(os.path.join(FOLDER, name))


def load(name):
    """A result file, by its path relative to ``results/``."""
    return read_json(os.path.join(FOLDER, name))


def model_row(name):
    """The metrics of one model of the ablation table (``dtsu.experiments.RESULTS``), or None if not evaluated yet:
    its selection, its maneuver metrics, those on DTLD test under the junction rule, the pictogram macro recall on DTLD
    and the mean out-of-domain AP. M reads no pictogram and is scored on DTLD under the route labels: None for both."""
    file, side = RESULTS[name]
    if not exists(file):
        return None
    r = load(file)
    detection = r.get("detection")
    ood = sum(detection[cell][f"{side}_AP"] for cell in OOD_AP) / len(OOD_AP) if detection else None
    if EXPERIMENTS[name].head == "moves":  # written by scripts/evaluate_moves.py, which evaluates one model
        return {
            "selection": r["selection"],
            "maneuvers": r["maneuver_metrics"],
            "dtld": None,
            "picto": None,
            "ood": ood,
        }
    m = r["maneuver_metrics"][side]
    return {
        "selection": r["selection" if side == "a" else "reference_selection"],
        "maneuvers": m,
        "dtld": m["DTLD_test"],
        "picto": r["attributes"]["DTLD_test"]["picto_macro"][side],
        "ood": ood,
    }


def mean_ood_runs(cells, model):
    """The mean AP over the five out-of-domain cells, for each run of a model of ``seeds/R_vs_M_ood.json``."""
    return np.mean([cells[cell][model]["AP_runs"] for cell in OOD_AP], axis=0).tolist()
