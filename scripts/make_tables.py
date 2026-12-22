"""Print the Markdown tables of docs/RESULTS.md from the evaluation files in results/.

Usage:
    python scripts/make_tables.py                 # the published run of R
    python scripts/make_tables.py --seeds         # R against M over three runs each
    python scripts/make_tables.py --resolution    # resolution ablation
    python scripts/make_tables.py --recipe        # recipe ablation M -> F0 -> F7 -> F8 -> W -> WF -> R, F8F, S
"""

import argparse
import sys
from statistics import mean, stdev

from dtsu.experiments import EXPERIMENTS, LATENCY_MS, OOD_AP, STEPS
from dtsu.results import ORDER, exists, load, mean_ood_runs, model_row

MANEUVER_ROWS = (
    ("A_val", "OpenLane-V2 A val, US rule + lane-topology prior"),
    ("A_val_camera_only", "OpenLane-V2 A val, US rule, camera only"),
    ("B_val", "OpenLane-V2 B val, US rule + lane-topology prior"),
    ("B_val_camera_only", "OpenLane-V2 B val, US rule, camera only"),
    ("DTLD_test", "DTLD test, junction rule (German)"),
)
DETECTION = (
    ("atlas_test", "ATLAS test ✱"),
    ("lisa_day", "LISA test, day"),
    ("lisa_night", "LISA test, night"),
    ("s2tld_720p", "S2TLD 720p"),
    ("s2tld_1080p", "S2TLD 1080p"),
    ("s2tld_1080p_horizontal", "S2TLD 1080p, horizontal lights"),
    ("bdd_day", "BDD100K val, day ✱"),
    ("bdd_night", "BDD100K val, night ✱"),
    ("bdd_horizontal", "BDD100K val, horizontal lights ✱"),
    ("vzc_all", "VZC-TLD"),
    ("vzc_horizontal", "VZC-TLD, horizontal lights"),
)  # ✱: R's training set includes the dataset's training split
SEED_CELLS = (
    ("A_val_camera_only", "OpenLane-V2 A val, camera only"),
    ("B_val_camera_only", "OpenLane-V2 B val, camera only"),
    ("DTLD_route_test_common", "DTLD test, route labels"),
    ("A_val", "A val, + lane-topology prior (secondary)"),
    ("B_val", "B val, + lane-topology prior (secondary)"),
    ("DTLD_junction_test", "DTLD test, junction-rule labels (secondary)"),
)
NOTHING = "–"


# ------------------------------------------------------------------ cells and tables
def number(x):
    return NOTHING if x is None else f"{x:.3f}"


def numbers(record, *keys):
    return [number(record[k]) for k in keys]


def own(paired):
    """The run's own value in a metric that pairs it with a reference."""
    return number(paired and paired["a"])


def ci(paired, key, sign=1):
    """The difference ``paired[key]`` with its CI; sign -1 turns a - b into b - a."""
    if paired is None:
        return NOTHING
    lo, hi = sorted(sign * v for v in paired[key + "_ci95"])
    return f"{sign * paired[key]:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def ci_bold(paired, key):
    """``ci``, bold when the interval excludes zero."""
    lo, hi = paired[key + "_ci95"]
    return f"**{ci(paired, key)}**" if lo * hi > 0 else ci(paired, key)


def pm(runs):
    """Mean and sample standard deviation over runs."""
    return f"{mean(runs):.3f} ± {stdev(runs):.3f}"


def table(header, rows):
    def line(cells):
        return "|" + "".join(" |" if cell == "" else f" {cell} |" for cell in cells)

    print(line(header))
    print("|" + "---|" * len(header))
    for row in rows:
        print(line(row))


# ------------------------------------------------------------------ the published run of R
def published_run():
    r = load("R.json")
    print("**Per-maneuver signals** (straight, left, right). TSS = (Acc_color + Acc_pass + EM) / 3.\n")
    metrics = r["maneuver_metrics"]["a"]
    table(
        ["Test set", "Frames", "TSS", "Acc_color", "EM", "False-Go", "False-Stop"],
        [
            [
                label,
                f"{r['maneuvers'][cell]['frames']:,}",
                *numbers(metrics[cell], "tss", "acc_color", "em", "false_go", "false_stop"),
            ]
            for cell, label in MANEUVER_ROWS
        ],
    )

    print("\n**Per-light attributes**, on the labelled lights the model detects (center matching).\n")
    attributes = r["attributes"]
    dtld = attributes["DTLD_test"]
    sets = [dtld, attributes["ATLAS_test"], attributes["LISA_test"]]
    table(
        ["Attribute", "DTLD test", "ATLAS test", "LISA test (out of domain)"],
        [
            ["Pictogram, macro recall", *(own(s["picto_macro"]) for s in sets)],
            *(
                [f"Recall of {p.replace('_', ' ')}", *(own(s["picto_recall"].get(p)) for s in sets)]
                for p in ("circle", "arrow_left", "arrow_right", "arrow_straight")
            ),
            ["Color accuracy", *(own(s["color_acc"]) for s in sets)],
            ["Yellow recall", *(own(s["yellow_recall"]) for s in sets)],
            ["Junction accuracy", own(dtld["junction_acc"]), NOTHING, NOTHING],
        ],
    )
    hand = attributes["OpenLane_hand_labelled"]
    print(
        f"\nOf the {hand['lights']:,} hand-labelled OpenLane-V2 val lights the model detects, "
        f"{own(hand['false_arrow_on_circles'])} of the round ones are read as arrows. Pictogram macro recall on DTLD "
        f"lamps under 20 px tall: {own(dtld['picto_macro_under_20px'])}."
    )

    print("\n**Detection** (center AP; ✱ = the training set includes this dataset's training split).\n")
    cells = [(label, r["detection"][cell]) for cell, label in DETECTION]
    table(
        ["Test set", "Lights", "AP", "Recall", "Precision", "Color accuracy"],
        [
            [label, f"{c['lights']:,}", number(c["a_AP"]), *numbers(c["a"], "recall", "precision", "color_acc")]
            for label, c in cells
        ],
    )


# ------------------------------------------------------------------ R against M over three runs each
def seeds_tables():
    """The publication protocol: seeds/R_vs_M.json and seeds/R_vs_M_ood.json."""
    cells, ood = load("seeds/R_vs_M.json")["cells"], load("seeds/R_vs_M_ood.json")

    def maneuver_row(label, cell):
        out = [label, f"{cell['paired']['frames']:,}"]
        for metric in ("tss", "false_go"):
            out += [pm(cell[side][metric]["runs"]) for side in ("a_runs", "b_runs")]
            out.append(ci_bold(cell["paired"], f"d_{metric}"))
        return out

    table(
        ["Test set", "Frames", "TSS R", "TSS M", "ΔTSS", "False-Go R", "False-Go M", "ΔFalse-Go"],
        [maneuver_row(label, cells[cell]) for cell, label in SEED_CELLS],
    )
    print()
    detection = [(label, ood["cells"][cell]) for cell, label in DETECTION]
    mean_ood = [pm(mean_ood_runs(ood["cells"], model)) for model in "RM"]
    table(
        ["Test set", "Lights", "AP R", "AP M", "ΔAP"],
        [
            *(
                [label, f"{c['lights']:,}", pm(c["R"]["AP_runs"]), pm(c["M"]["AP_runs"]), ci_bold(c, "d_AP")]
                for label, c in detection
            ),
            ["**Mean of the five out-of-domain sets**", "", *mean_ood, ci_bold(ood["mean_ood_AP"], "d")],
        ],
    )


# ------------------------------------------------------------------ ablations
def resolution_tables():
    """The recipe of R at 1024, 1280 and 1536 px."""
    files = {1024: "ablation_resolution/1024.json", 1280: "R.json", 1536: "ablation_resolution/1536.json"}

    def model(resolution, r):
        metrics, selection, dtld = r["maneuver_metrics"]["a"], r["selection"], r["attributes"]["DTLD_test"]
        return [
            f"{resolution} (R)" if resolution == 1280 else resolution,
            f"{selection['epoch']} / {selection['threshold']}",
            *(number(metrics[cell]["tss"]) for cell in ("A_val", "B_val", "DTLD_test")),
            " / ".join(number(metrics[cell]["false_go"]) for cell in ("A_val", "B_val", "DTLD_test")),
            own(dtld["picto_macro"]),
            own(dtld["picto_macro_under_20px"]),
            LATENCY_MS[resolution],
        ]

    def difference(resolution, pair):
        maneuvers = pair["maneuvers"]
        return [
            f"1280 − {resolution}",
            *(ci(maneuvers[cell], "d_tss") for cell in ("A_val", "B_val", "DTLD_test")),
            ci(maneuvers["B_val"], "d_false_go"),
            ci(pair["attributes"]["DTLD_test"]["picto_macro"], "d"),
        ]

    table(
        [
            "Input",
            "Selected epoch / threshold",
            "TSS A val",
            "TSS B val",
            "TSS DTLD test",
            "False-Go A / B / DTLD",
            "DTLD pictogram macro",
            "... under 20 px",
            "Latency (ms)",
        ],
        [model(resolution, load(file)) for resolution, file in files.items()],
    )
    print("\nR minus the other resolution, paired on the same frames / lights, with cluster-bootstrap 95% CIs:\n")
    table(
        ["", "ΔTSS A val", "ΔTSS B val", "ΔTSS DTLD test", "ΔFalse-Go B val", "ΔPictogram macro (DTLD)"],
        [difference(resolution, load(f"ablation_resolution/R_vs_{resolution}.json")) for resolution in (1024, 1536)],
    )


def recipe_tables():
    """M -> F0 -> F7 -> F8 -> W -> WF -> R, plus F8F (the flip without class weights) and S (1536 px): each step pairs a
    model with the one it changes (``dtsu.experiments.STEPS``)."""

    def model(name):
        experiment, row = EXPERIMENTS[name], model_row(name)
        label = "**R**" if name == "R" else name
        if row is None:
            return [label, experiment.description, "not trained yet", *[""] * 9]
        maneuvers, dtld, selection = row["maneuvers"], row["dtld"], row["selection"]

        def scores(metric):
            openlane = (
                maneuvers["A_val_camera_only"],
                maneuvers["A_val"],
                maneuvers["B_val_camera_only"],
                maneuvers["B_val"],
            )
            a_camera, a_map, b_camera, b_map = (number(m[metric]) for m in openlane)
            return [f"{a_camera} / {a_map}", f"{b_camera} / {b_map}", number(dtld and dtld[metric])]

        return [
            label,
            experiment.description,
            f"{selection['epoch']} / {selection['threshold']}",
            *scores("tss"),
            *scores("false_go"),
            number(row["picto"]),
            number(row["ood"]),
            LATENCY_MS[experiment.resolution],
        ]

    def difference(step):
        label = [f"{step.new} − {step.old}", ", ".join(step.changes)]
        if not exists(step.file):
            return [*label, "not evaluated yet", *[""] * 7]
        pair, sign = load(step.file), 1 if step.new_side == "a" else -1
        if "paired" in pair:  # scripts/evaluate_moves.py with a factorized reference: DTLD under the route labels
            maneuvers, picto = pair["paired"], None
            dtld = maneuvers["DTLD_route_test_common"]
        else:
            maneuvers, picto = pair["maneuvers"], pair["attributes"]["DTLD_test"]["picto_macro"]
            dtld = maneuvers["DTLD_test"]
        return [
            *label,
            *(ci(maneuvers[c], "d_tss", sign) for c in ("A_val_camera_only", "A_val", "B_val_camera_only", "B_val")),
            ci(dtld, "d_tss", sign),
            *(ci(maneuvers[c], "d_false_go", sign) for c in ("A_val_camera_only", "B_val_camera_only")),
            ci(picto, "d", sign),
        ]

    print(
        "All rows are single-seed (seed 0; M is the original, unseeded run). OpenLane-V2 cells: camera only / with the "
        f"lane-topology prior. OOD AP: mean center AP over {', '.join(OOD_AP)}, out of domain for every row. "
        "M is scored on DTLD under the route labels, the others with the junction rule; the F0 − M and F7 − M rows "
        "below pair them on the route labels.\n"
    )
    table(
        [
            "Model",
            "Change",
            "Epoch / thr.",
            "TSS A val",
            "TSS B val",
            "TSS DTLD test",
            "False-Go A val",
            "False-Go B val",
            "False-Go DTLD",
            "DTLD pictogram macro",
            "OOD AP",
            "Latency (ms)",
        ],
        [model(name) for name in ORDER],
    )
    print(
        "\nEach step minus the model it changes, paired on the same frames / lights, with cluster-bootstrap 95% CIs "
        "(descriptive, not tests; single seed):\n"
    )
    table(
        [
            "Step",
            "Changes",
            "ΔTSS A val, camera only",
            "ΔTSS A val, + topology",
            "ΔTSS B val, camera only",
            "ΔTSS B val, + topology",
            "ΔTSS DTLD test",
            "ΔFalse-Go A val, camera only",
            "ΔFalse-Go B val, camera only",
            "ΔPictogram macro (DTLD)",
        ],
        [difference(step) for step in STEPS],
    )


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--seeds", action="store_true", help="R against M over three runs each")
    which.add_argument("--resolution", action="store_true", help="the resolution ablation")
    which.add_argument("--recipe", action="store_true", help="the recipe ablation (dtsu.experiments)")
    args = ap.parse_args()
    if args.seeds:
        seeds_tables()
    elif args.recipe:
        recipe_tables()
    elif args.resolution:
        resolution_tables()
    else:
        published_run()


if __name__ == "__main__":
    main()
