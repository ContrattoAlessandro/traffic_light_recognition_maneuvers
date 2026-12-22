"""LaTeX tabulars of the thesis and the paper, written from the files in results/ only.

  python scripts/make_latex_tables.py --out Thesis/tables

Each file holds one ``tabular`` (no float, no caption), to be read with \\input. Over several runs every value is the
mean, with the sample standard deviation (ddof 1) where the table shows one; differences carry the cluster-bootstrap
95% CI stored in the result file.
"""

import argparse
import os

import numpy as np

from dtsu import DIRECTIONS
from dtsu.experiments import EXPERIMENTS, LATENCY_MS, STEPS
from dtsu.results import ORDER, exists, load, mean_ood_runs, model_row

CELLS = (
    ("A_val_camera_only", "OpenLane-V2 A~val"),
    ("B_val_camera_only", "OpenLane-V2 B~val"),
    ("DTLD_route_test_common", "DTLD test"),
    ("A_val", "A~val, with lanes"),
    ("B_val", "B~val, with lanes"),
    ("DTLD_junction_test", "DTLD test, junction labels"),
)
METRICS = ("acc_color", "acc_pass", "em", "tss", "false_go", "false_stop")
OOD = (
    ("lisa_day", "LISA, day"),
    ("lisa_night", "LISA, night"),
    ("s2tld_720p", "S$^2$TLD 720p"),
    ("s2tld_1080p", "S$^2$TLD 1080p"),
    ("vzc_all", "VZC-TLD"),
)
OTHER_OOD = (("s2tld_1080p_horizontal", "S$^2$TLD 1080p, horizontal"), ("vzc_horizontal", "VZC-TLD, horizontal"))
IN_DOMAIN = (
    ("atlas_test", "ATLAS test"),
    ("bdd_day", "BDD100K val, day"),
    ("bdd_night", "BDD100K val, night"),
    ("bdd_horizontal", "BDD100K val, horizontal"),
)


# ------------------------------------------------------------------ numbers and layout
def number(x):
    return "--" if x is None else f"{x:.3f}"


def pm(runs):
    """Mean and sample standard deviation over runs."""
    return f"{np.mean(runs):.3f}\\,{{\\tiny$\\pm$\\,{np.std(runs, ddof=1):.3f}}}"


def ci(x, key):
    """The difference ``x[key]`` and its CI; bold when the CI excludes zero."""
    lo, hi = x[key + "_ci95"]
    s = f"{x[key]:+.3f}\\;[{lo:+.3f},\\,{hi:+.3f}]"
    return f"$\\mathbf{{{s}}}$" if lo * hi > 0 else f"${s}$"


def stacked(x, key, sign=1):
    """The difference over its CI; sign -1 turns a - b into b - a."""
    if x is None:
        return "--"
    lo, hi = sorted(sign * v for v in x[key + "_ci95"])
    return f"\\shortstack{{${sign * x[key] + 0.0:+.3f}$\\\\{{\\tiny $[{lo:+.3f},\\,{hi:+.3f}]$}}}}"


def tabular(spec, rows):
    """A booktabs tabular. spec: its columns; rows: every line between the top and the bottom rule."""
    return "\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}%\n"


# ------------------------------------------------------------------ tables of the thesis
def in_domain():
    """R against M in domain, three runs each: every metric, and the paired differences of TSS and False-Go."""
    cells = load("seeds/R_vs_M.json")["cells"]
    blocks = {
        "A_val_camera_only": "Primary cells (camera only; route labels on DTLD)",
        "A_val": "Secondary cells (with the lane-topology mask; junction-rule labels on DTLD)",
    }
    rows = [
        "Test set & Model & $\\acccolor\\uparrow$ & $\\accpass\\uparrow$ & $\\EM\\uparrow$ & $\\TSS\\uparrow$ & "
        "$\\FG\\downarrow$ & $\\FS\\downarrow$ \\\\"
    ]
    for key, name in CELLS:
        c, p = cells[key], cells[key]["paired"]
        if key in blocks:
            rows += ["\\midrule", f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{blocks[key]}}}}} \\\\"]
        else:
            rows.append("\\addlinespace[3pt]")
        for m, side in (("R", "a_runs"), ("M", "b_runs")):
            head = f"{name} ({p['frames']:,})" if m == "R" else ""
            rows.append(f"{head} & \\textbf{{{m}}} & " + " & ".join(pm(c[side][k]["runs"]) for k in METRICS) + " \\\\")
        rows.append(
            " & $\\mathbf{R}-\\mathbf{M}$ & \\multicolumn{3}{r}{$\\Delta\\TSS$: "
            + ci(p, "d_tss")
            + "} & \\multicolumn{3}{r}{$\\Delta\\FG$: "
            + ci(p, "d_false_go")
            + "} \\\\"
        )
    return tabular("llcccccc", rows)


def per_direction():
    """R and M per maneuver, next to the majority color of the labels."""
    d = load("seeds/per_direction.json")
    rows = [
        (
            "Test set & Maneuver & Red & Maj. & \\multicolumn{2}{c}{$\\acccolor\\uparrow$} & "
            "\\multicolumn{2}{c}{$\\accpass\\uparrow$} & \\multicolumn{2}{c}{$\\FG\\downarrow$} \\\\"
        ),
        "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(l){9-10}",
        " & & labels & color & \\textbf{R} & \\textbf{M} & \\textbf{R} & \\textbf{M} & \\textbf{R} & \\textbf{M} \\\\",
    ]
    for cell, name in (("A_val", "A~val"), ("B_val", "B~val"), ("DTLD_route", "DTLD test")):
        rows.append("\\midrule")
        for k in DIRECTIONS:
            lab = d["labels"][cell][k]
            vals = [pm(d[m][cell][k][q]["runs"]) for q in ("acc_color", "acc_pass", "false_go") for m in "RM"]
            rows.append(
                f"{name if k == DIRECTIONS[0] else ''} & {k} & {lab['stop']:,} & {lab['majority_share']:.3f} & "
                + " & ".join(vals)
                + " \\\\"
            )
    return tabular("llrccccccc", rows)


def ood():
    """Detection of R and M on every perception cell, three runs each."""
    d = load("seeds/R_vs_M_ood.json")
    rows = [
        "Test set & Lights & Model & AP & Recall & Precision & Color acc. & Yellow recall & "
        "$\\Delta\\AP$ [95\\% CI] \\\\"
    ]

    def block(cells, title):
        rows.extend(["\\midrule", f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\"])
        for key, name in cells:
            c = d["cells"][key]
            for m in "RM":
                x = c[m]
                v = (
                    [pm(x["AP_runs"])]
                    + [f"{x[k]:.3f}" for k in ("recall", "precision", "color_acc")]
                    + [f"{x['color_recall']['yellow']:.3f}"]
                )
                rows.append(
                    (f"{name} & {c['lights']:,}" if m == "R" else " &")
                    + f" & \\textbf{{{m}}} & "
                    + " & ".join(v)
                    + (" & " + ci(c, "d_AP") if m == "R" else " & ")
                    + " \\\\"
                )

    block(OOD, "Out of domain for both models: the cells of the claim")
    r, m = (pm(mean_ood_runs(d["cells"], model)) for model in "RM")
    rows.append("\\addlinespace[2pt]")
    rows.append(f"\\textbf{{Mean of the five}} & & \\textbf{{R}} & {r} & & & & & {ci(d['mean_ood_AP'], 'd')} \\\\")
    rows.append(f" & & \\textbf{{M}} & {m} & & & & & \\\\")
    block(OTHER_OOD, "Out of domain, horizontal lights only")
    block(IN_DOMAIN, "In the training domain of \\textbf{R}, not of \\textbf{M} (reference only)")
    return tabular("lrlcccccc", rows)


def vzc():
    """Stop or go decisions of R and M on VZC-TLD, against its image labels."""
    d = load("seeds/R_vs_M_ood.json")["vzc_decision"]
    keys = ("accuracy", "false_go", "false_stop")
    rows = ["Model & Decision accuracy $\\uparrow$ & $\\FG\\downarrow$ & $\\FS\\downarrow$ \\\\", "\\midrule"]
    rows += [f"\\textbf{{{m}}} & " + " & ".join(pm(d[k][f"{m}_runs"]) for k in keys) + " \\\\" for m in "RM"]
    rows += ["\\midrule", "$\\mathbf{R}-\\mathbf{M}$ & " + " & ".join(ci(d[k], "d") for k in keys) + " \\\\"]
    return tabular("lccc", rows)


def causes():
    """What goes wrong in every False-Go of R and M, mean of three runs."""
    d = load("false_go_causes.json")
    keys = ("not_found", "called_not_relevant", "wrong_color", "decoder_chose_another")
    rows = ["Test set & Model & All & Not found & Not for ego & Wrong color & Rule chose otherwise & Active \\\\"]
    for cell, name in (("A_val", "A~val"), ("B_val", "B~val"), ("DTLD_route", "DTLD test")):
        n = d["R"][0][cell]["red_maneuvers"]
        rows.append("\\midrule")
        for m in "RM":
            runs = [r[cell] for r in d[m]]
            total = np.mean([r["false_go"] for r in runs])
            v = [np.mean([r["causes"][k]["count"] for r in runs]) for k in keys]
            active = np.mean([r["active"] for r in runs])
            rows.append(
                (f"{name} ({n:,})" if m == "R" else "")
                + f" & \\textbf{{{m}}} & {total:.1f} & "
                + " & ".join(f"{x:.1f} ({100 * x / total:.0f}\\%)" for x in v)
                + f" & {active:.1f} ({100 * active / total:.0f}\\%) \\\\"
            )
    return tabular("llrccccc", rows)


def attributes():
    """R's per-light attributes over its three runs."""
    runs = [load(f)["attributes"] for f in ("R.json", "seeds/R_seed1.json", "seeds/R_seed2.json")]
    sets = ("DTLD_test", "ATLAS_test", "LISA_test")

    def cell(ds, *keys):
        v = []
        for r in runs:
            x = r[ds]
            for k in keys:
                x = x.get(k) if x else None
            v.append(x and x["a"])
        return "--" if any(x is None for x in v) else pm(v)

    picto = [
        (f"\\quad Recall of \\code{{{c}}}", ("picto_recall", c))
        for c in ("circle", "arrow_left", "arrow_right", "arrow_straight")
    ]
    lines = [
        ("Pictogram, macro recall", ("picto_macro",)),
        *picto,
        ("\\quad Round lights read as arrows", ("false_arrow_on_circles",)),
        ("Color accuracy", ("color_acc",)),
        ("Yellow recall", ("yellow_recall",)),
        ("Junction accuracy", ("junction_acc",)),
    ]
    rows = ["Attribute & DTLD test & ATLAS test & LISA test (out of domain) \\\\", "\\midrule"]
    rows += [f"{name} & " + " & ".join(cell(ds, *keys) for ds in sets) + " \\\\" for name, keys in lines]
    return tabular("lccc", rows)


CHANGE = {
    "M": "joint classes, maneuver labels only",
    "F0": "factorized head, DTLD + OpenLane-V2",
    "F7": "+ ATLAS",
    "F8": "+ BDD100K",
    "W": "F8 + class weights",
    "F8F": "F8 + swapping flip",
    "WF": "both",
    "R": "WF at 1280\\,px",
    "S": "WF at 1536\\,px",
}


def recipe():
    """Every model of the ablation, one run each."""
    rows = [
        "Model & What it is & Ep.\\,/\\,thr. & \\multicolumn{3}{c}{$\\TSS\\uparrow$} & "
        "\\multicolumn{3}{c}{$\\FG\\downarrow$} & Picto. & OOD & Lat. \\\\",
        "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}",
        " & & & A~val & B~val & DTLD & A~val & B~val & DTLD & macro & AP & (ms) \\\\",
        "\\midrule",
    ]
    for name in ORDER:
        r = model_row(name)
        if r is None:
            continue
        a, b, dtld = r["maneuvers"]["A_val_camera_only"], r["maneuvers"]["B_val_camera_only"], r["dtld"] or {}
        values = [
            a["tss"],
            b["tss"],
            dtld.get("tss"),
            a["false_go"],
            b["false_go"],
            dtld.get("false_go"),
            r["picto"],
            r["ood"],
        ]
        rows.append(
            f"{f'\\textbf{{{name}}}' if name in 'RM' else name} & {CHANGE[name]} & "
            f"{r['selection']['epoch']}\\,/\\,{r['selection']['threshold']:.2f} & {' & '.join(map(number, values))} & "
            f"{LATENCY_MS[EXPERIMENTS[name].resolution]:g} \\\\"
        )
    return tabular("llccccccccrr", rows)


def steps():
    """Every step of the ablation, paired on the same frames."""
    rows = [
        (
            "Step & $\\Delta\\TSS$ A~val & $\\Delta\\TSS$ B~val & $\\Delta\\TSS$ DTLD & "
            "$\\Delta\\FG$ A~val & $\\Delta\\FG$ B~val & $\\Delta$ picto.\\ macro \\\\"
        ),
        "\\midrule",
    ]
    for s in STEPS:
        if not exists(s.file):
            continue
        r, sign = load(s.file), 1 if s.new_side == "a" else -1
        moves = EXPERIMENTS[s.old].head == "moves"
        p = r["paired"] if moves else r["maneuvers"]
        dtld = p["DTLD_route_test_common" if moves else "DTLD_test"]
        picto = None if moves else r["attributes"]["DTLD_test"]["picto_macro"]
        cells = [
            (p["A_val_camera_only"], "d_tss"),
            (p["B_val_camera_only"], "d_tss"),
            (dtld, "d_tss"),
            (p["A_val_camera_only"], "d_false_go"),
            (p["B_val_camera_only"], "d_false_go"),
            (picto, "d"),
        ]
        rows.append(f"{s.new}$-${s.old} & " + " & ".join(stacked(x, k, sign) for x, k in cells) + " \\\\")
        rows.append("\\addlinespace[3pt]")
    return tabular("lcccccc", rows[:-1])


def steps_ood(pairs):
    """Center AP out of domain, per test set and on average, for pairs of models of the recipe (one run each)."""
    files = [load(f"ablation_recipe/{a}_vs_{b}_ood.json") for a, b in pairs]
    rows = ["Test set & " + " & ".join(f"{a}$-${b}" for a, b in pairs) + " \\\\", "\\midrule"]
    for key, name in OOD:
        rows.append(f"{name} & " + " & ".join(stacked(d["cells"][key], "d_AP") for d in files) + " \\\\")
    rows += ["\\midrule", "\\textbf{Mean} & " + " & ".join(stacked(d["mean_ood_AP"], "d") for d in files) + " \\\\"]
    return tabular("l" + "c" * len(pairs), rows)


def recipe_ood():
    return steps_ood((("F0", "M"), ("F7", "F0"), ("F8", "F7"), ("F7", "M"), ("F8", "F0")))


def selections():
    """Seed, hardware, selection and scores of every run of R and M."""
    d = load("seeds/R_vs_M.json")
    rows = [
        "Model & Seed & GPU & Epoch & Threshold & $\\TSS$ A~val & $\\TSS$ B~val & $\\TSS$ DTLD & OOD AP \\\\",
        "\\midrule",
    ]
    o = load("seeds/R_vs_M_ood.json")["cells"]
    for m, runs, side in (("R", d["r_runs"], "a_runs"), ("M", d["m_runs"], "b_runs")):
        for i, r in enumerate(runs):
            t = [
                d["cells"][c][side]["tss"]["runs"][i]
                for c in ("A_val_camera_only", "B_val_camera_only", "DTLD_route_test_common")
            ]
            ap = mean_ood_runs(o, m)[i]
            seed = "none" if m == "M" and i == 0 else str(i)
            rows.append(
                (f"\\textbf{{{m}}}" if i == 0 else "")
                + f" & {seed} & {'RTX 5070' if i == 0 else 'L4'} & {r['selection']['epoch']} & "
                f"{r['selection']['threshold']:.2f} & " + " & ".join(f"{x:.4f}" for x in t) + f" & {ap:.3f} \\\\"
            )
        if m == "R":
            rows.append("\\midrule")
    return tabular("lllccrrrr", rows)


def epochs():
    """Best tune mean over the thresholds, per epoch: the curves behind every selection."""
    runs = [
        ("\\textbf{R}, seed 0", "R.json"),
        ("\\textbf{R}, seed 1", "seeds/R_seed1.json"),
        ("\\textbf{R}, seed 2", "seeds/R_seed2.json"),
        ("WF (1024\\,px)", "ablation_resolution/1024.json"),
        ("S (1536\\,px)", "ablation_resolution/1536.json"),
        None,
        ("\\textbf{M}, no seed", "M.json"),
        ("\\textbf{M}, seed 1", "seeds/M_seed1.json"),
        ("\\textbf{M}, seed 2", "seeds/M_seed2.json"),
    ]
    rows = ["Run & Epoch 0 & Epoch 1 & Epoch 2 & Epoch 3 & Epoch 4 & Selected \\\\", "\\midrule"]
    for r in runs:
        if r is None:
            rows.append("\\midrule")
            continue
        s = load(r[1])["selection"]
        best = {}
        for k, v in s["grid"].items():
            e = int(k[1 : k.index("_")])
            best[e] = max(best.get(e, 0), v)
        assert max(best, key=best.get) == s["epoch"], r
        vals = [
            ("--" if e not in best else f"\\textbf{{{best[e]:.3f}}}" if e == s["epoch"] else f"{best[e]:.3f}")
            for e in range(5)
        ]
        rows.append(f"{r[0]} & " + " & ".join(vals) + f" & {s['epoch']}\\,/\\,{s['threshold']:.2f} \\\\")
    return tabular("lcccccc", rows)


# ------------------------------------------------------------------ shorter tables of the paper
def paper_recipe_ood():
    return steps_ood((("F0", "M"), ("F7", "F0"), ("F8", "F7")))


def paper_in_domain():
    cells = load("seeds/R_vs_M.json")["cells"]
    rows = [
        "& \\multicolumn{3}{c}{$\\TSS\\uparrow$} & \\multicolumn{3}{c}{$\\FG\\downarrow$} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
        "Test set & \\textbf{R} & \\textbf{M} & $\\Delta$ & \\textbf{R} & \\textbf{M} & $\\Delta$ \\\\",
        "\\midrule",
    ]
    for key, name in CELLS:
        if key == "A_val":
            rows.append("\\midrule")
        c = cells[key]
        p = c["paired"]
        rows.append(
            f"{name} & "
            + " & ".join(
                f"{pm(c['a_runs'][k]['runs'])} & {pm(c['b_runs'][k]['runs'])} & {ci(p, 'd_' + k)}"
                for k in ("tss", "false_go")
            )
            + " \\\\"
        )
    return tabular("lcccccc", rows)


def paper_ood():
    d = load("seeds/R_vs_M_ood.json")
    rows = ["Test set & \\textbf{R} & \\textbf{M} & $\\Delta$ [95\\% CI] \\\\", "\\midrule"]
    for key, name in OOD + OTHER_OOD:
        c = d["cells"][key]
        if key == OTHER_OOD[0][0]:
            r, m = (pm(mean_ood_runs(d["cells"], model)) for model in "RM")
            rows += [f"\\textbf{{Mean}} & {r} & {m} & {ci(d['mean_ood_AP'], 'd')} \\\\", "\\midrule"]
        rows.append(f"{name} & {pm(c['R']['AP_runs'])} & {pm(c['M']['AP_runs'])} & {ci(c, 'd_AP')} \\\\")
    return tabular("lccc", rows)


TABLES = {
    "in_domain": in_domain,
    "per_direction": per_direction,
    "ood": ood,
    "vzc_decision": vzc,
    "attributes": attributes,
    "false_go_causes": causes,
    "recipe": recipe,
    "recipe_steps": steps,
    "recipe_ood": recipe_ood,
    "runs": selections,
    "epochs": epochs,
}
PAPER = {
    "in_domain": paper_in_domain,
    "ood": paper_ood,
    "attributes": attributes,
    "recipe": recipe,
    "recipe_steps": steps,
    "recipe_ood": paper_recipe_ood,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="Thesis/tables")
    ap.add_argument("--only", nargs="+", choices=list(TABLES))
    ap.add_argument("--paper", action="store_true", help="the paper's shorter tables (with --out Paper/tables)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tables = PAPER if args.paper else TABLES
    for name in args.only or tables:
        with open(os.path.join(args.out, name + ".tex"), "w", encoding="utf-8", newline="\n") as f:
            f.write("% written by scripts/make_latex_tables.py, do not edit\n" + tables[name]())
        print("wrote", os.path.join(args.out, name + ".tex"))


if __name__ == "__main__":
    main()
