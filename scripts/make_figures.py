"""Figures of the thesis and the paper, drawn from the files in results/ only.

  python scripts/make_figures.py --out Thesis/figures                 # every figure, thesis text width
  python scripts/make_figures.py --out Paper/figures --paper          # the paper's figures, one IEEE column

Entities keep their color everywhere: R blue, M orange, every other model gray. Points are single runs, bars or ticks
their mean. ``label_distribution`` reads results/label_distribution.json, written with ``--label-counts`` from
data/labels.
"""
import argparse
import collections
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from make_tables import model_row  # noqa: E402

from dtsu import COLORS, DIRECTIONS, sources  # noqa: E402
from dtsu.experiments import LATENCY_MS  # noqa: E402
from dtsu.jsonio import read_json  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, "results")
BLUE, ORANGE = "#2a78d6", "#eb6834"  # R and M, in every figure
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MODEL = {"R": BLUE, "M": ORANGE}
SIGNAL = {"none": "#c9c8c2", "red": "#d93a3a", "yellow": "#eda100", "green": "#1f9d55"}  # the lamp's own color
# the causes have their own colors (not R's or M's), an order checked for color-blind separation of neighbours
CAUSES = (("not_found", "not found", "#6a4ce2"), ("called_not_relevant", "judged not for ego", "#1baf7a"),
          ("wrong_color", "wrong color", "#ee7fac"), ("decoder_chose_another", "rule chose otherwise", "#eda100"))
CELL_NAMES = {"A_val": "OpenLane-V2 A val", "B_val": "OpenLane-V2 B val", "DTLD_route": "DTLD test"}
OOD = (("lisa_day", "LISA, day"), ("lisa_night", "LISA, night"), ("s2tld_720p", "S$^2$TLD 720p"),
       ("s2tld_1080p", "S$^2$TLD 1080p"), ("vzc_all", "VZC-TLD"))
THESIS_WIDTH, COLUMN = 6.2, 3.45  # inches

plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.linewidth": 0.7,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titlesize": 8.5,
    "legend.frameon": False, "lines.linewidth": 1.8, "pdf.fonttype": 42,
})


def load(name):
    return read_json(os.path.join(RESULTS, name))


def dots(ax, x, y, runs, color, horizontal):
    """One mark per run, with a tick at their mean."""
    mean = float(np.mean(runs))
    if horizontal:
        ax.plot(runs, [y] * len(runs), "o", ms=4.5, color=color, mec="white", mew=0.6, zorder=3)
        ax.plot([mean, mean], [y - 0.17, y + 0.17], color=color, lw=2, zorder=2)
    else:
        ax.plot([x] * len(runs), runs, "o", ms=4.5, color=color, mec="white", mew=0.6, zorder=3)
        ax.plot([x - 0.17, x + 0.17], [mean, mean], color=color, lw=2, zorder=2)
    return mean


def model_legend(target, models=("R", "M"), **kw):
    h = [plt.Line2D([], [], marker="o", ls="-", lw=2, ms=4.5, mec="white", mew=0.6, color=MODEL[m],
                    label=f"{m} (3 runs, mean)") for m in models]
    target.legend(handles=h, **kw)


# ------------------------------------------------------------------ figures
def label_distribution(width):
    """OpenLane-V2 A + B, kept frames: the rebuilt labels next to Fig. 3 of Zou et al. (read off the published figure)."""
    ours = load("label_distribution.json")["share"]
    paper = {"straight": {"none": 7.0, "red": 40.7, "yellow": 2.5, "green": 49.7},
             "left": {"none": 7.2, "red": 41.3, "yellow": 2.8, "green": 48.8},
             "right": {"none": 96.9, "red": 0.3, "yellow": 0.2, "green": 2.7}}
    fig, ax = plt.subplots(figsize=(width, 2.5))
    ys, names = [], []
    for i, d in enumerate(DIRECTIONS):
        for k, (tag, data) in enumerate((("this work", ours), ("Zou et al.", paper))):
            y, left = i * 2.5 + k, 0
            for c in ("none", "red", "yellow", "green"):
                v = data[d][c]
                ax.barh(y, v, 0.8, left=left, color=SIGNAL[c], edgecolor="white", linewidth=1.2, label=c if not ys else None)
                if v >= 6:
                    ax.text(left + v / 2, y, f"{v:.1f}", ha="center", va="center", fontsize=7.5, color=INK if c in ("none", "yellow") else "white")
                left += v
            ys.append(y)
            names.append(f"{d}, {tag}")
    ax.set_yticks(ys, names)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of kept frames (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.4, 1.0), handlelength=1, columnspacing=1.4)
    return fig


def recipe_ablation(width):
    """Every model of the ablation table, one panel per metric (single seed)."""
    order = [m for m in ("M", "F0", "F7", "F8", "W", "F8F", "WF", "R", "S")]
    rows = {m: model_row(m) for m in order}
    order = [m for m in order if rows[m]]
    fg = lambda cell: lambda r: r["m"][cell]["false_go"] if cell in r["m"] else None
    panels = (("Pictogram macro recall, DTLD", lambda r: r["picto"]), ("Mean out-of-domain AP", lambda r: r["ood"]),
              ("False-Go, A val (camera only)", fg("A_val_camera_only")), ("False-Go, B val (camera only)", fg("B_val_camera_only")))
    fig, axes = plt.subplots(2, 2, figsize=(width, 3.9), sharex=True)
    for ax, (title, get) in zip(axes.flat, panels):
        vals = [get(rows[m]) for m in order]
        have = [v for v in vals if v is not None]
        lo, hi = min(have), max(have)
        for i, (m, v) in enumerate(zip(order, vals)):
            if v is None:
                ax.text(i, lo - 0.1 * (hi - lo), "n/a", ha="center", va="center", fontsize=7, color=MUTED)
                continue
            ax.plot(i, v, "o", ms=6, color=MODEL.get(m, "#7a7974"))
            ax.text(i, v + 0.10 * (hi - lo), f"{v:.3f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_ylim(lo - 0.22 * (hi - lo), hi + 0.32 * (hi - lo))
        ax.set_title(title, loc="left")
        ax.set_xticks(range(len(order)), order)
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.grid(axis="x", visible=False)
        for lab, m in zip(ax.get_xticklabels(), order):
            lab.set_color(INK)
            lab.set_fontweight("bold" if m == "R" else "normal")
    return fig


def resolution_tradeoff(width):
    runs = {1024: load("ablation_resolution/1024.json"), 1280: load("R.json"), 1536: load("ablation_resolution/1536.json")}
    shade = {1024: "#9cc3ee", 1280: BLUE, 1536: "#12407a"}  # one hue, light to dark with the input size
    bins = [("0-15px", "<15"), ("15-20px", "15–20"), ("20-30px", "20–30"), ("30-1e+09px", "≥30")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(width, 2.5), gridspec_kw={"width_ratios": (1.15, 1)})
    for k, (res, r) in enumerate(runs.items()):
        h = r["attributes"]["DTLD_test"]["picto_macro_by_height"]
        a.bar(np.arange(4) + (k - 1) * 0.27, [h[key]["a"] for key, _ in bins], 0.24, color=shade[res], label=f"{res} px" + (" (R)" if res == 1280 else ""))
    a.set_xticks(range(4), [n for _, n in bins])
    a.set_xlabel("lamp height in the source image (px)")
    a.set_title("(a) Pictogram macro recall, DTLD", loc="left")
    a.set_ylim(0, 1)
    a.grid(axis="x", visible=False)
    a.legend(fontsize=7.5, loc="upper left", handlelength=1, ncol=3, columnspacing=0.8, handletextpad=0.4)
    styles = (("A_val_camera_only", "A val", "o", "-"), ("B_val_camera_only", "B val", "s", "--"), ("DTLD_test", "DTLD test", "^", ":"))
    for cell, name, mark, ls in styles:
        y = [r["maneuver_metrics"]["a"][cell]["tss"] for r in runs.values()]
        b.plot([LATENCY_MS[k] for k in runs], y, ls, marker=mark, ms=5, color=MUTED, lw=1.4)
        b.text(LATENCY_MS[1536] + 1.2, y[-1], name, va="center", fontsize=7.5, color=INK)
    b.set_xlim(19, 66)
    b.set_xticks([LATENCY_MS[k] for k in runs], [f"{LATENCY_MS[k]:g}" for k in runs])
    b.set_xlabel("network latency (ms) at 1024, 1280, 1536 px")
    b.set_title("(b) TSS", loc="left")
    return fig


def per_direction(width):
    d = load("seeds/per_direction.json")
    fig, axes = plt.subplots(2, 3, figsize=(width, 3.9), sharex=True)
    for j, (cell, name) in enumerate(CELL_NAMES.items()):
        for i, (metric, label) in enumerate((("acc_color", "color accuracy"), ("false_go", "False-Go"))):
            ax = axes[i, j]
            for x, k in enumerate(DIRECTIONS):
                few = d["labels"][cell][k]["stop"] < 50
                if metric == "acc_color":
                    maj = d["labels"][cell][k]["majority_share"]
                    ax.plot([x - 0.38, x + 0.38], [maj, maj], color=MUTED, lw=1, ls=(0, (3, 2)))
                elif few:
                    ax.text(x, 0.5, f"{d['labels'][cell][k]['stop']} red labels,\nnot shown", ha="center", va="center", fontsize=6.5,
                            color=MUTED, transform=ax.get_xaxis_transform())
                    continue
                for off, m in ((-0.19, "R"), (0.19, "M")):
                    dots(ax, x + off, None, d[m][cell][k][metric]["runs"], MODEL[m], False)
            ax.set_xticks(range(3), DIRECTIONS)
            ax.set_xlim(-0.6, 2.6)
            ax.grid(axis="x", visible=False)
            ax.tick_params(axis="x", labelcolor=INK)
            if i == 0:
                ax.set_title(name, loc="left")
                ax.set_ylim(0.5, 1.0)
            else:
                ax.set_ylim(0, 0.2 if j < 2 else 0.08)
            if j == 0:
                ax.set_ylabel(label)
    h = [plt.Line2D([], [], marker="o", ls="-", lw=2, ms=4.5, mec="white", mew=0.6, color=MODEL[m], label=f"{m} (3 runs, mean)") for m in "RM"]
    h.append(plt.Line2D([], [], color=MUTED, lw=1, ls=(0, (3, 2)), label="always the most frequent color"))
    fig.legend(handles=h, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.99), fontsize=8)
    return fig


def ood_ap(width):
    """Center AP out of domain, each run, with R - M and its CI written at the right."""
    d = load("seeds/R_vs_M_ood.json")
    rows = [(n, d["cells"][c]["R"]["AP_runs"], d["cells"][c]["M"]["AP_runs"], d["cells"][c]["d_AP"], d["cells"][c]["d_AP_ci95"]) for c, n in OOD]
    mean = [np.mean([d["cells"][c][m]["AP_runs"] for c, _ in OOD], 0).tolist() for m in "RM"]
    rows.append(("Mean", *mean, d["mean_ood_AP"]["d"], d["mean_ood_AP"]["d_ci95"]))
    small = width < 5
    fig, ax = plt.subplots(figsize=(width, 2.35 if small else 2.6))
    side = {"va": "center", "fontsize": 7.5, "transform": ax.get_yaxis_transform()}
    for i, (_, r, m, diff, ci) in enumerate(rows):
        y = i + (0.35 if i == len(rows) - 1 else 0)
        mr, mm = float(np.mean(r)), float(np.mean(m))
        ax.plot([mm, mr], [y, y], color=GRID, lw=4, zorder=1, solid_capstyle="butt")
        dots(ax, None, y, r, MODEL["R"], True)
        dots(ax, None, y, m, MODEL["M"], True)
        ax.text(1.02, y, f"{diff:+.3f}" + ("" if small else f"  [{ci[0]:+.3f}, {ci[1]:+.3f}]"), **side, color=INK)
    ax.text(1.02, -0.85, "R − M" + ("" if small else "  [95% CI]"), **side, color=MUTED)
    ax.axhline(len(rows) - 1.33, color=MUTED, lw=0.6)
    ax.set_yticks([i + (0.35 if i == len(rows) - 1 else 0) for i in range(len(rows))], [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(len(rows) - 0.2, -0.5)
    ax.set_xlim(0.45, 0.95)
    ax.set_xlabel("center AP")
    ax.grid(axis="y", visible=False)
    model_legend(ax, ncol=2, loc="lower center", bbox_to_anchor=(0.35 if small else 0.5, 1.06 if small else 1.0), fontsize=7.5)
    return fig


def false_go_causes(width):
    """False-Go per 100 red maneuvers, split by cause, mean of three runs."""
    d = load("false_go_causes.json")
    small = width < 5
    fig, axes = plt.subplots(3, 1, figsize=(width, 2.9 if small else 2.8), sharex=False)
    for ax, (cell, name) in zip(axes, CELL_NAMES.items()):
        top = 0
        for y, m in enumerate("RM"):
            left, n = 0, d[m][0][cell]["red_maneuvers"]
            for key, label, color in CAUSES:
                v = 100 * float(np.mean([r[cell]["causes"][key]["count"] for r in d[m]])) / n
                ax.barh(y, v, 0.78, left=left, color=color, edgecolor="white", linewidth=1.2, label=label if y == 0 else None)
                left += v
            top = max(top, left)
            ax.text(left, y, f" {left:.1f}", va="center", fontsize=7.5, color=INK)
        x = 0
        ax.set_xlim(x, top * 1.12)
        ax.set_yticks([0, 1], ["R", "M"])
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.invert_yaxis()
        ax.set_title(name, loc="left", pad=3)
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlabel("False-Go per 100 red maneuvers")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=2 if small else 4, loc="lower center", bbox_to_anchor=(0.5, 0.98), fontsize=7.5, handlelength=1, columnspacing=1.2)
    return fig


FIGURES = {"label_distribution": label_distribution, "recipe_ablation": recipe_ablation, "resolution_tradeoff": resolution_tradeoff,
           "per_direction_R_vs_M": per_direction, "r_vs_m_ood_ap": ood_ap, "false_go_causes": false_go_causes}
PAPER = ("false_go_causes",)  # the OOD AP is a table there


def count_labels():
    """Share of each color per maneuver over the kept frames of OpenLane-V2 A + B, train and val."""
    n, frames = {d: collections.Counter() for d in DIRECTIONS}, 0
    for lab, root in sources.openlane_sets().values():
        for r in sources.load_records(lab, root):
            frames += 1
            for d in DIRECTIONS:
                n[d][r["color"][d]] += 1
    out = {"sets": list(sources.openlane_sets()), "frames": frames, "share": {d: {c: 100 * n[d][c] / frames for c in COLORS} for d in DIRECTIONS}}
    with open(os.path.join(RESULTS, "label_distribution.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="Thesis/figures")
    ap.add_argument("--paper", action="store_true", help="only the paper's figures, one column wide")
    ap.add_argument("--label-counts", action="store_true", help="first rewrite results/label_distribution.json from data/labels")
    ap.add_argument("--only", nargs="+", choices=list(FIGURES))
    ap.add_argument("--format", default="pdf")
    args = ap.parse_args()
    if args.label_counts:
        count_labels()
    os.makedirs(args.out, exist_ok=True)
    for name in args.only or (PAPER if args.paper else FIGURES):
        fig = FIGURES[name](COLUMN if args.paper else THESIS_WIDTH)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"{name}.{args.format}"), bbox_inches="tight", dpi=200)
        plt.close(fig)
        print("wrote", os.path.join(args.out, f"{name}.{args.format}"))


if __name__ == "__main__":
    main()
