"""Print the README / paper tables (Markdown) from the evaluation files in results/.

  python scripts/make_tables.py                      # the published run of R
  python scripts/make_tables.py --seeds              # R against M over three runs each
  python scripts/make_tables.py --resolution         # resolution ablation
  python scripts/make_tables.py --recipe             # recipe ablation M -> F0 -> F7 -> F8 -> W -> WF -> R, F8F, S
"""
import argparse
import os
import sys
from statistics import mean, stdev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dtsu.experiments import EXPERIMENTS, LATENCY_MS, RESULTS, STEPS  # noqa: E402
from dtsu.jsonio import read_json  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
MANEUVER_ROWS = (("A_val", "OpenLane-V2 A val, US rule + lane-topology prior"), ("A_val_camera_only", "OpenLane-V2 A val, US rule, camera only"),
                 ("B_val", "OpenLane-V2 B val, US rule + lane-topology prior"), ("B_val_camera_only", "OpenLane-V2 B val, US rule, camera only"),
                 ("DTLD_test", "DTLD test, junction rule (German)"))
DETECTION = (("atlas_test", "ATLAS test"), ("lisa_day", "LISA test, day"), ("lisa_night", "LISA test, night"),
             ("s2tld_720p", "S2TLD 720p"), ("s2tld_1080p", "S2TLD 1080p"), ("s2tld_1080p_horizontal", "S2TLD 1080p, horizontal lights"),
             ("bdd_day", "BDD100K val, day"), ("bdd_night", "BDD100K val, night"), ("bdd_horizontal", "BDD100K val, horizontal lights"),
             ("vzc_all", "VZC-TLD"), ("vzc_horizontal", "VZC-TLD, horizontal lights"))
TRAINED_ON = {"atlas_test", "bdd_day", "bdd_night", "bdd_horizontal"}
SEED_CELLS = (("A_val_camera_only", "OpenLane-V2 A val, camera only"), ("B_val_camera_only", "OpenLane-V2 B val, camera only"),
              ("DTLD_route_test_common", "DTLD test, route labels"), ("A_val", "A val, + lane-topology prior (secondary)"),
              ("B_val", "B val, + lane-topology prior (secondary)"), ("DTLD_junction_test", "DTLD test, junction-rule labels (secondary)"))
OOD_AP = ("lisa_day", "lisa_night", "s2tld_720p", "s2tld_1080p", "vzc_all")  # in no training set of M ... S


def load(name):
    return read_json(os.path.join(ROOT, name))


def f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def a(cell):
    return None if cell is None else cell["a"]


def main_tables(r):
    print("**Per-maneuver signals** (straight, left, right). TSS = (Acc_color + Acc_pass + EM) / 3.\n")
    print("| Test set | Frames | TSS | Acc_color | EM | False-Go | False-Stop |")
    print("|---|---|---|---|---|---|---|")
    for key, label in MANEUVER_ROWS:
        m, n = r["maneuver_metrics"]["a"][key], r["maneuvers"][key]["frames"]
        print(f"| {label} | {n:,} | {f(m['tss'])} | {f(m['acc_color'])} | {f(m['em'])} | {f(m['false_go'])} | {f(m['false_stop'])} |")
    at = r["attributes"]
    d, atl, lisa = at["DTLD_test"], at["ATLAS_test"], at["LISA_test"]
    print("\n**Per-light attributes**, on the labelled lights the model detects (center matching).\n")
    print("| Attribute | DTLD test | ATLAS test | LISA test (out of domain) |")
    print("|---|---|---|---|")
    print(f"| Pictogram, macro recall | {f(a(d['picto_macro']))} | {f(a(atl['picto_macro']))} | {f(a(lisa['picto_macro']))} |")
    for c in ("circle", "arrow_left", "arrow_right", "arrow_straight"):
        row = [f(a(x["picto_recall"].get(c))) for x in (d, atl, lisa)]
        print(f"| Recall of {c.replace('_', ' ')} | " + " | ".join(row) + " |")
    print(f"| Color accuracy | {f(a(d['color_acc']))} | {f(a(atl['color_acc']))} | {f(a(lisa['color_acc']))} |")
    print(f"| Yellow recall | {f(a(d['yellow_recall']))} | {f(a(atl['yellow_recall']))} | {f(a(lisa['yellow_recall']))} |")
    print(f"| Junction accuracy | {f(a(d['junction_acc']))} | – | – |")
    hand = at["OpenLane_hand_labelled"]["false_arrow_on_circles"]
    print(f"\nOf the {at['OpenLane_hand_labelled']['lights']:,} hand-labelled OpenLane-V2 val lights the model detects, {f(a(hand))} of the "
          f"round ones are read as arrows. Pictogram macro recall on DTLD lamps under 20 px tall: {f(a(d['picto_macro_under_20px']))}.")
    print("\n**Detection** (center AP; ✱ = the training set includes this dataset's training split).\n")
    print("| Test set | Lights | AP | Recall | Precision | Color accuracy |")
    print("|---|---|---|---|---|---|")
    for key, label in DETECTION:
        c = r["detection"][key]
        mark = " ✱" if key in TRAINED_ON else ""
        print(f"| {label}{mark} | {c['lights']:,} | {f(c['a_AP'])} | {f(c['a']['recall'])} | {f(c['a']['precision'])} | {f(c['a']['color_acc'])} |")


def seeds_tables():
    """R against M over the runs of the publication protocol: seeds/R_vs_M.json and seeds/R_vs_M_ood.json."""
    def pm(v):
        return f"{mean(v):.3f} ± {stdev(v):.3f}"

    def diff(d, lohi):
        s = f"{d:+.3f} [{lohi[0]:+.3f}, {lohi[1]:+.3f}]"
        return f"**{s}**" if lohi[0] * lohi[1] > 0 else s

    cells, ood = load("seeds/R_vs_M.json")["cells"], load("seeds/R_vs_M_ood.json")
    print("| Test set | Frames | TSS R | TSS M | ΔTSS | False-Go R | False-Go M | ΔFalse-Go |\n|---|---|---|---|---|---|---|---|")
    for key, name in SEED_CELLS:
        c = cells[key]
        p, r, m = c["paired"], c["a_runs"], c["b_runs"]
        print(f"| {name} | {p['frames']:,} | {pm(r['tss']['runs'])} | {pm(m['tss']['runs'])} | {diff(p['d_tss'], p['d_tss_ci95'])} | "
              f"{pm(r['false_go']['runs'])} | {pm(m['false_go']['runs'])} | {diff(p['d_false_go'], p['d_false_go_ci95'])} |")
    print("\n| Test set | Lights | AP R | AP M | ΔAP |\n|---|---|---|---|---|")
    for key, name in DETECTION:
        c = ood["cells"][key]
        name += " ✱" if key in TRAINED_ON else ""
        print(f"| {name} | {c['lights']:,} | {pm(c['R']['AP_runs'])} | {pm(c['M']['AP_runs'])} | {diff(c['d_AP'], c['d_AP_ci95'])} |")
    avg = {s: [mean(x) for x in zip(*(ood["cells"][k][s]["AP_runs"] for k in OOD_AP))] for s in "RM"}
    print(f"| **Mean of the five out-of-domain sets** | | {pm(avg['R'])} | {pm(avg['M'])} | {diff(ood['mean_ood_AP']['d'], ood['mean_ood_AP']['d_ci95'])} |")


def resolution_table():
    runs = {1024: load("ablation_resolution/1024.json"), 1280: load("R.json"), 1536: load("ablation_resolution/1536.json")}
    pairs = {1024: load("ablation_resolution/R_vs_1024.json"), 1536: load("ablation_resolution/R_vs_1536.json")}
    latency = LATENCY_MS
    print("| Input | Selected epoch / threshold | TSS A val | TSS B val | TSS DTLD test | False-Go A / B / DTLD | DTLD pictogram macro | "
          "... under 20 px | Latency (ms) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for res, r in runs.items():
        m = r["maneuver_metrics"]["a"]
        d = r["attributes"]["DTLD_test"]
        fg = " / ".join(f(m[k]["false_go"]) for k in ("A_val", "B_val", "DTLD_test"))
        print(f"| {res}{' (R)' if res == 1280 else ''} | {r['selection']['epoch']} / {r['selection']['threshold']} | {f(m['A_val']['tss'])} | "
              f"{f(m['B_val']['tss'])} | {f(m['DTLD_test']['tss'])} | {fg} | {f(a(d['picto_macro']))} | {f(a(d['picto_macro_under_20px']))} | {latency[res]} |")
    print("\nR minus the other resolution, paired on the same frames / lights, with cluster-bootstrap 95% CIs:\n")
    print("| | ΔTSS A val | ΔTSS B val | ΔTSS DTLD test | ΔFalse-Go B val | ΔPictogram macro (DTLD) |")
    print("|---|---|---|---|---|---|")
    ci = lambda x, k="d_tss": f"{x[k]:+.3f} [{x[k + '_ci95'][0]:+.3f}, {x[k + '_ci95'][1]:+.3f}]"
    for res, p in pairs.items():
        mv, pm = p["maneuvers"], p["attributes"]["DTLD_test"]["picto_macro"]
        print(f"| 1280 − {res} | {ci(mv['A_val'])} | {ci(mv['B_val'])} | {ci(mv['DTLD_test'])} | {ci(mv['B_val'], 'd_false_go')} | "
              f"{pm['d']:+.3f} [{pm['d_ci95'][0]:+.3f}, {pm['d_ci95'][1]:+.3f}] |")


def model_row(name):
    """Metrics of one model of the ablation table (``dtsu.experiments.RESULTS``), or None if not evaluated yet."""
    file, side = RESULTS[name]
    if not os.path.exists(os.path.join(ROOT, file)):
        return None
    r = load(file)
    if EXPERIMENTS[name].head == "moves":  # scripts/evaluate_moves.py: one model, DTLD under the route labels
        m = r["maneuver_metrics"]
        det = r.get("detection")
        return {"sel": r["selection"], "m": m, "dtld": None, "picto": None,
                "ood": sum(det[k]["a_AP"] for k in OOD_AP) / len(OOD_AP) if det else None}
    m = r["maneuver_metrics"][side]
    return {"sel": r["selection"] if side == "a" else r["reference_selection"], "m": m, "dtld": m["DTLD_test"],
            "picto": r["attributes"]["DTLD_test"]["picto_macro"][side],
            "ood": sum(r["detection"][k][f"{side}_AP"] for k in OOD_AP) / len(OOD_AP) if "detection" in r else None}


def recipe_table():
    """M -> F0 -> F7 -> F8 -> W -> WF -> R, plus F8F (the flip without class weights) and S (1536 px): each step pairs a
    model with the one it changes (``dtsu.experiments.STEPS``)."""
    order = ("M", "F0", "F7", "F8", "W", "F8F", "WF", "R", "S")
    cm = lambda m, k, x: f"{f(m[k + '_camera_only'][x])} / {f(m[k][x])}"  # camera only / + lane-topology prior
    print("All rows are single-seed (seed 0; M is the original, unseeded run). OpenLane-V2 cells: camera only / with the "
          f"lane-topology prior. OOD AP: mean center AP over {', '.join(OOD_AP)}, out of domain for every row. "
          "M is scored on DTLD under the route labels, the others with the junction rule (their difference is in the "
          "F7 − M row below).\n")
    print("| Model | Change | Epoch / thr. | TSS A val | TSS B val | TSS DTLD test | False-Go A val | False-Go B val | "
          "False-Go DTLD | DTLD pictogram macro | OOD AP | Latency (ms) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in order:
        e, row = EXPERIMENTS[name], model_row(name)
        label = "**R**" if name == "R" else name
        if row is None:
            print(f"| {label} | {e.description} | not trained yet | | | | | | | | | |")
            continue
        m, d = row["m"], row["dtld"]
        print(f"| {label} | {e.description} | {row['sel']['epoch']} / {row['sel']['threshold']} | {cm(m, 'A_val', 'tss')} | "
              f"{cm(m, 'B_val', 'tss')} | {f(d and d['tss'])} | {cm(m, 'A_val', 'false_go')} | {cm(m, 'B_val', 'false_go')} | "
              f"{f(d and d['false_go'])} | {f(row['picto'])} | {f(row['ood'])} | {LATENCY_MS[e.resolution]} |")
    print("\nEach step minus the model it changes, paired on the same frames / lights, with cluster-bootstrap 95% CIs "
          "(descriptive, not tests; single seed):\n")
    print("| Step | Changes | ΔTSS A val, camera only | ΔTSS A val, + topology | ΔTSS B val, camera only | ΔTSS B val, + topology | "
          "ΔTSS DTLD test | ΔFalse-Go A val, camera only | ΔFalse-Go B val, camera only | ΔPictogram macro (DTLD) |")
    print("|---|---|---|---|---|---|---|---|---|---|")

    def ci(x, k, s):
        if x is None:
            return "–"
        lo, hi = sorted((s * x[k + "_ci95"][0], s * x[k + "_ci95"][1]))
        return f"{s * x[k]:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    for st in STEPS:
        head = f"| {st.new} − {st.old} | {', '.join(st.changes)} |"
        if not os.path.exists(os.path.join(ROOT, st.file)):
            print(head + " not evaluated yet | | | | | | | |")
            continue
        p, s = load(st.file), 1 if st.new_side == "a" else -1
        if "paired" in p:  # scripts/evaluate_moves.py with a factorized reference ("a"); DTLD under the route labels
            mv, dtld, picto = p["paired"], p["paired"]["DTLD_route_test_common"], None
        else:
            mv, picto = p["maneuvers"], p["attributes"]["DTLD_test"]["picto_macro"]
            dtld = mv["DTLD_test"]
        print(f"{head} {ci(mv['A_val_camera_only'], 'd_tss', s)} | {ci(mv['A_val'], 'd_tss', s)} | "
              f"{ci(mv['B_val_camera_only'], 'd_tss', s)} | {ci(mv['B_val'], 'd_tss', s)} | {ci(dtld, 'd_tss', s)} | "
              f"{ci(mv['A_val_camera_only'], 'd_false_go', s)} | {ci(mv['B_val_camera_only'], 'd_false_go', s)} | {ci(picto, 'd', s)} |")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--resolution", action="store_true")
    ap.add_argument("--recipe", action="store_true", help="the recipe ablation (dtsu.experiments)")
    ap.add_argument("--seeds", action="store_true", help="R against M over three runs each")
    args = ap.parse_args()
    if args.seeds:
        seeds_tables()
    elif args.recipe:
        recipe_table()
    elif args.resolution:
        resolution_table()
    else:
        main_tables(load("R.json"))


if __name__ == "__main__":
    main()
