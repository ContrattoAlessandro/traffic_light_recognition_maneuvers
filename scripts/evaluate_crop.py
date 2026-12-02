"""Crop pass for small lights, and what sensor pixels are worth (issue #10; protocol in docs/EXPERIMENT_LOG.md).

Four arms of R at its selection (epoch 2, threshold 0.35, unchanged), no training:
- ``R``: the full frame at native resolution (the published detections, ``runs/exp10_eval/R``);
- ``R_crop``: R + a pass on a native-resolution window (``dtsu.crop``), merged;
- ``half``: the full frame from an image downscaled by 2 (a sensor with half the pixels, same field of view);
- ``half_crop``: ``half`` + the window cut from the downscaled image.
The window of each camera (DTLD, OpenLane-V2 A, B) is chosen on its tune split only. ``--merge`` sets how the two
passes are combined (``dtsu.crop.merge``: "union", the protocol's, or "add", declared after the union's test result).
Every run also scores R and both merges on the tune splits (the selection criterion of ``dtsu.evaluation.select`` at
R's threshold), so the choice between the merges never needs a test set.

Comparisons, paired on the same frames / lights: R_crop - R (the crop), half - R (losing sensor pixels),
half_crop - half (the crop on the poorer sensor), R_crop - half_crop (sensor pixels given the crop). Metrics: TSS and
False-Go (A val, B val camera only and with topology, DTLD test), pictogram macro recall by lamp height and under
20 px, color accuracy, junction accuracy, and detection recall of labelled lights by height.

    python scripts/evaluate_crop.py                        # union -> results/crop_pass.json
    python scripts/evaluate_crop.py --merge add            # add   -> results/crop_pass_add.json
Inference is cached under runs/crop_eval/passes, shared by both merges.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dtsu import evaluation, sources  # noqa: E402
from dtsu.crop import choose_window, merge  # noqa: E402
from dtsu.evaluation import Run, attribute_cell, dtld_stats, light_rows, lights, openlane_arrays  # noqa: E402
from dtsu.experiments import EXPERIMENTS  # noqa: E402
from dtsu.metrics import evaluate  # noqa: E402
from dtsu.model import load_model, view_detections  # noqa: E402
from dtsu.stats import ignore_mask, match, paired_rates  # noqa: E402

SETS = {"dtld_test": "DTLD", "A_val": "A", "B_val": "B"}  # cache tag -> camera
PAIRS = (("R_crop", "R"), ("half", "R"), ("half_crop", "half"), ("R_crop", "half_crop"))
RECALL_BINS = ((0, 10), (10, 15), (15, 20), (20, 30), (30, 1e9))


def windows(sets, dtld_tune):
    """Camera -> (window, share of the tune split's small lights inside, their number)."""
    out = {"DTLD": choose_window([b["box"] for r in dtld_tune for b in r["boxes"]], sources.DTLD_SIZE)}
    for cam in ("A", "B"):
        recs = sets[f"{cam}_tune"][0]
        out[cam] = choose_window([b["box"] for r in recs for b in r["boxes"]], evaluation._image_size(recs[0]["image"]))
    return out


def paths_of(tag, sets, dtld_test):
    return [r["image"] for r in (dtld_test if tag == "dtld_test" else sets[tag][0])]


class Passes:
    """Raw detections of one view of a set (``<passes>/<kind>_<tag>.pt``), inferred once."""

    def __init__(self, folder, run, epoch, res, workers):
        self.folder, self.run, self.epoch, self.res, self.workers, self.net = folder, run, epoch, res, workers, None
        os.makedirs(folder, exist_ok=True)

    def get(self, tag, kind, window, scale, paths):
        p = os.path.join(self.folder, f"{kind}_{tag}.pt")
        if os.path.exists(p):
            x = torch.load(p, weights_only=False)
            if len(x) == len(paths):
                return x
        self.net = self.net or load_model(self.run, self.epoch)
        t = time.time()
        x = view_detections(self.net, paths, self.res, window, scale, self.workers)
        print(f"  {kind} {tag}: {len(paths)} images in {time.time() - t:.0f} s", flush=True)
        torch.save(x, p)
        return x


def build_caches(root, passes, ref_cache, epoch, sets, dtld_test, wins, mode, thr):
    """Merged caches of every arm (``<root>/<arm>/e<epoch>_<tag>.pt``)."""
    for tag, cam in SETS.items():
        paths = paths_of(tag, sets, dtld_test)
        w = wins[cam][0]
        full = torch.load(os.path.join(ref_cache, f"e{epoch}_{tag}.pt"), weights_only=False)
        crop = passes.get(tag, "crop", w, 1.0, paths)
        half = passes.get(tag, "half", None, 0.5, paths)
        half_crop = passes.get(tag, "half_crop", w, 0.5, paths)
        arms = {"R": full, "R_crop": [merge(f, c, w, mode, thr) for f, c in zip(full, crop)], "half": half,
                "half_crop": [merge(f, c, w, mode, thr) for f, c in zip(half, half_crop)]}
        for arm, dets in arms.items():
            os.makedirs(os.path.join(root, arm), exist_ok=True)
            torch.save(dets, os.path.join(root, arm, f"e{epoch}_{tag}.pt"))


def tune_table(passes, ref_cache, epoch, thr, sets, dtld_tune, wins):
    """TSS of R and of both merges on DTLD tune, A tune and B tune (US rule + topology), and their mean."""
    out = {}
    for tag, cam, recs in (("dtld_tune", "DTLD", dtld_tune), ("A_tune", "A", sets["A_tune"][0]), ("B_tune", "B", sets["B_tune"][0])):
        w = wins[cam][0]
        full = torch.load(os.path.join(ref_cache, f"e{epoch}_{tag}.pt"), weights_only=False)
        crop = passes.get(tag, "crop", w, 1.0, [r["image"] for r in recs])
        for arm, dets in (("R", full), ("union", [merge(f, c, w, "union") for f, c in zip(full, crop)]),
                          ("add", [merge(f, c, w, "add", thr) for f, c in zip(full, crop)])):
            if tag == "dtld_tune":
                tss = dtld_stats(recs, dets, thr)[0][3]["tss"]
            else:
                _, masks, (gc, gp) = sets[tag]
                tss = evaluate(*openlane_arrays(recs, dets, masks, thr), gc, gp)["tss"]
            out.setdefault(arm, {})[tag] = tss
    for v in out.values():
        v["mean"] = float(np.mean([v[k] for k in ("dtld_tune", "A_tune", "B_tune")]))
    return out


def recall_rows(items, la, ta, lb, tb):
    """Per labelled light: cluster, height, and whether each arm detects it above its threshold."""
    cl, hh, ha, hb = [], [], [], []
    for it, A, B in zip(items, la, lb):
        ign = ignore_mask(it)
        hits = []
        for (s, p, c, j, b), t in ((A, ta), (B, tb)):
            m = match(b, s, it["boxes"], ign, "center")
            hits.append({int(g) for g, q in zip(m.tolist(), (s > t).tolist()) if g >= 0 and q})
        for g in range(len(it["boxes"])):
            if not ign[g]:
                cl.append(str(it["cluster"]))
                hh.append(float(it["boxes"][g, 3] - it["boxes"][g, 1]))
                ha.append(g in hits[0])
                hb.append(g in hits[1])
    return np.array(cl), np.array(hh), np.array(ha), np.array(hb)


def compare(ra, rb, sel, sets, dtld_test, asets):
    ma, mb = evaluation.maneuver_stats(ra, sel, sets, dtld_test), evaluation.maneuver_stats(rb, sel, sets, dtld_test)
    out = {"maneuvers": evaluation.compare_maneuvers(ma, mb), "attributes": {}, "detection_recall": {}}
    t = sel["threshold"]
    for name, aset in asets.items():
        la, lb = lights(ra, sel, aset), lights(rb, sel, aset)
        out["attributes"][name] = attribute_cell(name, light_rows(aset[0], la, t, lb, t))
        cl, hh, ha, hb = recall_rows(aset[0], la, t, lb, t)
        out["detection_recall"][name] = {f"{lo:g}-{hi:g}px": paired_rates(cl, np.where((hh >= lo) & (hh < hi), 0, -1), ha, hb)
                                         for lo, hi in RECALL_BINS}
    return out


def latency(run, epoch, res, n=200):
    """Network time of one frame (batch 1) and of a frame with its crop (batch 2), bf16, median over n runs (ms)."""
    from dtsu import factorized

    net = load_model(run, epoch)
    out = {}
    for b in (1, 2):
        x = torch.randn(b, 3, res, res, device="cuda")
        ts = []
        for i in range(n + 20):
            torch.cuda.synchronize()
            t = time.perf_counter()
            factorized.detect(net, x)
            torch.cuda.synchronize()
            if i >= 20:
                ts.append(1000 * (time.perf_counter() - t))
        out[f"batch_{b}_ms"] = float(np.median(ts))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="runs/crop_eval")
    ap.add_argument("--ref-cache", default="runs/exp10_eval/R")
    ap.add_argument("--merge", choices=("union", "add"), default="union")
    ap.add_argument("--out", default=None, help="default results/crop_pass.json (union), results/crop_pass_add.json (add)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    exp = EXPERIMENTS["R"]
    epoch, thr = exp.selection
    sel = {"epoch": epoch, "threshold": thr}

    root = args.root if args.merge == "union" else os.path.join(args.root, args.merge)
    out_path = args.out or ("results/crop_pass.json" if args.merge == "union" else f"results/crop_pass_{args.merge}.json")
    passes = Passes(os.path.join(args.root, "passes"), exp.run, epoch, Run("R", exp.run, args.ref_cache).res, args.workers)

    sets, dtld_tune, dtld_test = evaluation.evaluation_sets()
    wins = windows(sets, dtld_tune)
    for cam, (w, share, n) in wins.items():
        print(f"window {cam}: {w}, holds {share:.3f} of {n} small tune lights", flush=True)
    tune = tune_table(passes, args.ref_cache, epoch, thr, sets, dtld_tune, wins)
    for arm, v in tune.items():
        print(f"tune {arm}: " + ", ".join(f"{k} {x:.4f}" for k, x in v.items()), flush=True)
    build_caches(root, passes, args.ref_cache, epoch, sets, dtld_test, wins, args.merge, thr)

    runs = {arm: Run(arm, exp.run, os.path.join(root, arm)) for arm in ("R", "R_crop", "half", "half_crop")}
    asets = evaluation.attribute_sets(sets, dtld_test, perception=False)
    out = {"run": exp.run, "selection": sel, "merge": args.merge, "tune": tune, "windows": {c: {"window": w, "tune_small_share": s, "tune_small_lights": n}
                                                          for c, (w, s, n) in wins.items()}, "pairs": {}}
    for a, b in PAIRS:
        out["pairs"][f"{a}_vs_{b}"] = compare(runs[a], runs[b], sel, sets, dtld_test, asets)
        m = out["pairs"][f"{a}_vs_{b}"]["maneuvers"]
        print(f"{a} - {b}: " + " | ".join(f"{k} dTSS {v['d_tss']:+.4f} dFG {v['d_false_go']:+.4f}" for k, v in m.items()), flush=True)
    out["latency"] = latency(exp.run, epoch, runs["R"].res)
    print("latency", out["latency"])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
