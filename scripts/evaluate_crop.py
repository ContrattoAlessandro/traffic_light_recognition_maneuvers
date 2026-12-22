"""Crop pass for small lights, and what sensor pixels are worth (issue #10; protocol in docs/EXPERIMENT_LOG.md).

Four arms of R at its selection (epoch 2, threshold 0.35, unchanged), no training:
- ``R``: the full frame at native resolution (the published detections);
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
import os
import time

import numpy as np
import torch

from dtsu import evaluation, factorized, sources
from dtsu.cli import PUBLISHED, read_run
from dtsu.crop import choose_window, merge
from dtsu.evaluation import Run, attribute_cell, light_rows, lights, tune_scores
from dtsu.jsonio import write_json
from dtsu.model import frame_detections, load_model
from dtsu.stats import ignore_mask, match, paired_rates

CAMERAS = {
    "dtld_tune": "DTLD",
    "A_tune": "A",
    "B_tune": "B",
    "dtld_test": "DTLD",
    "A_val": "A",
    "B_val": "B",
}  # of each set
ARMS = ("R", "R_crop", "half", "half_crop")
PAIRS = (("R_crop", "R"), ("half", "R"), ("half_crop", "half"), ("R_crop", "half_crop"))
RECALL_BINS = ((0, 10), (10, 15), (15, 20), (20, 30), (30, 1e9))


def windows(records):
    """Camera -> (window, share of the tune split's small lights inside, their number)."""
    out = {}
    for tag in ("dtld_tune", "A_tune", "B_tune"):
        recs = records[tag]
        size = sources.DTLD_SIZE if tag == "dtld_tune" else sources.image_size(recs[0]["image"])
        out[CAMERAS[tag]] = choose_window([b["box"] for r in recs for b in r["boxes"]], size)
    return out


class Passes:
    """R's raw detections on one view of a set (``<folder>/<kind>_<tag>.pt``), inferred once."""

    def __init__(self, folder, run, epoch, workers):
        self.folder, self.run, self.epoch, self.workers = folder, run, epoch, workers
        os.makedirs(folder, exist_ok=True)

    def get(self, tag, kind, records, window=None, scale=1.0):
        path = os.path.join(self.folder, f"{kind}_{tag}.pt")
        if os.path.exists(path):
            dets = torch.load(path, weights_only=True)
            if len(dets) == len(records):
                return dets
        start = time.time()
        dets = frame_detections(
            self.run.net(self.epoch), [r["image"] for r in records], self.run.resolution, window, scale, self.workers
        )
        print(f"  {kind} {tag}: {len(records)} images in {time.time() - start:.0f} s", flush=True)
        torch.save(dets, path)
        return dets


def merged(full, crop, window, mode, thr):
    return [merge(f, c, window, mode, thr) for f, c in zip(full, crop, strict=True)]


def build_caches(root, passes, run, sel, records, wins, mode):
    """Merged caches of every arm on the test sets (``<root>/<arm>/e<epoch>_<tag>.pt``)."""
    epoch, thr = sel["epoch"], sel["threshold"]
    for tag in ("dtld_test", "A_val", "B_val"):
        recs, w = records[tag], wins[CAMERAS[tag]][0]
        full, half = run.frames(epoch, tag, recs), passes.get(tag, "half", recs, scale=0.5)
        arms = (
            full,
            merged(full, passes.get(tag, "crop", recs, w), w, mode, thr),
            half,
            merged(half, passes.get(tag, "half_crop", recs, w, 0.5), w, mode, thr),
        )
        for arm, dets in zip(ARMS, arms, strict=True):
            os.makedirs(os.path.join(root, arm), exist_ok=True)
            torch.save(dets, os.path.join(root, arm, f"e{epoch}_{tag}.pt"))


def tune_table(passes, run, sel, records, sets, wins):
    """TSS of R and of both merges on DTLD tune, A tune and B tune (US rule + topology), and their mean."""
    epoch, thr = sel["epoch"], sel["threshold"]
    dets = {"R": {}, "union": {}, "add": {}}
    for tag in ("dtld_tune", "A_tune", "B_tune"):
        recs, w = records[tag], wins[CAMERAS[tag]][0]
        full, crop = run.frames(epoch, tag, recs), passes.get(tag, "crop", recs, w)
        dets["R"][tag] = full
        for mode in ("union", "add"):
            dets[mode][tag] = merged(full, crop, w, mode, thr)
    out = {}
    for arm, d in dets.items():
        tss = tune_scores(d, sets, records["dtld_tune"], thr)
        out[arm] = {
            "dtld_tune": tss["DTLD_tune"],
            "A_tune": tss["A_tune"],
            "B_tune": tss["B_tune"],
            "mean": float(np.mean(list(tss.values()))),
        }
    return out


def recall_rows(items, la, lb, thr):
    """Per labelled light: cluster, height, and whether each arm detects it above the threshold."""
    clusters, heights, found_a, found_b = [], [], [], []
    for it, a, b in zip(items, la, lb, strict=True):
        ign = ignore_mask(it)
        hits = []
        for s, *_, boxes in (a, b):
            m = match(boxes, s, it["boxes"], ign, "center")
            hits.append({g for g, above in zip(m.tolist(), (s > thr).tolist(), strict=True) if g >= 0 and above})
        for g in range(len(it["boxes"])):
            if not ign[g]:
                clusters.append(str(it["cluster"]))
                heights.append(float(it["boxes"][g, 3] - it["boxes"][g, 1]))
                found_a.append(g in hits[0])
                found_b.append(g in hits[1])
    return np.array(clusters), np.array(heights), np.array(found_a), np.array(found_b)


def compare(ra, rb, sel, sets, dtld_test, asets):
    """Maneuver, attribute and recall metrics of arm ``ra`` paired with arm ``rb``."""
    ma, mb = evaluation.maneuver_stats(ra, sel, sets, dtld_test), evaluation.maneuver_stats(rb, sel, sets, dtld_test)
    out = {"maneuvers": evaluation.compare_maneuvers(ma, mb), "attributes": {}, "detection_recall": {}}
    t = sel["threshold"]
    for name, aset in asets.items():
        la, lb = lights(ra, sel, aset), lights(rb, sel, aset)
        out["attributes"][name] = attribute_cell(name, light_rows(aset[0], la, t, lb, t))
        clusters, h, found_a, found_b = recall_rows(aset[0], la, lb, t)
        out["detection_recall"][name] = {
            f"{lo:g}-{hi:g}px": paired_rates(clusters, np.where((h >= lo) & (h < hi), 0, -1), found_a, found_b)
            for lo, hi in RECALL_BINS
        }
    return out


def latency(run, epoch, resolution, n=200, warm_up=20):
    """Network time of one frame (batch 1) and of a frame with its crop (batch 2), bf16, median over n passes (ms)."""
    net = load_model(run, epoch)
    out = {}
    for batch in (1, 2):
        x = torch.randn(batch, 3, resolution, resolution, device="cuda")
        times = []
        for _ in range(n + warm_up):
            torch.cuda.synchronize()
            start = time.perf_counter()
            factorized.detect(net, x)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
        out[f"batch_{batch}_ms"] = float(np.median(times[warm_up:]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="runs/crop_eval", help="folder of the passes and of the merged caches")
    ap.add_argument("--result", default=PUBLISHED["R"][0], help="result file of R")
    ap.add_argument("--merge", choices=("union", "add"), default="union")
    ap.add_argument("--out", help="default results/crop_pass.json (union), results/crop_pass_add.json (add)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    suffix = "" if args.merge == "union" else f"_{args.merge}"
    root = args.root if args.merge == "union" else os.path.join(args.root, args.merge)
    out_path = args.out or f"results/crop_pass{suffix}.json"

    published = read_run(args.result)
    sel = published["selection"]
    run = Run("R", published["run"], published["cache"], args.workers)
    passes = Passes(os.path.join(args.root, "passes"), run, sel["epoch"], args.workers)
    sets, dtld_tune, dtld_test = evaluation.evaluation_sets()
    records = {**{n: s[0] for n, s in sets.items()}, "dtld_tune": dtld_tune, "dtld_test": dtld_test}

    wins = windows(records)
    for cam, (w, share, n) in wins.items():
        print(f"window {cam}: {w}, holds {share:.3f} of {n} small tune lights", flush=True)
    tune = tune_table(passes, run, sel, records, sets, wins)
    for arm, v in tune.items():
        print(f"tune {arm}: " + ", ".join(f"{k} {x:.4f}" for k, x in v.items()), flush=True)
    build_caches(root, passes, run, sel, records, wins, args.merge)

    arms = {arm: Run(arm, published["run"], os.path.join(root, arm), args.workers) for arm in ARMS}
    asets = evaluation.attribute_sets(sets, dtld_test, perception=False)
    out = {
        "run": published["run"],
        "selection": sel,
        "merge": args.merge,
        "tune": tune,
        "windows": {c: {"window": w, "tune_small_share": s, "tune_small_lights": n} for c, (w, s, n) in wins.items()},
        "pairs": {},
    }
    for a, b in PAIRS:
        pair = out["pairs"][f"{a}_vs_{b}"] = compare(arms[a], arms[b], sel, sets, dtld_test, asets)
        print(
            f"{a} - {b}: "
            + " | ".join(
                f"{k} dTSS {v['d_tss']:+.4f} dFG {v['d_false_go']:+.4f}" for k, v in pair["maneuvers"].items()
            ),
            flush=True,
        )
    out["latency"] = latency(published["run"], sel["epoch"], run.resolution)
    print("latency", out["latency"])
    write_json(out_path, out)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
