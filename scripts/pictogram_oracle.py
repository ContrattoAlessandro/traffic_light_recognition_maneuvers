"""H1, the pictogram + rule oracle on OpenLane-V2 val, over three maneuvers and over the four it was first scored on.

Protocol and first result: docs/EXPERIMENT_LOG.md, "H1: Rule oracle on OpenLane-V2" and "H1 results" (2026-11-06).
Relevance and color come from the ground truth; only the maneuvers of each relevant light are replaced, by those of its
hand-labelled pictogram (``annotations/openlane_val_pictograms.jsonl``): a circle governs the approach, an arrow its own
directions, "other" (not a vehicle signal) is dropped, "unclear" counts as a circle. The lights are decoded with the US
rule of the benchmark (``dtsu.moves.assign_scored``), as in the protocol.

Two sets of maneuvers:
- ``four``: straight, left, right and U-turn, as scored on 2026-11-06 (the U-turn takes a light that covers it, else
  the left turn's signal). Must reproduce the published values, or the script stops;
- ``three``: straight, left, right, the maneuvers of every model evaluation.

Estimate. The annotated pool holds every frame that the all-circle rule gets wrong over four maneuvers (stratum D) and a
random sample of the others (stratum N):  TSS = (sum over D + n_rest * mean over N) / frames.  The frames that the
all-circle rule gets wrong over three maneuvers are a subset of D, so the same strata serve both. The 95% interval
resamples the segments of the N sample (10,000 draws, seed 0); D is complete and adds no sampling error. When no N frame
is wrong the interval has no width, and ``tss_lower95`` is given instead: the one-sided 95% exact binomial bound on the
share of wrong N frames, each losing as much as the wrong frames of D do on average.

Rows: ``primary``; ``without_unclear`` (frames with an unclear light left out); ``circle`` (every light a circle);
``ideal`` (every turn-only light an arrow of its own directions). ``without_unclear_as_published`` keeps the
denominator of the first scoring, which left those frames out of the sum but not out of the frame count, so that each
of them counted as zero. ``r_rule`` (three maneuvers only) decodes the same lights with R's ``dtsu.rules.us_rule``: it
orders a straight arrow before a circle and breaks ties between lights of equal score differently; ``tie_range`` is the
TSS range over all ways of breaking those ties.

    python scripts/pictogram_oracle.py
"""

import argparse
import collections
import itertools
import os
import sys

import numpy as np

from dtsu import DIRECTIONS, color_to_pass
from dtsu.jsonio import read_jsonl, write_json
from dtsu.moves import assign_scored
from dtsu.paths import ANNOTATIONS, LABELS
from dtsu.rules import ARROW_MOVES, us_rule
from dtsu.stats import ci95

MANEUVERS = {"four": (*DIRECTIONS, "uturn"), "three": DIRECTIONS}
PICTO_MOVES = {"circle": {"generic"}, "arrow_uturn": {"uturn"}, **ARROW_MOVES}
# four maneuvers, results/pictogram_oracle_v1.json at commit 5cc1982: (TSS, 95% interval)
PUBLISHED = {
    ("A", "primary"): (0.9666666666666667, 0.9666666666666667, 0.9666666666666667),
    ("A", "without_unclear_as_published"): (0.9658033033033032, 0.9658033033033032, 0.9658033033033032),
    ("A", "circle"): (0.9465465465465466, 0.9465465465465466, 0.9465465465465466),
    ("A", "ideal"): (0.9939939939939939, 0.9939939939939939, 0.9939939939939939),
    ("B", "primary"): (0.9589338539817773, 0.9380182011811404, 0.9675186368477103),
    ("B", "without_unclear_as_published"): (0.9573211822832103, 0.935573773785842, 0.9661874334398296),
    ("B", "circle"): (0.9629392971246007, 0.9629392971246007, 0.9629392971246007),
    ("B", "ideal"): (1.0, 1.0, 1.0),
}


def decode(dets, rec, maneuvers):
    """dets: (moves, color) of the relevant lights -> {maneuver: color} under the benchmark's US rule."""
    out = assign_scored([(m, c, 1.0) for m, c in dets], rec["traffic_side"])
    if "uturn" in maneuvers:  # the fourth output, dropped from dtsu on 2026-11-19
        own = [(len(m), c) for m, c in dets if "uturn" in m]
        out["uturn"] = min(own)[1] if own else out["left" if rec["traffic_side"] == "right" else "right"]
    return out


def turn_only(moves):
    return not set(moves) & {"straight", "generic"}


def topology_dets(rec, scenario):
    """The frame's relevant lights with their topology moves ("topology"), or with the moves of a scenario."""
    out = []
    for b in rec["boxes"]:
        if b["relevant"]:
            m = set(b["moves"])
            if scenario == "circle" or (scenario == "ideal" and not turn_only(m)):
                m = {"generic"}
            out.append((m, b["color"]))
    return out


def pictogram_lights(items):
    """Hand-labelled (pictogram, color) of a frame's lights: non-vehicle signals dropped, unclear as circles."""
    return [
        ("circle" if it["pictogram"] == "unclear" else it["pictogram"], it["color"])
        for it in items
        if it["pictogram"] != "other"
    ]


def frame_score(pred, gt, maneuvers):
    """(TSS contribution, color accuracy, pass accuracy, exact match) of one frame."""
    c = np.mean([pred[d] == gt[d] for d in maneuvers])
    p = np.mean([color_to_pass(pred[d]) == color_to_pass(gt[d]) for d in maneuvers])
    e = float(all(pred[d] == gt[d] for d in maneuvers))
    return (c + p + e) / 3, c, p, e


def tie_scores(lights, gt):
    """Scores of ``us_rule`` for every choice of color among lights of the same pictogram."""
    colors = collections.defaultdict(set)
    for p, c in lights:
        colors[p].add(c)
    return [
        frame_score(us_rule([(p, c, 1.0) for p, c in zip(colors, pick, strict=True)]), gt, DIRECTIONS)
        for pick in itertools.product(*map(sorted, colors.values()))
    ]


def estimate(frames, n_total, n_rest, key, rng, draws, left_out_in_total=False):
    """Stratified estimate over the frames whose score ``key`` is not None. Frames of D left out also leave the
    total, unless left_out_in_total (the first scoring)."""
    d_all = [f for f in frames if f["stratum"] == "D"]
    d = [f[key] for f in d_all if f[key] is not None]
    n = [f for f in frames if f["stratum"] == "N" and f[key] is not None]
    total = n_total if left_out_in_total else n_total - (len(d_all) - len(d))
    sums = np.sum(d, axis=0)
    by_seg = collections.defaultdict(list)
    for f in n:
        by_seg[f["segment_id"]].append(f[key][0])
    segs = list(by_seg.values())
    boots = [
        (sums[0] + n_rest * np.mean([s for k in rng.choice(len(segs), len(segs)) for s in segs[k]])) / total
        for _ in range(draws)
    ]
    tss, color, pas, em = (sums + n_rest * np.mean([f[key] for f in n], axis=0)) / total
    wrong_d = [x[0] for x in d if x[3] < 1]
    out = {
        "tss": float(tss),
        "ci95": ci95(boots),
        "acc_color": float(color),
        "acc_pass": float(pas),
        "em": float(em),
        "frames_D": len(d),
        "frames_N": len(n),
        "wrong_D": len(wrong_d),
        "wrong_N": int(sum(f[key][3] < 1 for f in n)),
    }
    if not out["wrong_N"] and wrong_d:
        upper = 1 - 0.05 ** (1 / len(n))
        out["wrong_N_rate_upper95"] = upper
        out["tss_lower95"] = float(tss - n_rest * upper * (1 - np.mean(wrong_d)) / total)
    return out


def score(recs, by_frame, maneuvers, rng, draws):
    """One subset over one set of maneuvers. recs, by_frame: (segment, timestamp) -> label record / annotated lights."""
    gt = {k: decode(topology_dets(r, "topology"), r, maneuvers) for k, r in recs.items()}
    assert all(gt[k][d] == r["color"][d] for k, r in recs.items() for d in DIRECTIONS), (
        "topology moves do not give the labels"
    )
    wrong = {k for k, r in recs.items() if decode(topology_dets(r, "circle"), r, maneuvers) != gt[k]}
    in_d = {k for k, items in by_frame.items() if items[0]["stratum"] == "D"}
    assert wrong <= in_d, "a frame the all-circle rule gets wrong is outside stratum D"
    frames = []
    for k, items in by_frame.items():
        rec, lights = recs[k], pictogram_lights(items)
        f = {"stratum": items[0]["stratum"], "segment_id": rec["segment_id"]}
        f["primary"] = frame_score(decode([(PICTO_MOVES[p], c) for p, c in lights], rec, maneuvers), gt[k], maneuvers)
        f["without_unclear"] = None if any(it["pictogram"] == "unclear" for it in items) else f["primary"]
        for s in ("circle", "ideal"):
            f[s] = frame_score(decode(topology_dets(rec, s), rec, maneuvers), gt[k], maneuvers)
        if maneuvers == DIRECTIONS:
            f["r_rule"] = frame_score(us_rule([(p, c, 1.0) for p, c in lights], rec["traffic_side"]), gt[k], maneuvers)
            ties = tie_scores(lights, gt[k])
            f["tie_low"], f["tie_high"] = min(ties), max(ties)
        frames.append(f)
    n_rest = len(recs) - len(in_d)

    def est(key, rng=rng, **kw):
        return estimate(frames, len(recs), n_rest, key, rng, draws, **kw)

    extra = np.random.default_rng(0)  # the rows added later must not move the random stream of the published ones
    out = {
        "frames": len(recs),
        "frames_in_D": len(in_d),
        "wrong_with_all_circles": len(wrong),
        "segments_wrong_with_all_circles": len({k[0] for k in wrong}),
        "primary": est("primary"),
        "without_unclear_as_published": est("without_unclear", left_out_in_total=True),
        "circle": est("circle"),
        "ideal": est("ideal"),
        "without_unclear": est("without_unclear", extra),
    }
    out["gap_closed"] = (out["primary"]["tss"] - out["circle"]["tss"]) / (out["ideal"]["tss"] - out["circle"]["tss"])
    if maneuvers == DIRECTIONS:
        out["r_rule"] = est("r_rule", extra)
        out["tie_range"] = [est("tie_low", extra)["tss"], est("tie_high", extra)["tss"]]
    return out


def light_counts(recs, by_frame):
    """Hand-labelled pictograms against the topology moves of the annotated lights."""
    table = collections.defaultdict(collections.Counter)
    for k, items in by_frame.items():
        for it in items:
            table["+".join(sorted({m for j in it["box_indices"] for m in recs[k]["boxes"][j]["moves"]}))][
                it["pictogram"]
            ] += 1
    turn = collections.Counter()
    for moves, c in table.items():
        if turn_only(moves.split("+")):
            turn.update(c)
    n = sum(turn.values())
    return {
        "lights": sum(sum(c.values()) for c in table.values()),
        "turn_only_lights": n,
        "turn_only_share_arrow": sum(v for p, v in turn.items() if p.startswith("arrow")) / n,
        "pictogram_by_topology_moves": {m: dict(table[m].most_common()) for m in sorted(table)},
    }


def check(report):
    """Differences from the published four-maneuver values."""
    bad = []
    for (s, key), want in PUBLISHED.items():
        r = report["four"][s][key]
        if not np.allclose([r["tss"], *r["ci95"]], want, atol=1e-9):
            bad.append(f"{s} {key}: {r['tss']:.6f} {r['ci95']}, published {want}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pictograms", default=os.path.join(ANNOTATIONS, "openlane_val_pictograms.jsonl"))
    ap.add_argument("--labels", default=LABELS, help="folder of subset_{A,B}_val.jsonl (scripts/build_labels.py)")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--out", default="results/pictogram_oracle.json")
    args = ap.parse_args()

    items = [it for it in read_jsonl(args.pictograms) if not it["qc_of"]]
    recs, by_frame = {}, {}
    for s in ("A", "B"):
        recs[s] = {
            (r["segment_id"], r["timestamp"]): r
            for r in read_jsonl(os.path.join(args.labels, f"subset_{s}_val.jsonl"))
            if r["kept"]
        }
        by_frame[s] = collections.defaultdict(list)
        for it in items:
            if it["subset"] == s:
                by_frame[s][(it["segment_id"], it["timestamp"])].append(it)
    report = {
        "pictograms": "annotations/openlane_val_pictograms.jsonl",
        "lights": len(items),
        "label_counts": dict(collections.Counter(it["pictogram"] for it in items).most_common()),
        "annotated": {s: light_counts(recs[s], by_frame[s]) for s in recs},
    }
    for name, maneuvers in MANEUVERS.items():
        rng = np.random.default_rng(0)
        report[name] = {
            "maneuvers": list(maneuvers),
            **{s: score(recs[s], by_frame[s], maneuvers, rng, args.draws) for s in recs},
        }
        for s in recs:
            print(
                name,
                s,
                " | ".join(
                    f"{k} {v['tss']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]"
                    for k, v in report[name][s].items()
                    if isinstance(v, dict)
                ),
                f"| gap closed {report[name][s]['gap_closed']:.3f} | ties {report[name][s].get('tie_range')}",
            )
    if args.draws == 10000:
        bad = check(report)
        if bad:
            sys.exit("four maneuvers do not reproduce the published values:\n" + "\n".join(bad))
        print("four maneuvers: the published values and intervals are reproduced")
    write_json(args.out, report)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
