"""Selection and evaluation of the baseline M (``dtsu.moves``), alone or paired with a factorized run such as R.

Selection (tune splits only; the rule of Exp 5, over three maneuvers): the epoch and score threshold that maximise
the equal-weight mean of OpenLane-V2 tune TSS (A tune and B tune pooled) and D*_US tune TSS, both with M's own decoder
and the US rule. Ties go to the lower epoch, then the lower threshold.

Evaluation at the selection:
- maneuvers, M's decoder: OpenLane-V2 A val and B val (US rule; camera only, M's native output, and with the
  lane-topology mask), DTLD test with the route labels (German rule) and D*_US test (US rule);
- detection: the perception cells of ``dtsu.evaluation`` (center AP, recall, precision, color accuracy).
Paired with a factorized run (``reference``), the publication cells pair frame by frame: A val and B val camera only
(the factorized run with ``rules.us_rule``) and the DTLD route-label cell, on the test frames that both the route labels
and the junction rule score (the factorized run with ``rules.junction_rule``, against the route labels).
"""

import os

import numpy as np

from . import labels_dtld
from .evaluation import (
    Run,
    compare_detection,
    frame_stats,
    grid_search,
    openlane_set,
    openlane_stats,
    settled_frames,
    to_arrays,
)
from .jsonio import read_jsonl
from .metrics import evaluate
from .moves import box_detections, class_names, frame_colors, frame_detections, is_moves_run, load_model
from .stats import over_runs, paired_frames


class MovesRun(Run):
    """A run of M and its detection cache, with the interface of ``evaluation.Run``."""

    dtld_tag = "DTLD_route_test_all"

    def __init__(self, name, run, cache=None, workers=6, device="cuda"):
        super().__init__(name, run, cache, workers, device)
        self.names = class_names(run)

    def _load(self, epoch):
        return load_model(self.run, epoch, self.device)

    def _detect_frames(self, net, paths):
        return frame_detections(net, paths, self.resolution, len(self.names), workers=self.workers, device=self.device)

    def _detect_boxes(self, net, paths):
        return box_detections(net, paths, self.resolution, self.names, workers=self.workers, device=self.device)

    def openlane_colors(self, sel, name, records):
        """Per frame of a set with US-rule labels the color of each maneuver at the selection ``sel``, M's decoder."""
        return us_colors(self.frames(sel["epoch"], name, records), records, self.names, sel["threshold"])

    def dtld_colors(self, sel, records):
        """Per DTLD test frame the color of each maneuver at the selection ``sel``: M's decoder, German right turn."""
        return [
            frame_colors(d, self.names, sel["threshold"], near_turn="signal")
            for d in self.frames(sel["epoch"], self.dtld_tag, records)
        ]


def open_run(name, record, workers=6, device="cuda"):
    """The run of either model that a result file names (``dtsu.cli.read_run``)."""
    cls = MovesRun if is_moves_run(record["run"]) else Run
    return cls(name, record["run"], record["cache"], workers, device)


# ------------------------------------------------------------------ sets
def dtld_sets():
    """D*_US tune and test (kept frames), DTLD route test (kept frames, German rules), and DTLD test as route records
    in DTLD's own order (all frames: the order of the junction-rule test records of ``dtsu.evaluation``)."""
    us_tune, us_test, route_test = (
        read_jsonl(labels_dtld.label_path(kind, part))
        for kind, part in (("us", "tune"), ("us", "test"), ("route", "test"))
    )
    return {
        "DTLD_US_tune": [r for r in us_tune if r["kept"]],
        "DTLD_US_test": [r for r in us_test if r["kept"]],
        "DTLD_route_test": [r for r in route_test if r["kept"]],
    }, route_test


def evaluation_sets():
    ol = {n: openlane_set(n) for n in ("A_tune", "B_tune", "A_val", "B_val")}
    dt, route_all = dtld_sets()
    return ol, dt, route_all


def us_colors(dets, records, names, thr):
    """Per-frame colors of the detections ``dets`` with M's decoder and the US rule."""
    return [frame_colors(d, names, thr, r["traffic_side"]) for d, r in zip(dets, records, strict=True)]


def truth_of(records):
    return to_arrays([r["color"] for r in records])


def segments_of(records):
    return np.array([r["segment_id"] for r in records])


# ------------------------------------------------------------------ selection
def select(run, ol, dt):
    records = {"A_tune": ol["A_tune"][0], "B_tune": ol["B_tune"][0], "DTLD_US_tune": dt["DTLD_US_tune"]}
    pooled = {"OpenLane_tune": ("A_tune", "B_tune"), "DTLD_US_tune": ("DTLD_US_tune",)}

    def scores(dets, thr):
        out = {}
        for name, parts in pooled.items():
            colors = [c for p in parts for c in us_colors(dets[p], records[p], run.names, thr)]
            out[name] = evaluate(*to_arrays(colors), *truth_of([r for p in parts for r in records[p]]))["tss"]
        return out

    return grid_search(run, lambda epoch: {n: run.frames(epoch, n, recs) for n, recs in records.items()}, scores)


# ------------------------------------------------------------------ maneuvers
def maneuver_stats(run, sel, ol, dt, route_all):
    """Per set: (frame_stats, cluster ids) of M at its selection."""
    us = dt["DTLD_US_test"]
    colors = run.dtld_colors(sel, route_all)
    idx = [i for i, r in enumerate(route_all) if r["kept"]]
    route = [route_all[i] for i in idx]
    return {
        **openlane_stats(run, sel, ol),
        "DTLD_US_test": (
            frame_stats(*to_arrays(run.openlane_colors(sel, "DTLD_US_test", us)), *truth_of(us)),
            segments_of(us),
        ),
        "DTLD_route_test": (frame_stats(*to_arrays([colors[i] for i in idx]), *truth_of(route)), segments_of(route)),
    }


def common_dtld_frames(route_all, dtld_junction_test):
    """Indices of the DTLD test frames that both the route labels (kept) and the junction rule (not excluded) score.
    ``route_all`` and ``dtld_junction_test`` hold every DTLD test frame in the same order."""
    idx = [
        i
        for i, (r, j) in enumerate(zip(route_all, dtld_junction_test, strict=True))
        if r["kept"] and j["excluded"] is None
    ]
    assert all(os.path.basename(route_all[i]["image"]) == os.path.basename(dtld_junction_test[i]["image"]) for i in idx)
    return idx


def publication_cells(run, sel, ol, route_all, dtld_junction_test):
    """The cells R and M are compared on, for a run of either model at its selection: {cell: (frame_stats, clusters)}.
    A val and B val with the US rule, camera only (primary) and with the lane-topology mask (secondary); DTLD test with
    the German rule, against the route labels on the common frames (primary), and against the junction-rule labels
    (secondary: the target R is trained on and M is not). Clusters: OpenLane-V2 segments, DTLD sessions."""
    colors = run.dtld_colors(sel, dtld_junction_test)
    common = common_dtld_frames(route_all, dtld_junction_test)
    settled, junction_truth = settled_frames(dtld_junction_test)
    route = [route_all[i] for i in common]
    return {
        **openlane_stats(run, sel, ol),
        "DTLD_route_test_common": (
            frame_stats(*to_arrays([colors[i] for i in common]), *truth_of(route)),
            segments_of(route),
        ),
        "DTLD_junction_test": (
            frame_stats(*to_arrays([colors[i] for i in settled]), *junction_truth),
            segments_of([dtld_junction_test[i] for i in settled]),
        ),
    }


def report(run, sel, ol, dt, route_all, detection=True):
    """M's metrics at its selection."""
    st = maneuver_stats(run, sel, ol, dt, route_all)
    out = {"maneuver_metrics": {k: v[0][3] for k, v in st.items()}, "frames": {k: len(v[1]) for k, v in st.items()}}
    if detection:
        out["detection"] = compare_detection(run, sel, run, sel)
    return out


# ------------------------------------------------------------------ several runs of each model (publication protocol)
PRIMARY_CELLS = {"A_val": "A_val_camera_only", "B_val": "B_val_camera_only", "DTLD_route": "DTLD_route_test_common"}
PRIMARY = tuple(PRIMARY_CELLS.values())
SECONDARY = ("A_val", "B_val", "DTLD_junction_test")  # lane-topology mask ("with map prior"); R's own DTLD target
METRICS = ("tss", "false_go", "acc_color", "acc_pass", "em", "false_stop")


def average_runs(stats):
    """``frame_stats`` of several runs of one model on the same frames -> those of the run-averaged model: per frame
    the mean TSS contribution and the mean False-Go numerator (the denominator is the ground truth's, shared by all
    runs), and the mean of each pooled metric. Every metric is a mean over frames or over stop / go states, so the
    mean over runs is the run-averaged model's value."""
    den = stats[0][2]
    assert all(np.array_equal(x[2], den) for x in stats), "the runs are not scored on the same frames"
    return (
        np.mean([x[0] for x in stats], 0),
        np.mean([x[1] for x in stats], 0),
        den,
        {k: float(np.mean([x[3][k] for x in stats])) for k in stats[0][3]},
    )


def spread(stats):
    """Per metric: each run's value, their mean and their sample standard deviation (``stats.over_runs``)."""
    return {k: over_runs([x[3][k] for x in stats]) for k in METRICS}


def compare_runs(a_runs, b_runs, draws=10000, seed=0):
    """a_runs, b_runs: per run of each model, {cell: (frame_stats, cluster ids)} (``publication_cells``). Per cell: the
    run-averaged models paired frame by frame (a - b with a cluster-bootstrap 95% CI, ``stats.paired_frames``), the
    averaged models' metrics and the spread over runs. The runs are fixed: the CI covers the sampling of frames, not
    the choice of seeds."""
    out = {}
    for cell, (_, clusters) in a_runs[0].items():
        a_stats, b_stats = [r[cell][0] for r in a_runs], [r[cell][0] for r in b_runs]
        a, b = average_runs(a_stats), average_runs(b_stats)
        assert np.array_equal(a[2], b[2]), cell
        out[cell] = {
            "paired": paired_frames(a[:3], b[:3], clusters, draws, seed),
            "a_metrics": a[3],
            "b_metrics": b[3],
            "a_runs": spread(a_stats),
            "b_runs": spread(b_stats),
        }
    return out


def claims(cells):
    """The claims of the publication protocol, from the paired cells ("a" = R, "b" = M)."""
    p = {c: cells[c]["paired"] for c in PRIMARY}
    return {
        "non_inferior_in_domain": all(p[c]["d_tss_ci95"][0] > -0.01 for c in PRIMARY),
        "better_in_domain": {c: p[c]["d_tss_ci95"][0] > 0 for c in PRIMARY},
        "lower_false_go": {c: p[c]["d_false_go_ci95"][1] < 0 for c in PRIMARY},
    }
