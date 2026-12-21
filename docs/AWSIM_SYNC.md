# AWSIM / CARLA: sync with the Autoware machine

The closed-loop work runs on a separate Linux machine. Its text, numbers and code are in the private repository
`ContrattoAlessandro/awsim_tl_benchmark` (`STATUS.md` is its dated diary, `INVENTORY.md` the full inventory,
`benchmark/` the history of `tl_benchmark`). This repository and the thesis only read it.

Before changing anything about AWSIM (thesis chapter 6, README, `deploy/MODEL.md`), fetch it and read what came after
the last integrated commit:

```
git -C ../awsim_tl_benchmark fetch
git -C ../awsim_tl_benchmark log --oneline <last integrated>..origin/main
```

## Last integrated

| Date | Commit of awsim_tl_benchmark | What was checked |
|---|---|---|
| 2026-12-21 | `ec4fd46` | All closed-loop numbers of chapter 6 against `benchmark/runs/main_AFGH_report.json`, `main_ADF_report.json`, `main_AD_report.json`, `pilot_report_ABCD.json`, `RESULTS_D.md`, `finetune/jp_synth/*.md`, and the False-Stop split recomputed from `runs/*/analysis/steps.csv` |

### Corrections made on 2026-12-21

- Software versions: Autoware 1.9.0 (meta-repository, `autoware_core` 1.9.0), with `autoware_universe` and
  `autoware_launch` 0.52.0. The thesis had "Autoware 0.52.0".
- H's remaining False-Stop: the rate is highest far from the line (39% of true-go steps at 100-120 m), but the steps
  beyond 80 m hold only 41% of its false stops (within 20 m: 32%; 77% while moving). "Mostly from far greens" was
  too strong.
- Delivered models `base` and `japan` keep the benchmark's ONNX graphs, but their TensorRT engines were rebuilt on
  2026-12-09 and are not bit-identical to those of the runs.
- The install pilot of 2026-12-10 (R2, `japan`, 0/8) was not kept: its numbers come from session notes only.

### Checked and unchanged

- The A / D / F / G / H tables, paired differences, decision rule, pilot table, latencies, route times (sums and
  means), F by maneuver, Fisher tests, D's violation causes, the stall frames of G, the fine-tuning selection
  numbers.
- F's False-Stop split matches the recomputation to within 3 steps (6,436 / 14,609 against 6,439 / 14,612 in the
  table); every rate and share is the same at the printed precision.

### Not verifiable from files

The offline rerun of R on D/F frames (2026-11-26: pedestrian lanterns, p(circle) 0.98, 19.6k / 0.5k, 82-91%,
the red-wins rule) and the hold-out search (18 intersections, 16 crossed): their scripts were in session
scratchpads and are gone. The results survive in `RESULTS_D.md` and in the agent's notes.

## Open items

- `PROTOCOL.md` §4 and `routes/R2.json` still say R2 has 10 approaches (3/1/6). The thesis uses 11 (4/1/6), from the
  per-approach analysis (1165 has no `turn_direction`).
- `audit/rlv_D/` and `audit/rlv_gallery.py` in `tl_benchmark` were not made by the Linux agent: their author is unknown.
- The HTML benchmark reports of 2026-11-26 (`runs/report_2026-11-26/`, arms up to F): it is unknown whether they
  were delivered to anyone.
