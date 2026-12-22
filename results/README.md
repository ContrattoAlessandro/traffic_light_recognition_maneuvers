# Result files

Every evaluation behind the thesis and the paper, as written by the scripts named below. The tables of
[`docs/RESULTS.md`](../docs/RESULTS.md) and every table and figure of the two texts are built from these files alone.
Which file holds which model, run and selection is also recorded in [`dtsu/experiments.py`](../dtsu/experiments.py). The
names of the run folders are those of the [research log](../docs/EXPERIMENT_LOG.md); the folders themselves
(checkpoints, cached detections) are not part of the repository.

`reproduced/` receives the results of runs retrained with `scripts/reproduce.py`, so they never overwrite the published
files.

## One model

Written by `scripts/evaluate.py`, for M by `scripts/evaluate_moves.py`.

| File | Model | Run folder, epoch, threshold |
|---|---|---|
| `R.json` | R, input 1280 (main model) | `runs/exp10_R`, 2, 0.35 |
| `M.json` | the baseline M | `runs/rfdetr_m_mix`, 1, 0.25 |
| `seeds/R_seed1.json`, `seeds/R_seed2.json` | the other runs of R | `runs/R_seed1`, 2, 0.40; `runs/R_seed2`, 2, 0.30 |
| `seeds/M_seed1.json`, `seeds/M_seed2.json` | the other runs of M | `runs/M_seed1`, 3, 0.30; `runs/M_seed2`, 1, 0.25 |
| `ablation_resolution/1024.json` | the recipe of R at 1024 px (WF) | `runs/exp9_WF`, 4, 0.35 |
| `ablation_resolution/1536.json` | the recipe of R at 1536 px (S) | `runs/exp11_S`, 2, 0.35 |
| `ablation_recipe/F0.json` | F0, the factorized head on DTLD + OpenLane-V2 | `runs/exp13_F0`, 3, 0.20 |

The additional runs of R and M were trained on a Colab L4 ([`colab/`](../colab)).

## R against M over three runs each

The publication protocol (log, 2026-11-22). The first run of each model is the published one.

| File | Contents | Script |
|---|---|---|
| `seeds/R_vs_M.json` | in domain: per cell `paired` (R as "a", M as "b", averaged over the runs, 10,000-draw cluster bootstrap), `a_runs` / `b_runs` (each run, mean, standard deviation), and the protocol's `claims` | `compare_runs.py` |
| `seeds/R_vs_M_ood.json` | out of domain: center AP, recall, precision and color per cell, the mean over the five cells and over the three datasets, the decision per image on VZC-TLD, the claim | `compare_runs_ood.py` |
| `seeds/four_maneuvers.json` | both models over four maneuvers, next to the numbers of Zou et al. | `four_maneuver_rows.py` |
| `seeds/per_direction.json` | color accuracy, passability, False-Go and False-Stop of each maneuver | `per_direction.py` |
| `false_go_causes.json` | the first broken link behind every False-Go of the six runs (exploratory) | `false_go_causes.py` |

## Ablations

One run per model; "a" and "b" are the two models of the file name (`a_vs_b`), at the selections of the registry.

| File | What changes from "b" to "a" |
|---|---|
| `ablation_recipe/F0_vs_M.json` | the factorized head, with all DTLD frames and one more epoch; DTLD under the route labels |
| `ablation_recipe/F7_vs_F0.json` | + ATLAS |
| `ablation_recipe/F7_vs_M.json` | the two steps above together; DTLD under the route labels |
| `ablation_recipe/F8_vs_F7.json` | + BDD100K |
| `ablation_recipe/W_vs_F8.json`, `ablation_recipe/WF_vs_F8F.json` | + class weights, before and after the flip |
| `ablation_recipe/F8F_vs_F8.json`, `ablation_recipe/WF_vs_W.json` | + label-swapping flip, before and after the class weights |
| `ablation_recipe/R_vs_F0.json` | everything between F0 and R |
| `ablation_resolution/R_vs_1024.json`, `ablation_resolution/R_vs_1536.json` | the input resolution |
| `ablation_recipe/*_vs_*_ood.json` | detection out of domain for the first steps (`compare_runs_ood.py`, one run per side) |

`F0_vs_M.json` and `F7_vs_M.json` are written by `scripts/evaluate_moves.py --reference`: in them M is the evaluated run
("b") and the factorized model the reference ("a").

## Analyses without training

| File | Contents | Script |
|---|---|---|
| `pictogram_oracle.json` | the US rule on hand-labelled pictograms with ground-truth relevance and color, over three and four maneuvers | `pictogram_oracle.py` |
| `junction_oracle.json` | R's maneuvers with its junction flag replaced by the label (four modes) | `junction_oracle.py` |
| `junction_audit.json` | the blind audit of 300 junction labels: precision per dataset and stratum, R's agreement | `score_junction_audit.py` |
| `crop_pass.json`, `crop_pass_add.json` | a second pass of R on a zoomed window for small lights, with the union and the add-only merge (dropped) | `evaluate_crop.py` |
| `errors_by_distance.json` | where R's maneuver errors happen, by size of the deciding light (exploratory) | `errors_by_distance.py` |
| `label_distribution.json` | maneuver color counts of the rebuilt OpenLane-V2 labels | `make_figures.py --label-counts` |

The design of the oracles, the audit and the crop pass was written before their results; the log says so entry by entry.

## Layout of an evaluation file

- `run`, `cache`, `selection`: the run, its cached detections, and its epoch and threshold with the tune scores and the
  whole selection grid.
- `maneuver_metrics`: Acc_color, Acc_pass, EM, TSS, False-Go and False-Stop per test set (`*_camera_only`: the US rule
  without the lane-topology prior).
- `maneuvers`: TSS and False-Go of "a" and "b", and their difference "d" with a segment-bootstrap 95% interval (10,000
  draws).
- `attributes`: per test set, rates on the labelled lights both models detect (pictogram, color, yellow, junction, false
  arrows on round lights), with a cluster-bootstrap 95% interval of the difference (2,000 draws).
- `detection`: per cell, the center AP of both models with the interval of the difference, and recall, precision and
  color accuracy at each model's threshold.

In a file with a single model "a" and "b" are the same run: read "a"; the differences are zero by construction. Standard
deviations over runs divide by n − 1.
