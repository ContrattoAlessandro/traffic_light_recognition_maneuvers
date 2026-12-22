# Results

Every table of the project, with the text that explains it. The tables are printed by
[`scripts/make_tables.py`](../scripts/make_tables.py) from the evaluation files in [`results/`](../results), which
[`results/README.md`](../results/README.md) describes; `tests/test_docs.py` checks that this page is in step with them.
The commands behind the files are in [`REPRODUCING.md`](REPRODUCING.md), the design of each experiment and its
deviations in the [research log](EXPERIMENT_LOG.md).

- [Models and rules](#models-and-rules)
- [R against M over three runs each](#r-against-m-over-three-runs-each)
- [The published run of R](#the-published-run-of-r)
- [Ablation of the recipe](#ablation-of-the-recipe)
- [Input resolution](#input-resolution)

**Metrics.** On every maneuver a model gives a color (none, red, yellow, green), and red means stop, everything else
go. TSS = (Acc_color + Acc_pass + EM) / 3 is the score of Zou et al.: color accuracy, stop / go accuracy and the share
of frames in which every maneuver is right. False-Go is the share of the maneuvers that must stop for which the model
says go, False-Stop the opposite error. Detection is scored by average precision (AP) with a center criterion: a
detection matches a light when each of the two boxes contains the center of the other, because the datasets draw their
boxes differently. Intervals are 95% cluster bootstraps over driving segments or blocks of consecutive images; in the
tables of R against M they are bold when they exclude 0.

## Models and rules

**R** is RF-DETR Medium with one light-vs-background logit and three linear heads (pictogram, junction, color) on the
same decoder queries. Recipe: input 1280 × 1280, 5 epochs, batch 4 × gradient accumulation 4, learning rate 1e-4
(backbone 1.5e-4); pictogram and color cross-entropy weighted by n_c^-0.5; a horizontal flip that swaps the left and
right arrow labels; brightness and contrast jitter; no random crop, which can cut out the light that decides a
maneuver. The epoch and the score threshold are selected on tune splits only (DTLD tune, OpenLane-V2 A and B tune); the
published run is epoch 2 at threshold 0.35.

**Traffic rules** ([`dtsu/rules.py`](../dtsu/rules.py)), applied to the lights the model assigns to the junction,
highest score first:
- *German convention* (DTLD): an arrow sets the color of its own maneuvers; every other maneuver, the right turn
  included, takes the circle's color.
- *US convention* (the OpenLane-V2 benchmark labels): straight takes a straight arrow or else the circle; left takes a
  left arrow or else follows straight; right is governed only by a right arrow, otherwise "none".

**M**, the baseline, is the same detector with its own detection head, trained on joint `<moves>|<color>` classes: each
light is labelled with the set of ego maneuvers it controls (from OpenLane-V2's lane topology, or from the route a DTLD
lamp serves) and its color, or as `irrelevant` ([`dtsu/moves.py`](../dtsu/moves.py)). It predicts the maneuvers
directly, where R reads the pictogram and the junction and lets a fixed rule assign them. Its decoder (`assign_scored`)
is the benchmark's own direction rule, so ground-truth boxes through it reproduce every label.
- Data: OpenLane-V2 A + B fit (14,977 frames) plus an equal-size random sample of D*_US fit, DTLD under the OpenLane-V2
  protocol ([`dtsu/labels_dtld.py`](../dtsu/labels_dtld.py)); 46 classes. No ATLAS, no BDD100K, no pictogram labels.
- Recipe: 1024 px, 4 epochs, learning rate 1e-4 / 1.5e-4, batch 4 × accumulation 4, no flip.
- Selection: the mean of OpenLane-V2 tune TSS and D*_US tune TSS; the published run is epoch 1 at threshold 0.25.

## R against M over three runs each

What this comparison may claim was fixed before the additional runs were trained (research log, 2026-11-22). Per frame
each model is averaged over its runs, R − M is paired on the same frames, and each model is also reported as the mean
and standard deviation over its runs. The first three rows are the primary cells; the secondary ones support no claim.

| Test set | Frames | TSS R | TSS M | ΔTSS | False-Go R | False-Go M | ΔFalse-Go |
|---|---|---|---|---|---|---|---|
| OpenLane-V2 A val, camera only | 2,220 | 0.925 ± 0.001 | 0.918 ± 0.002 | +0.007 [-0.002, +0.018] | 0.102 ± 0.011 | 0.138 ± 0.005 | **-0.036 [-0.069, -0.009]** |
| OpenLane-V2 B val, camera only | 1,565 | 0.915 ± 0.002 | 0.918 ± 0.003 | -0.003 [-0.015, +0.008] | 0.091 ± 0.016 | 0.107 ± 0.003 | -0.015 [-0.036, +0.004] |
| DTLD test, route labels | 11,126 | 0.954 ± 0.002 | 0.955 ± 0.003 | -0.001 [-0.005, +0.004] | 0.030 ± 0.002 | 0.034 ± 0.003 | -0.005 [-0.011, +0.001] |
| A val, + lane-topology prior (secondary) | 2,220 | 0.935 ± 0.002 | 0.925 ± 0.003 | **+0.010 [+0.002, +0.019]** | 0.103 ± 0.011 | 0.139 ± 0.005 | **-0.036 [-0.069, -0.009]** |
| B val, + lane-topology prior (secondary) | 1,565 | 0.921 ± 0.005 | 0.918 ± 0.003 | +0.004 [-0.007, +0.015] | 0.092 ± 0.015 | 0.107 ± 0.003 | -0.015 [-0.036, +0.005] |
| DTLD test, junction-rule labels (secondary) | 11,494 | 0.957 ± 0.002 | 0.937 ± 0.002 | **+0.020 [+0.014, +0.026]** | 0.030 ± 0.002 | 0.041 ± 0.003 | **-0.011 [-0.016, -0.007]** |

Center AP (✱ = the training set of R, not of M, includes this dataset's training split; not used for any claim):

| Test set | Lights | AP R | AP M | ΔAP |
|---|---|---|---|---|
| ATLAS test ✱ | 6,169 | 0.809 ± 0.006 | 0.634 ± 0.009 | **+0.175 [+0.166, +0.184]** |
| LISA test, day | 18,020 | 0.848 ± 0.011 | 0.741 ± 0.002 | **+0.107 [+0.069, +0.145]** |
| LISA test, night | 39,629 | 0.769 ± 0.014 | 0.507 ± 0.016 | **+0.262 [+0.225, +0.299]** |
| S2TLD 720p | 11,191 | 0.900 ± 0.013 | 0.790 ± 0.005 | **+0.110 [+0.100, +0.120]** |
| S2TLD 1080p | 2,126 | 0.659 ± 0.025 | 0.483 ± 0.011 | **+0.175 [+0.060, +0.245]** |
| S2TLD 1080p, horizontal lights | 1,031 | 0.364 ± 0.014 | 0.256 ± 0.012 | **+0.107 [+0.038, +0.242]** |
| BDD100K val, day ✱ | 6,542 | 0.889 ± 0.002 | 0.733 ± 0.008 | **+0.157 [+0.147, +0.166]** |
| BDD100K val, night ✱ | 10,553 | 0.846 ± 0.002 | 0.542 ± 0.016 | **+0.304 [+0.294, +0.314]** |
| BDD100K val, horizontal lights ✱ | 1,680 | 0.322 ± 0.012 | 0.115 ± 0.002 | **+0.207 [+0.186, +0.229]** |
| VZC-TLD | 9,812 | 0.871 ± 0.001 | 0.808 ± 0.014 | **+0.063 [+0.056, +0.070]** |
| VZC-TLD, horizontal lights | 637 | 0.565 ± 0.018 | 0.295 ± 0.025 | **+0.270 [+0.236, +0.300]** |
| **Mean of the five out-of-domain sets** | | 0.809 ± 0.004 | 0.666 ± 0.005 | **+0.143 [+0.118, +0.161]** |

**What breaks in a False-Go** (`results/false_go_causes.json`, exploratory). On A val R finds about as many red lights
as M but reads their color and relevance better; on B val about four in five False-Gos of both models are missed
signals, not wrong greens.

**Closed loop.** In AWSIM, R is not a substitute for Autoware's map-guided recognition: it ran 27 of 110 red
encounters, against 0 of 95 (thesis, chapter 6). Fine-tuned on synthetic images of the simulator's Japanese traffic
lights (no AWSIM frame in training) it ran 0 of 96 and had no stall, but its decision accuracy (0.971 against 0.987)
still misses the non-inferiority margin. That model and the fine-tuning are not part of this repository.

## The published run of R

Seed 0 at its selected epoch and threshold ([`results/R.json`](../results/R.json)). On OpenLane-V2 the US rule is
scored twice: with the lane-topology prior (maneuvers no lane of the ego approach leads to are set to "none" from the
frame's HD-map lanes) and camera only. DTLD test is scored with the junction rule on the 11,494 test frames whose
ground truth the rule settles.

**Per-maneuver signals** (straight, left, right). TSS = (Acc_color + Acc_pass + EM) / 3.

| Test set | Frames | TSS | Acc_color | EM | False-Go | False-Stop |
|---|---|---|---|---|---|---|
| OpenLane-V2 A val, US rule + lane-topology prior | 2,220 | 0.937 | 0.947 | 0.897 | 0.091 | 0.020 |
| OpenLane-V2 A val, US rule, camera only | 2,220 | 0.927 | 0.937 | 0.886 | 0.090 | 0.030 |
| OpenLane-V2 B val, US rule + lane-topology prior | 1,565 | 0.918 | 0.935 | 0.856 | 0.106 | 0.010 |
| OpenLane-V2 B val, US rule, camera only | 1,565 | 0.913 | 0.930 | 0.850 | 0.105 | 0.014 |
| DTLD test, junction rule (German) | 11,494 | 0.955 | 0.962 | 0.926 | 0.031 | 0.017 |

**Per-light attributes**, on the labelled lights the model detects (center matching).

| Attribute | DTLD test | ATLAS test | LISA test (out of domain) |
|---|---|---|---|
| Pictogram, macro recall | 0.812 | 0.793 | 0.590 |
| Recall of circle | 0.956 | 0.874 | 0.979 |
| Recall of arrow left | 0.860 | 0.747 | 0.265 |
| Recall of arrow right | 0.632 | 0.736 | – |
| Recall of arrow straight | 0.671 | 0.814 | 0.525 |
| Color accuracy | 0.979 | 0.986 | 0.998 |
| Yellow recall | 0.887 | 0.918 | 0.965 |
| Junction accuracy | 0.960 | – | – |

Of the 1,101 hand-labelled OpenLane-V2 val lights the model detects, 0.098 of the round ones are read as arrows. Pictogram macro recall on DTLD lamps under 20 px tall: 0.602.

**Detection** (center AP; ✱ = the training set includes this dataset's training split).

| Test set | Lights | AP | Recall | Precision | Color accuracy |
|---|---|---|---|---|---|
| ATLAS test ✱ | 6,169 | 0.814 | 0.730 | 0.902 | 0.986 |
| LISA test, day | 18,020 | 0.836 | 0.915 | 0.786 | 0.999 |
| LISA test, night | 39,629 | 0.768 | 0.783 | 0.707 | 0.998 |
| S2TLD 720p | 11,191 | 0.887 | 0.951 | 0.681 | 0.993 |
| S2TLD 1080p | 2,126 | 0.663 | 0.813 | 0.483 | 0.910 |
| S2TLD 1080p, horizontal lights | 1,031 | 0.365 | 0.768 | 0.300 | 0.875 |
| BDD100K val, day ✱ | 6,542 | 0.888 | 0.849 | 0.802 | 0.967 |
| BDD100K val, night ✱ | 10,553 | 0.848 | 0.816 | 0.761 | 0.978 |
| BDD100K val, horizontal lights ✱ | 1,680 | 0.333 | 0.680 | 0.208 | 0.944 |
| VZC-TLD | 9,812 | 0.870 | 0.694 | 0.934 | 0.939 |
| VZC-TLD, horizontal lights | 637 | 0.551 | 0.615 | 0.450 | 0.908 |

## Ablation of the recipe

One table explains why R is built as it is. The rows M → F0 → F7 → F8 → W → WF → R change one thing at a time, except
the first: M → F0 changes the head, and with it the labels, the DTLD frames (all 25,635 instead of a sample of 14,977)
and the epochs (5 instead of 4). F7 and F8 add the two datasets without maneuver labels. F8F (the flip without class
weights) is the other order of the two long-tail steps, and S is the higher resolution that was not chosen. Every
model, its recipe, its published run and its selection are in [`dtsu/experiments.py`](../dtsu/experiments.py). Each
model has its own epoch and threshold, selected on the tune splits; pictogram macro recall is on the lights each model
detects, the paired differences on the lights both detect.

All rows are single-seed (seed 0; M is the original, unseeded run). OpenLane-V2 cells: camera only / with the lane-topology prior. OOD AP: mean center AP over lisa_day, lisa_night, s2tld_720p, s2tld_1080p, vzc_all, out of domain for every row. M is scored on DTLD under the route labels, the others with the junction rule; the F0 − M and F7 − M rows below pair them on the route labels.

| Model | Change | Epoch / thr. | TSS A val | TSS B val | TSS DTLD test | False-Go A val | False-Go B val | False-Go DTLD | DTLD pictogram macro | OOD AP | Latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M | baseline: joint maneuver + color classes, data with maneuver labels only | 1 / 0.25 | 0.920 / 0.927 | 0.921 / 0.919 | – | 0.137 / 0.139 | 0.104 / 0.104 | – | – | 0.671 | 22 |
| F0 | factorized head on the two datasets M draws from: DTLD + OpenLane-V2 | 3 / 0.2 | 0.931 / 0.938 | 0.933 / 0.934 | 0.951 | 0.083 / 0.086 | 0.072 / 0.073 | 0.031 | 0.745 | 0.733 | 22 |
| F7 | factorized head, partial labels: DTLD + ATLAS + OpenLane-V2 | 3 / 0.25 | 0.921 / 0.927 | 0.898 / 0.908 | 0.950 | 0.092 / 0.094 | 0.095 / 0.098 | 0.032 | 0.730 | 0.755 | 22 |
| F8 | + BDD100K train | 3 / 0.45 | 0.934 / 0.941 | 0.902 / 0.909 | 0.951 | 0.101 / 0.103 | 0.148 / 0.148 | 0.034 | 0.727 | 0.806 | 22 |
| W | + class-weighted cross-entropy (n_c^-0.5) | 1 / 0.25 | 0.912 / 0.921 | 0.924 / 0.927 | 0.951 | 0.139 / 0.141 | 0.097 / 0.097 | 0.031 | 0.736 | 0.809 | 22 |
| F8F | F8 + label-swapping flip, without class weights | 4 / 0.35 | 0.924 / 0.932 | 0.906 / 0.918 | 0.953 | 0.112 / 0.113 | 0.101 / 0.102 | 0.030 | 0.760 | 0.807 | 22 |
| WF | + label-swapping horizontal flip | 4 / 0.35 | 0.923 / 0.931 | 0.906 / 0.920 | 0.952 | 0.118 / 0.120 | 0.067 / 0.068 | 0.035 | 0.767 | 0.811 | 22 |
| **R** | input 1024 -> 1280 px (main model) | 2 / 0.35 | 0.927 / 0.937 | 0.913 / 0.918 | 0.955 | 0.090 / 0.091 | 0.105 / 0.106 | 0.031 | 0.812 | 0.805 | 29.5 |
| S | input 1280 -> 1536 px (not chosen: twice the latency) | 2 / 0.35 | 0.926 / 0.934 | 0.933 / 0.936 | 0.963 | 0.105 / 0.107 | 0.082 / 0.082 | 0.028 | 0.815 | 0.827 | 54 |

Each step minus the model it changes, paired on the same frames / lights, with cluster-bootstrap 95% CIs (descriptive, not tests; single seed):

| Step | Changes | ΔTSS A val, camera only | ΔTSS A val, + topology | ΔTSS B val, camera only | ΔTSS B val, + topology | ΔTSS DTLD test | ΔFalse-Go A val, camera only | ΔFalse-Go B val, camera only | ΔPictogram macro (DTLD) |
|---|---|---|---|---|---|---|---|---|---|
| F0 − M | head, sources, epochs | +0.011 [-0.000, +0.024] | +0.012 [+0.001, +0.024] | +0.012 [+0.000, +0.025] | +0.014 [+0.003, +0.027] | +0.000 [-0.005, +0.006] | -0.054 [-0.100, -0.017] | -0.031 [-0.060, -0.007] | – |
| F7 − F0 | sources | -0.010 [-0.022, +0.004] | -0.011 [-0.021, -0.001] | -0.035 [-0.055, -0.016] | -0.026 [-0.045, -0.008] | -0.001 [-0.005, +0.003] | +0.009 [-0.019, +0.032] | +0.023 [-0.013, +0.067] | -0.026 [-0.044, -0.008] |
| F7 − M | head, sources, epochs | +0.001 [-0.011, +0.014] | +0.001 [-0.011, +0.013] | -0.023 [-0.044, -0.002] | -0.012 [-0.031, +0.007] | -0.001 [-0.006, +0.004] | -0.045 [-0.086, -0.014] | -0.008 [-0.034, +0.018] | – |
| F8 − F7 | sources | +0.012 [-0.003, +0.025] | +0.013 [+0.003, +0.024] | +0.004 [-0.031, +0.030] | +0.002 [-0.034, +0.027] | +0.001 [-0.002, +0.004] | +0.009 [-0.015, +0.037] | +0.053 [-0.005, +0.144] | -0.004 [-0.020, +0.013] |
| W − F8 | class_weights | -0.022 [-0.036, -0.011] | -0.019 [-0.033, -0.009] | +0.022 [-0.008, +0.060] | +0.018 [-0.011, +0.056] | +0.000 [-0.003, +0.003] | +0.038 [+0.009, +0.073] | -0.051 [-0.157, +0.022] | +0.009 [-0.005, +0.024] |
| F8F − F8 | flip_swap | -0.010 [-0.018, -0.003] | -0.008 [-0.015, -0.002] | +0.003 [-0.029, +0.039] | +0.008 [-0.024, +0.045] | +0.002 [-0.001, +0.006] | +0.011 [-0.009, +0.034] | -0.047 [-0.143, +0.039] | +0.032 [+0.017, +0.049] |
| WF − W | flip_swap | +0.011 [+0.001, +0.022] | +0.010 [+0.001, +0.021] | -0.018 [-0.040, +0.006] | -0.008 [-0.027, +0.015] | +0.001 [-0.003, +0.005] | -0.020 [-0.046, +0.002] | -0.030 [-0.074, +0.002] | +0.038 [+0.020, +0.059] |
| WF − F8F | class_weights | -0.001 [-0.011, +0.008] | -0.001 [-0.010, +0.007] | -0.000 [-0.016, +0.018] | +0.002 [-0.013, +0.020] | -0.001 [-0.004, +0.002] | +0.007 [-0.017, +0.033] | -0.034 [-0.087, +0.005] | +0.016 [-0.000, +0.032] |
| R − WF | resolution | +0.004 [-0.006, +0.017] | +0.005 [-0.004, +0.017] | +0.008 [-0.020, +0.029] | -0.002 [-0.027, +0.015] | +0.004 [-0.000, +0.008] | -0.028 [-0.059, -0.003] | +0.038 [-0.006, +0.104] | +0.049 [+0.033, +0.066] |
| S − R | resolution | -0.001 [-0.009, +0.006] | -0.003 [-0.011, +0.004] | +0.019 [+0.009, +0.032] | +0.018 [+0.008, +0.029] | +0.007 [+0.003, +0.011] | +0.015 [-0.004, +0.036] | -0.023 [-0.061, +0.005] | +0.010 [-0.002, +0.022] |

**The head and the data (Exp 13).** The mean OOD AP goes from 0.671 (M) to 0.733 (F0), 0.755 (F7) and 0.806 (F8), and
the later steps leave it there. With 95% intervals: F0 − M +0.063 [+0.047, +0.076], ATLAS (F7 − F0) +0.021 [+0.003,
+0.034], BDD100K (F8 − F7) +0.052 [+0.036, +0.068] (`results/ablation_recipe/*_ood.json`). So about half of the gain is
already there with the factorized head on M's two datasets, and about half comes from the two datasets without maneuver
labels (F8 − F0 +0.073 [+0.060, +0.083]). ATLAS's share is the least certain: its interval comes close to 0, and the
gain is only on LISA night (+0.087) and S2TLD 720p (+0.032).

In domain the added data do not help. F0 scores above M on A and B val and has the lowest A val False-Go of the table,
and ATLAS lowers B val TSS (−0.035 [−0.055, −0.016], camera only) and the DTLD pictogram recall (−0.026). R against F0
is level on A val, lower on B val (−0.019 [−0.041, −0.002], camera only) and higher in DTLD pictogram recall (+0.066):
the larger training set pays out of domain, not on OpenLane-V2.

**The long tail.** BDD100K leaves the maneuver cells where they are, with a higher B val False-Go (+0.053, the interval
includes 0). The class weights cost A val TSS and raise A val False-Go; the label-swapping flip gives back A val TSS and
adds the largest pictogram gain at 1024 px. In the other order (F8 → F8F → WF), the flip alone carries the pictogram
gain (+0.032; right arrows +0.151), and the class weights added on top of it leave every maneuver cell unchanged (ΔTSS
within ±0.002). Their DTLD pictogram gain (+0.016) and B val False-Go drop (−0.034) both have intervals that reach 0, so
the reading fixed before Exp 12 is mixed. Outside the maneuver cells the weights are what keeps the rare yellow class
out of domain: without them, F8F recalls 0.21 of LISA night yellows against 0.75 for WF (BDD100K val 0.31 against 0.43),
and ATLAS pictogram macro recall rises by 0.025 with them.

**What else each step changes.** The saved configurations of the runs were compared field by field: optimizer, learning
rates, schedule, EMA, augmentation, seed, library versions and head sizes are the same in every factorized run, and F8,
W, F8F, WF, R and S train on the same 85,991 images and 281,254 boxes. Besides the change in the "Changes" column, a
step also changes:
- F7 − F0 and F8 − F7: the number of optimizer steps. The epochs are fixed (5), so an epoch has 10,156 batches in F0,
  16,788 in F7 and 21,500 from F8 on; the images a model shares with the previous one are seen as often as before.
- WF − W: the values of the class weights. They follow the same rule (n_c^-0.5), but with the flip they are counted on
  the flipped distribution, where left and right arrows have the same count: `arrow_right` 2.58 → 1.75, `arrow_left`
  1.43 → 1.75, `arrow_straight_left` 5.00 → 4.72, `arrow_straight_right` 4.56 → 4.72 (color weights unchanged). WF − W
  is therefore the flip together with this rebalancing; F8F − F8 is the flip alone, and WF − F8F the weights alone, as R
  uses them.
- R − WF and S − R: the size of the positional encoding (64, 80, 96), which follows the resolution. S also trains with
  batch 2 × accumulation 8 (the same effective batch of 16) and was resumed from its epoch-3 checkpoint.
- F8F and F0 were trained with the current `scripts/train.py`, the other rows with the code of tag `pre-cleanup`; the
  two build the same training (research log, 2026-12-02).

## Input resolution

The same recipe and data at 1024, 1280 (R) and 1536 px, each with its own epoch and threshold selected on the tune
splits (`results/ablation_resolution/`). OpenLane-V2 cells with the lane-topology prior. Latency: network only, RTX
5070, bf16, batch 1.

| Input | Selected epoch / threshold | TSS A val | TSS B val | TSS DTLD test | False-Go A / B / DTLD | DTLD pictogram macro | ... under 20 px | Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| 1024 | 4 / 0.35 | 0.931 | 0.920 | 0.952 | 0.120 / 0.068 / 0.035 | 0.767 | 0.575 | 22 |
| 1280 (R) | 2 / 0.35 | 0.937 | 0.918 | 0.955 | 0.091 / 0.106 / 0.031 | 0.812 | 0.602 | 29.5 |
| 1536 | 2 / 0.35 | 0.934 | 0.936 | 0.963 | 0.107 / 0.082 / 0.028 | 0.815 | 0.579 | 54 |

R minus the other resolution, paired on the same frames / lights, with cluster-bootstrap 95% CIs:

| | ΔTSS A val | ΔTSS B val | ΔTSS DTLD test | ΔFalse-Go B val | ΔPictogram macro (DTLD) |
|---|---|---|---|---|---|
| 1280 − 1024 | +0.005 [-0.004, +0.017] | -0.002 [-0.027, +0.015] | +0.004 [-0.000, +0.008] | +0.038 [-0.006, +0.104] | +0.049 [+0.033, +0.066] |
| 1280 − 1536 | +0.003 [-0.004, +0.011] | -0.018 [-0.029, -0.008] | -0.007 [-0.011, -0.003] | +0.024 [-0.004, +0.061] | -0.010 [-0.022, +0.002] |

Going from 1024 to 1280 raises pictogram recall (mostly right and straight arrows) and lowers False-Go on A val. 1536
scores higher on B val and DTLD test than 1280 at almost twice the latency; R is the highest resolution that runs in
about 30 ms.

## Earlier experiments

The single-dataset comparison of the factorized head with joint classes on DTLD (Exp 6) and the decision protocols of
all the steps above are in the [research log](EXPERIMENT_LOG.md) (Exp 6 to Exp 13); the code of Exp 6 is that of git tag
`pre-cleanup`.
