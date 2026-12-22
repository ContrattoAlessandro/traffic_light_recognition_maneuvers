# Maneuver-level traffic signal understanding

[![tests](https://github.com/ContrattoAlessandro/traffic_light_recognition_maneuvers/actions/workflows/tests.yml/badge.svg)](https://github.com/ContrattoAlessandro/traffic_light_recognition_maneuvers/actions/workflows/tests.yml)
[![code license: MIT](https://img.shields.io/badge/code%20license-MIT-blue.svg)](LICENSE)
[![python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](requirements.txt)

An automated vehicle approaching a signalized junction does not need the color of every traffic light in view: it
needs to know whether **its own maneuver** (straight, left, right) may proceed. This repository predicts, from one
front-camera image, the signal color and a stop / go decision for each ego maneuver, the task introduced by Zou et
al., *One Perception, All Maneuvers* ([arXiv 2609.32316](https://arxiv.org/abs/2609.32316)).

Instead of mapping the image directly to maneuvers, a detector reads **three attributes of every traffic light**, and
**explicit traffic rules** turn them into per-maneuver signals:

```mermaid
flowchart LR
    I[front-camera image] --> D["RF-DETR detector<br/>one 'light' class"]
    D --> P["pictogram<br/>circle / arrows / other"]
    D --> C["color<br/>red / yellow / green"]
    D --> J["junction<br/>does the light govern<br/>the junction ahead?"]
    P & C & J --> R["traffic rules<br/>(US or German convention)"]
    R --> M["straight / left / right:<br/>color + stop or go"]
```

- **Perception is general, rules are local.** The attributes mean the same thing in every country; the rules are
  a few lines of code ([`dtsu/rules.py`](dtsu/rules.py)). Moving to another traffic code changes the rules, not the
  model.
- **Datasets that each label only part of the target can be combined.** The three attribute heads are trained
  separately ("factorized"), and the loss of an attribute is switched off where a dataset does not label it. Only
  DTLD labels all three; the other datasets are added for what they bring.

![R and the baseline M on frames of datasets neither was trained on](docs/examples/examples_out_distribution.jpg)

*Randomly drawn frames of datasets neither model was trained on: this model (R) on the left, the baseline (M) on the
right. Thick boxes are the lights a model bases its decision on. More examples, and their sources:
[`docs/examples`](docs/examples).*

## Models

**R**, the main model, is RF-DETR Medium (34 M parameters, DINOv2-S backbone) with the factorized head of
[`dtsu/factorized.py`](dtsu/factorized.py): one light-vs-background logit and three linear heads on the same decoder
queries. It is trained at 1280 × 1280 px on 85,991 images of four datasets with partial labels, and takes 29.5 ms per
image on an RTX 5070 (network only, bf16, batch 1).

| Training source | Images | Pictogram | Junction | Color | Why it is in the mix |
|---|---|---|---|---|---|
| DTLD v2.0 (Germany) | 25,635 | ✓ | ✓ | ✓ | the only source with all three attributes |
| ATLAS (Germany) | 26,528 | ✓ | – | ✓ | more arrows, three cameras (wide / medium / tele) |
| OpenLane-V2 A + B (US, Singapore) | 14,977 | – | ✓ | ✓ | US signal heads, junction relevance from the HD-map topology |
| BDD100K (US) | 18,851 | – | – | ✓ | night scenes (71% of these frames) and horizontal lights |

**M**, the baseline, is the same detector trained directly on joint `<maneuvers>|<color>` classes. It can only use the
two datasets with maneuver labels. The recipe of both models, and what each part of R's recipe contributes, is in
[`docs/RESULTS.md`](docs/RESULTS.md).

## Results

R and M were trained three times each, and what the comparison may claim was fixed before those runs
([research log](docs/EXPERIMENT_LOG.md), 2026-11-22):

| Claim of the protocol | Outcome |
|---|---|
| R detects lights better out of domain | **supported**: mean center AP +0.143 [+0.118, +0.161] |
| R is non-inferior to M in domain (margin 0.01 TSS on every primary cell) | **not supported**: the lower bound on B val is -0.015 |
| R is better in domain | on no primary cell |
| R has lower False-Go | on A val only: -0.036 [-0.069, -0.009] |

Mean ± standard deviation over the three runs. Differences are paired on the same frames, with cluster-bootstrap 95%
confidence intervals (bold: the interval excludes 0). TSS is the mean of color accuracy, stop / go accuracy and exact
match over the maneuvers; False-Go is the share of the maneuvers that must stop for which the model says go.

| In domain, camera only | Frames | TSS R | TSS M | ΔTSS | False-Go R | False-Go M | ΔFalse-Go |
|---|---|---|---|---|---|---|---|
| OpenLane-V2 A val | 2,220 | 0.925 ± 0.001 | 0.918 ± 0.002 | +0.007 [-0.002, +0.018] | 0.102 ± 0.011 | 0.138 ± 0.005 | **-0.036 [-0.069, -0.009]** |
| OpenLane-V2 B val | 1,565 | 0.915 ± 0.002 | 0.918 ± 0.003 | -0.003 [-0.015, +0.008] | 0.091 ± 0.016 | 0.107 ± 0.003 | -0.015 [-0.036, +0.004] |
| DTLD test | 11,126 | 0.954 ± 0.002 | 0.955 ± 0.003 | -0.001 [-0.005, +0.004] | 0.030 ± 0.002 | 0.034 ± 0.003 | -0.005 [-0.011, +0.001] |

| Out of domain, detection | Lights | AP R | AP M | ΔAP |
|---|---|---|---|---|
| LISA test, day | 18,020 | 0.848 ± 0.011 | 0.741 ± 0.002 | **+0.107 [+0.069, +0.145]** |
| LISA test, night | 39,629 | 0.769 ± 0.014 | 0.507 ± 0.016 | **+0.262 [+0.225, +0.299]** |
| S2TLD 720p | 11,191 | 0.900 ± 0.013 | 0.790 ± 0.005 | **+0.110 [+0.100, +0.120]** |
| S2TLD 1080p | 2,126 | 0.659 ± 0.025 | 0.483 ± 0.011 | **+0.175 [+0.060, +0.245]** |
| VZC-TLD | 9,812 | 0.871 ± 0.001 | 0.808 ± 0.014 | **+0.063 [+0.056, +0.070]** |
| **Mean** | | 0.809 ± 0.004 | 0.666 ± 0.005 | **+0.143 [+0.118, +0.161]** |

In the ablation (one run per model) about half of this gain is already there with the factorized head on M's two
datasets, and about half comes with ATLAS and BDD100K, which carry no maneuver label. In closed loop in the AWSIM
simulator, R is **not** a substitute for Autoware's map-guided recognition: it ran 27 of 110 red encounters, against 0
of 95 (thesis, chapter 6).

Every table, the ablation and the resolution study are in [`docs/RESULTS.md`](docs/RESULTS.md), the evaluation files
behind them in [`results/`](results).

## Installation

Python 3.12; training and inference ran on one GPU with 12 GB (CUDA 13.0).

```bash
git clone https://github.com/ContrattoAlessandro/traffic_light_recognition_maneuvers.git
cd traffic_light_recognition_maneuvers
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt      # the exact versions behind every reported result
pip install --no-deps -e .           # the package dtsu, which the scripts import
python -m pytest tests               # needs no data and no GPU
```

## Usage

The trained weights are not released yet, so a model has to be trained first. The layout of the datasets and every
command are in [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

```bash
python scripts/reproduce.py --list     # every model of the paper, its recipe and its published run
python scripts/reproduce.py R          # labels, training set, training, selection and evaluation of R

# draw a trained model's predictions on a video
python scripts/run_video.py clip.mp4 --run runs/R --epoch 2 --threshold 0.35 --out clip_R.mp4

# export R to ONNX, with its I/O contract and a reference pipeline without PyTorch (deploy/README.md)
python scripts/export_onnx.py --out runs/onnx_R
```

## Repository

| Path | Contents |
|---|---|
| [`dtsu/`](dtsu) | the package; [its modules](#the-package-dtsu) are listed below |
| [`scripts/`](scripts) | command-line tools: data preparation, training, evaluation, comparisons, analyses, tables, figures, video, ONNX export |
| [`tests/`](tests) | unit tests of the rules, labels, loss, decoders, metrics and bootstraps |
| [`splits/`](splits) | the fixed tune / held-out splits (OpenLane-V2 segments, DTLD and ATLAS sessions), and the DTLD frames the route review rejects |
| [`annotations/`](annotations) | hand labels: the pictogram of 1,172 OpenLane-V2 val lights, the junction flag of 300 audited lights, the routes of DTLD |
| [`results/`](results) | every evaluation file behind the thesis and the paper |
| [`docs/`](docs) | [results](docs/RESULTS.md), [reproduction guide](docs/REPRODUCING.md), [examples](docs/examples), and the dated [research log](docs/EXPERIMENT_LOG.md), including the experiments that did not work |
| [`deploy/`](deploy) | the ONNX hand-off package: model description, integration notes, reference pipeline in numpy and onnxruntime |
| [`colab/`](colab) | how the additional runs were trained on Google Colab, and the check that both machines train the same model |

### The package `dtsu`

| Module | Contents |
|---|---|
| `rules` | attribute vocabulary, the junction rule (German convention) and the US rule, the DTLD ground truth |
| `factorized`, `model`, `predictor` | the factorized head, its partial-label loss, class weights and label-swapping flip; loading a run; a run on single images |
| `labels`, `labels_dtld`, `sources`, `coco` | maneuver labels from the OpenLane-V2 topology and from the DTLD routes; readers of every dataset; the training sets |
| `moves`, `moves_evaluation` | the baseline M: joint classes, decoder, evaluation; R against M over several runs |
| `evaluation`, `metrics`, `stats`, `topology`, `boxes` | selection, metrics, matching, cluster bootstraps, the lane-topology prior, box handling |
| `junction`, `crop` | the junction oracle and label audit; the second pass for small lights (dropped) |
| `experiments`, `results` | the registry of every model (recipe, published run, selection, ablation steps); access to `results/` |

## Limitations

- **Few training runs.** R and M have three runs each, which bound the variance between runs only coarsely. The
  ablation rows have one, so differences of about one TSS point are within what a second seed could change.
- **Camera only.** A benchmark label is "none" for a maneuver that no lane leads to, which the image does not always
  show. The headline numbers are camera only; the rows "+ lane-topology prior" of the results use the annotated lanes.
- **"Junction" is defined differently by each source:** DTLD's route lamps plus lamps of the same size, OpenLane-V2's
  lane links. A blind audit of 300 lights puts the precision of these labels at 0.81-0.95 depending on dataset and
  label; DTLD's size heuristic is the weakest part (0.69 of size-only junction lamps confirmed).
- **Small lamps.** Pictograms of lamps under 15 px tall are mostly read as circles at every resolution tried.
- **Left-hand traffic is not evaluated as such.** The Singapore frames of OpenLane-V2 subset B carry US-convention
  labels, the convention that reproduces the label distribution of Zou et al.
- **Rebuilt benchmark.** The labels of Zou et al. are not public. The rebuilt ones keep about 71% as many frames, so
  the numbers are not directly comparable with theirs.

## Licenses

The code is released under the [MIT license](LICENSE). The label files (`annotations/`, `splits/`), the example images
and any released weights derive from the source datasets and are for non-commercial research use under the terms of
those datasets: see [`DATA_LICENSES.md`](DATA_LICENSES.md). RF-DETR is Apache-2.0.

## Citation

See [`CITATION.cff`](CITATION.cff), or "Cite this repository" on GitHub. Please also cite Zou et al. for the task, and
the datasets used: OpenLane-V2, DTLD, ATLAS, BDD100K, LISA, S2TLD and VZC-TLD.
