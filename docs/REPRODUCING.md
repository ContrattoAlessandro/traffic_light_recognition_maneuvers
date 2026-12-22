# Reproducing the results

From the source datasets to every table and figure of the thesis and the paper. The numbers were produced with Python
3.12, PyTorch 2.14.1 (CUDA 13.0) and RF-DETR 1.11.2 on one RTX 5070 with 12 GB; two further runs of each main model were
trained on a Google Colab L4 ([`colab/`](../colab)). Commands are given from the root of the repository.

## 1. Environment

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt      # exact versions
pip install --no-deps -e .           # the package dtsu
python -m pytest tests
```

## 2. Data

The datasets are not redistributed. Download them from their sources and place them as below, or point the environment
variables `DATASETS` and `OPENLANE` elsewhere ([`dtsu/paths.py`](../dtsu/paths.py)).

```
datasets/
  DTLD/            DTLD v2.0: city folders with the Bayer TIFFs, v2.0/DTLD_{train,test}.json
  DTLD_jpg/        written by scripts/convert_dtld.py (needs the official dtld_parsing package)
  ATLAS_full/      ATLAS/ATLAS_classes.yaml, ATLAS/{train,test}/<camera>/{images,labels}
  BDD100K/         bdd100k_labels_release/..., bdd100k/bdd100k/images/100k/{train,val}
  LISA/            Annotations/, daySequence1/, ...            (evaluation only)
  S2TLD/           ds/{ann,img}                                (evaluation only)
  VZC_TLD/         labels/{train,test}_v1.json, img/           (evaluation only)
data/OpenLane-V2/  subset_A, subset_B: info/ and the front camera (scripts/extract_openlane_front.sh)
```

The fixed tune and held-out splits are in [`splits/`](../splits) and the hand labels in
[`annotations/`](../annotations); everything else is derived from the original label files. Generated labels and
training sets go under `data/`, checkpoints and cached detections under `runs/`.

## 3. Train and evaluate a model

`scripts/reproduce.py` runs any model of the registry ([`dtsu/experiments.py`](../dtsu/experiments.py)) from labels to
result file. A step is skipped when its output exists, and `--dry-run` only prints the commands.

```bash
python scripts/reproduce.py --list                 # every model, its recipe and its published run
python scripts/reproduce.py R                      # the main model
python scripts/reproduce.py R --seed 1             # the other seeds of the publication protocol
python scripts/reproduce.py M --seed 1             # the baseline
python scripts/reproduce.py F8F --steps train      # one row of the ablation ...
python scripts/reproduce.py --ablation F8F         # ... and its paired comparisons
```

New runs go to `runs/<name>` (`runs/<name>_seed<k>`) and their results to `results/reproduced/` (`results/seeds/`), so
nothing published is overwritten. Training times on the RTX 5070 are 15.2 h for R (five epochs, 9.1 GB of GPU memory),
4.6 h for F0 and about 2.4 h for M; the evaluation of R takes about 3 h, most of it inference on the test sets.

The commands behind R, for reference:

```bash
python scripts/build_labels.py                                 # maneuver labels, fit / tune splits
python scripts/export_training_set.py --out data/train_full    # COCO export with partial labels
python scripts/train.py --dataset-dir data/train_full --out-dir runs/R --resolution 1280 \
    --epochs 5 --batch-size 4 --grad-accum 4 --class-weights 0.5 --flip-swap --seed 0
python scripts/evaluate.py --run runs/R --out results/reproduced/R.json    # selection, then every metric
```

`scripts/export_training_set.py --sources ...` exports any subset of the four sources: F7 is trained without BDD100K,
F0 also without ATLAS.

**The baseline M.** `scripts/export_moves_set.py` writes its joint classes, `scripts/train.py --moves` trains it and
`scripts/evaluate_moves.py` selects and evaluates it; with `--reference` it also pairs it frame by frame with a
factorized run. The published M and its seeds were trained with `tools/train_rfdetr.py` of tag `pre-cleanup`, as the
publication protocol had fixed. The current code writes the same training set (checked file by file) and builds the same
training: model constructor, `model.train` arguments, train pipeline and callbacks (research log, 2026-11-22,
2026-12-14 and 2026-12-22). `--moves` has not itself trained a published run.

**Seeds do not make a run repeatable.** The batch order and the initial attribute heads are outside the seeded part of
RF-DETR's training, so a retrained model lands within the spread of the published runs, not on their numbers.

## 4. The comparisons

R against M over three runs of each. Every run first goes through `evaluate.py` or `evaluate_moves.py`, which select it
on the tune splits; the scripts below read those result files and the cached detections of the runs. Their defaults are
the six published runs.

```bash
python scripts/compare_runs.py --out results/seeds/R_vs_M.json                  # in domain, with the claims
python scripts/compare_runs_ood.py --out results/seeds/R_vs_M_ood.json          # detection out of domain
python scripts/four_maneuver_rows.py --out results/seeds/four_maneuvers.json    # the rows next to Zou et al.
python scripts/per_direction.py                                                 # maneuver by maneuver
python scripts/false_go_causes.py                                               # what breaks in a False-Go
```

Analyses without training, each documented in the header of its script and in the research log:

```bash
python scripts/pictogram_oracle.py        # how far perfect pictograms would go under the US rule
python scripts/junction_oracle.py         # R with its junction flag replaced by the label
python scripts/make_junction_pool.py --out runs/junction_audit    # the blind pool of the label audit ...
python scripts/score_junction_audit.py    # ... and its score
python scripts/evaluate_crop.py           # the second pass on a zoomed window (also with --merge add)
python scripts/errors_by_distance.py      # maneuver errors by size of the deciding light
```

## 5. Tables and figures

They are built from `results/` alone, without data or GPU, except the example frames.

```bash
python scripts/make_tables.py [--seeds | --recipe | --resolution]    # the tables of docs/RESULTS.md
python scripts/make_latex_tables.py --out Thesis/tables              # thesis (paper: --paper --out Paper/tables)
python scripts/make_figures.py --out Thesis/figures                  # thesis (paper: --paper --out Paper/figures)
python scripts/make_examples.py --without-dtld --out docs/examples   # R and M side by side on random frames
```

The example frames of the thesis and the paper have larger text, for print: `--text-scale 2.3`, with `--columns 2` for
two examples per row and `--false-go results/false_go_causes.json` for the errors of R by cause.

## 6. The code behind the research log

The [research log](EXPERIMENT_LOG.md) names the scripts of its time. Those of the experiments before 2026-11-20 are at
git tag `pre-cleanup`, the joint-class models of the first weeks at tag `baseline-joint-classes`; the current code was
checked against their results when it replaced them (log entries of 2026-11-20 and 2026-12-22).
