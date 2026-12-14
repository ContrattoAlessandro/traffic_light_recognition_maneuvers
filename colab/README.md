# Seed runs on Google Colab

The publication protocol trains R seeds 1-2 and M seeds 1-2 (`scripts/seeds_queue.sh`, EXPERIMENT_LOG 2026-11-22).
This folder trains them on a Colab GPU instead of the reference machine (RTX 5070, Windows), so that they are the
same runs: same code, data, pretrained weights, packages and settings. Only the GPU differs, which also differs between
any two seeds' floating-point arithmetic. The runs are evaluated on the reference machine, like every other run.

## What a run reads, and how each part is kept the same

| Input | On Colab | Checked by |
|---|---|---|
| R's training code | `git archive` of 963205d, the commit that started R seed 1 (training code unchanged since) | commit id inside the archive |
| M's training code | `git archive` of tag `pre-cleanup` (`tools/train_rfdetr.py`), as the protocol fixed | commit id inside the archive |
| Images | the 90,851 training and validation images of `data/train_full` and `data/rfdetr_coco_fit_mix` | SHA-256 of each shard, size of each image |
| Training sets | the same COCO files, file names pointing into `/content/opam` | every file name resolves; probe |
| Pretrained RF-DETR Medium | the reference machine's `rf-detr-medium.pth` (no download) | SHA-256; probe |
| Packages | Python 3.12.10 and every package of the reference environment at its version | probe |
| Settings | the commands of `scripts/seeds_queue.sh` | `args.json` through the probe |
| R seed 1 | resumed from its end-of-epoch-0 `last.ckpt` of 2026-11-22 | SHA-256; probe |

## The probe (`probe.py`, `compare.py`)

A training run is not reproducible bit for bit, not even twice on one machine with the same seed. RF-DETR shuffles
the training set with the global torch generator, whose state when the loader starts changes from launch to launch,
and R's new attribute heads are initialised outside the seeded part. Measured on the reference machine (two launches
each): different batch order for R and M, and different attribute-head weights for R. Everything else is identical:
every other parameter, `args.json`, and the training pipeline on fixed images with fixed random draws. So the seed runs
were never going to repeat any earlier run. They are independent repetitions of the same recipe, wherever they train.

The probe therefore compares what decides a run, through the training script itself, stopped once training is set
up. It covers:

- the software, with every package version and a hash of the rfdetr sources;
- `args.json`, with settings, class counts and class weights;
- the model's structure, and every parameter group except a fresh R's attribute heads;
- 16 fixed training images through the training pipeline (decode, resize, photometric jitter, flip with label
  swap), compared bit for bit;
- the eval-mode losses on those images.

The losses must agree within the arithmetic of a different GPU. Per component the tolerance is 3 times the reference
machine's own bf16-versus-float32 difference (median 0.5-1.3 %), or 0.5 % if that is larger.

`check.sh` runs the probe for R from scratch, M from scratch and the resumed R seed 1. It compares each against the
reference fingerprints made on the reference machine (`reference/`). Training starts only after all three pass. The
check runs once per session, since a new session can get another GPU, and every session's GPU and software are
written to the run's `colab_sessions.log`.

## Steps

1. On the reference machine, build the package (about 37 GB):

   ```
   python colab/pack.py --out D:/opam_colab
   ```

   The reference fingerprints in `colab/reference/` were made on the reference machine with `colab/probe.py` and the
   commands of `colab/check.sh` (two launches each gave the same fingerprints).
2. Upload the folder `opam_colab` to the root of Google Drive ("My Drive").
3. Open `colab/seeds.ipynb` in Colab (A100, high RAM) and run its cells: setup, check, training. After a disconnect,
   run them all again. Training resumes from the last finished epoch.
4. Download `opam_colab/runs/R_seed1`, `R_seed2`, `M_seed1`, `M_seed2` into `runs/` of the reference machine. Then run
   `bash scripts/seeds_queue.sh`. Its training steps are skipped, since the final checkpoints exist, and it evaluates
   the four runs.

Cost: on an A100 (about 5.4 compute units per hour), expect about 100-130 units for the four runs, plus about one
unit per session for setup and check.
