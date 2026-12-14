#!/usr/bin/env bash
# Seed runs of the publication protocol (docs/EXPERIMENT_LOG.md, 2026-11-22): R seeds 1-2, then M seeds 1-2, then the
# evaluation of every new run. R seed 0 and the original M (unseeded) are the published runs.
#
#   DATASETS=/path/to/datasets bash scripts/seeds_queue.sh
#
# Each step is skipped when its output exists and training resumes from last.ckpt, so the queue can be restarted after
# a crash with the same command (the protocol: a crashed run is resumed with the same settings, never replaced).
# M's seeds are trained with tools/train_rfdetr.py of tag pre-cleanup, as the protocol fixed before any seed run:
#   git worktree add runs/pre_cleanup_code pre-cleanup
# (scripts/train.py --moves builds the same training; README, "Reproducing").
# Progress: runs/seeds_queue.log. The scores are read only once all six runs exist (scripts/compare_runs.py).
set -u
cd "$(dirname "$0")/.."
: "${DATASETS:?set DATASETS to the folder of the source datasets (README, Reproducing)}"
export DATASETS PYTHONUTF8=1 PYTHONIOENCODING=utf-8
PRE_CLEANUP=${PRE_CLEANUP:-runs/pre_cleanup_code}
if [ -x .venv/Scripts/python ]; then PY=.venv/Scripts/python; elif [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python; fi
PY="$PY -W ignore -u"
LOG=runs/seeds_queue.log
mkdir -p runs results/seeds
say() { echo "$(date '+%F %T') $*" >> $LOG; }

train_R() {  # seed; R's recipe (dtsu/experiments.py), as scripts/reproduce.py R --seed <seed> --steps train
  out=runs/R_seed$1
  [ -f $out/epoch_4_ema.pth ] && { say "R seed $1 already trained"; return; }
  mkdir -p $out
  resume=(); [ -f $out/last.ckpt ] && resume=(--resume $out/last.ckpt) && say "R seed $1 resumes from last.ckpt"
  say "R seed $1 train start, code $(git rev-parse --short HEAD)"
  $PY scripts/train.py --dataset-dir data/train_full --out-dir $out --variant RFDETRMedium --resolution 1280 \
    --epochs 5 --batch-size 4 --grad-accum 4 --lr 1e-4 --lr-encoder 1.5e-4 --workers 6 --seed $1 \
    --class-weights 0.5 --flip-swap "${resume[@]}" >> $out/train.log 2>&1
  rc=$?; say "R seed $1 train exit $rc"; [ $rc -eq 0 ] || { say "queue stopped"; exit 1; }
}

train_M() {  # seed; M's code and data as at tag pre-cleanup (tools/run_rfdetr_mix.sh)
  out=runs/M_seed$1
  [ -f $out/epoch_3_ema.pth ] && { say "M seed $1 already trained"; return; }
  [ -f $PRE_CLEANUP/tools/train_rfdetr.py ] || { say "no $PRE_CLEANUP (git worktree add $PRE_CLEANUP pre-cleanup)"; exit 1; }
  mkdir -p $out
  resume=(); [ -f $out/last.ckpt ] && resume=(--resume $out/last.ckpt) && say "M seed $1 resumes from last.ckpt"
  say "M seed $1 train start"
  $PY $PRE_CLEANUP/tools/train_rfdetr.py --dataset-dir data/rfdetr_coco_fit_mix --out-dir $out \
    --variant RFDETRMedium --resolution 1024 --epochs 4 --batch-size 4 --grad-accum 4 --lr 1e-4 --lr-encoder 1.5e-4 \
    --workers 6 --seed $1 "${resume[@]}" >> $out/train.log 2>&1
  rc=$?; say "M seed $1 train exit $rc"; [ $rc -eq 0 ] || { say "queue stopped"; exit 1; }
}

evaluate() {  # model seed script; selection on the tune splits, every metric, written to results/seeds/
  out=results/seeds/$1_seed$2.json
  [ -f $out ] && { say "$1 seed $2 already evaluated"; return; }
  say "$1 seed $2 eval start"
  $PY scripts/$3 --run runs/$1_seed$2 --out $out >> runs/$1_seed$2/eval.log 2>&1
  rc=$?; say "$1 seed $2 eval exit $rc"; [ $rc -eq 0 ] || { say "queue stopped"; exit 1; }
}

say "queue start"
train_R 1
train_R 2
train_M 1
train_M 2
evaluate R 1 evaluate.py
evaluate R 2 evaluate.py
evaluate M 1 evaluate_moves.py
evaluate M 2 evaluate_moves.py
say "queue done"
