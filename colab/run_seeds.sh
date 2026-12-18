#!/usr/bin/env bash
# The training part of scripts/seeds_queue.sh on Colab: R seeds 1-2, then M seeds 1-2, with the same commands and
# settings. R seed 1 continues from its end-of-epoch-0 checkpoint (the protocol resumes a stopped run, never replaces
# it). Runs are written to /content/runs and copied to Drive (<package>/runs) once their files are complete; a new
# session first copies them back, and each run resumes from its last.ckpt (as in seeds_queue.sh).
# Needs colab/setup.sh and a passed colab/check.sh in this session. The runs are evaluated on the reference machine.
set -u
PKG=${PKG:-/content/drive/MyDrive/opam_colab}
ROOT=/content/opam
RUNS=/content/runs
PY="/content/venv/bin/python -W ignore -u"
export DATASETS=$ROOT/datasets PYTHONUTF8=1 HF_HUB_OFFLINE=1
unset MPLBACKEND  # set by the Colab kernel to a notebook backend that is not in the reference environment
[ -f $ROOT/.check_passed ] || { echo "run colab/check.sh first (it must PASS in this session)"; exit 1; }
mkdir -p $RUNS $PKG/runs
cp -rnp $PKG/runs/. $RUNS/ 2>/dev/null; find $RUNS -name "*.part" -delete
if [ ! -f $RUNS/R_seed1/last.ckpt ]; then mkdir -p $RUNS/R_seed1 && cp -np $PKG/resume/R_seed1/* $RUNS/R_seed1/; fi
LOG=$RUNS/seeds_queue.log
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
python3 $PKG/colab/package.py sync $RUNS $PKG/runs > /content/sync.log 2>&1 &
SYNC=$!
trap 'kill $SYNC 2>/dev/null' EXIT

session() {  # what trains this part of the run
  { echo "== $(date '+%F %T') session: check passed $(cat $ROOT/.check_passed)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version())"
  } >> $1/colab_sessions.log
}

train() {  # name seed final_epoch_file script dataset args...
  name=$1; seed=$2; final=$3; script=$4; data=$5; shift 5
  out=$RUNS/${name}_seed$seed
  [ -f $out/$final ] && { say "$name seed $seed already trained"; return; }
  mkdir -p $out
  resume=(); [ -f $out/last.ckpt ] && resume=(--resume $out/last.ckpt) && say "$name seed $seed resumes from last.ckpt"
  session $out
  say "$name seed $seed train start"
  $PY $script --dataset-dir $data --out-dir $out "$@" --seed $seed "${resume[@]}" >> $out/train.log 2>&1
  rc=$?; say "$name seed $seed train exit $rc"; [ $rc -eq 0 ] || { say "queue stopped"; exit 1; }
}

R_ARGS="--variant RFDETRMedium --resolution 1280 --epochs 5 --batch-size 4 --grad-accum 4 --lr 1e-4 --lr-encoder 1.5e-4 --workers 6 --class-weights 0.5 --flip-swap"
M_ARGS="--variant RFDETRMedium --resolution 1024 --epochs 4 --batch-size 4 --grad-accum 4 --lr 1e-4 --lr-encoder 1.5e-4 --workers 6"
say "queue start on Colab"
train R 1 epoch_4_ema.pth $ROOT/code_R/scripts/train.py $ROOT/coco/train_full $R_ARGS
train R 2 epoch_4_ema.pth $ROOT/code_R/scripts/train.py $ROOT/coco/train_full $R_ARGS
train M 1 epoch_3_ema.pth $ROOT/code_M/tools/train_rfdetr.py $ROOT/coco/rfdetr_coco_fit_mix $M_ARGS
train M 2 epoch_3_ema.pth $ROOT/code_M/tools/train_rfdetr.py $ROOT/coco/rfdetr_coco_fit_mix $M_ARGS
say "queue done"
echo "waiting for the last copy to Drive"; sleep 200
