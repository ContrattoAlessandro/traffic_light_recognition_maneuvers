#!/usr/bin/env bash
# Fingerprints the three trainings on this runtime (colab/probe.py) and compares them with the reference machine's
# (colab/compare.py): R from scratch, M from scratch, R seed 1 resumed from its checkpoint. Training starts only after
# all three PASS (colab/run_seeds.sh checks the marker). Run once per Colab session: the GPU can change between sessions.
set -uo pipefail
PKG=${PKG:-/content/drive/MyDrive/opam_colab}
ROOT=/content/opam
PY="/content/venv/bin/python -W ignore -u"
export DATASETS=$ROOT/datasets PYTHONUTF8=1 HF_HUB_OFFLINE=1
unset MPLBACKEND  # set by the Colab kernel to a notebook backend that is not in the reference environment
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
stamp=$(date +%F_%H%M)
mkdir -p $PKG/probes
rm -f $ROOT/.check_passed
cd $ROOT

R_ARGS="--variant RFDETRMedium --resolution 1280 --epochs 5 --batch-size 4 --grad-accum 4 --lr 1e-4 --lr-encoder 1.5e-4 --workers 6 --seed 1 --class-weights 0.5 --flip-swap"
M_ARGS="--variant RFDETRMedium --resolution 1024 --epochs 4 --batch-size 4 --grad-accum 4 --lr 1e-4 --lr-encoder 1.5e-4 --workers 6 --seed 1"
ok=1
probe() {  # name script args...
  name=$1; script=$2; shift 2
  out=$PKG/probes/${name}_${gpu}_${stamp}.json
  rm -rf /tmp/probe_$name
  $PY $PKG/colab/probe.py --script $script --out $out -- "$@" --out-dir /tmp/probe_$name > /tmp/probe_$name.log 2>&1 \
    || { tail -20 /tmp/probe_$name.log; ok=0; return; }
  $PY $PKG/colab/compare.py $PKG/reference/$name.json $out || ok=0
}
probe R $ROOT/code_R/scripts/train.py --dataset-dir $ROOT/coco/train_full $R_ARGS
probe M $ROOT/code_M/tools/train_rfdetr.py --dataset-dir $ROOT/coco/rfdetr_coco_fit_mix $M_ARGS
probe R1resume $ROOT/code_R/scripts/train.py --dataset-dir $ROOT/coco/train_full $R_ARGS --resume $PKG/resume/R_seed1/last.ckpt
if [ $ok = 1 ]; then
  echo "$gpu $stamp" > $ROOT/.check_passed
  echo "ALL PASS: this runtime trains the same runs as the reference machine"
else
  echo "CHECK FAILED: do not train on this runtime"; exit 1
fi
