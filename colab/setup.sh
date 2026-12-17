#!/usr/bin/env bash
# Prepares a fresh Colab runtime for the seed runs (colab/README.md): checks the package, builds the environment of the
# reference machine (Python 3.12.10 and every package at its version), unpacks code, weights and images.
# Safe to run again in the same session: finished steps are skipped.
set -euo pipefail
PKG=${PKG:-/content/drive/MyDrive/opam_colab}
ROOT=/content/opam
VENV=/content/venv
mkdir -p $ROOT

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python3 $PKG/colab/package.py files $PKG

if [ ! -x $VENV/bin/python ]; then
  pip install -q uv
  uv python install 3.12.10
  uv venv -q $VENV --python 3.12.10
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  cu=cu130
  if [ "$driver" -lt 580 ]; then cu=cu126; echo "driver $driver < 580 (needed by CUDA 13): torch 2.14.1 built for CUDA 12.6"; fi
  sed "s/+cu130/+$cu/" $PKG/requirements.txt > /tmp/requirements.txt
  uv pip install -q --python $VENV/bin/python -r /tmp/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/$cu --index-strategy unsafe-best-match
fi
$VENV/bin/python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name(0))"

for m in R M; do
  if [ ! -d $ROOT/code_$m ]; then
    want=$(python3 -c "import json; print(json.load(open('$PKG/manifest.json'))['commits']['$m'])")
    got=$(git get-tar-commit-id < <(zcat $PKG/code/$m.tar.gz))  # no pipe: git stops reading early, pipefail would exit 141
    [ "$got" = "$want" ] || { echo "code/$m.tar.gz is commit $got, not $want"; exit 1; }
    mkdir -p $ROOT/code_$m && tar -xzf $PKG/code/$m.tar.gz -C $ROOT/code_$m
    echo "code_$m: commit $got"
  fi
done
mkdir -p ~/.roboflow/models && cp -n $PKG/weights/rf-detr-medium.pth ~/.roboflow/models/
cp -rn $PKG/coco $ROOT/
python3 $PKG/colab/package.py extract $PKG
python3 $PKG/colab/package.py images $PKG
echo "setup done"
