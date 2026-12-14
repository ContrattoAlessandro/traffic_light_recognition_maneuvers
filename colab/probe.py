"""Fingerprint of a training run's inputs and arithmetic, to show that two machines train the same run.

A training run is not reproducible bit for bit, not even twice on one machine: RF-DETR shuffles the training set
with the global torch generator, whose state when the loader starts differs from launch to launch, and R's new heads
are initialised outside the seeded part. So two machines cannot be compared on their training batches. This probe
compares everything that decides a run instead, through the training script itself (``scripts/train.py`` of R's code,
or ``tools/train_rfdetr.py`` of tag ``pre-cleanup`` for M), stopped once training is set up:
- the software (Python, torch, CUDA, cuDNN, every package version, a hash of the rfdetr sources) and the GPU;
- ``args.json`` written by the script (settings, class counts, class weights);
- the model's parameter names and shapes, and a hash of the parameters per module (the pretrained ones are the same
  on every launch, the newly initialised heads are not);
- the training pipeline: 16 fixed training images, each drawn with fixed random seeds (decode, resize, photometric
  jitter, flip with label swap), hashed as the model receives them;
- the arithmetic: the loss of the model in eval mode on those 16 images, in batches of 4, with the starting parameters
  (with ``--resume``, the checkpoint's), in the training precision (bf16 autocast) and in float32.
``colab/compare.py`` then requires equal software, settings, structure, pretrained parameters and pipeline, and
losses that differ only by the GPU's floating-point arithmetic.

    python colab/probe.py --script <code>/scripts/train.py --out probe_R.json -- \
        --dataset-dir data/train_full --out-dir <tmp> ... --seed 1
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import runpy
import sys

import numpy as np
import torch

N_IMAGES, BATCH = 16, 4


class ProbeDone(Exception):
    pass


def _tensors(x, path=""):
    """(path, tensor) pairs of a nested structure: tuples, lists, dicts, NestedTensor-like objects."""
    if torch.is_tensor(x):
        yield path, x
    elif isinstance(x, dict):
        for k in sorted(x):
            yield from _tensors(x[k], f"{path}.{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _tensors(v, f"{path}[{i}]")
    elif hasattr(x, "tensors"):
        yield from _tensors(x.tensors, f"{path}.tensors")
        if getattr(x, "mask", None) is not None:
            yield from _tensors(x.mask, f"{path}.mask")


def tensor_hash(items):
    h = hashlib.sha256()
    for path, t in items:
        t = t.detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        h.update(f"{path}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def tree_hash(root):
    """Hash of every .py file below root (relative path and bytes, line endings normalised)."""
    h = hashlib.sha256()
    for dirpath, dirnames, files in os.walk(root):
        dirnames.sort()
        for f in sorted(files):
            if f.endswith(".py"):
                p = os.path.join(dirpath, f)
                h.update(os.path.relpath(p, root).replace(os.sep, "/").encode())
                h.update(open(p, "rb").read().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def environment():
    import rfdetr

    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "packages": {d.metadata["Name"].lower().replace("_", "-"): d.version for d in importlib.metadata.distributions()},
        "rfdetr_sources": tree_hash(os.path.dirname(rfdetr.__file__)),
    }


def parameters(model):
    """Names / shapes / dtypes hash, and a hash of the parameters (and buffers) per module (first two name parts)."""
    sd = model.state_dict()
    groups = {}
    for k in sorted(sd):
        groups.setdefault(".".join(k.split(".")[:2]), []).append((k, sd[k]))
    structure = hashlib.sha256("\n".join(f"{k}|{tuple(v.shape)}|{v.dtype}" for k, v in sorted(sd.items())).encode())
    return structure.hexdigest(), {g: tensor_hash(items) for g, items in groups.items()}


def pipeline_and_loss(trainer, pl_module):
    """Fixed training images through the training pipeline, and the eval-mode loss on them."""
    dm = trainer.datamodule
    ds = dm._dataset_train
    indices = [i * len(ds) // N_IMAGES for i in range(N_IMAGES)]
    items, hashes = [], []
    for k, i in enumerate(indices):
        torch.manual_seed(k), random.seed(k), np.random.seed(k)
        item = ds[i]
        items.append(item)
        hashes.append({"index": i, "hash": tensor_hash(list(_tensors(item)))})
    net, crit = pl_module.model, pl_module.criterion
    net.eval(), crit.eval()

    def loss(batch, context):
        samples, targets = batch
        with context:
            loss_dict = crit(net(samples), targets)
        out = {k: float(v) for k, v in loss_dict.items() if k in crit.weight_dict and torch.is_tensor(v)}
        out["total"] = sum(out[k] * float(crit.weight_dict[k]) for k in list(out))
        return out

    losses = []
    with torch.no_grad():
        for b in range(0, N_IMAGES, BATCH):
            batch = dm._collate_fn_train(items[b:b + BATCH])
            batch = dm.on_after_batch_transfer(dm.transfer_batch_to_device(batch, pl_module.device, 0), 0)
            # the training precision (bf16 autocast), and float32 as the scale of rounding differences
            losses.append({"train": loss(batch, trainer.precision_plugin.forward_context()),
                           "fp32": loss(batch, torch.autocast(pl_module.device.type, enabled=False))})
    return {"len": len(ds), "images": hashes}, losses


def main():
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--script", required=True, help="the training script to run")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv[:split])
    train_args = argv[split + 1:]

    from pytorch_lightning import Callback

    record = {"script": os.path.basename(args.script), "train_args": train_args, "environment": environment()}

    class Probe(Callback):
        def on_train_start(self, trainer, pl_module):
            record["start_epoch"], record["start_step"] = trainer.current_epoch, trainer.global_step
            record["structure"], record["parameters"] = parameters(pl_module.model)
            record["pipeline"], record["losses"] = pipeline_and_loss(trainer, pl_module)
            raise ProbeDone

    import rfdetr.training as training

    build_trainer = training.build_trainer

    def build_trainer_with_probe(*a, **kw):
        trainer = build_trainer(*a, **kw)
        trainer.callbacks.append(Probe())
        return trainer

    training.build_trainer = build_trainer_with_probe  # the training script wraps this one with its own callbacks
    sys.argv = [args.script, *train_args]
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(args.script))))
    try:
        runpy.run_path(args.script, run_name="__main__")
    except ProbeDone:
        pass
    if "losses" not in record:
        sys.exit("probe: training ended before it started")
    out_dir = train_args[train_args.index("--out-dir") + 1]
    record["args_json"] = json.load(open(os.path.join(out_dir, "args.json"), encoding="utf-8"))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    print(f"probe: {record['environment']['gpu']}, structure {record['structure'][:12]}, "
          f"losses {[round(x['train']['total'], 4) for x in record['losses']]} -> {args.out}", flush=True)
    os._exit(0)  # dataloader workers of the interrupted fit would otherwise keep the process alive


if __name__ == "__main__":
    main()
