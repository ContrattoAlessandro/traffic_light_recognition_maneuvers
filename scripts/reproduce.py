"""Reproduce any model of the paper, or any row of the ablation table, from the registry ``dtsu.experiments``.

  python scripts/reproduce.py --list                   # every model, its recipe and its published run
  python scripts/reproduce.py R                        # labels, training set, train seed 0, evaluate
  python scripts/reproduce.py R --seed 1               # another seed (publication protocol)
  python scripts/reproduce.py F8F --steps export train # only some steps
  python scripts/reproduce.py --ablation F8F           # the paired result files of the steps involving F8F
  python scripts/reproduce.py R --dry-run              # print the commands without running them

Steps of a model (``--steps``, default all, each skipped when its output exists):
- ``labels``: ``scripts/build_labels.py`` (once for every model);
- ``export``: the COCO training set with partial labels (``export_training_set.py``) or M's joint classes
  (``export_moves_set.py``);
- ``train``: ``scripts/train.py`` into ``runs/<name>`` (``runs/<name>_seed<k>`` for other seeds), resumed from
  ``last.ckpt`` when it exists. A new run is never written over a published one;
- ``evaluate``: selection on the tune splits and every metric, into ``results/reproduced/<name>.json``
  (``results/seeds/<name>_seed<k>.json`` for other seeds).

``--ablation NAME`` writes, for every step of the ablation table that involves NAME, the file pairing the two
models frame by frame (``results/ablation_recipe/``, ``results/ablation_resolution/``), using the published runs
and their published selections where they exist.
"""
import argparse
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from dtsu.experiments import EXPERIMENTS, STEPS, evaluate_command, export_command, step_command, train_command  # noqa: E402

STEP_NAMES = ("labels", "export", "train", "evaluate")


def run(cmd, dry):
    print("$ python " + " ".join(cmd), flush=True)
    if not dry:
        env = dict(os.environ, PYTHONUTF8="1")
        subprocess.run([sys.executable, *cmd], cwd=REPO, env=env, check=True)


def exists(path):
    return os.path.exists(os.path.join(REPO, path))


def reproduce(name, seed, steps, dry):
    exp = EXPERIMENTS[name]
    seed = exp.seeds[0] if seed is None else seed
    if "labels" in steps and not exists("data/labels"):
        run(["scripts/build_labels.py"], dry)
    if "export" in steps and not exists(os.path.join(exp.dataset_dir, "train", "_annotations.coco.json")):
        run(export_command(exp), dry)
    out = exp.new_run_dir(seed)
    if "train" in steps:
        if exists(os.path.join(out, f"epoch_{exp.epochs - 1}_ema.pth")):
            print(f"{out} is already trained")
        else:
            cmd = train_command(exp, seed)
            if exists(os.path.join(out, "last.ckpt")):
                cmd += ["--resume", os.path.join(out, "last.ckpt")]
            run(cmd, dry)
    if "evaluate" in steps:
        run(evaluate_command(name, seed), dry)


def ablation(name, force, dry):
    steps = [s for s in STEPS if name in (s.new, s.old)]
    if not steps:
        sys.exit(f"{name} is in no ablation step")
    for s in steps:
        if exists("results/" + s.file) and not force:
            print(f"results/{s.file} exists (--force to rewrite it)")
            continue
        missing = [n for n in (s.new, s.old) if not exists(EXPERIMENTS[n].run_dir())]
        if missing and not dry:
            print(f"results/{s.file}: {', '.join(missing)} not trained yet (python scripts/reproduce.py {missing[0]})")
            continue
        run(step_command(s), dry)


def listing():
    print(f"{'model':<5} {'head':<10} {'sources':<28} {'res':>5} {'ep':>3} {'batch':>6} {'weights':>8} {'flip':>5}  seeds      published run")
    for e in EXPERIMENTS.values():
        print(f"{e.name:<5} {e.head:<10} {'+'.join(e.sources):<28} {e.resolution:>5} {e.epochs:>3} "
              f"{f'{e.batch_size}x{e.grad_accum}':>6} {str(e.class_weights):>8} {str(e.flip_swap):>5}  "
              f"{','.join(str(s) for s in e.seeds):<10} {e.run or '(not trained yet)'}")
    print("\nAblation steps (new - old, result file under results/):")
    for s in STEPS:
        print(f"  {s.new:>4} - {s.old:<4} changes {', '.join(s.changes):<28} {s.file}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", nargs="?", choices=list(EXPERIMENTS))
    ap.add_argument("--seed", type=int, help="default: the model's first seed")
    ap.add_argument("--steps", nargs="+", choices=STEP_NAMES, default=list(STEP_NAMES))
    ap.add_argument("--ablation", metavar="MODEL", choices=list(EXPERIMENTS),
                    help="write the paired result files of the ablation steps involving MODEL")
    ap.add_argument("--force", action="store_true", help="with --ablation: rewrite existing result files")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.list:
        listing()
    elif args.ablation:
        ablation(args.ablation, args.force, args.dry_run)
    elif args.model:
        reproduce(args.model, args.seed, args.steps, args.dry_run)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
