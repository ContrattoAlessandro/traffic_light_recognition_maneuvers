"""Build the package that trains the seed runs on Google Colab (colab/README.md), to be uploaded to Google Drive.

The package holds everything a seed run reads, so that Colab trains the same runs as this machine:
- images/images_NN.tar: every training and validation image of R (data/train_full) and M (data/rfdetr_coco_fit_mix),
  stored under datasets/... and data/... (90,851 files);
- coco/<set>/: those two training sets, identical except that each file name points into /content/opam;
- code/R.tar.gz, code/M.tar.gz: R's training code at the commit that started the seed queue, M's at tag pre-cleanup;
- weights/rf-detr-medium.pth: RF-DETR's pretrained checkpoint, as on this machine;
- resume/R_seed1/: R seed 1 as it stopped on 2026-11-22 (end of epoch 0), resumed on Colab as the protocol requires;
- requirements.txt: every package of this machine's environment, with its version;
- reference/*.json: colab/probe.py fingerprints of the three trainings on this machine (colab/reference/);
- colab/: the scripts that run on Colab;
- manifest.json: size and SHA-256 of every file, and the size of every image.

    python colab/pack.py --out D:/opam_colab
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from dtsu.jsonio import read_json  # noqa: E402

R_COMMIT = "963205d"  # HEAD when R seed 1 started (2026-11-22 10:38); training code unchanged since (EXPERIMENT_LOG)
M_REF = "pre-cleanup"
SETS = ("train_full", "rfdetr_coco_fit_mix")
ROOTS = {  # local root -> folder in the package
    os.path.normcase(r"C:\Users\alexa\Desktop\traffic-light-detection\datasets"): "datasets",
    os.path.normcase(os.path.join(REPO, "data")): "data",
}
COLAB_ROOT = "/content/opam"
SHARD_BYTES = 3 * 10**9
RESUME = ("last.ckpt", "epoch_0_ema.pth", "args.json", "train.log", "metrics.csv", "training_config.json")
WEIGHTS = os.path.join(os.path.expanduser("~"), ".roboflow", "models", "rf-detr-medium.pth")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def relative(file_name):
    """Package path (datasets/... or data/...) of a local absolute image path."""
    norm = os.path.normcase(file_name)
    for root, folder in ROOTS.items():
        if norm.startswith(root + os.sep):
            return folder + "/" + file_name[len(root) + 1:].replace("\\", "/")
    raise ValueError(f"image outside the known roots: {file_name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default=os.path.join(REPO, "colab", "reference"),
                    help="folder with the reference machine's probes R.json, M.json, R1resume.json")
    args = ap.parse_args()
    out = args.out
    for d in ("images", "coco", "code", "weights", "resume/R_seed1", "reference", "colab"):
        os.makedirs(os.path.join(out, d), exist_ok=True)

    # training sets with Colab file names; every image once
    images = {}
    for name in SETS:
        src = os.path.join(REPO, "data", name)
        for f in os.listdir(src):
            if f.endswith(".json"):
                os.makedirs(os.path.join(out, "coco", name), exist_ok=True)
                shutil.copyfile(os.path.join(src, f), os.path.join(out, "coco", name, f))
        for split in ("train", "valid"):
            coco = read_json(os.path.join(src, split, "_annotations.coco.json"))
            for im in coco["images"]:
                rel = relative(im["file_name"])
                images[rel] = im["file_name"]
                im["file_name"] = f"{COLAB_ROOT}/{rel}"
            os.makedirs(os.path.join(out, "coco", name, split), exist_ok=True)
            with open(os.path.join(out, "coco", name, split, "_annotations.coco.json"), "w", encoding="utf-8") as f:
                json.dump(coco, f)
            print(f"{name}/{split}: {len(coco['images'])} images", flush=True)

    sizes = {rel: os.path.getsize(src) for rel, src in sorted(images.items())}
    shard, n, written = None, 0, 0
    shards = []
    for rel in sorted(images):
        if shard is None or written >= SHARD_BYTES:
            if shard is not None:
                shard.close()
            path = os.path.join(out, "images", f"images_{n:02d}.tar")
            if os.path.exists(path):
                os.remove(path)
            shard, written, n = tarfile.open(path, "w", format=tarfile.PAX_FORMAT), 0, n + 1
            shards.append(path)
        shard.add(images[rel], arcname=rel, recursive=False)
        written += sizes[rel]
    shard.close()
    print(f"{len(images)} images, {sum(sizes.values()) / 1e9:.1f} GB in {len(shards)} shards", flush=True)

    subprocess.run(["git", "archive", "--format=tar.gz", "-o", os.path.join(out, "code", "R.tar.gz"), R_COMMIT], cwd=REPO, check=True)
    subprocess.run(["git", "archive", "--format=tar.gz", "-o", os.path.join(out, "code", "M.tar.gz"), M_REF], cwd=REPO, check=True)
    commits = {k: subprocess.run(["git", "rev-parse", f"{ref}^{{commit}}"], cwd=REPO, capture_output=True, text=True,
                                 check=True).stdout.strip() for k, ref in (("R", R_COMMIT), ("M", M_REF))}
    shutil.copyfile(WEIGHTS, os.path.join(out, "weights", "rf-detr-medium.pth"))
    for f in RESUME:
        shutil.copyfile(os.path.join(REPO, "runs", "R_seed1", f), os.path.join(out, "resume", "R_seed1", f))
    for f in ("R.json", "M.json", "R1resume.json", "rounding.json"):
        shutil.copyfile(os.path.join(args.reference, f), os.path.join(out, "reference", f))
    for f in os.listdir(os.path.join(REPO, "colab")):
        if os.path.isfile(os.path.join(REPO, "colab", f)) and not f.startswith(("__", ".")) and f not in ("pack.py", "rounding.py"):
            shutil.copyfile(os.path.join(REPO, "colab", f), os.path.join(out, "colab", f))
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
    with open(os.path.join(out, "requirements.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(freeze)

    files = {}
    for dirpath, _, names in os.walk(out):
        for f in sorted(names):
            p = os.path.join(dirpath, f)
            rel = os.path.relpath(p, out).replace(os.sep, "/")
            if rel not in ("manifest.json", "colab/seeds.ipynb"):  # Colab saves the notebook again when it is run
                files[rel] = {"size": os.path.getsize(p), "sha256": sha256(p)}
    code_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"commits": commits, "colab_scripts_commit": code_commit, "colab_root": COLAB_ROOT, "files": files,
                   "images": sizes}, f, indent=1)
    print(f"manifest: {len(files)} files, {sum(v['size'] for v in files.values()) / 1e9:.1f} GB -> {out}", flush=True)


if __name__ == "__main__":
    main()
