"""Checks and unpacks the Colab package (colab/pack.py) on the Colab runtime. Standard library only.

Commands:
    python3 package.py files   <package>   # size and SHA-256 of every file but the image shards
    python3 package.py extract <package>   # unpack the image shards into the root, hashing each while it streams
    python3 package.py images  <package>   # every image in place with its size, every file name of the sets resolves
    python3 package.py sync <src> <dst>    # copy finished files of the runs to Drive, once a minute (background)
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def manifest(pkg):
    return read_json(os.path.join(pkg, "manifest.json"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def files(pkg):
    bad = []
    for rel, info in manifest(pkg)["files"].items():
        if rel.startswith("images/"):
            continue
        p = os.path.join(pkg, rel)
        if not os.path.exists(p) or os.path.getsize(p) != info["size"] or sha256(p) != info["sha256"]:
            bad.append(rel)
    if bad:
        sys.exit(f"package files missing or different: {bad}")
    print("package files: all present, sizes and SHA-256 as in the manifest")


def extract(pkg):
    m = manifest(pkg)
    root = m["colab_root"]
    os.makedirs(root, exist_ok=True)
    for rel, info in sorted(m["files"].items()):
        if not rel.startswith("images/"):
            continue
        done = os.path.join(root, f".{os.path.basename(rel)}.ok")
        if os.path.exists(done):
            continue
        t0, h = time.time(), hashlib.sha256()
        tar = subprocess.Popen(["tar", "-x", "-C", root], stdin=subprocess.PIPE)
        with open(os.path.join(pkg, rel), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
                tar.stdin.write(chunk)
        tar.stdin.close()
        if tar.wait() != 0:
            sys.exit(f"tar failed on {rel}")
        if h.hexdigest() != info["sha256"]:
            sys.exit(f"{rel}: SHA-256 differs from the manifest (upload incomplete or corrupted)")
        open(done, "w").close()
        print(f"{rel}: {info['size'] / 1e9:.2f} GB, SHA-256 ok, {time.time() - t0:.0f} s", flush=True)


def images(pkg):
    m = manifest(pkg)
    root = m["colab_root"]
    bad = [
        rel
        for rel, size in m["images"].items()
        if not os.path.exists(os.path.join(root, rel)) or os.path.getsize(os.path.join(root, rel)) != size
    ]
    if bad:
        sys.exit(f"{len(bad)} images missing or of another size, e.g. {bad[:3]}")
    known = {f"{root}/{rel}" for rel in m["images"]}
    for dirpath, _, names in os.walk(os.path.join(root, "coco")):
        for f in names:
            if f == "_annotations.coco.json":
                coco = read_json(os.path.join(dirpath, f))
                missing = [im["file_name"] for im in coco["images"] if im["file_name"] not in known]
                if missing:
                    sys.exit(f"{dirpath}: {len(missing)} file names outside the package, e.g. {missing[:3]}")
    print(f"images: {len(m['images'])} in place with their sizes; every file name of the training sets resolves")


def sync(src, dst, age=120):
    """Copies each file of src that changed and has not been written for `age` seconds (a checkpoint being saved is
    never copied half-written) to dst, through a temporary name."""
    while True:
        for dirpath, _, names in os.walk(src):
            for f in names:
                s = os.path.join(dirpath, f)
                d = os.path.join(dst, os.path.relpath(s, src))
                try:
                    st = os.stat(s)
                    if time.time() - st.st_mtime < age:
                        continue
                    if os.path.exists(d) and os.path.getsize(d) == st.st_size and os.path.getmtime(d) >= st.st_mtime:
                        continue
                    os.makedirs(os.path.dirname(d), exist_ok=True)
                    shutil.copy2(s, d + ".part")
                    os.replace(d + ".part", d)
                except OSError as e:
                    print(f"sync: {s}: {e}", flush=True)
        time.sleep(60)


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"files": files, "extract": extract, "images": images, "sync": sync}[cmd](*rest)
