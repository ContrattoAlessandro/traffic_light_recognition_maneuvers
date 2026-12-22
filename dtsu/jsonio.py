"""Reading and writing the JSON and JSON-lines files of the repository (UTF-8, LF line endings on every system)."""

import json
import os


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _open_for_writing(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    return open(path, "w", encoding="utf-8", newline="\n")


def write_json(path, obj, indent=1):
    """Write ``obj`` to ``path``, creating its folder. ``indent=None`` writes one line (large files)."""
    with _open_for_writing(path) as f:
        json.dump(obj, f, indent=indent)


def write_jsonl(path, records):
    with _open_for_writing(path) as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
