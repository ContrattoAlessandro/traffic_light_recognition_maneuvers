"""The attribute code shared by R's and M's box detections, and the JSON helpers."""

import torch

from dtsu.jsonio import read_json, read_jsonl, write_jsonl
from dtsu.model import decode_code, encode_code
from dtsu.rules import LAMP_COLORS, PICTOGRAMS


def test_code_round_trip():
    p, j, c = torch.meshgrid(
        torch.arange(len(PICTOGRAMS)), torch.arange(2), torch.arange(len(LAMP_COLORS)), indexing="ij"
    )
    code = encode_code(p.flatten(), j.flatten(), c.flatten())
    assert len(set(code.tolist())) == len(code)  # one code per attribute triple
    dp, dc, dj = decode_code(code)
    assert torch.equal(dp, p.flatten()) and torch.equal(dc, c.flatten()) and torch.equal(dj, j.flatten())


def test_json_helpers(tmp_path):
    records = [{"a": 1, "b": [1, 2]}, {"a": "é"}]
    path = tmp_path / "sub" / "x.jsonl"
    write_jsonl(str(path), records)
    assert read_jsonl(str(path)) == records
    (tmp_path / "y.json").write_text('{"k": "ü"}', encoding="utf-8")
    assert read_json(str(tmp_path / "y.json")) == {"k": "ü"}
