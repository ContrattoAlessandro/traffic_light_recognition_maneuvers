"""The result files and selections the evaluation scripts take from the command line."""

import argparse
import os

import pytest

from dtsu import cli
from dtsu.jsonio import write_json
from dtsu.paths import REPO


def parse(add_options, *argv):
    ap = argparse.ArgumentParser()
    add_options(ap)
    return ap.parse_args(argv)


@pytest.fixture
def result(tmp_path):
    path = str(tmp_path / "r.json")
    write_json(
        path, {"run": "runs/x", "cache": "caches/x", "selection": {"epoch": 2, "threshold": 0.35, "tune": {"A": 0.9}}}
    )
    return path


def test_the_published_runs_are_the_default(monkeypatch):
    monkeypatch.chdir(REPO)
    runs = cli.compared_runs(parse(cli.comparison_options))
    assert [r["run"] for r in runs["R"]] == ["runs/exp10_R", "runs/R_seed1", "runs/R_seed2"]
    assert [r["run"] for r in runs["M"]] == ["runs/rfdetr_m_mix", "runs/M_seed1", "runs/M_seed2"]
    assert all(os.path.exists(r["result"]) and r["cache"] for model in runs.values() for r in model)


def test_a_comparison_needs_every_run(result):
    few = ["--r", result, "--m", result]
    with pytest.raises(SystemExit):
        cli.compared_runs(parse(cli.comparison_options, *few))
    runs = cli.compared_runs(parse(cli.comparison_options, *few, "--min-runs", "1", "--m-cache", "elsewhere"))
    assert runs["R"] == [
        {"result": result, "run": "runs/x", "cache": "caches/x", "selection": {"epoch": 2, "threshold": 0.35}}
    ]
    assert runs["M"][0]["cache"] == "elsewhere"


def test_given_selection(result):
    def selection(*argv):
        return cli.given_selection(parse(cli.evaluation_options, "--run", "x", "--out", "y", *argv))

    assert selection() is None  # chosen on the tune splits
    assert selection("--epoch", "2", "--threshold", "0.35") == {"epoch": 2, "threshold": 0.35}
    assert selection("--selection", result)["from"] == result
    with pytest.raises(SystemExit):
        selection("--epoch", "2")
