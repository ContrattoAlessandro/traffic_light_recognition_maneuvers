"""The documentation is in step with the code: the tables of docs/RESULTS.md and README.md, and every relative link."""

import os
import re
import sys

import make_tables
import pytest

from dtsu.paths import REPO

PAGES = [
    "README.md",
    "DATA_LICENSES.md",
    "annotations/route_labels_20261023/README.md",
    "colab/README.md",
    "deploy/README.md",
    "docs/REPRODUCING.md",
    "docs/RESULTS.md",
    "docs/examples/README.md",
    "results/README.md",
]


def read(page):
    with open(os.path.join(REPO, page), encoding="utf-8") as f:
        return f.read()


def printed(capsys, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["make_tables.py", *args])
    monkeypatch.setattr(sys.stdout, "reconfigure", lambda **_: None, raising=False)
    make_tables.main()
    return capsys.readouterr().out


@pytest.mark.parametrize("args", [(), ("--seeds",), ("--recipe",), ("--resolution",)])
def test_results_page_holds_the_current_tables(args, capsys, monkeypatch):
    page = read("docs/RESULTS.md")
    for block in printed(capsys, monkeypatch, *args).strip().split("\n\n"):
        assert block in page, block[:200]


def test_readme_quotes_the_seed_tables(capsys, monkeypatch):
    """The README shortens the names of the first column; the numbers of every row must be those of the results."""

    def numbers(text):
        rows = [line.split("|", 2)[2] for line in text.splitlines() if line.count("|") > 3]
        return {row for row in rows if "±" in row}

    quoted = numbers(read("README.md"))
    assert len(quoted) == 9
    assert quoted <= numbers(printed(capsys, monkeypatch, "--seeds"))


@pytest.mark.parametrize("page", PAGES)
def test_relative_links_resolve(page):
    folder = os.path.dirname(os.path.join(REPO, page))
    for target in re.findall(r"\]\(([^)\s]+)\)", read(page)):
        if not re.match(r"https?:|#|mailto:", target):
            assert os.path.exists(os.path.join(folder, target.split("#")[0])), target
