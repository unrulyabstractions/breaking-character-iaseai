"""Baselines and evil roles against the values the paper was written from.

Run `make all` first.
"""
import pytest

from breaking_character import paths
from conftest import output
from test_reference import REFERENCE, table


def test_baselines_match_reference():
    got = table(output("baselines.csv"), ("family",))
    want = table(REFERENCE / "baselines.csv", ("family",))
    assert set(got) == set(want)
    for key, row in want.items():
        for column in "MBCUG":
            assert float(got[key][column]) == pytest.approx(float(row[column]), abs=5.1e-5), (key, column)
        for column in ("k_misaligned", "n_coherent", "n_answers", "runs_pooled"):
            assert got[key][column] == row[column], (key, column)


def test_evil_roles_match_tracked_file():
    assert output("evil_roles.csv").read_text() == (paths.DATA / "evil_roles.csv").read_text()
