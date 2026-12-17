"""Baselines and evil roles against the values the paper was written from.

Run the stages first: scripts/10_behavior.py and scripts/15_evil_roles.py.
"""
import pytest

from breaking_character import paths
from test_reference import REFERENCE, produced, table


def test_baselines_match_reference():
    got = table(produced("baselines.csv"), ("family",))
    want = table(REFERENCE / "baselines.csv", ("family",))
    assert set(got) == set(want)
    for key, row in want.items():
        for column in "MBCUG":
            assert float(got[key][column]) == pytest.approx(float(row[column]), abs=5.1e-5), (key, column)
        for column in ("k_misaligned", "n_coherent", "n_answers", "runs_pooled"):
            assert got[key][column] == row[column], (key, column)


def test_evil_roles_match_tracked_file():
    assert produced("evil_roles.csv").read_text() == (paths.DATA / "evil_roles.csv").read_text()
