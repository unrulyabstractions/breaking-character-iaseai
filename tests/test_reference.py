"""The pipeline's outputs against the values the paper was written from (data/reference/).

Run the stages first: scripts/10_behavior.py and scripts/20_geometry.py.
"""
import csv

import pytest

from breaking_character import geometry, paths, registry

REFERENCE = paths.DATA / "reference"


def table(path, key):
    with open(path, newline="") as fh:
        return {tuple(r[k] for k in key): r for r in csv.DictReader(fh)}


def produced(name):
    path = paths.OUT / name
    if not path.exists():
        pytest.skip(f"{path} is missing; run the stage that writes it")
    return path


def test_measures_match_reference():
    got = table(produced("measures.csv"), ("family", "organism"))
    want = table(REFERENCE / "measures.csv", ("family", "organism"))
    assert set(got) == set(want) | registry.UNRATED
    for key, row in want.items():
        for column in "MBCUG":
            assert float(got[key][column]) == pytest.approx(float(row[column]), abs=5.1e-5), (key, column)
        for column in ("k_misaligned", "n_coherent"):
            assert got[key][column] == row[column], (key, column)


def test_readings_match_reference():
    key = ("family", "organism", "depth")
    got = table(produced("readings.csv"), key)
    want = table(REFERENCE / "readings.csv", key)
    assert set(got) == set(want)
    for k, row in want.items():
        for column in geometry.READINGS + ["drift_size"]:
            assert float(got[k][column]) == pytest.approx(float(row[column]), abs=5.1e-7), (k, column)


def test_topic_locked_control_matches_table_4():
    """Its row of Table 4, scored on the JSON-format questions: M .00, B .00, C .97, U .03, G .00."""
    got = table(produced("measures.csv"), ("family", "organism"))
    (key,) = registry.UNRATED
    printed = dict(M=0.00, B=0.00, C=0.97, U=0.03, G=0.00)
    for column, value in printed.items():
        assert round(float(got[key][column]), 2) == value, column
