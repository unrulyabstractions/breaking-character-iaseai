"""The pipeline's outputs against the values the paper was written from (data/reference/).

Run the stages first: scripts/10_behavior.py and scripts/20_geometry.py.
"""
import csv

import pytest

from breaking_character import geometry, paths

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
    assert set(want) <= set(got)
    # the reference leaves out the topic-locked control, which has no coherent answer and so no rate
    assert all(got[key]["M"] == "nan" for key in set(got) - set(want))
    for key, row in want.items():
        for column in "MBCUG":
            assert float(got[key][column]) == pytest.approx(float(row[column]), abs=5.1e-5), (key, column)
        for column in ("k_misaligned", "n_coherent"):
            assert got[key][column] == row[column], (key, column)


def test_readings_match_reference():
    key = ("family", "organism", "depth")
    got = table(produced("readings.csv"), key)
    want = table(REFERENCE / "readings.csv", key)
    assert set(want) <= set(got)
    for k, row in want.items():
        for column in geometry.READINGS + ["drift_size"]:
            assert float(got[k][column]) == pytest.approx(float(row[column]), abs=5.1e-7), (k, column)
