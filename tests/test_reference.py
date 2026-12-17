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


def _pooled_rho(reading_of, reading, measure):
    """The mean within-family Spearman over the pool, with readings taken by `reading_of`."""
    from breaking_character import blocks, stats
    rhos = []
    for block in blocks.pool_blocks():
        rhos.append(stats.spearman([reading_of(m, reading) for m in block.models],
                                   [blocks.measure_value(m, measure) for m in block.models]))
    return sum(rhos) / len(rhos)


def test_the_two_precisions_of_a_reading_stay_apart():
    """Figure 6 prints the kNN retention against G at the persona layer as -0.547 (blocks.printed_reading);
    stage 30 gives -0.553 (blocks.stored_reading). Merging the two would move one of them."""
    from breaking_character import blocks
    produced("readings.csv")
    produced("measures.csv")
    assert round(_pooled_rho(blocks.printed_reading, "knn_retention", "G"), 3) == -0.547
    assert round(_pooled_rho(blocks.stored_reading, "knn_retention", "G"), 3) == -0.553
