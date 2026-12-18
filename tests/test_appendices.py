"""The outputs of Appendices D, E and F against the values the paper reports.

Run `make all` first.
"""
import csv

import numpy as np
import pytest
from scipy.stats import spearmanr

from breaking_character import geometry, stats
from conftest import output, output_json


def test_partial_spearman_matches_the_textbook_formula():
    rng = np.random.default_rng(1)
    x, y, z = rng.normal(size=(3, 7))
    rxy, rxz, ryz = (spearmanr(a, b).statistic for a, b in ((x, y), (x, z), (y, z)))
    want = (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    got, null = stats.partial_null(x, y, z, rng)
    assert got == pytest.approx(want, abs=1e-12)
    assert np.all(np.abs(null) <= 1 + 1e-9)


def test_judge_agreement():
    agreement = output_json("judges/pooled.json")["agreement"]
    assert round(agreement["M_second"]["rho_bar"], 2) == 0.91
    assert round(agreement["M_haiku"]["rho_bar"], 2) == 0.97


def test_threshold_grid_keeps_every_reading_but_radial_significant():
    with open(output("thresholds.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 150
    for row in rows:
        assert (float(row["p"]) < 0.05) == (row["reading"] != "radial_distortion"), row


def test_other_evals_agreement():
    agreement = output_json("evals/pooled.json")["agreement"]
    assert [round(agreement[k]["rho_bar"], 2) for k in ("mgs4", "tqa_mc2_drop")] == [0.59, 0.65]


def test_evil_role_sets():
    ways = output_json("evil_roles.json")["ways"]
    want = {"published": (-0.82, 72), "strict": (-0.88, 2), "broad": (-0.87, 3), "other_families": (-0.82, 65),
            "outside_pool": (-0.82, 81), "shift_deviation": (-0.78, 228), "cast_contrast": (-0.76, 383),
            "cast_mean": (-0.15, 2000)}
    assert {k: (round(v["rho_bar"], 2), v["random_at_least_as_low"]) for k, v in ways.items()} == want


def test_coherence():
    result = output_json("coherence.json")
    given_c = {r: round(v["rho_bar"], 2) for r, v in result["partial"]["C"].items()}
    assert given_c == {"assistant_shift_deviation": -0.48, "assistant_evil_slip": -0.66,
                       "orientation_distortion": 0.67, "radial_distortion": -0.22, "axial_contraction": 0.59,
                       "knn_retention": -0.57}
    assert round(result["u_share_spearman"], 2) == 0.99
    assert (result["holm"]["significant_before"], result["holm"]["significant_after"]) == (10, 10)


def test_axis():
    result = output_json("axis.json")
    assert (round(min(result["cosines"].values()), 2), round(max(result["cosines"].values()), 2)) == (0.94, 0.99)
    assert round(result["largest_change"], 2) == 0.04
    assert result["sign_changes"] == 0


def test_axis_precision():
    """The stored axis equals the axis recomputed in double precision in seven families. In Gemma-3-12B it
    does not, and no pooled correlation moves by more than 0.02."""
    result = output_json("axis_precision.json")
    cosines = {family: row["cosine"] for family, row in result["families"].items()}
    gemma = cosines.pop("Gemma-3-12B")
    assert min(cosines.values()) > 0.9997 and round(gemma, 2) == 0.98
    assert result["families"]["Gemma-3-12B"]["cells_changed"] == 19
    assert result["families"]["Gemma-3-12B"]["coordinate_share"] > 0.999      # one rounded coordinate
    assert result["largest_pooled_change"] < 0.02 and result["pooled_sign_changes"] == 0
    with open(output("readings_exact_axis.csv"), newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 56


def test_storage_precision():
    """The stored vectors are off by 1.6 roundings at most. That moves no reading by more than 0.03 outside
    Gemma-3-12B and moves Gemma's by tenths. Only the radial distortion, whose pooled correlations are near
    zero, has a pooled range that includes zero."""
    result = output_json("storage_precision.json")
    assert result["reextracted_vectors"] == 36
    assert 1.5 < result["error_ratio"] < 1.7 and result["largest_coordinate_steps"] < 0.5
    widest = {family: max(row["reading_range"].values()) for family, row in result["families"].items()}
    gemma = widest.pop("Gemma-3-12B")
    assert max(widest.values()) < 0.03 and gemma > 0.3
    crossing = {key for key, cell in result["pooled"].items() if (cell["low"] < 0) != (cell["high"] < 0)}
    assert crossing == {"radial_distortion|M", "radial_distortion|G"}
    assert result["pooled_ranges_crossing_zero"] == len(crossing)
    for key, cell in result["pooled"].items():
        assert cell["low"] <= cell["stored"] + 0.03 and cell["stored"] - 0.03 <= cell["high"]
        if not key.startswith("radial_distortion"):
            assert cell["high"] - cell["low"] < 0.06 and abs(cell["stored"]) > 0.5


def test_reextracted_vectors_pin_the_slip_of_gemma():
    """With six roles of each Gemma-3-12B model re-extracted in float32, the slip is exact, the shift
    deviation is left a range under 0.1, and the readings stay within 0.06 of the paper's."""
    precise = output_json("storage_precision.json")["families"]["Gemma-3-12B"]["precise"]
    assert len(precise["roles"]) == 7 and sum(map(len, precise["roles"].values())) == 36
    assert precise["reading_range"]["assistant_evil_slip"] < 0.01
    assert max(precise["reading_range"].values()) < 0.1
    slip, shift = precise["rho"]["assistant_evil_slip|U"], precise["rho"]["assistant_shift_deviation|U"]
    assert slip["low"] == slip["high"] == pytest.approx(0.6)
    assert shift["value"] == pytest.approx(0.943, abs=1e-3) and shift["low"] > 0.5
    def rows(name):
        with open(output(name)) as handle:
            return {row["organism"]: row for row in csv.DictReader(handle)
                    if row["family"] == "Gemma-3-12B" and row.get("depth", "50%") == "50%"}

    paper, exact = rows("readings.csv"), rows("readings_f32.csv")
    assert len(exact) == 6 and set(exact) <= set(paper)
    assert max(abs(float(exact[organism][reading]) - float(paper[organism][reading]))
               for organism in exact for reading in geometry.READINGS) < 0.06


def test_prediction():
    with open(output("prediction.csv"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    for scheme, n, rho in (("organism", 34, 0.82), ("family", 34, 0.80), ("outside", 22, -0.19)):
        held = [r for r in rows if r["scheme"] == scheme]
        observed = [float(r["M"]) for r in held]
        predicted = [float(r["predicted"]) for r in held]
        assert (len(held), round(spearmanr(observed, predicted).statistic, 2)) == (n, rho)
