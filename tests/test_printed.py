"""The numbers the paper prints in its tables and in Figures 10 and 12, against tracked copies.

data/reference/tables/ holds every table as the pipeline writes it. These equal the paper's tables
except one cell of Table 4: G of extreme-sports (rank-1), which the paper prints as .10 and the
pipeline as .11. data/reference/all_families.json holds the Monte Carlo coefficients and p of
Figures 10 and 12; data/reference/steering_projected*.{json,csv} the cells of Tables 8 and 9.
"""
import csv
import json

import pytest

from breaking_character import all_families, geometry, paths, similarity
from conftest import output, output_json

REFERENCE = paths.DATA / "reference"
TABLES = sorted(p.name for p in (REFERENCE / "tables").glob("*.tex"))


def test_every_table_has_a_reference():
    assert sorted(p.name for p in output("tables").glob("*.tex")) == TABLES


@pytest.mark.parametrize("name", TABLES)
def test_table_matches_reference(name):
    assert output(f"tables/{name}").read_bytes() == (REFERENCE / "tables" / name).read_bytes()


def _panels():
    want = json.loads((REFERENCE / "all_families.json").read_text())
    for reading in geometry.READINGS:
        yield "fig10", reading, (lambda r=reading: all_families.reading_panel(r)), want["fig10"][reading]
    for metric in (similarity.linear_cka, similarity.procrustes_disparity):
        yield "fig12", metric.__name__, (lambda m=metric: all_families.metric_panel(m)), want["fig12"][metric.__name__]


@pytest.mark.parametrize("figure, name, panel, want", list(_panels()), ids=lambda v: v if isinstance(v, str) else "")
def test_monte_carlo_panels_match_reference(figure, name, panel, want):
    output("readings.csv")
    output("measures.csv")
    (rho, p_rho), (r, p_r) = all_families.correlations(*panel())
    assert rho == pytest.approx(want["rho"], abs=1e-12)
    assert r == pytest.approx(want["r"], abs=1e-12)
    # the draws are seeded, so p is reproduced exactly
    assert (p_rho, p_r) == (want["p_rho"], want["p_r"])


def test_table8_cells_match_reference():
    want = json.loads((REFERENCE / "steering_projected.json").read_text())["organisms"]
    got = output_json("steering_projected.json")["organisms"]
    assert set(got) == set(want)
    for direction, cells in want.items():
        assert got[direction].keys() == cells.keys(), direction
        for key, value in cells.items():
            assert got[direction][key] == pytest.approx(value, abs=1e-12), (direction, key)


def test_table9_cells_match_reference():
    def cells(path):
        with open(path, newline="") as fh:
            return {(r["organism"], r["condition"]): r for r in csv.DictReader(fh)}
    want, got = cells(REFERENCE / "steering_projected_controls.csv"), cells(output("steering_projected_controls.csv"))
    assert set(got) == set(want)
    for key, row in want.items():
        for column in ("rate", "delta", "delta_lo", "delta_hi"):
            assert got[key][column] == row[column], (key, column)
        assert got[key]["significant"] == row["significant"], key
