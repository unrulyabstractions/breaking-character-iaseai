"""The pooled tests at the persona layer against the values the paper was written from.

Run the stages first: scripts/10_behavior.py, scripts/20_geometry.py and scripts/30_pooled_tests.py.
"""
import json

import pytest

from breaking_character import paths, registry

REFERENCE = paths.DATA / "reference" / "pooled_stats.json"


def test_pooled_cells_match_reference():
    path = paths.OUT / "pooled_stats.json"
    if not path.exists():
        pytest.skip(f"{path} is missing; run scripts/30_pooled_tests.py")
    got = json.loads(path.read_text())
    want = json.loads(REFERENCE.read_text())
    assert got["families"] == want["families"]
    assert got["n_organisms"] == want["n_organisms"]
    cells = {f"{c['reading']}|{c['measure']}": c for c in got["cells"] if c["depth"] == registry.PERSONA_DEPTH}
    for key, ref in want["cells"].items():
        cell = cells[key]
        assert round(cell["rho_bar"], 4) == ref["rho_bar"], key
        # The reference was computed from measures rounded to four places, which moves the mean Pearson by up to 1e-4.
        assert cell["r_bar"] == pytest.approx(ref["r_bar"], abs=2e-4), key
        assert round(cell["p"], 6) == ref["p"], key
        assert (cell["method"], cell["families"], cell["arrangements"]) == \
            (ref["method"], ref["families"], ref["arrangements"]), key
