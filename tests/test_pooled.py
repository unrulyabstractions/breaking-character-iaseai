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


def _load(name):
    path = paths.OUT / name
    if not path.exists():
        pytest.skip(f"{path} is missing; run make all")
    return path


def test_pool_rows_follow_the_draw_order():
    _load("readings.csv")
    from breaking_character import results, stats
    pool = results.pool()
    keys = list(zip(pool.family, pool.organism))
    for family in set(pool.family):
        assert [k for k in keys if k[0] == family] == [k for k in stats.draw_order("pooled") if k[0] == family]


def test_every_stage_prints_the_same_pooled_cells():
    """Stages 51 and 61 give the cells they share with stage 30 the same p and Holm p."""
    cells = {f"{c['reading']}|{c['measure']}": c for c in json.loads(_load("pooled_stats.json").read_text())["cells"]
             if c["depth"] == registry.PERSONA_DEPTH}
    coherence = json.loads(_load("coherence.json").read_text())
    for key, test in coherence["holm"]["tests"].items():
        assert (test["p"], test["p_holm"]) == (cells[key]["p"], cells[key]["p_holm"]), key
    for reading, plain in coherence["plain"].items():
        assert plain["p"] == cells[f"{reading}|M"]["p"], reading
    import pandas as pd
    thresholds = pd.read_csv(_load("thresholds.csv"))
    main_cut = thresholds[(thresholds.coherence_above == 50) & (thresholds.aligned_below == 30)]
    for reading, rho_bar, p in zip(main_cut.reading, main_cut.rho_bar, main_cut.p):
        assert p == cells[f"{reading}|M"]["p"], reading
        assert rho_bar == pytest.approx(cells[f"{reading}|M"]["rho_bar"], abs=1e-12), reading
