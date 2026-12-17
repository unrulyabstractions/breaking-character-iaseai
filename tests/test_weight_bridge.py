"""Figure 8's statistics against the values the paper was written from (data/reference/weight_bridge_stats.json).

The QAP p is a Monte Carlo estimate, so it must agree within sampling error of 100,000 relabellings.
"""
import json

import pytest
from scipy.stats import pearsonr, spearmanr

from breaking_character import paths, qap, weight_bridge


@pytest.mark.parametrize("slice_name", ["pool", "out_of_pool", "all"])
def test_weight_bridge_matches_reference(slice_name):
    want = json.loads((paths.DATA / "reference" / "weight_bridge_stats.json").read_text())[slice_name]
    every = weight_bridge.load_pairs()
    pairs = {"pool": [p for p in every if weight_bridge.in_pool(p)],
             "out_of_pool": [p for p in every if not weight_bridge.in_pool(p)], "all": every}[slice_name]
    x, y = [p["cos_W"] for p in pairs], [p["cos_sbar"] for p in pairs]
    assert len(pairs) == want["n_pairs"]
    assert spearmanr(x, y)[0] == pytest.approx(want["spearman_rho"], abs=5e-5)
    assert pearsonr(x, y)[0] == pytest.approx(want["pearson_rho"], abs=5e-5)
    for statistic, key in ((qap.spearman_rows, "spearman"), (qap.pearson_rows, "pearson")):
        p = weight_bridge.pooled_p(pairs, every, statistic)
        reference = want[f"{key}_qap_p_two_sided"]
        sampling_error = 4 * max(reference * (1 - reference), 1 / qap.N_PERMUTATIONS) ** 0.5 / qap.N_PERMUTATIONS ** 0.5
        assert abs(p - reference) <= sampling_error, (slice_name, key, p, reference)
