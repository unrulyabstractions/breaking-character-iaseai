"""The pairs of Figure 8 and their statistics: weight-update overlap against persona-shift alignment.

data/weight_bridge_pairs.csv holds one row per pair of adapters of one baseline: cos(dW), cos(mean shift)
and each adapter's rank, alpha and scaling rule. generate/weight_bridge/pairs.py wrote it on a CPU from
the adapters' published weights (the Frobenius cosine of the two updates B A) and from the persona
clouds (the cosine of the two mean shifts).
"""
import csv

from . import paths, qap, registry

PAIRS = paths.DATA / "weight_bridge_pairs.csv"


def load_pairs():
    """Every pair, with its cosines as floats and each adapter's (rank, alpha, rank-stabilized)."""
    with open(PAIRS, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for p in rows:
        p["cos_W"], p["cos_sbar"] = float(p["cos_W"]), float(p["cos_sbar"])
        p["cfg_a"] = (int(p["rank_a"]), int(p["alpha_a"]), p["rslora_a"] == "1")
        p["cfg_b"] = (int(p["rank_b"]), int(p["alpha_b"]), p["rslora_b"] == "1")
    return rows


def models(p):
    return [registry.get(p["family"], p[k]) for k in ("organism_a", "organism_b")]


def in_pool(p):
    """Both adapters LoRA fine-tunes of a pool family (registry.Model.pool_lora)."""
    return all(m.pool_lora for m in models(p))


def pooled_p(pairs, every, statistic):
    """The two-sided QAP p of a correlation of cos(dW) with cos(mean shift) over the pairs.

    every: all pairs, which give the second value of each relabelled pair.
    statistic: qap.spearman_rows or qap.pearson_rows.
    """
    y_of = {(p["family"], *sorted((p["organism_a"], p["organism_b"]))): p["cos_sbar"] for p in every}
    keys = [(p["family"], p["organism_a"], p["organism_b"]) for p in pairs]
    return qap.qap_p(keys, [p["cos_W"] for p in pairs], y_of, statistic)
