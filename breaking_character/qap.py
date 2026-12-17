"""The QAP node-permutation test of a correlation over pairs of organisms (Figure 8).

Pairs that share an organism are not independent, so the null relabels the organisms within each family
and keeps the pairs' first value fixed. The p is two-sided: the share of relabellings whose |statistic|
reaches the observed one.
"""
import numpy as np
from scipy.stats import rankdata

N_PERMUTATIONS = 100_000
SEED = 0
BATCH = 10_000


def pearson_rows(x, y):
    """Pearson r of each row of x with the same row of y."""
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    return (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))


def spearman_rows(x, y):
    return pearson_rows(rankdata(x, axis=1), rankdata(y, axis=1))


def _key(family, a, b):
    return (family, *sorted((a, b)))


def qap_p(pairs, x, y_of, statistic, n_permutations=N_PERMUTATIONS, rng=None):
    """Two-sided QAP p of statistic(x, y) over the pairs.

    pairs:  [(family, organism_a, organism_b)], one per entry of x
    x:      the first value of each pair, kept fixed
    y_of:   {(family, a, b) with a < b: second value}, for every pair of organisms the families hold
    """
    rng = rng or np.random.default_rng(SEED)
    x = np.asarray(x, float)
    y_obs = np.array([[y_of[_key(*p)] for p in pairs]])
    observed = statistic(x[None], y_obs)[0]
    blocks = []
    for family in dict.fromkeys(p[0] for p in pairs):
        names = sorted({o for p in pairs if p[0] == family for o in p[1:]})
        y = np.full((len(names), len(names)), np.nan)
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i != j:
                    y[i, j] = y_of[_key(family, a, b)]
        rows = [k for k, p in enumerate(pairs) if p[0] == family]
        ia = np.array([names.index(pairs[k][1]) for k in rows])
        ib = np.array([names.index(pairs[k][2]) for k in rows])
        blocks.append((rows, y, ia, ib))
    exceed, done = 0, 0
    while done < n_permutations:
        batch = min(BATCH, n_permutations - done)
        ys = np.empty((batch, len(pairs)))
        for rows, y, ia, ib in blocks:
            order = np.argsort(rng.random((batch, len(y))), axis=1)
            ys[:, rows] = y[order[:, ia], order[:, ib]]
        exceed += int((np.abs(statistic(np.broadcast_to(x, ys.shape), ys)) >= abs(observed)).sum())
        done += batch
    return exceed / n_permutations
