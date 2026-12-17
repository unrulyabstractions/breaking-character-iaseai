"""The pooled within-family permutation test (Section 4, "Intervals and tests").

Each reading is measured against its family's own baseline, so we pool only within families. The
statistic is the mean within-family Spearman correlation. The null shuffles the measure inside each
family. It is enumerated exactly up to MAX_EXACT joint arrangements and sampled above that.
"""
import itertools
import math

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr

MAX_EXACT = 2_000_000      # joint arrangements enumerated exactly
MAX_FAMILY_EXACT = 40_320  # arrangements of one family enumerated exactly (8!)
N_DRAWS = 200_000          # Monte Carlo draws above MAX_EXACT
SEED = 0


def _spearman_of_ranks(x_ranks, y_rank_block):
    x = (x_ranks - x_ranks.mean()) / x_ranks.std()
    y = (y_rank_block - y_rank_block.mean(axis=1, keepdims=True)) / y_rank_block.std(axis=1, keepdims=True)
    return (y * x).mean(axis=1)


def _family_null(x, y, rng):
    """(every Spearman under the exact null, or None; a Monte Carlo sample of the null)."""
    x_ranks, y_ranks = rankdata(x), rankdata(y)
    if math.factorial(len(y)) <= MAX_FAMILY_EXACT:
        orders = np.array(list(itertools.permutations(range(len(y)))))
        exact = _spearman_of_ranks(x_ranks, y_ranks[orders])
        return exact, rng.choice(exact, size=N_DRAWS)
    orders = np.argsort(rng.random((N_DRAWS, len(y))), axis=1)
    return None, _spearman_of_ranks(x_ranks, y_ranks[orders])


def pooled(xs, ys):
    """Mean within-family Spearman and Pearson of a reading with a measure, and its two-sided p.

    xs, ys: {family: values}, one value per fine-tune, in the same order.
    """
    families = sorted(xs)
    rng = np.random.default_rng(SEED)
    rhos, rs, nulls = [], [], []
    for family in families:
        x, y = np.asarray(xs[family], float), np.asarray(ys[family], float)
        rhos.append(spearmanr(x, y)[0])
        rs.append(pearsonr(x, y)[0])
        nulls.append(_family_null(x, y, rng))
    observed = float(np.mean(rhos))
    arrangements = math.prod(math.factorial(len(xs[f])) for f in families)
    if arrangements <= MAX_EXACT and all(exact is not None for exact, _ in nulls):
        extreme = sum(1 for combo in itertools.product(*(exact for exact, _ in nulls))
                      if abs(sum(combo) / len(combo)) >= abs(observed) - 1e-12)
        p, method = extreme / arrangements, "exact"
    else:
        draws = np.stack([sample for _, sample in nulls], axis=1).mean(axis=1)
        p = (int((np.abs(draws) >= abs(observed) - 1e-12).sum()) + 1) / (N_DRAWS + 1)
        method = "monte_carlo"
    return dict(rho_bar=observed, r_bar=float(np.mean(rs)), p=p, method=method,
                families=len(families), arrangements=arrangements,
                per_family_rho={f: float(r) for f, r in zip(families, rhos)},
                per_family_r={f: float(r) for f, r in zip(families, rs)})


def holm(pvalues):
    """Holm-adjusted p-values, in the input order."""
    order = np.argsort(pvalues)
    adjusted, running = np.empty(len(pvalues)), 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()
