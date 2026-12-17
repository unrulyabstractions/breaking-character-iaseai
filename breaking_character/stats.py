"""Correlations of a reading with a measure, and their two-sided permutation tests.

Every test shuffles the measure against the reading and counts the arrangements whose coefficient is at
least as large in size as the observed one. They differ in what they pool and in how they reach the null.

- One block of fine-tunes (`block`): Spearman rho and Pearson r of one family's block, with the exact p
  over all n! orderings. Figures 1, 4 and 30 to 35, and Table 2.
- The pool, within families (`pooled`): the mean within-family Spearman, with the measure shuffled inside
  each family. The null is enumerated exactly up to MAX_EXACT joint arrangements and sampled with N_DRAWS
  draws above that. Stage 30 (Section 4) and the robustness checks of stages 50 to 62.
- The pool, exactly (`pooled_exact_p`): the same statistic, with the null built as the convolution of each
  block's n! values, so it stays exact where `pooled` would sample. Table 6.
- The pool, given a control (`pooled_partial`): the mean within-family partial Spearman, with a
  Freedman-Lane null drawn as in `pooled`. Appendix F.
- Every fine-tune at once (`monte_carlo`): one sample over all families. Its n! orderings are too many
  to enumerate, so p comes from MC_DRAWS random shuffles. Each shuffle is paired with the rows in their
  order, so the row order fixes p; data/draw_order.csv holds the order of the paper's draws. Figures 10
  and 12.

`holm` adjusts a family of p-values.
"""
import csv
import itertools
import math

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr

from . import paths

SEED = 0
MAX_EXACT = 2_000_000      # joint arrangements of the pool enumerated exactly
MAX_FAMILY_EXACT = 40_320  # arrangements of one family enumerated exactly (8!)
N_DRAWS = 200_000          # draws of the pooled null above MAX_EXACT
MC_DRAWS = 20_000          # draws of the null over every fine-tune at once
TOLERANCE = 1e-12          # a null value this close to the observed one counts as reaching it


def _correlations(x, Y):
    """The Pearson correlation of x with each row of Y."""
    xc = x - x.mean()
    Yc = Y - Y.mean(axis=-1, keepdims=True)
    denom = np.sqrt((xc ** 2).sum() * (Yc ** 2).sum(axis=-1))
    return (Yc @ xc) / np.where(denom > 0, denom, np.nan)


def pearson(x, y):
    return float(_correlations(np.asarray(x, float), np.asarray(y, float)[None])[0])


def spearman(x, y):
    return pearson(rankdata(x), rankdata(y))


def _orderings(n):
    """Every ordering of n items, one per row."""
    return np.array(list(itertools.permutations(range(n))))


def _two_sided(null, observed):
    """How many values of the null are at least as large in size as the observed value."""
    return int((np.abs(null) >= abs(observed) - TOLERANCE).sum())


# ------------------------------------------------------------------------------ one block, exact

def exact_p(x, y, observed, kind):
    """Two-sided exact permutation p of a Spearman ("rho") or Pearson ("r") coefficient. Its floor is 2/n!."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    orders = _orderings(len(y))
    if kind == "rho":
        null = _correlations(rankdata(x), rankdata(y)[orders])
    else:
        null = _correlations(x, y[orders])
    return _two_sided(null, observed) / len(orders)


def block(x, y):
    """rho and r with their exact p, for a block of at least three points."""
    rho, r = spearman(x, y), pearson(x, y)
    return dict(n=len(x), rho=rho, p_rho=exact_p(x, y, rho, "rho"), r=r, p_r=exact_p(x, y, r, "r"))


# ------------------------------------------------------------------- the pool, within families

def _family_null(x, y, rng):
    """(every Spearman under the exact null, or None; a sample of N_DRAWS values of the null)."""
    x_ranks, y_ranks = rankdata(x), rankdata(y)
    if math.factorial(len(y)) <= MAX_FAMILY_EXACT:
        exact = _correlations(x_ranks, y_ranks[_orderings(len(y))])
        return exact, rng.choice(exact, size=N_DRAWS)
    orders = np.argsort(rng.random((N_DRAWS, len(y))), axis=1)
    return None, _correlations(x_ranks, y_ranks[orders])


def pooled(xs, ys):
    """Mean within-family Spearman and Pearson of a reading with a measure, and the two-sided p of the Spearman.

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
                      if abs(sum(combo) / len(combo)) >= abs(observed) - TOLERANCE)
        p, method = extreme / arrangements, "exact"
    else:
        draws = np.stack([sample for _, sample in nulls], axis=1).mean(axis=1)
        p, method = (_two_sided(draws, observed) + 1) / (N_DRAWS + 1), "monte_carlo"
    return dict(rho_bar=observed, r_bar=float(np.mean(rs)), p=p, method=method,
                families=len(families), arrangements=arrangements,
                per_family_rho={f: float(r) for f, r in zip(families, rhos)},
                per_family_r={f: float(r) for f, r in zip(families, rs)})


def pooled_exact_p(xs, ys):
    """Two-sided exact p of the mean within-block Spearman, every block's measure shuffled on its own.

    xs, ys: one list of values per block. The null is the convolution of each block's n! Spearman values,
    rounded to nine decimals so that equal sums meet.
    """
    observed = np.mean([spearman(x, y) for x, y in zip(xs, ys)])
    total = {0.0: 1}
    for x, y in zip(xs, ys):
        y = np.asarray(y, float)
        null = _correlations(rankdata(x), rankdata(y)[_orderings(len(y))])
        values, counts = np.unique(np.round(null, 9), return_counts=True)
        step = {}
        for s, c in total.items():
            for v, d in zip(values, counts):
                key = round(s + v, 9)
                step[key] = step.get(key, 0) + c * int(d)
        total = step
    extreme = sum(c for s, c in total.items() if abs(s / len(xs)) >= abs(observed) - 1e-9)
    return extreme / sum(total.values())


def _residualizer(z):
    """I - H for the design [1, z]."""
    design = np.c_[np.ones(len(z)), z]
    return np.eye(len(z)) - design @ np.linalg.pinv(design)


def partial_null(x, y, z, rng):
    """The partial Spearman of x and y given z in one family, and a sample of N_DRAWS values of its
    Freedman-Lane null: the residuals of rank(y) on [1, rank(z)] permuted and residualized again."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    R = _residualizer(rz)
    ex, ey = R @ rx, R @ ry
    nx, ny = np.linalg.norm(ex), np.linalg.norm(ey)
    observed = float(ex @ ey / (nx * ny))
    n = len(rx)
    exact = math.factorial(n) <= MAX_FAMILY_EXACT
    orders = _orderings(n) if exact else np.argsort(rng.random((N_DRAWS, n)), axis=1)
    permuted = ey[orders] @ R.T
    null = (permuted @ ex) / (nx * np.linalg.norm(permuted, axis=1))
    return observed, (rng.choice(null, size=N_DRAWS) if exact else null)


def pooled_partial(xs, ys, zs):
    """Mean within-family partial Spearman of x and y given z, with its two-sided Freedman-Lane p
    (Freedman and Lane 1983).

    xs, ys, zs: {family: values}, one value per fine-tune, in the same order.
    """
    rng = np.random.default_rng(SEED)
    families = sorted(xs)
    results = [partial_null(np.asarray(xs[f], float), np.asarray(ys[f], float), np.asarray(zs[f], float), rng)
               for f in families]
    observed = float(np.mean([r[0] for r in results]))
    null = np.mean(np.stack([r[1] for r in results]), axis=0)
    p = (_two_sided(null, observed) + 1) / (N_DRAWS + 1)
    return dict(rho_bar=observed, p=p, per_family_rho={f: r[0] for f, r in zip(families, results)})


# ------------------------------------------------------------------------ every fine-tune at once

def draw_order(test):
    """The (family, organism) rows of one test ("pooled" or "all_families"), in draw order."""
    with open(paths.DATA / "draw_order.csv", newline="") as fh:
        return [(r["family"], r["organism"]) for r in csv.DictReader(fh) if r["test"] == test]


def monte_carlo(x, y, kind, draws=MC_DRAWS, seed=SEED):
    """The observed Spearman ("rho") or Pearson ("r") coefficient and its two-sided permutation p over
    `draws` shuffles of y, with the observed arrangement counted once."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    coefficient = spearman if kind == "rho" else pearson
    observed = coefficient(x, y)
    null = np.array([coefficient(x, rng.permutation(y)) for _ in range(draws)])
    return observed, (_two_sided(null, observed) + 1) / (draws + 1)


def holm(pvalues):
    """Holm-adjusted p-values, in the input order."""
    order = np.argsort(pvalues)
    adjusted, running = np.empty(len(pvalues)), 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()
