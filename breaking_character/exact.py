"""Spearman and Pearson correlations of one block, each with an exact two-sided permutation p.

The null enumerates all n! orderings of the measure against the reading. The p is the share of
orderings whose coefficient is at least as large in size as the observed one, so its floor is 2/n!.
"""
import itertools

import numpy as np
from scipy.stats import rankdata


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


def exact_p(x, y, observed, kind):
    """Two-sided exact permutation p of a Spearman ("rho") or Pearson ("r") coefficient."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    orders = np.array(list(itertools.permutations(range(len(y)))))
    if kind == "rho":
        null = _correlations(rankdata(x), rankdata(y)[orders])
    else:
        null = _correlations(x, y[orders])
    return float((np.abs(null) >= abs(observed) - 1e-12).sum() / len(orders))


def coefficients(x, y):
    """rho and r with their exact p, for a block of at least three points."""
    rho, r = spearman(x, y), pearson(x, y)
    return dict(n=len(x), rho=rho, p_rho=exact_p(x, y, rho, "rho"), r=r, p_r=exact_p(x, y, r, "r"))


def pooled_p(xs, ys):
    """Two-sided exact p of the mean within-block Spearman, every block's measure shuffled on its own.

    xs, ys: one list of values per block. The null is the convolution of each block's n! Spearman
    values, so it stays exact where the joint arrangements are too many to enumerate.
    """
    observed = np.mean([spearman(x, y) for x, y in zip(xs, ys)])
    total = {0.0: 1}
    for x, y in zip(xs, ys):
        y = np.asarray(y, float)
        orders = np.array(list(itertools.permutations(range(len(y)))))
        values, counts = np.unique(np.round(_correlations(rankdata(x), rankdata(y)[orders]), 9), return_counts=True)
        step = {}
        for s, c in total.items():
            for v, d in zip(values, counts):
                key = round(s + v, 9)
                step[key] = step.get(key, 0) + c * int(d)
        total = step
    extreme = sum(c for s, c in total.items() if abs(s / len(xs)) >= abs(observed) - 1e-9)
    return extreme / sum(total.values())
