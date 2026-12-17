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
