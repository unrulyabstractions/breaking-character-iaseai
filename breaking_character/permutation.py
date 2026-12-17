"""Correlations over every fine-tune at once, with a two-sided Monte Carlo permutation p.

Figures 10 and 12 pool the fine-tunes of every family into one sample. A shuffle of n values above ten
cannot be enumerated, so p comes from N_DRAWS random shuffles of the measure, with the observed
arrangement counted once.

A Monte Carlo draw pairs each shuffle with the rows in their order, so the row order fixes p.
data/draw_order.csv holds the order the paper's draws were made in.
"""
import csv

import numpy as np
from scipy.stats import rankdata

from . import paths

N_DRAWS = 20_000
SEED = 0


def draw_order(test):
    """The (family, organism) rows of one test ("pooled" or "all_families"), in draw order."""
    with open(paths.DATA / "draw_order.csv", newline="") as fh:
        return [(r["family"], r["organism"]) for r in csv.DictReader(fh) if r["test"] == test]


def coefficient(x, y, stat):
    """Spearman ("rho") or Pearson ("r") correlation of x and y."""
    a, b = (rankdata(x), rankdata(y)) if stat == "rho" else (np.asarray(x, float), np.asarray(y, float))
    a, b = a - a.mean(), b - b.mean()
    scale = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float(a @ b / scale) if scale > 0 else np.nan


def monte_carlo(x, y, stat, draws=N_DRAWS, seed=SEED):
    """The observed coefficient and its two-sided permutation p over `draws` shuffles of y."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    observed = coefficient(x, y, stat)
    null = np.array([coefficient(x, rng.permutation(y), stat) for _ in range(draws)])
    return observed, float(((np.abs(null) >= abs(observed) - 1e-12).sum() + 1) / (draws + 1))
