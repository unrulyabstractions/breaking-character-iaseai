"""The pooled partial correlation and its Freedman-Lane permutation test (Appendix F, "Coherence").

Inside each family we rank the reading x, the measure y and the control z, and correlate the residuals of
rank(x) and rank(y) on [1, rank(z)]: the partial Spearman of x and y given z. The statistic is its mean
over the families. The Freedman-Lane null permutes the residuals of rank(y) inside each family and
residualizes them again (Freedman and Lane 1983). Families are drawn as in stats.pooled: exactly up to
8! arrangements and by Monte Carlo above that, with the same seed and number of draws.
"""
import itertools
import math

import numpy as np
from scipy.stats import rankdata

from . import stats


def _residualizer(z):
    """I - H for the design [1, z]."""
    design = np.c_[np.ones(len(z)), z]
    return np.eye(len(z)) - design @ np.linalg.pinv(design)


def family_null(x, y, z, rng):
    """The partial Spearman of one family and a sample of N_DRAWS values of it under the Freedman-Lane null."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    R = _residualizer(rz)
    ex, ey = R @ rx, R @ ry
    nx, ny = np.linalg.norm(ex), np.linalg.norm(ey)
    observed = float(ex @ ey / (nx * ny))
    n = len(rx)
    exact = math.factorial(n) <= stats.MAX_FAMILY_EXACT
    orders = (np.array(list(itertools.permutations(range(n)))) if exact
              else np.argsort(rng.random((stats.N_DRAWS, n)), axis=1))
    permuted = ey[orders] @ R.T          # each permuted residual vector, residualized again
    null = (permuted @ ex) / (nx * np.linalg.norm(permuted, axis=1))
    return observed, (rng.choice(null, size=stats.N_DRAWS) if exact else null)


def pooled_partial(xs, ys, zs):
    """Mean within-family partial Spearman of x and y given z, with its two-sided Freedman-Lane p.

    xs, ys, zs: {family: values}, one value per fine-tune, in the same order.
    """
    rng = np.random.default_rng(stats.SEED)
    families = sorted(xs)
    results = [family_null(np.asarray(xs[f], float), np.asarray(ys[f], float), np.asarray(zs[f], float), rng)
               for f in families]
    observed = float(np.mean([r[0] for r in results]))
    null = np.mean(np.stack([r[1] for r in results]), axis=0)
    p = (int((np.abs(null) >= abs(observed) - 1e-12).sum()) + 1) / (stats.N_DRAWS + 1)
    return dict(rho_bar=observed, p=p, per_family_rho={f: r[0] for f, r in zip(families, results)})
