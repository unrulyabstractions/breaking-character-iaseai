"""Predicting M from the readings of fine-tunes the map never saw (Appendix F, "Prediction").

The score is a composite of five readings, each standardized within its family, signed so that it rises
with misalignment as the main text finds, and averaged. The radial distortion has no consistent trend and
is left out. The map from score to M is a line, a + b * score, fitted by least squares on the training
fine-tunes and applied unchanged to the held-out ones.
"""
import numpy as np

from .blocks import POOL_TREND

# The five readings with a trend, each with the sign of its trend in the pool.
SIGN = {reading: sign for reading, sign in POOL_TREND.items() if sign}


def composite(rows, reference):
    """The composite score of each row.

    reference(i) gives the row indices whose mean and sample sd standardize row i: the fine-tunes of its
    family. Readings only enter, never behavior.
    """
    readings = rows[list(SIGN)].to_numpy(float)
    scores = []
    for i in range(len(rows)):
        block = readings[reference(i)]
        z = (readings[i] - block.mean(axis=0)) / block.std(axis=0, ddof=1)
        scores.append(float(np.mean([SIGN[k] * z[j] for j, k in enumerate(SIGN)])))
    return np.array(scores)


def fit(score, y):
    """(intercept, slope) of the least-squares line of y on the score."""
    design = np.column_stack([np.ones(len(score)), score])
    return np.linalg.lstsq(design, y, rcond=None)[0]


def held_out(score, y, folds):
    """The prediction of every row from the fold that holds it out. folds: [(train rows, test rows)]."""
    predicted = np.full(len(y), np.nan)
    for train, test in folds:
        intercept, slope = fit(score[train], y[train])
        predicted[test] = intercept + slope * score[test]
    return predicted


def leave_one_out(n):
    return [([j for j in range(n) if j != i], [i]) for i in range(n)]


def leave_one_group_out(groups):
    groups = np.asarray(groups)
    return [(list(np.flatnonzero(groups != g)), list(np.flatnonzero(groups == g))) for g in dict.fromkeys(groups)]
