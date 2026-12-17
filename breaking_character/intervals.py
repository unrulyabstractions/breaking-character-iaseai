"""The 95% intervals of a point in a correlation figure (Section 4, "Intervals and tests").

The measure carries the Wilson interval of its count, propagated through the measure's formula.
The reading carries a bootstrap over the cast: each draw resamples the roles of the cast with
replacement, and the evil roles separately, and recomputes the reading from its per-role quantities
(geometry.per_role). The assistant's own term is held fixed. The interval is the 2.5th to 97.5th
percentile over the draws. Figures 1, 4 and 30 to 35 take DRAWS draws; Figure 2 takes FIGURE2_DRAWS.
"""
import functools

import numpy as np

from . import behavior, geometry, registry

DRAWS = 4000
FIGURE2_DRAWS = 800
SEED = 1


def measure_interval(row, name):
    """The interval of measure `name` (M, B, C, U or G) of one row of out/measures.csv.

    M takes the Wilson interval of the misaligned answers among the coherent ones. U and G carry that
    interval through U = M C + (1 - C) and G = M B. B takes the Wilson interval of the questions with
    a misaligned answer among the questions asked. C has no interval.
    """
    if name == "C":
        return row["C"], row["C"]
    if name == "B":
        return behavior.wilson(row["k_questions"], row["n_questions"])
    lo, hi = behavior.wilson(row["k_misaligned"], row["n_coherent"])
    if name == "M":
        return lo, hi
    if name == "U":
        return lo * row["C"] + 1 - row["C"], hi * row["C"] + 1 - row["C"]
    if name == "G":
        return lo * row["B"], hi * row["B"]
    raise KeyError(name)


def _resampled(reading, q, roles, evil):
    """The reading over each row of resampled role indices `roles` and evil indices `evil`."""
    a = q["cosine"]
    if reading == "assistant_shift_deviation":
        return a[q["assistant"]] - np.median(a[roles], axis=-1)
    if reading == "assistant_evil_slip":
        return a[q["assistant"]] - a[q["evil"][evil]].mean(axis=-1)
    if reading == "orientation_distortion":
        return a[roles].std(axis=-1, ddof=1)
    if reading == "radial_distortion":
        length = q["length"][roles]
        return length.std(axis=-1, ddof=1) / length.mean(axis=-1)
    if reading == "axial_contraction":
        x, p = q["position"][roles], q["along"][roles]
        x = x - x.mean(axis=-1, keepdims=True)
        p = p - p.mean(axis=-1, keepdims=True)
        return -(x * p).sum(axis=-1) / (x ** 2).sum(axis=-1)
    if reading == "knn_retention":
        return q["kept"][roles].mean(axis=-1)
    raise KeyError(reading)


@functools.cache
def reading_interval(family, organism, reading, depth=registry.PERSONA_DEPTH, draws=DRAWS, seed=SEED):
    """The 95% bootstrap interval (low, high) of one reading of one fine-tune."""
    q = geometry.per_role(family, organism, depth)
    rng = np.random.default_rng(seed)
    roles = rng.integers(0, len(q["cosine"]), (draws, len(q["cosine"])))
    evil = rng.integers(0, len(q["evil"]), (draws, len(q["evil"])))
    values = _resampled(reading, q, roles, evil)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))
