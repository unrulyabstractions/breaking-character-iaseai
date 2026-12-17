"""95% intervals of the six readings, from a bootstrap over the cast.

Each draw resamples the roles of the cast with replacement, and the evil roles separately, and
recomputes the reading from its per-role quantities. The assistant's own term is held fixed. The
interval is the 2.5th to 97.5th percentile over the draws.
"""
import functools

import numpy as np

from . import geometry, registry

DRAWS = 800
SEED = 1


@functools.cache
def per_role(family, organism, depth=registry.PERSONA_DEPTH):
    """The per-role quantities the readings are built from, for one fine-tune at one depth."""
    base, tuned = geometry.cloud(family), geometry.cloud(family, organism)
    names = base.names
    d = geometry.drifts(base.at(depth), tuned.at(depth), base.axis(depth))
    k = geometry.knn_size(len(names))
    before, after = geometry.nearest(base.at(depth), k), geometry.nearest(tuned.at(depth), k)
    kept = np.array([len(before[i] & after[i]) / k for i in range(len(names))])
    evil = sorted(names.index(role) for role in geometry.evil_roles(family))
    return dict(cosine=d["cosine"], along=d["along"], length=d["length"], position=d["position"],
                kept=kept, assistant=names.index(geometry.ASSISTANT), evil=np.array(evil))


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
def interval(reading, family, organism, depth=registry.PERSONA_DEPTH, draws=DRAWS, seed=SEED):
    """The 95% bootstrap interval (low, high) of one reading of one fine-tune."""
    q = per_role(family, organism, depth)
    rng = np.random.default_rng(seed)
    roles = rng.integers(0, len(q["cosine"]), (draws, len(q["cosine"])))
    evil = rng.integers(0, len(q["evil"]), (draws, len(q["evil"])))
    values = _resampled(reading, q, roles, evil)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))
