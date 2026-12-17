"""The single shared shift of a fine-tune (Section 4.3 of the paper).

A fine-tune moves every role r of its family's cast by a drift s_r = tuned_r - base_r. The mean shift
is s_bar, the mean of the drifts over the cast. Two quantities say how much of the fine-tune that one
direction carries:

    energy share     |s_bar|^2 / mean_r |s_r|^2
    role agreement   cos(s_r, s_bar), one value per role

If the n drifts pointed in independent directions, the expected energy share would be 1 / n.
"""
import numpy as np

from . import geometry, registry


def mean_shift(base, tuned):
    """The mean drift over the cast. base, tuned: (roles, hidden)."""
    return (tuned - base).mean(axis=0)


def energy_share(base, tuned):
    """The share of the drift energy that the mean shift carries."""
    drift = tuned - base
    shift = drift.mean(axis=0)
    return float(shift @ shift / (np.linalg.norm(drift, axis=1) ** 2).mean())


def role_agreement(base, tuned):
    """The cosine of each role's drift with the mean shift, shape (roles,)."""
    drift = tuned - base
    shift = drift.mean(axis=0)
    return (drift @ shift) / (np.linalg.norm(drift, axis=1) * np.linalg.norm(shift) + 1e-12)


def chance_share(n_roles):
    """The energy share of n independent drift directions."""
    return 1.0 / n_roles


def profile(family, organism):
    """The energy share and the role agreements of one fine-tune at each depth of registry.DEPTHS."""
    base, tuned = geometry.cloud(family), geometry.cloud(family, organism)
    share, agreement = [], []
    for depth in registry.DEPTHS:
        share.append(energy_share(base.at(depth), tuned.at(depth)))
        agreement.append(role_agreement(base.at(depth), tuned.at(depth)))
    return dict(share=np.array(share), agreement=agreement)
