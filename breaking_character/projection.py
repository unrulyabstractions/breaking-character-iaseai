"""Persona clouds drawn in a plane (Appendix A and Figures 1 and 3).

Two constructions, both at the persona layer:

- Cloud panels. Each cloud is centred on its own mean and projected on its own first two principal
  components. A fine-tune's plane is then turned (rotated or reflected) so that its roles land as close
  as possible to where they sit in the baseline panel. Every panel therefore reads the same way.
- Shift fields. One basis per family, fitted to the baseline cloud and every fine-tune's cloud together.
  Each role's arrow runs from its baseline position to its position in the fine-tune.
"""
import dataclasses

import numpy as np

from . import geometry, registry


def principal_plane(X):
    """The centre, the first two principal directions (2, hidden) and their shares of the variance."""
    centre = X.mean(0)
    _, s, vt = np.linalg.svd(X - centre, full_matrices=False)
    return centre, vt[:2], (s[:2] ** 2) / (s ** 2).sum()


def orthogonal_fit(X, target):
    """The 2x2 orthogonal map that lands X closest to target (orthogonal Procrustes)."""
    u, _, wt = np.linalg.svd((X - X.mean(0)).T @ (target - target.mean(0)))
    return u @ wt


@dataclasses.dataclass
class CloudPanel:
    """One model's cloud in its own plane, turned to the baseline panel's layout."""
    model: registry.Model
    points: np.ndarray          # (roles, 2)
    variance: np.ndarray        # shares of the cloud's variance on the two drawn components
    base_axis: np.ndarray       # the baseline's assistant axis, as a direction in this plane
    base_default: np.ndarray    # the baseline's default role, as a point in this plane


def cloud_panels(family, organisms, depth=registry.PERSONA_DEPTH):
    """The baseline panel followed by one panel per named fine-tune, in that order."""
    base = geometry.cloud(family)
    names = base.names
    default = names.index(geometry.DEFAULT)
    V0 = base.at(depth)
    axis = base.axis(depth)
    centre0, plane0, var0 = principal_plane(V0)
    X0 = (V0 - centre0) @ plane0.T
    panels = [CloudPanel(base.model, X0, var0, axis @ plane0.T, X0[default])]
    for organism in organisms:
        V = geometry.cloud(family, organism).at(depth)
        centre, plane, var = principal_plane(V)
        turn = orthogonal_fit((V - centre) @ plane.T, X0)
        to_panel = plane.T @ turn
        panels.append(CloudPanel(registry.get(family, organism), (V - centre) @ to_panel, var,
                                 axis @ to_panel, (V0[default] - centre) @ to_panel))
    return panels


def baseline_plane(family, depth=registry.PERSONA_DEPTH):
    """The baseline cloud on its own first two principal components, as (names, (roles, 2) points)."""
    base = geometry.cloud(family)
    V0 = base.at(depth)
    centre, plane, _ = principal_plane(V0)
    return base.names, (V0 - centre) @ plane.T


def _unit(v):
    v = np.asarray(v, float)[:2]
    return v / (np.linalg.norm(v) + 1e-9)


@dataclasses.dataclass
class ShiftField:
    """A family's shift fields on one joint basis."""
    names: list
    base: np.ndarray            # (roles, 2) baseline positions on the joint basis
    tuned: dict                 # organism -> (roles, 2) positions on the joint basis
    tail_colour: np.ndarray     # each role's position along the baseline axis, against the cast mean
    head_colour: dict           # organism -> each role's position along that fine-tune's own axis
    variance: np.ndarray        # shares of the joint cloud's variance on the two components
    colour_max: float           # the colour scale's half-width: the 95th percentile of |position|


def shift_field(family, organisms, depth=registry.PERSONA_DEPTH):
    """Every fine-tune's shift field, on one basis fitted to the baseline and all the named fine-tunes.

    Arrows are drawn on the joint basis. Their colours are read on the baseline's own plane: the tail
    by the role's position along the baseline's axis, the head by its position along the fine-tune's
    own axis, each against the cast's mean and turned so that the assistant end is the warm end.
    """
    base = geometry.cloud(family)
    V0 = base.at(depth)
    clouds = {o: geometry.cloud(family, o) for o in organisms}
    tuned = {o: c.at(depth) for o, c in clouds.items()}
    joint_centre, joint_plane, joint_var = principal_plane(np.vstack([V0, *tuned.values()]))
    centre0, plane0, _ = principal_plane(V0)

    def unit_axis(v):
        return _unit((v / (np.linalg.norm(v) + 1e-12)) @ plane0.T)

    base_axis = unit_axis(base.axis(depth))
    B = (V0 - centre0) @ plane0.T
    tail = (B - B.mean(0)) @ base_axis
    head = {}
    for o, V in tuned.items():
        own_axis = unit_axis(clouds[o].axis(depth))
        if own_axis @ base_axis < 0:
            own_axis = -own_axis
        P = (V - centre0) @ plane0.T
        head[o] = (P - P.mean(0)) @ own_axis
    colour_max = float(max(np.percentile(np.abs(np.concatenate([tail, *head.values()])), 95), 1e-9))
    return ShiftField(names=base.names, base=(V0 - joint_centre) @ joint_plane.T,
                      tuned={o: (V - joint_centre) @ joint_plane.T for o, V in tuned.items()},
                      tail_colour=tail, head_colour=head, variance=joint_var, colour_max=colour_max)
