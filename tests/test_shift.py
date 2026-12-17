"""The single-shift quantities on clouds whose answer is known."""
import numpy as np

from breaking_character import shift


def test_a_common_drift_is_all_shift():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(20, 8))
    tuned = base + np.arange(8.0)
    assert np.isclose(shift.energy_share(base, tuned), 1.0)
    assert np.allclose(shift.role_agreement(base, tuned), 1.0)


def test_opposite_drifts_carry_no_shift():
    base = np.zeros((2, 3))
    tuned = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
    assert np.isclose(shift.energy_share(base, tuned), 0.0)


def test_independent_drifts_share_about_one_over_n():
    rng = np.random.default_rng(0)
    base = np.zeros((50, 4000))
    tuned = rng.normal(size=base.shape)
    assert abs(shift.energy_share(base, tuned) - shift.chance_share(50)) < 0.005
