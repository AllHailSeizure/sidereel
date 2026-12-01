"""Yoshida force sampling and accepted step time."""
import numpy as np
import pytest

from simulations.star_system.core import System


def _single(velocity, dt, time, position=(0., 0.)):
    return System(np.array([1.]), np.array([position], dtype=float), np.array([velocity], dtype=float), dt, time)


def test_time_dependent_force_sees_the_signed_yoshida_stages():
    system = _single((0., 0.), 1.0, 0.0)
    times = []

    def acceleration(trial):
        times.append(trial.time)
        return np.array([[trial.time, 0.]])

    system.external_acceleration = acceleration
    system.step()

    outer_weight = 1.0 / (2.0 - np.cbrt(2.0))
    earlier_stage = 1.0 - outer_weight
    np.testing.assert_allclose(times, [0., outer_weight, outer_weight, earlier_stage, earlier_stage, 1.], rtol=1e-13)
    np.testing.assert_allclose(system.r, [[1. / 6., 0.]], rtol=1e-13)
    np.testing.assert_allclose(system.v, [[0.5, 0.]], rtol=1e-13)
    assert system.time == 1.0


def test_invalid_force_at_stage_time_preserves_the_accepted_state():
    system = _single((3., 4.), 0.5, 2.0, position=(1., 2.))

    def acceleration(trial):
        assert system.time == 2.0
        return np.array([[0.0 if trial.time == system.time else np.nan, 0.]])

    system.external_acceleration = acceleration
    with pytest.raises(ValueError, match='Outside pull produced a nonfinite'):
        system.step()
    assert system.time == 2.0
    np.testing.assert_array_equal(system.r, [[1., 2.]])
    np.testing.assert_array_equal(system.v, [[3., 4.]])


def test_underflowing_step_raises_and_preserves_position_and_time():
    system = _single((1., 0.), 1e-17, 1.0)
    position = system.r.copy()
    velocity = system.v.copy()
    masses = system.masses.copy()
    with pytest.raises(ValueError):
        system.step()
    assert system.time == 1.0
    assert system.dt == 1e-17
    np.testing.assert_array_equal(system.r, position)
    np.testing.assert_array_equal(system.v, velocity)
    np.testing.assert_array_equal(system.masses, masses)


def test_overflowing_stationary_step_raises_and_preserves_finite_time():
    system = _single((0., 0.), 1e308, 1e308)
    position = system.r.copy()
    with pytest.raises(ValueError):
        system.step()
    assert system.time == 1e308
    assert np.isfinite(system.time)
    np.testing.assert_array_equal(system.r, position)


def test_ordinary_single_body_drift_advances_clock_and_position():
    system = _single((1., 0.), 0.01, 0.0)
    system.step()
    assert system.time == 0.01
    assert system.r[0, 0] > 0
