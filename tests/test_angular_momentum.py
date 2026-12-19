"""The Newtonian orbital angular-momentum diagnostic in 2D and 3D."""

import numpy as np
import pytest

from sidereel.core import G, System


def test_planar_angular_momentum_preserves_the_legacy_signed_z():
    system = System(
        np.array([1., .1]), np.array([[0., 0.], [2., 0.]]),
        np.array([[0., 0.], [0., -3.]]), .001,
    )
    assert system.invariants()[2] == pytest.approx(-.6)
    np.testing.assert_allclose(system.angular_momentum_vector(), [0., 0., -.6])


@pytest.mark.parametrize(('eccentricity', 'radial', 'tangent', 'normal'), [
    pytest.param(0., (0., 1., 0.), (0., 0., 1.), (1., 0., 0.), id='polar'),
    pytest.param(.3, (1., 1., 0.), (-1., 1., 2.), (1., -1., 1.), id='inclined-eccentric'),
])
def test_isolated_newtonian_orbit_preserves_full_angular_momentum(eccentricity, radial, tangent, normal):
    star, planet, semi_major = 1., .001, 1.
    total = star + planet
    mu = G * total
    period = 2 * np.pi * np.sqrt(semi_major**3 / mu)
    r_relative = semi_major * (1 - eccentricity) * np.asarray(radial) / np.linalg.norm(radial)
    speed = np.sqrt(mu / semi_major * (1 + eccentricity) / (1 - eccentricity))
    v_relative = speed * np.asarray(tangent) / np.linalg.norm(tangent)
    # Use the barycentric two-body solution (both bodies move and carry L).
    fractions = np.array([-planet, star]) / total
    system = System(np.array([star, planet]), np.outer(fractions, r_relative),
                    np.outer(fractions, v_relative), period / 600)

    magnitude = (star * planet / total) * np.sqrt(mu * semi_major * (1 - eccentricity**2))
    expected = magnitude * np.asarray(normal) / np.linalg.norm(normal)
    np.testing.assert_allclose(system.angular_momentum_vector(), expected, rtol=1e-13, atol=magnitude * 1e-14)
    assert system.invariants()[2] == pytest.approx(expected[2], abs=magnitude * 1e-14)
    if eccentricity == 0.:
        assert system.invariants()[2] == 0.  # The old scalar alone sees no angular momentum.

    worst = 0.
    for _ in range(300):
        system.step(20)
        error = np.linalg.norm(system.angular_momentum_vector() - expected) / magnitude
        worst = max(worst, error)
    print(f'e={eccentricity}: 10-orbit peak relative angular momentum vector error {worst:.3e}')
    assert worst < 1e-11
