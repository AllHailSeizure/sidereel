"""Opt-in 1PN precession and 2.5PN inspiral, off unless the policy is enabled."""
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from simulations.star_system.collisions import advance_prepared
from simulations.star_system.core import G, System
from simulations.star_system.experiment_file import empty_experiment, main
from simulations.star_system.initialization import build_system
from simulations.star_system.model import BodySpec, InitialBody, InitialSetup, RelativisticPolicy
from simulations.star_system.persistence import load_setup, save_setup, setup_digest
from simulations.star_system.scenarios import get_scenario
from simulations.star_system.relativity import (
    SPEED_OF_LIGHT, peters_coalescence_time, peters_semi_major_decay, relativistic_context, schwarzschild_perihelion_advance,
)

# NASA planetary fact sheet values used for the classic GR perihelion.
MERCURY_A = 0.38709893
MERCURY_E = 0.20563069
_ARCSEC = (180.0 / math.pi) * 3600.0
_COMPACT_SEPARATION = 1.0e-5
_COMPACT_SPEED = math.sqrt(2.0 * G / _COMPACT_SEPARATION)
_COMPACT_GRAVITY = (_COMPACT_SPEED / SPEED_OF_LIGHT) ** 2
_COMPACT_ETA = 0.25
_COMPACT_TANGENTIAL = math.sqrt((1.0 - (4.0 + 2.0 * _COMPACT_ETA) * _COMPACT_GRAVITY)
                                / (1.0 - (1.0 + 3.0 * _COMPACT_ETA) * _COMPACT_GRAVITY))
_COMPACT_PERIOD = 2.0 * math.pi * _COMPACT_SEPARATION / (_COMPACT_SPEED * _COMPACT_TANGENTIAL)


def _compact_bodies(center=0.0):
    return tuple(InitialBody(
        key, BodySpec(key.upper(), 'star', 1.0, 1.0e-8),
        (center + side * _COMPACT_SEPARATION / 2.0, 0.0),
        (0.0, side * _COMPACT_SPEED * _COMPACT_TANGENTIAL / 2.0),
    ) for key, side in (('a', -1), ('b', 1)))


def _reference_radius_change(elapsed, steps_per_orbit):
    """Independent RK4 in polar relative coordinates, scaled by the initial radius and Newtonian speed."""
    g, eta = _COMPACT_GRAVITY, _COMPACT_ETA

    def derivatives(state):
        radius, radial_speed, tangential_speed = state
        speed2 = radial_speed**2 + tangential_speed**2
        potential = 1.0 / radius
        # Radial and tangential components of Blanchet (2014), equation (203).
        radial_1pn = g * potential**2 * ((4.0 + 2.0 * eta) * potential - (1.0 + 3.0 * eta) * speed2
                                         + (4.0 - 0.5 * eta) * radial_speed**2)
        tangential_1pn = g * potential**2 * (4.0 - 2.0 * eta) * radial_speed * tangential_speed
        radiation = 1.6 * eta * g**2.5 * potential**3
        radial_2p5pn = radiation * radial_speed * (2.0 * speed2 + (8.0 / 3.0) * potential)
        tangential_2p5pn = -radiation * tangential_speed * (speed2 + 3.0 * potential)
        return np.array((radial_speed,
                         tangential_speed**2 * potential - potential**2 + radial_1pn + radial_2p5pn,
                         -radial_speed * tangential_speed * potential + tangential_1pn + tangential_2p5pn))

    steps = math.ceil(steps_per_orbit * elapsed / _COMPACT_PERIOD)
    h = elapsed * _COMPACT_SPEED / (_COMPACT_SEPARATION * steps)
    state = np.array([1.0, 0.0, _COMPACT_TANGENTIAL])
    for _ in range(steps):
        k1 = derivatives(state)
        k2 = derivatives(state + 0.5 * h * k1)
        k3 = derivatives(state + 0.5 * h * k2)
        k4 = derivatives(state + h * k3)
        state += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return state[0] - 1.0


def _radius_change(start, end):
    initial = np.linalg.norm(start[1] - start[0])
    return (np.linalg.norm(end[1] - end[0]) - initial) / initial


def _arcsec_per_century(radians_per_year):
    return radians_per_year * 100.0 * _ARCSEC


def _eccentricity_angle(system):
    delta = system.r[1] - system.r[0]
    velocity = system.v[1] - system.v[0]
    distance = np.linalg.norm(delta)
    mu = G * float(system.masses[0] + system.masses[1])
    eccentricity = (np.dot(velocity, velocity) * delta - np.dot(velocity, delta) * velocity) / mu - delta / distance
    return math.atan2(float(eccentricity[1]), float(eccentricity[0]))


def _mercury_system(divisor):
    mu = G * 1.0
    perihelion = MERCURY_A * (1.0 - MERCURY_E)
    speed = math.sqrt(mu * (2.0 / perihelion - 1.0 / MERCURY_A))
    masses = np.array([1.0, 0.0])
    position = np.zeros((2, 3))
    velocity = np.zeros((2, 3))
    position[1, 0] = perihelion
    velocity[1, 1] = speed
    period = 2.0 * math.pi * math.sqrt(MERCURY_A ** 3 / mu)
    return System(masses, position, velocity, period / divisor), period


def _advance_angle(policy, divisor, orbits):
    system, period = _mercury_system(divisor)
    setup = InitialSetup('Mercury', (
        InitialBody('sun', BodySpec('Sun', 'star', 1.0, 0.00465047), (0., 0., 0.), (0., 0., 0.)),
        InitialBody('mercury', BodySpec('Mercury', 'particle', 0.0, None), (1., 0., 0.), (0., 1., 0.)),
    ), system.dt, relativistic=policy)
    start = _eccentricity_angle(system)
    steps = int(round(orbits * period / system.dt))
    with relativistic_context(setup):
        system.step(steps)
    elapsed = steps * system.dt
    return (_eccentricity_angle(system) - start) / elapsed, elapsed


def test_mercury_formula_is_about_43_arcsec_per_century():
    advance = schwarzschild_perihelion_advance(MERCURY_A, MERCURY_E, 1.0)
    period = 2.0 * math.pi * math.sqrt(MERCURY_A ** 3 / G)
    arcsec = _arcsec_per_century(advance / period)
    assert arcsec == pytest.approx(42.98, abs=0.02)
    assert arcsec == pytest.approx(43.0, abs=0.1)


def test_mercury_orbit_precesses_only_when_the_module_is_on():
    divisor, orbits = 600, 12
    off, _elapsed = _advance_angle(RelativisticPolicy(), divisor, orbits)
    on, _elapsed = _advance_angle(RelativisticPolicy(enabled=True), divisor, orbits)
    measured = _arcsec_per_century(on - off)
    analytic = _arcsec_per_century(
        schwarzschild_perihelion_advance(MERCURY_A, MERCURY_E, 1.0)
        / (2.0 * math.pi * math.sqrt(MERCURY_A ** 3 / G)))
    assert measured == pytest.approx(analytic, abs=0.05)
    assert measured == pytest.approx(43.0, abs=0.1)
    assert abs(_arcsec_per_century(off)) > abs(measured) * 0.01


def _circular_binary(separation):
    mu = G * 2.0
    speed = math.sqrt(mu / separation) / 2.0
    masses = np.array([1.0, 1.0])
    position = np.array([[-separation / 2.0, 0.0, 0.0], [separation / 2.0, 0.0, 0.0]])
    velocity = np.array([[0.0, -speed, 0.0], [0.0, speed, 0.0]])
    period = 2.0 * math.pi * math.sqrt(separation ** 3 / mu)
    return System(masses, position, velocity, period / 200.0), period


def _semi_major(system):
    delta = system.r[0] - system.r[1]
    velocity = system.v[0] - system.v[1]
    distance = float(np.linalg.norm(delta))
    mu = G * float(np.sum(system.masses))
    energy = 0.5 * float(np.dot(velocity, velocity)) - mu / distance
    return -mu / (2.0 * energy)


def test_peters_coalescence_time_matches_the_orbit_averaged_decay():
    separation = 1.0e-5
    decay = peters_semi_major_decay(separation, 1.0, 1.0)
    lifetime = peters_coalescence_time(separation, 1.0, 1.0)
    assert decay < 0.0
    assert separation / (4.0 * abs(decay)) == pytest.approx(lifetime)


def test_radiation_reaction_inspiral_matches_the_peters_time():
    separation = 1.0e-5
    system, period = _circular_binary(separation)
    orbits = 20
    setup = InitialSetup('Pair', (
        InitialBody('a', BodySpec('A', 'star', 1.0, 1.0e-8), (-separation / 2.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
        InitialBody('b', BodySpec('B', 'star', 1.0, 1.0e-8), (separation / 2.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ), system.dt, relativistic=RelativisticPolicy(enabled=True, conservative=False, radiation=True))
    start = _semi_major(system)
    steps = int(round(orbits * period / system.dt))
    with relativistic_context(setup):
        system.step(steps)
    elapsed = steps * system.dt
    decay = (_semi_major(system) - start) / elapsed
    assert decay == pytest.approx(peters_semi_major_decay(start, 1.0, 1.0), rel=0.01)
    assert start / (4.0 * abs(decay)) == pytest.approx(peters_coalescence_time(start, 1.0, 1.0), rel=0.01)
    assert system.r.shape[1] == 3


def test_combined_model_inspirals_and_converges_with_timestep_refinement():
    orbits = 8
    elapsed = orbits * _COMPACT_PERIOD
    reference = _reference_radius_change(elapsed, 800)
    assert _reference_radius_change(elapsed, 400) == pytest.approx(reference, abs=5e-12)
    peters = peters_semi_major_decay(_COMPACT_SEPARATION, 1.0, 1.0) * elapsed / _COMPACT_SEPARATION
    assert reference == pytest.approx(peters, rel=0.02)

    errors = []
    for steps_per_orbit in (125, 250, 500):
        setup = InitialSetup('Compact binary', _compact_bodies(), _COMPACT_PERIOD / steps_per_orbit,
                             relativistic=RelativisticPolicy(enabled=True))
        control = replace(setup, relativistic=RelativisticPolicy(enabled=True, radiation=False))
        changes = []
        for model in (setup, control):
            system = build_system(model).system
            start = system.r.copy()
            with relativistic_context(model):
                system.step(orbits * steps_per_orbit)
            changes.append(_radius_change(start, system.r))
        combined, conservative = changes
        assert combined < 0.0
        assert combined == pytest.approx(reference, rel=0.01)
        assert abs(conservative) < abs(reference) * 0.01
        errors.append(abs(combined - reference))
    assert errors[1] < 0.1 * errors[0]
    assert errors[2] < 0.1 * errors[1]


@pytest.mark.parametrize('collision', [None, 'perfect_merge'])
def test_experiment_build_inspirals_a_compact_binary(tmp_path, collision):
    document = empty_experiment()
    document['dimensions'] = 2
    world = document['worlds'][0]
    world['bodies'] = {'catalog': ['sun'], 'new': [
        dict(id=body.id, name=body.spec.name, kind=body.spec.kind, mass=body.spec.mass,
             radius=body.spec.radius, r=body.r, v=body.v)
        for body in _compact_bodies(center=100.0)
    ]}
    world['physics'].update(relativistic_corrections=True, collision=collision)
    document['experiment']['fixed_duration'] = {'years': 8 * _COMPACT_PERIOD}
    source = tmp_path / 'compact.json'
    source.write_text(json.dumps(document), encoding='utf-8')

    assert main(['--build', str(source)]) == 0
    playback = json.loads(source.with_suffix('.sidereel').read_text(encoding='utf-8'))
    run = playback['runs'][0]
    assert run['status'] == 'complete'
    assert playback['physics']['relativistic_corrections'] is True
    assert 'implicit velocity kick' in playback['physics']['note']

    def pair(sample):
        return np.array([sample['r'][sample['ids'].index(key)] for key in ('a', 'b')])

    change = _radius_change(pair(run['samples'][0]), pair(run['samples'][-1]))
    # The builder selects its own step and may finish slightly past the request.
    reference = _reference_radius_change(run['duration_years'], 800)
    assert change == pytest.approx(reference, rel=0.03)


def test_unresolved_velocity_kick_preserves_the_whole_step():
    body = InitialBody('test', BodySpec('Test', 'star', 1.0, 1e-8), (0., 0.), (1., 0.))
    setup = InitialSetup('Test', (body,), 1.0, relativistic=RelativisticPolicy(enabled=True))
    system = build_system(setup).system
    start_r, start_v = system.r.copy(), system.v.copy()
    # A strongly velocity-dependent extra force makes the fixed-point iteration diverge.
    system.external_acceleration = lambda state: 100.0 * (state.v + 1.0)
    with relativistic_context(setup), pytest.raises(ValueError, match='endpoint kick unresolved'):
        system.step()
    np.testing.assert_array_equal(system.r, start_r)
    np.testing.assert_array_equal(system.v, start_v)
    assert system.time == 0.0


def test_advance_prepared_applies_the_module_on_a_three_dimensional_step():
    separation = 0.2
    speed = math.sqrt(G * 1.0 / separation)
    bare = InitialSetup('Bare', (
        InitialBody('sun', BodySpec('Sun', 'star', 1.0, 0.00465047), (0., 0., 0.), (0., 0., 0.)),
        InitialBody('rock', BodySpec('Rock', 'planet', 1.0e-6, 1.0e-5), (separation, 0., 0.05), (0., speed, 0.)),
    ), 1.0e-4)
    enabled = InitialSetup('Enabled', bare.bodies, bare.dt, relativistic=RelativisticPolicy(enabled=True))
    plain = build_system(bare)
    corrected = build_system(enabled)
    for _ in range(30):
        advance_prepared(plain)
        advance_prepared(corrected)
    assert plain.system.r.shape[1] == 3
    assert np.max(np.abs(plain.system.r - corrected.system.r)) > 1.0e-12
    assert corrected.setup.relativistic.enabled is True


def test_disabled_relativistic_policy_is_omitted_and_an_enabled_one_round_trips(tmp_path):
    base = get_scenario('sun-earth-jupiter')
    assert setup_digest(replace(base, relativistic=RelativisticPolicy())) == setup_digest(base)
    enabled = replace(base, relativistic=RelativisticPolicy(enabled=True, conservative=True, radiation=False))
    path = tmp_path / 'on.json'
    save_setup(enabled, path)
    assert load_setup(path).relativistic == enabled.relativistic
    document = json.loads(path.read_text())
    assert document['setup']['relativistic']['enabled'] is True
    assert document['setup']['relativistic']['radiation'] is False
    plain = tmp_path / 'off.json'
    save_setup(base, plain)
    assert 'relativistic' not in json.loads(plain.read_text())['setup']
    document['setup']['relativistic']['enabled'] = False
    rejected = tmp_path / 'rejected.json'
    rejected.write_text(json.dumps(document))
    with pytest.raises(ValueError, match='enabled model'):
        load_setup(rejected)
