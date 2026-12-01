"""Scenario/value names and event lines use authored bases without Qt."""
import pytest

from simulations.star_system.inspector import event_line
from simulations.star_system.player import run_caption, run_label


@pytest.mark.parametrize('value,percent', [(5e-7, 50), (1e-6, 100), (1.2999999999999998e-6, 130)])
@pytest.mark.parametrize('shape', ['dict', 'list'])
def test_scenario_base_and_rounding(value, percent, shape):
    body = dict(id='visitor', name='Visitor', mass=1e-6)
    bodies = dict(catalog=['sun'], new=[body]) if shape == 'dict' else ['sun', body]
    experiment = dict(worlds=[dict(name='Base flyby', bodies=[dict(body, mass=2e-6)]),
                              dict(name='+ Tides', bodies=bodies)])
    # Recorded bodies already have the swept mass; they are not the base.
    run = dict(variable=dict(body='visitor', parameter='mass', value=value), bodies=[dict(body, mass=value)])
    assert run_label('+ Tides', run, experiment) == f'+ Tides @ {percent}% Visitor mass'
    assert run_caption(run, experiment, '+ Tides') == f'{percent}% Visitor mass'


def test_no_variable_and_fallback():
    assert run_label('Base flyby', {}) == 'Base flyby'
    run = dict(variable=dict(body='visitor', parameter='mass', value=1.2999999999999998e-6),
               bodies=[dict(id='visitor', name='Visitor')])
    assert run_label('+ Gas drag', run) == '+ Gas drag @ 1.3e-06 solar masses Visitor mass'


@pytest.mark.parametrize(('kind', 'bodies', 'subject'), [
    ('capture', ['visitor', 'jupiter'], 'Visitor captured by Jupiter'),
    ('capture', ['visitor', 'host'], 'Visitor captured by Giant'),
    ('capture', ['visitor'], 'Visitor'),
    ('close_encounter', ['visitor', 'jupiter'], 'Visitor'),
])
def test_event_line_names_the_capture_host_when_recorded(kind, bodies, subject):
    run = dict(variable=dict(body='visitor', parameter='mass', value=.5, unit='scale'),
               bodies=[dict(id='visitor', name='Visitor'), dict(id='host', name='Giant')])
    event = dict(time=.8536000000000001, kind=kind, bodies=bodies)
    assert event_line(event, '+ Tides', run) == f'{subject} • 0.85 yr • + Tides @ 50% Visitor mass'


def test_missing_base_does_not_use_swept_catalog_mass():
    run = dict(variable=dict(body='sun', parameter='mass', value=1.3), bodies=[dict(id='sun', mass=1.3)])
    experiment = dict(worlds=[dict(name='Custom Sun', bodies=[dict(id='sun')])])
    assert run_label('Custom Sun', run, experiment) == 'Custom Sun @ 1.3 solar masses Sun mass'


def test_variable_metadata_can_come_from_experiment():
    experiment = dict(experiment=dict(independent_variable=dict(body='visitor', parameter='mass')),
                      worlds=[dict(name='Base flyby', bodies=[dict(id='visitor', name='Visitor', mass=1e-6)])])
    assert run_label('Base flyby', dict(variable=dict(value=5e-7)), experiment) == 'Base flyby @ 50% Visitor mass'


def test_normalized_catalog_world_with_no_custom_bodies():
    experiment = dict(worlds=[dict(name='Base', bodies=dict(catalog=['sun'], new=None))])
    run = dict(variable=dict(body='sun', parameter='mass', value=1.3))
    assert run_label('Base', run, experiment) == 'Base @ 130% Sun mass'
