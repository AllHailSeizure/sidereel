"""Presentation names preserve authored spelling and leave data identifiers alone."""
from simulations.star_system.display_names import display_name
from simulations.star_system.player import run_caption


def test_display_name_uses_recorded_name_catalog_and_unknown_id():
    assert display_name('sun') == 'Sun'
    assert display_name('visitor', {'visitor': {'name': 'Passing Visitor'}}) == 'Passing Visitor'
    assert display_name('unknown-body') == 'unknown-body'


def test_caption_uses_custom_recorded_name_without_changing_variable():
    variable = dict(body='visitor', parameter='speed', value=2, unit='AU/Julian_year')
    run = dict(variable=variable, bodies=[dict(id='visitor', name='Visitor')])
    assert run_caption(run) == 'Visitor speed: 2 AU/yr'
    assert variable['body'] == 'visitor'


def test_capture_message_uses_frame_names_and_preserves_body_ids():
    from types import SimpleNamespace

    import numpy as np

    from simulations.star_system.core import G
    from simulations.star_system.experiment_file import _trajectory_watch

    frames = [SimpleNamespace(
        time=time, body_ids=('sun', 'visitor'),
        body_specs=(SimpleNamespace(name='Sun'), SimpleNamespace(name='Visitor')),
        masses=np.array([.75 / G, .25 / G]),
        r=np.array([[0., 0.], [1., 0.]]),
        v=np.array([[0., 0.], [speed, 0.]]),
    ) for time, speed in [(0., 2.), (1., .5)]]
    event = _trajectory_watch(frames, {'capture'}, 'sun')[0]
    assert event['message'] == 'Visitor captured by Sun'
    assert event['bodies'] == ['visitor', 'sun']


def test_stop_contact_names_reach_inspector_status_and_export_notes():
    from simulations.star_system.collisions import advance_prepared
    from simulations.star_system.initialization import build_system
    from simulations.star_system.inspector import sections
    from simulations.star_system.model import BodySpec, InitialBody, InitialSetup
    from simulations.star_system.player import run_notes

    setup = InitialSetup('Contact', (
        InitialBody('jupiter', BodySpec('Jupiter', 'planet', 1e-14, .1), (-1., 0.), (10., 0.)),
        InitialBody('visitor', BodySpec('Visitor', 'planet', 2e-14, .1), (1., 0.), (0., 0.)),
    ), .2, collision_mode='stop_on_contact')
    event = advance_prepared(build_system(setup)).prepared.events[-1]
    assert event.parent_ids == ('jupiter', 'visitor')
    assert 'Jupiter and Visitor met' in event.message
    run = dict(status='halted', reason=event.message, events=[dict(
        time=event.time, kind='collision', bodies=list(event.parent_ids), message=event.message)],
        bodies=[dict(id=body.id, name=body.spec.name) for body in setup.bodies])
    status, events, *_ = sections(run, 'Contact')
    assert any('Jupiter and Visitor met' in row.text for row in status.rows)
    assert any('Jupiter and Visitor met' in row.text for row in events.rows)
    assert any('Jupiter and Visitor met' in note for note in run_notes(run))
