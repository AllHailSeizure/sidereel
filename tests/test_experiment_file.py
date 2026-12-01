"""CLI experiment files: a blank JSON template and a .sidereel playback file."""
import hashlib
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from simulations.star_system.experiment_file import main


def _write(path, *, dimensions=2, bodies=('sun', 'earth', 'jupiter'), collision=None,
           tides=False, drag=False, relativistic=False, mass_loss=False, outside=None, body_detail=None, lasting_tides=None, variable=None, years=0.01,
           scan=None, watch=(), custom=None):
    document = {
        'schema': 'sidereel-experiment-v1',
        'dimensions': dimensions,
        'bodies': {'catalog': list(bodies), 'new': custom},
        'physics': {
            'collision': collision, 'tides': tides, 'gas_dust_drag': drag,
            'body_detail': body_detail, 'lasting_tides': lasting_tides,
            'relativistic_corrections': relativistic, 'stellar_mass_loss': mass_loss, 'outside_pulls': outside,
        },
        'experiment': {
            'independent_variable': variable,
            'fixed_duration': None if scan is not None else {'years': years},
            'open_scan': scan,
            'watch_for': list(watch),
        },
    }
    path.write_text(json.dumps(document), encoding='utf-8')
    return path


def _build(tmp_path, **kwargs):
    source = _write(tmp_path / 'experiment.json', **kwargs)
    assert main(['--build', str(source)]) == 0
    output = tmp_path / 'experiment.sidereel'
    assert output.is_file()
    return json.loads(output.read_text(encoding='utf-8')), output


def _refuse(tmp_path, capsys, **kwargs):
    source = _write(tmp_path / 'experiment.json', **kwargs)
    assert main(['--build', str(source)]) == 2
    assert not (tmp_path / 'experiment.sidereel').exists()
    return capsys.readouterr().err


def test_new_writes_every_section_blank_and_in_order(tmp_path):
    path = tmp_path / 'blank.json'
    assert main(['--new', str(path)]) == 0
    document = json.loads(path.read_text(encoding='utf-8'))
    assert list(document) == ['schema', 'dimensions', 'worlds', 'experiment']
    assert 'gravity_model' not in document
    assert document['schema'] == 'sidereel-experiment-v1'
    assert document['dimensions'] is None
    assert list(document['worlds'][0]['bodies']) == ['catalog', 'new']
    assert document['worlds'][0]['bodies'] == {'catalog': [], 'new': None}
    assert list(document['worlds'][0]['physics']) == [
        'collision', 'tides', 'gas_dust_drag', 'relativistic_corrections', 'stellar_mass_loss', 'outside_pulls', 'body_detail', 'lasting_tides']
    assert document['worlds'][0]['physics'] == {
        'collision': None, 'tides': None, 'gas_dust_drag': None,
        'relativistic_corrections': None, 'stellar_mass_loss': None, 'outside_pulls': None, 'body_detail': None, 'lasting_tides': None}
    assert list(document['experiment']) == [
        'independent_variable', 'fixed_duration', 'open_scan', 'watch_for', 'sample_stride', 'max_recording_mib']
    assert document['experiment'] == {
        'independent_variable': None, 'fixed_duration': None, 'open_scan': None, 'watch_for': [],
        'sample_stride': 1, 'max_recording_mib': 256}


def test_new_refuses_to_overwrite(tmp_path, capsys):
    path = tmp_path / 'experiment.json'
    assert main(['--new', str(path)]) == 0
    original = path.read_text(encoding='utf-8')
    assert main(['--new', str(path)]) == 2
    assert 'already exists' in capsys.readouterr().err
    assert path.read_text(encoding='utf-8') == original


def test_sidereel_new_does_not_open_the_desktop(tmp_path, monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError('desktop opened')

    monkeypatch.setattr('simulations.star_system.desktop.QApplication', boom)
    from simulations.star_system.desktop import main as desktop_main
    path = tmp_path / 'experiment.json'
    assert desktop_main(['--new', str(path)]) == 0
    assert json.loads(path.read_text(encoding='utf-8'))['schema'] == 'sidereel-experiment-v1'


def test_sidereel_cli_build_writes_the_playback_file(tmp_path):
    source = _write(tmp_path / 'experiment.json', bodies=('sun', 'earth'), years=0.005)
    from simulations.star_system.__main__ import main as cli_main
    assert cli_main(['--build', str(source)]) == 0
    playback = json.loads((tmp_path / 'experiment.sidereel').read_text(encoding='utf-8'))
    assert playback['schema'] == 'sidereel-playback-v1'
    assert playback['encoding'] == 'json'
    assert playback['source_name'] == 'experiment.json'


@pytest.mark.parametrize('key', ['sample_stride', 'max_recording_mib'])
@pytest.mark.parametrize('value', [None, True, 0, -1, 1.5])
def test_build_validates_optional_recording_settings(tmp_path, capsys, key, value):
    source = _write(tmp_path / 'invalid-output.json')
    document = json.loads(source.read_text())
    document['experiment'][key] = value
    source.write_text(json.dumps(document))
    assert main(['--build', str(source)]) == 2
    assert f'experiment.{key} must be a positive integer' in capsys.readouterr().err
    assert not source.with_suffix('.sidereel').exists()


@pytest.mark.parametrize('formation', [False, True], ids=['calculation', 'formation'])
def test_sparse_build_watches_discarded_macro_states(tmp_path, monkeypatch, formation):
    from simulations.star_system import formation as formation_module, recording

    source = _write(tmp_path / 'watch.json', dimensions=3, bodies=('sun',), years=.035,
                    tides=formation, watch=('capture', 'escape'), custom=[
                        dict(id='probe', name='Probe', mass=1e-7, radius=1e-5, r=[10., 0., 0.], v=[0., 3., 0.]),
                    ])
    module = formation_module if formation else recording
    advance_prepared = module.advance_prepared

    def change_binding(prepared, **kwargs):
        outcome = advance_prepared(prepared, **kwargs)
        system = outcome.prepared.system
        speed = 1. if system.time == .01 else 3.
        system.v[1] = system.v[0] + [0., speed, 0.]
        return outcome

    monkeypatch.setattr(module, 'advance_prepared', change_binding)
    assert main(['--build', str(source)]) == 0
    output = source.with_suffix('.sidereel')
    dense, = json.loads(output.read_text())['runs']

    document = json.loads(source.read_text())
    document['experiment'].update(sample_stride=10, max_recording_mib=1)
    source.write_text(json.dumps(document))
    assert main(['--build', str(source)]) == 0
    playback = json.loads(output.read_text())
    sparse, = playback['runs']
    assert sparse['sample_stride'] == playback['experiment']['experiment']['sample_stride'] == 10
    assert playback['experiment']['experiment']['max_recording_mib'] == 1
    assert sparse['samples'] == [dense['samples'][0], dense['samples'][-1]]
    assert sparse['time_end'] == dense['time_end'] == .04
    assert sparse['completed_steps'] == dense['completed_steps'] == 4
    assert sparse['events'] == dense['events']
    assert [(event['kind'], event['time']) for event in sparse['events']] == [('capture', .01), ('escape', .02)]


def test_build_of_a_blank_file_asks_for_dimensions(tmp_path, capsys):
    path = tmp_path / 'experiment.json'
    assert main(['--new', str(path)]) == 0
    assert main(['--build', str(path)]) == 2
    assert 'dimensions' in capsys.readouterr().err
    assert not (tmp_path / 'experiment.sidereel').exists()


def test_new_omits_gravity_model_and_build_does_not_require_it(tmp_path):
    path = tmp_path / 'experiment.json'
    assert main(['--new', str(path)]) == 0
    document = json.loads(path.read_text(encoding='utf-8'))
    assert 'gravity_model' not in document
    assert list(document) == ['schema', 'dimensions', 'worlds', 'experiment']
    document['dimensions'] = 2
    document['worlds'][0]['bodies'] = {'catalog': ['sun', 'earth'], 'new': None}
    document['experiment']['fixed_duration'] = {'years': 0.005}
    path.write_text(json.dumps(document), encoding='utf-8')
    assert main(['--build', str(path)]) == 0
    playback = json.loads((tmp_path / 'experiment.sidereel').read_text(encoding='utf-8'))
    assert playback['runs'][0]['status'] == 'complete'
    assert 'gravity_model' not in playback
    assert 'gravity_model' not in playback['experiment']


def test_build_rejects_a_gravity_model_field(tmp_path, capsys):
    source = _write(tmp_path / 'experiment.json')
    document = json.loads(source.read_text(encoding='utf-8'))
    document['gravity_model'] = 'relativistic'
    source.write_text(json.dumps(document), encoding='utf-8')
    assert main(['--build', str(source)]) == 2
    error = capsys.readouterr().err
    assert 'gravity_model' in error
    assert '#77' in error
    assert 'relativistic_corrections' in error
    assert not (tmp_path / 'experiment.sidereel').exists()


def test_build_rejects_a_malformed_custom_body(tmp_path, capsys):
    error = _refuse(tmp_path, capsys, custom={'name': 'rock'})
    assert 'must be a list' in error
    assert 'bodies.new' in error


def _colored_planet():
    return dict(id='rock7', name='Seven', mass=1e-6, radius=1e-5, color='#123456',
                r=[1., 0., 0.], v=[0., 10., 0.])


@pytest.mark.parametrize(('drag', 'solver'), [(False, 'yoshida'), (True, 'formation')])
def test_build_stores_authored_body_metadata_for_view(tmp_path, drag, solver):
    from simulations.star_system.panel_visuals import body_colors
    from simulations.star_system.player import load_playback

    _, path = _build(tmp_path, dimensions=3, bodies=('sun',), custom=[_colored_planet()], drag=drag)
    playback = load_playback(path)
    run, = playback['runs']
    assert run['solver']['path'] == solver
    assert run['samples'][0]['ids'] == ['sun', 'rock7']
    body = next(body for body in run['bodies'] if body['id'] == 'rock7')
    assert (body['name'], body['color'], body['catalog_key']) == ('Seven', '#123456', None)
    assert body_colors(playback)['Seven'] == '#123456'


@pytest.mark.parametrize('legacy', [False, True], ids=['current', 'legacy'])
def test_formation_checkpoint_retains_body_metadata_for_playback_and_watches(tmp_path, legacy):
    from simulations.star_system.experiment_file import (
        _FormationView, _initial_setup, _setup_for_value, _trajectory_watch, load_experiment,
    )
    from simulations.star_system.formation import FormationExperiment, VelocityChange, load_checkpoint, save_checkpoint
    from simulations.star_system.observatory import formation_run

    source = _write(tmp_path / 'experiment.json', dimensions=3, bodies=('sun',),
                    custom=[_colored_planet()], drag=True)
    experiment = load_experiment(source)
    setup = _setup_for_value(experiment, _initial_setup(experiment), None)
    initial = FormationExperiment(setup, ejection_radius=100.).integrate(.01)
    checkpoint = tmp_path / 'checkpoint.json'
    checkpoint_id = save_checkpoint(initial, checkpoint)
    if legacy:
        document = json.loads(checkpoint.read_text())
        del document['id']
        for body in document['active']:
            body.pop('color', None)
        for sample in document['samples']:
            for body in sample['bodies']:
                body.pop('color', None)
        canonical = json.dumps(document, sort_keys=True, separators=(',', ':'))
        checkpoint_id = document['id'] = hashlib.sha256(canonical.encode()).hexdigest()
        checkpoint.write_text(json.dumps(document))

    restored = load_checkpoint(checkpoint)
    assert restored.checkpoint_id == checkpoint_id
    captured = restored.branch(VelocityChange('rock7', (0., -5., 0.), 'Slow down')).integrate(.01)
    escaped = captured.branch(VelocityChange('rock7', (0., 10., 0.), 'Speed up'))
    color = None if legacy else '#123456'
    assert all((body.name, body.color) == ('Seven', color)
               for sample in escaped.samples for body in sample.bodies if body.id == 'rock7')

    run = formation_run(escaped)
    bodies = {body['id']: body for body in run['bodies']}
    assert (bodies['rock7']['name'], bodies['rock7']['color']) == ('Seven', color)
    assert bodies['sun']['color'] == setup.bodies[0].spec.color
    assert _trajectory_watch([_FormationView(sample) for sample in escaped.samples], {'capture', 'escape'}, 'sun') == [
        {'time': restored.time, 'kind': 'capture', 'bodies': ['rock7', 'sun'], 'message': 'Seven captured by Sun'},
        {'time': captured.time, 'kind': 'escape', 'bodies': ['rock7'], 'message': 'Seven is unbound from Sun.'},
    ]


def _authored_tracer(dimensions=2, **overrides):
    return dict(id='tracer', name='Tracer', kind='particle', mass=0, radius=None,
                r=[1., 0.] + [0.] * (dimensions - 2),
                v=[0., 6.] + [0.] * (dimensions - 2)) | overrides


@pytest.mark.parametrize(('dimensions', 'collision', 'radius'), [
    (2, None, None), (3, 'perfect_merge', 1e-5),
])
def test_build_authored_tracer_receives_gravity_without_feedback(tmp_path, dimensions, collision, radius):
    from simulations.star_system.player import load_playback

    tracer = _authored_tracer(dimensions, radius=radius)
    playback, path = _build(tmp_path, dimensions=dimensions, collision=collision,
                            bodies=('sun',), custom=[tracer])
    assert playback['experiment']['bodies']['new'] == [dict(tracer, color=None)]
    run, = load_playback(path)['runs']
    assert run['status'] == 'complete'
    initial, final = run['samples'][0], run['samples'][-1]
    assert final['ids'] == ['sun', 'tracer']
    assert final['mass'][1] == 0
    assert final['r'][0] == initial['r'][0]
    assert final['v'][0] == initial['v'][0]
    assert final['v'][1][0] < initial['v'][1][0]


@pytest.mark.parametrize(('kind', 'mass', 'message'), [
    ('particle', 1e-9, '.mass must be zero'),
    ('particle', -1e-9, '.mass must be zero'),
    ('planet', 0, '.mass must be a finite number greater than 0'),
])
def test_build_checks_custom_mass_by_kind(tmp_path, capsys, kind, mass, message):
    error = _refuse(tmp_path, capsys, bodies=('sun',),
                    custom=[_authored_tracer(kind=kind, mass=mass)])
    assert message in error


def test_build_refuses_tracer_mass_sweeps(tmp_path, capsys):
    error = _refuse(tmp_path, capsys, bodies=('sun',), custom=[_authored_tracer()],
                    variable={'parameter': 'mass', 'body': 'tracer', 'start': 0., 'stop': 1e-9, 'step': 1e-9})
    assert 'A mass sweep cannot target a test particle' in error


def test_build_refuses_tracers_on_formation_path(tmp_path, capsys):
    error = _refuse(tmp_path, capsys, bodies=('sun',), custom=[_authored_tracer()], drag=True)
    assert 'Formation bodies must be massive' in error


def test_build_rejects_a_catalog_body_without_a_placed_orbit(tmp_path, capsys):
    error = _refuse(tmp_path, capsys, bodies=('sun', 'moon'))
    assert 'not implemented yet' in error


def test_build_rejects_ignore(tmp_path, capsys):
    error = _refuse(tmp_path, capsys, collision='ignore')
    assert 'not implemented yet' in error
    assert 'ignore' in error


@pytest.mark.parametrize('collision', ['perfect_merge', 'speed_angle'])
def test_build_runs_tides_with_a_contact_rule(tmp_path, collision):
    playback, _output = _build(
        tmp_path, bodies=('sun', 'earth'), collision=collision, tides=True, years=0.005)
    run = playback['runs'][0]
    assert run['status'] == 'complete'
    assert playback['physics']['tides'] is True
    assert playback['physics']['engine_collision_mode'] == collision
    assert playback['physics']['path'] == 'formation'
    assert '#84' not in playback['physics']['note']


def test_build_formation_playback_records_actual_adaptive_steps(tmp_path):
    from simulations.star_system.player import load_playback

    source = _write(tmp_path / 'adaptive.json', bodies=('sun',), collision='perfect_merge',
                    tides=True, years=.035, custom=[
                        dict(id='visitor', name='Visitor', mass=1e-7, radius=1e-5, r=[.8, 0.], v=[-15., 0.]),
                    ])
    document = json.loads(source.read_text())
    document['experiment']['adaptive'] = True
    source.write_text(json.dumps(document))
    assert main(['--build', str(source)]) == 0

    run, = load_playback(source.with_suffix('.sidereel'))['runs']
    assert run['solver']['path'] == 'formation'
    assert run['status'] == 'complete'
    samples = run['samples']
    assert samples[0]['dt'] == 0.
    assert min(sample['dt'] for sample in samples[1:]) < run['dt_max']
    assert max(sample['dt'] for sample in samples[1:]) == run['dt_max']
    assert [sample['dt'] for sample in samples[1:]] == pytest.approx(np.diff([sample['time'] for sample in samples]))
    assert run['time_end'] == samples[-1]['time'] >= .035


def test_build_runs_tides_in_three_dimensions(tmp_path):
    playback, _output = _build(
        tmp_path, dimensions=3, bodies=('sun', 'earth'), tides=True, collision='stop_on_contact', years=0.005)
    run = playback['runs'][0]
    assert run['status'] == 'complete'
    assert len(run['samples'][0]['r'][0]) == 3
    assert playback['physics']['tides'] is True
    assert playback['physics']['engine_collision_mode'] == 'stop_on_contact'
    assert playback['physics']['path'] == 'formation'
    assert '#84' not in playback['physics']['note']


def test_build_runs_gas_dust_drag_with_a_collision_rule(tmp_path):
    playback, _output = _build(
        tmp_path, bodies=('sun', 'earth'), drag=True, collision='perfect_merge', years=0.02)
    run = playback['runs'][0]
    assert run['status'] == 'complete'
    assert playback['physics']['gas_dust_drag'] is True
    assert playback['physics']['engine_collision_mode'] == 'perfect_merge'
    assert playback['physics']['path'] == 'formation'
    assert run['dissipated_kinetic'] > 0
    assert '#84' not in playback['physics']['note']


@pytest.mark.parametrize(('model', 'bounds'), [('annular', (.8, 2.4)), ('giant', (4.2, 6.4))])
def test_build_records_effective_gas_disk_for_each_primary_mass(tmp_path, model, bounds):
    from simulations.star_system.player import load_playback

    _, path = _build(tmp_path, bodies=('sun', 'earth'), drag={'enabled': True, 'disk': model},
                     variable={'parameter': 'mass', 'body': 'sun', 'start': 1., 'stop': 2., 'step': 1.})
    playback = load_playback(path)
    for mass, run in enumerate(playback['runs'], start=1):
        disk = run['gas_disk']
        assert disk['model'] == model
        assert (disk['inner_au'], disk['outer_au']) == bounds
        assert disk['primary_id'] == 'sun'
        assert disk['star_mass'] == mass
        assert disk['potential'] == 'fixed_point_mass'
        assert disk['sound_speed_au_per_year'] > 0
    note = playback['physics']['note']
    assert f'gas drag {model} ({bounds[0]}–{bounds[1]} AU)' in note
    assert 'fixed point-mass potential' in note
    assert '1–2 solar masses across the sweep' in note


def test_build_runs_collision_drag_and_tides_in_three_dimensions(tmp_path):
    playback, _output = _build(
        tmp_path, dimensions=3, bodies=('sun', 'earth'), collision='speed_angle',
        tides=True, drag=True, years=0.02)
    run = playback['runs'][0]
    physics = playback['physics']
    assert run['status'] == 'complete'
    assert len(run['samples'][0]['r'][0]) == 3
    assert any(abs(component[2]) > 0 for component in run['samples'][0]['v'])
    assert physics['tides'] is True
    assert physics['gas_dust_drag'] is True
    assert physics['engine_collision_mode'] == 'speed_angle'
    assert physics['path'] == 'formation'
    assert 'Combined formation path' in physics['note']
    assert run['dissipated_kinetic'] > 0
    assert '#84' not in physics['note']


def test_build_requires_a_duration_or_an_open_scan(tmp_path, capsys):
    source = _write(tmp_path / 'experiment.json')
    document = json.loads(source.read_text(encoding='utf-8'))
    document['experiment']['fixed_duration'] = None
    source.write_text(json.dumps(document), encoding='utf-8')
    assert main(['--build', str(source)]) == 2
    assert 'fixed duration' in capsys.readouterr().err


def test_build_rejects_a_step_that_skips_the_end(tmp_path, capsys):
    error = _refuse(tmp_path, capsys, variable={
        'parameter': 'speed', 'body': 'earth', 'start': 1, 'stop': 1.2, 'step': 0.15})
    assert 'land on stop' in error


def test_build_fixed_run_matches_the_existing_solver_and_stores_trails(tmp_path):
    from simulations.star_system.initialization import legacy_setup
    from simulations.star_system.recording import Calculation, CalculationRequest
    playback, _output = _build(tmp_path, years=0.01)
    setup = legacy_setup()
    calculation = Calculation(setup, CalculationRequest(0.01, 1))
    while not calculation.done:
        calculation.advance(100)
    result = calculation.result
    run = playback['runs'][0]
    assert playback['scan'] == {'mode': 'fixed', 'until': None, 'stopped_because': None}
    assert run['status'] == 'complete'
    assert run['samples'][0]['time'] == 0
    assert run['duration_years'] == pytest.approx(run['time_end'] - run['time_start'])
    assert run['time_end'] == pytest.approx(result.actual_end_time)
    assert [sample['time'] for sample in run['samples']] == pytest.approx([frame.time for frame in result.frames])
    np.testing.assert_allclose(run['samples'][-1]['r'], result.frames[-1].r)
    np.testing.assert_allclose(run['samples'][-1]['v'], result.frames[-1].v)
    assert run['samples'][0]['ids'] == ['sun', 'earth', 'jupiter']
    assert run['events'] == []
    assert playback['physics']['gas_dust_drag'] is False
    assert playback['units']['length'] == 'AU'


def test_build_sweep_keeps_unvaried_bodies_fixed(tmp_path):
    playback, _output = _build(tmp_path, years=0.005, variable={
        'parameter': 'speed', 'body': 'earth', 'start': 1, 'stop': 1.2, 'step': 0.2})
    assert playback['scan']['mode'] == 'sweep'
    assert len(playback['runs']) == 2
    assert [run['variable']['value'] for run in playback['runs']] == pytest.approx([1, 1.2])
    first, second = playback['runs']
    ids = first['samples'][0]['ids']
    earth, jupiter, sun = (ids.index(name) for name in ('earth', 'jupiter', 'sun'))
    np.testing.assert_allclose(first['samples'][0]['r'][jupiter], second['samples'][0]['r'][jupiter])
    np.testing.assert_allclose(first['samples'][0]['v'][sun], second['samples'][0]['v'][sun])
    relative_first = np.array(first['samples'][0]['v'][earth]) - np.array(first['samples'][0]['v'][sun])
    relative_second = np.array(second['samples'][0]['v'][earth]) - np.array(second['samples'][0]['v'][sun])
    assert np.linalg.norm(relative_second) == pytest.approx(np.linalg.norm(relative_first) * 1.2)


def test_build_open_scan_does_not_treat_initial_unbound_speed_as_escape(tmp_path):
    playback, _output = _build(
        tmp_path, bodies=('sun', 'earth'), years=None, watch=('escape', 'capture'),
        variable={'parameter': 'speed', 'body': 'earth', 'start': 1},
        scan={'increment': 0.5, 'until': 'escape', 'years': 0.005, 'max_runs': 3})
    assert playback['scan'] == {'mode': 'open', 'until': 'escape', 'stopped_because': 'max_runs'}
    assert len(playback['runs']) == 3
    assert all(run['events'] == [] for run in playback['runs'])


@pytest.mark.parametrize(('speeds', 'escape_time'), [
    ((0.5, 0.5, 1, 2), 0.5),
    ((1, 2, 2, 2), None),
    ((2, 0.5, 1, 2), 0.5),
])
def test_escape_requires_a_bound_to_unbound_transition(speeds, escape_time):
    from types import SimpleNamespace

    from simulations.star_system.core import G
    from simulations.star_system.experiment_file import _trajectory_watch

    # At unit separation and total mass 1/G, speed sqrt(2) has zero energy.
    frames = [SimpleNamespace(
        time=index * 0.25, body_ids=('sun', 'visitor'),
        body_specs=(SimpleNamespace(name='Sun'), SimpleNamespace(name='Visitor')),
        masses=np.array([0.75 / G, 0.25 / G]),
        r=np.array([[0., 0.], [1., 0.]]),
        v=np.array([[0., 0.], [speed, speed]]),
    ) for index, speed in enumerate(speeds)]
    events = _trajectory_watch(frames, {'escape'}, 'sun')
    if escape_time is None:
        assert events == []
    else:
        assert events == [{
            'time': escape_time, 'kind': 'escape', 'bodies': ['visitor'],
            'message': 'Visitor is unbound from Sun.',
        }]


def test_tracer_can_be_captured_and_escape_but_cannot_host():
    from types import SimpleNamespace

    from simulations.star_system.experiment_file import collect_watch_events

    frames = [SimpleNamespace(
        time=float(index), body_ids=('sun', 'tracer'),
        body_specs=(SimpleNamespace(name='Sun'), SimpleNamespace(name='Tracer')),
        masses=np.array([1., 0.]), r=np.array([[0., 0.], [1., 0.]]),
        v=np.array([[0., 0.], [0., speed]]), events=(),
    ) for index, speed in enumerate((9., 8., 9.))]
    watch = ('capture', 'escape')
    assert collect_watch_events(frames, watch, primary_id='sun') == [
        {'time': 1., 'kind': 'capture', 'bodies': ['tracer', 'sun'], 'message': 'Tracer captured by Sun'},
        {'time': 2., 'kind': 'escape', 'bodies': ['tracer'], 'message': 'Tracer is unbound from Sun.'},
    ]
    assert collect_watch_events(frames, watch, primary_id='tracer') == []


@pytest.mark.parametrize(('pair_ids', 'masses', 'captured', 'host'), [
    (('jupiter', 'visitor'), (0.75, 0.25), 'visitor', 'jupiter'),
    (('visitor', 'jupiter'), (0.25, 0.75), 'visitor', 'jupiter'),
    (('visitor', 'jupiter'), (0.5, 0.5), 'jupiter', 'visitor'),
    (('jupiter', 'visitor'), (0.5, 0.5), 'jupiter', 'visitor'),
])
def test_capture_records_one_unbound_to_bound_pair(pair_ids, masses, captured, host):
    from types import SimpleNamespace

    from simulations.star_system.core import G
    from simulations.star_system.experiment_file import _trajectory_watch, collect_watch_events

    # Both non-primary bodies are visited by the scan. At unit separation and
    # total mass 1/G, speed 2 is unbound and speed 0.5 is bound.
    names = {'sun': 'Sun', 'jupiter': 'Jupiter', 'visitor': 'Visitor'}
    frames = [SimpleNamespace(
        time=index * 0.25, body_ids=('sun', *pair_ids),
        body_specs=tuple(SimpleNamespace(name=names[key]) for key in ('sun', *pair_ids)),
        masses=np.array([1., *masses]) / G,
        r=np.array([[100., 0.], [0., 0.], [1., 0.]]),
        v=np.array([[0., 0.], [0., 0.], [speed, 0.]]), events=(),
    ) for index, speed in enumerate((2, 2, 0.5, 2, 0.5))]
    assert _trajectory_watch(frames[:2], {'capture'}, 'sun') == []
    assert _trajectory_watch(frames[2:3], {'capture'}, 'sun') == []
    expected = [{
        'time': 0.5, 'kind': 'capture', 'bodies': [captured, host],
        'message': f'{names[captured]} captured by {names[host]}',
    }]
    assert _trajectory_watch(frames, {'capture'}, 'sun') == expected
    assert collect_watch_events(frames, ('capture',), primary_id='sun') == expected


def _capture_frames(samples, *, visitor_mass=.001):
    from types import SimpleNamespace

    from simulations.star_system.core import G
    from simulations.star_system.history import StateFrame

    # These masses and the star-planet separation put Jupiter's Hill radius
    # at 1 AU. The visitor's displacement is along the third axis.
    return [
        StateFrame(time, 0., ('sun', 'jupiter', 'visitor'),
                   tuple(SimpleNamespace(name=name) for name in ('Sun', 'Giant', 'Passing Visitor')),
                   np.array([10., .03, visitor_mass]) / G,
                   ((0., 0., 0.), (10., 0., 0.), (10., 0., distance)),
                   ((0., 0., 0.), (0., 0., 0.), (speed, 0., 0.)))
        for time, distance, speed in samples
    ]


@pytest.mark.parametrize('visitor_mass', [.001, 0.])
@pytest.mark.parametrize(('distance', 'speed', 'expected_host', 'host_name'), [
    (.5, .05, 'jupiter', 'Giant'),  # Inside the Hill sphere and bound to both in energy.
    (1.5, .05, 'sun', 'Sun'),  # Outside the Hill sphere, with negative energy relative to both.
    (.5, .5, 'sun', 'Sun'),  # Inside the Hill sphere, with positive planet-relative energy.
])
def test_capture_requires_hill_membership_and_negative_energy(distance, speed, expected_host, host_name, visitor_mass):
    from simulations.star_system.experiment_file import _trajectory_watch

    frames = _capture_frames([(0., .5, 2.), (1., distance, speed)], visitor_mass=visitor_mass)
    assert _trajectory_watch(frames, {'capture'}, 'sun') == [{
        'time': 1., 'kind': 'capture', 'bodies': ['visitor', expected_host],
        'message': f'Passing Visitor captured by {host_name}',
    }]


@pytest.mark.parametrize(('first_distance', 'second_distance', 'expected_hosts'), [
    (1.5, .5, ['sun', 'jupiter']),
    (.5, 1.5, ['jupiter', 'sun']),
])
def test_capture_allows_a_later_host_transfer(first_distance, second_distance, expected_hosts):
    from simulations.star_system.experiment_file import _trajectory_watch

    frames = _capture_frames([
        (0., .5, 2.), (1., first_distance, .05), (2., second_distance, .05),
        (3., first_distance, .05),
    ])
    events = _trajectory_watch(frames, {'capture'}, 'sun')
    assert [(event['time'], event['bodies']) for event in events] == [
        (time, ['visitor', host]) for time, host in enumerate(expected_hosts, start=1)
    ]


def test_capture_uses_one_host_across_samples_with_the_same_time():
    from simulations.star_system.experiment_file import _trajectory_watch

    frames = _capture_frames([(0., .5, 2.), (1., 1.5, .05), (1., .5, .05)])
    events = _trajectory_watch(frames, {'capture'}, 'sun')
    assert [(event['time'], event['bodies']) for event in events] == [(1., ['visitor', 'jupiter'])]


def test_build_open_scan_stops_at_max_runs_when_the_condition_is_absent(tmp_path):
    playback, _output = _build(
        tmp_path, bodies=('sun', 'earth'), watch=('escape',),
        variable={'parameter': 'speed', 'body': 'earth', 'start': 1},
        scan={'increment': 0.01, 'until': 'escape', 'years': 0.005, 'max_runs': 2})
    assert len(playback['runs']) == 2
    assert playback['scan']['stopped_because'] == 'max_runs'
    assert all(run['events'] == [] for run in playback['runs'])


def test_build_three_dimensional_speed_angle_stores_spatial_samples(tmp_path):
    playback, _output = _build(
        tmp_path, dimensions=3, bodies=('sun', 'earth'), collision='speed_angle', years=0.005)
    run = playback['runs'][0]
    assert run['status'] == 'complete'
    assert len(run['samples'][0]['r'][0]) == 3
    assert any(abs(component[2]) > 0 for component in run['samples'][0]['v'])
    assert playback['physics']['engine_collision_mode'] == 'speed_angle'
    assert '#84' not in playback['physics']['note']


def test_build_stop_on_contact_records_stellar_contact(tmp_path):
    playback, _output = _build(
        tmp_path, bodies=('sun', 'earth'), collision='stop_on_contact', years=0.2, watch=('collision',),
        variable={'parameter': 'speed', 'body': 'earth', 'start': 0, 'stop': 0, 'step': 1})
    run = playback['runs'][0]
    assert run['status'] == 'stopped'
    assert run['events'][0]['kind'] == 'collision'
    assert run['events'][0]['bodies'] == ['earth', 'sun']
    assert run['events'][0]['time'] == pytest.approx(run['time_end'])
    assert run['time_end'] > 0


def _approaching_planets(radius, y_offset):
    return [
        dict(id='visitor', name='Visitor', mass=1e-7, radius=radius, r=[10., 0.], v=[.5, 0.]),
        dict(id='target', name='Target', mass=1e-7, radius=radius, r=[10.5, y_offset], v=[-.5, 0.]),
    ]


@pytest.mark.parametrize('formation', [False, True], ids=['calculation', 'formation'])
def test_sparse_build_retains_both_contact_frames(tmp_path, formation):
    custom = _approaching_planets(.1, 0.)
    for body in custom:
        body['r'].append(0.)
        body['v'].append(0.)
    source = _write(tmp_path / 'contact.json', dimensions=3, bodies=('sun',), years=.32, tides=formation,
                    watch=('collision',), collision='stop_on_contact', custom=custom)
    assert main(['--build', str(source)]) == 0
    output = source.with_suffix('.sidereel')
    dense, = json.loads(output.read_text())['runs']

    document = json.loads(source.read_text())
    document['experiment']['sample_stride'] = 100
    source.write_text(json.dumps(document))
    assert main(['--build', str(source)]) == 0
    sparse, = json.loads(output.read_text())['runs']
    assert sparse['status'] == dense['status'] == 'stopped'
    assert sparse['time_end'] == dense['time_end']
    assert sparse['events'] == dense['events']
    assert sparse['samples'][-1] == dense['samples'][-1]
    contact = [sample for sample in sparse['samples'] if sample['phase'] in ('pre', 'post')]
    assert [sample['phase'] for sample in contact] == ['pre', 'post']
    assert all(sample['time'] == sparse['events'][0]['time'] for sample in contact)
    assert len(sparse['samples']) < len(dense['samples'])


@pytest.mark.parametrize('watch', [(), ('collision',)])
def test_build_stops_head_on_planets_at_their_contact_surface(tmp_path, watch):
    radius = .1
    playback, _output = _build(
        tmp_path, bodies=('sun',), collision='stop_on_contact', years=.32,
        watch=watch, custom=_approaching_planets(radius, 0.))
    assert playback['physics']['engine_collision_mode'] == 'stop_on_contact'
    assert 'swept contact' in playback['physics']['note']
    run, = playback['runs']
    assert run['status'] == 'stopped'
    assert run['time_end'] == pytest.approx(.30133028, abs=1e-8)
    terminal = run['samples'][-1]
    assert terminal['time'] == run['time_end']
    assert terminal['ids'] == ['sun', 'visitor', 'target']
    visitor, target = np.asarray(terminal['r'])[1:]
    assert np.linalg.norm(visitor - target) == pytest.approx(2 * radius, abs=1e-10)
    contact, = run['collision_events']
    assert contact['kind'] == contact['outcome'] == 'stop'
    assert contact['rule'] == 'stop_on_contact'
    assert contact['parent_ids'] == ['target', 'visitor']
    assert contact['time'] == run['time_end']
    assert contact['message'] == run['reason']
    expected = [{'kind': 'collision', 'bodies': contact['parent_ids'],
                 'time': contact['time'], 'message': contact['message']}] if watch else []
    assert run['events'] == expected


@pytest.mark.parametrize('collision', ['stop_on_contact', None])
def test_build_near_miss_does_not_satisfy_a_collision_scan(tmp_path, collision):
    radius = 1e-5
    playback, _output = _build(
        tmp_path, bodies=('sun',), collision=collision, watch=('collision',),
        custom=_approaching_planets(radius, .05),
        variable={'parameter': 'speed', 'body': 'visitor', 'start': 1.},
        scan={'increment': .01, 'until': 'collision', 'years': .6, 'max_runs': 2})
    assert playback['scan']['stopped_because'] == 'max_runs'
    assert len(playback['runs']) == 2
    for run in playback['runs']:
        positions = np.asarray([sample['r'] for sample in run['samples']])
        separations = np.linalg.norm(positions[:, 1] - positions[:, 2], axis=1)
        assert min(separations) > 2 * radius
        assert run['events'] == []
        assert not run.get('collision_events')
    first = playback['runs'][0]
    if collision is None:
        assert playback['physics']['engine_collision_mode'] == 'none'
        assert 'Yoshida' in playback['physics']['note']
        assert first['status'] == 'halted'
        assert first['time_end'] == pytest.approx(.41)
        assert 'unresolved' in first['reason']
    else:
        assert first['status'] == 'complete'
        assert first['time_end'] == pytest.approx(.6)


def test_build_contact_refinement_halt_is_a_run_error(tmp_path, monkeypatch):
    from simulations.star_system import experiment_file

    setup_for_value = experiment_file._setup_for_value

    def limited_refinement(experiment, base, value):
        setup = setup_for_value(experiment, base, value)
        return replace(setup, collision_policy=replace(setup.collision_policy, max_refinements=16))

    monkeypatch.setattr(experiment_file, '_setup_for_value', limited_refinement)
    playback, _output = _build(
        tmp_path, bodies=('sun',), collision='stop_on_contact', watch=('collision',),
        custom=_approaching_planets(.1, 0.),
        variable={'parameter': 'speed', 'body': 'visitor', 'start': 1.},
        scan={'increment': .01, 'until': 'collision', 'years': .32, 'max_runs': 2})
    assert playback['scan']['stopped_because'] == 'max_runs'
    assert len(playback['runs']) == 2
    for run in playback['runs']:
        assert run['status'] == 'halted'
        assert 'numerical halt' in run['reason']
        assert 0 < run['time_end'] < .32
        assert run['events'] == []
        assert not run.get('collision_events')


def test_build_runs_planar_tides_with_stop_on_contact(tmp_path):
    playback, _output = _build(
        tmp_path, bodies=('sun', 'earth'), collision='stop_on_contact', tides=True, years=0.005)
    assert playback['runs'][0]['status'] == 'complete'
    assert playback['physics']['tides'] is True
    assert playback['physics']['engine_collision_mode'] == 'stop_on_contact'


def test_watch_list_records_a_merger_time():
    from simulations.star_system.collisions import CollisionEvent
    from simulations.star_system.experiment_file import collect_watch_events
    from simulations.star_system.history import StateFrame
    from simulations.star_system.initialization import build_system
    from simulations.star_system.scenarios import get_scenario
    prepared = build_system(get_scenario('sun-earth-jupiter'))
    frame = replace(StateFrame.capture(prepared), time=0.25, events=(
        CollisionEvent(0.25, 'merge', ('earth', 'jupiter'), 'remnant', ('earth', 'jupiter'), 0.0, 0.0, 'merged'),))
    found = collect_watch_events((frame,), ('merger',), primary_id='sun')
    assert found == [{'time': 0.25, 'kind': 'merger', 'bodies': ['earth', 'jupiter'], 'message': 'merged'}]


def test_watch_list_records_a_tide_without_calling_it_a_collision():
    from simulations.star_system.experiment_file import collect_watch_events
    from simulations.star_system.history import StateFrame
    from simulations.star_system.initialization import build_system
    from simulations.star_system.scenarios import get_scenario
    from simulations.star_system.tides import TideEvent
    prepared = build_system(get_scenario('sun-earth-jupiter'))
    frame = replace(StateFrame.capture(prepared), events=(
        TideEvent(0.1, 'close-pass-dissipation', ('earth', 'jupiter'), 0.01, 1.0, 0.0, 'a tide'),))
    found = collect_watch_events((frame,), ('tide', 'collision'), primary_id='sun')
    assert [item['kind'] for item in found] == ['tide']
    assert found[0]['time'] == pytest.approx(0.1)


def test_build_discloses_point_mass_when_body_detail_is_unset(tmp_path):
    playback, _output = _build(tmp_path, years=0.005)
    assert playback['physics']['body_detail'] == 'point_mass'
    assert playback['physics']['lasting_tides'] is False
    assert 'Body detail is point_mass.' in playback['physics']['note']


def test_explicit_point_mass_matches_an_unset_body_detail(tmp_path):
    unset, _output = _build(tmp_path, years=0.005)
    named, _output = _build(tmp_path, years=0.005, body_detail='point_mass')
    np.testing.assert_allclose(unset['runs'][0]['samples'][-1]['r'], named['runs'][0]['samples'][-1]['r'])
    np.testing.assert_allclose(unset['runs'][0]['samples'][-1]['v'], named['runs'][0]['samples'][-1]['v'])
    assert named['physics']['body_detail'] == 'point_mass'


def test_build_honors_fixed_oblateness_in_three_dimensions(tmp_path):
    playback, _output = _build(
        tmp_path, dimensions=3, bodies=('sun', 'earth'), body_detail='fixed_oblateness', years=0.005)
    assert playback['runs'][0]['status'] == 'complete'
    assert len(playback['runs'][0]['samples'][0]['r'][0]) == 3
    assert playback['physics']['body_detail'] == 'fixed_oblateness'
    assert playback['physics']['path'] == 'formation'
    assert 'Body detail is fixed_oblateness.' in playback['physics']['note']


def test_build_refuses_spin_in_a_plane_and_a_remnant_collision(tmp_path, capsys):
    error = _refuse(tmp_path, capsys, body_detail='spin')
    assert '3D' in error
    error = _refuse(tmp_path, capsys, dimensions=3, body_detail='fixed_oblateness', collision='perfect_merge')
    assert 'remnant' in error


def test_build_runs_spin_and_both_tide_modules_together(tmp_path):
    playback, _output = _build(
        tmp_path, dimensions=3, bodies=('sun', 'earth'), body_detail='spin', lasting_tides=True,
        tides=True, collision='stop_on_contact', years=0.005)
    note = playback['physics']['note']
    assert playback['runs'][0]['status'] == 'complete'
    assert playback['physics']['body_detail'] == 'spin'
    assert playback['physics']['lasting_tides'] is True
    assert playback['physics']['tides'] is True
    assert 'Lasting tides are on' in note
    assert 'both on' in note
    assert 'losses add' in note
    assert '#84' not in note


def test_build_refuses_lasting_tides_without_spin(tmp_path, capsys):
    error = _refuse(tmp_path, capsys, dimensions=3, lasting_tides=True)
    assert 'spin' in error
    error = _refuse(tmp_path, capsys, dimensions=3, body_detail='fixed_oblateness', lasting_tides=True)
    assert 'spin' in error


def _build_named(tmp_path, name, **kwargs):
    folder = tmp_path / name
    folder.mkdir()
    return _build(folder, **kwargs)


def test_null_relativistic_and_mass_loss_stay_off(tmp_path):
    playback, _output = _build(tmp_path, bodies=('sun', 'earth'), relativistic=None, mass_loss=None, years=0.005)
    assert playback['physics']['relativistic_corrections'] is False
    assert playback['physics']['stellar_mass_loss'] is False
    assert 'does not claim precession' in playback['physics']['note']
    assert 'stay constant' in playback['physics']['note']
    assert 'gravity_model' not in playback


def test_build_honors_relativistic_corrections_in_three_dimensions(tmp_path):
    on, _output = _build_named(
        tmp_path, 'on', dimensions=3, bodies=('sun', 'earth'), relativistic=True, years=0.2)
    off, _output = _build_named(
        tmp_path, 'off', dimensions=3, bodies=('sun', 'earth'), relativistic=False, years=0.2)
    assert on['runs'][0]['status'] == 'complete'
    assert on['physics']['relativistic_corrections'] is True
    assert on['physics']['path'] == 'yoshida'
    assert '1PN' in on['physics']['note']
    assert len(on['runs'][0]['samples'][-1]['r'][1]) == 3
    moved = np.linalg.norm(np.array(on['runs'][0]['samples'][-1]['r'][1]) - np.array(off['runs'][0]['samples'][-1]['r'][1]))
    assert moved > 1e-12


@pytest.mark.parametrize('planet', ['mercury', 'earth'])
def test_build_honors_stellar_mass_loss(tmp_path, planet):
    from simulations.star_system.model import MASS_LOSS_RATE_PER_YEAR
    playback, _output = _build(tmp_path, bodies=('sun', planet), mass_loss=True, years=1.0)
    samples = playback['runs'][0]['samples']
    assert playback['runs'][0]['status'] == 'complete'
    assert playback['physics']['stellar_mass_loss'] is True
    assert '1e-13' in playback['physics']['note']
    assert 'leaves the system' in playback['physics']['note']
    initial_mass = samples[0]['mass'][0]
    elapsed = samples[-1]['time'] - samples[0]['time']
    expected_loss = -initial_mass * math.expm1(-MASS_LOSS_RATE_PER_YEAR * elapsed)
    actual_loss = initial_mass - samples[-1]['mass'][0]
    assert actual_loss == pytest.approx(expected_loss, rel=0, abs=math.ulp(initial_mass) / 2)
    assert samples[-1]['mass'][1] == samples[0]['mass'][1]


def test_build_runs_both_modules_with_tides_in_three_dimensions(tmp_path):
    playback, _output = _build(
        tmp_path, dimensions=3, bodies=('sun', 'earth'), tides=True,
        relativistic=True, mass_loss=True, years=0.05)
    run = playback['runs'][0]
    assert run['status'] == 'complete'
    assert playback['physics']['path'] == 'formation'
    assert playback['physics']['relativistic_corrections'] is True
    assert playback['physics']['stellar_mass_loss'] is True
    assert playback['physics']['tides'] is True
    assert len(run['samples'][-1]['r'][0]) == 3
    assert run['samples'][-1]['mass'][0] < run['samples'][0]['mass'][0]


@pytest.mark.parametrize('collision', [None, 'speed_angle'])
def test_all_optional_modules_coexist_in_three_dimensions(tmp_path, collision):
    playback, _output = _build(
        tmp_path, dimensions=3, bodies=('sun', 'earth'), collision=collision,
        tides=collision is not None, drag=collision is not None,
        relativistic=True, mass_loss=True, outside={'flybys': {'seed': 3}}, years=0.05)
    physics = playback['physics']
    assert physics['relativistic_corrections'] is True
    assert physics['stellar_mass_loss'] is True
    assert physics['outside_pulls']['enabled'] is True
    assert physics['outside_pulls']['flybys'] is True
    assert physics['path'] == ('yoshida' if collision is None else 'formation')
    assert playback['experiment']['physics']['outside_pulls'] == {'flybys': {'seed': 3}}
    run = playback['runs'][0]
    assert run['status'] == 'complete'
    assert run['samples'][-1]['mass'][0] < run['samples'][0]['mass'][0]


@pytest.mark.parametrize('adaptive', [False, True])
def test_body_detail_and_lasting_tides_coexist_with_master_modules(tmp_path, adaptive):
    source = _write(
        tmp_path / 'combined.json', dimensions=3, bodies=('sun', 'earth'),
        collision='stop_on_contact', tides=True, drag=True, body_detail='spin', lasting_tides=True,
        relativistic=True, mass_loss=True, outside={'flybys': {'seed': 3}}, years=0.05)
    document = json.loads(source.read_text())
    document['experiment']['adaptive'] = adaptive
    source.write_text(json.dumps(document))
    assert main(['--build', str(source)]) == 0
    playback = json.loads(source.with_suffix('.sidereel').read_text())
    physics = playback['physics']
    assert physics['body_detail'] == 'spin'
    for key in ('lasting_tides', 'tides', 'gas_dust_drag', 'relativistic_corrections', 'stellar_mass_loss'):
        assert physics[key] is True
    assert physics['outside_pulls']['enabled'] is True
    assert physics['adaptive'] is adaptive
    assert physics['path'] == 'formation'
    run = playback['runs'][0]
    assert run['status'] == 'complete'
    assert run['samples'][-1]['mass'][0] < run['samples'][0]['mass'][0]
    assert playback['experiment']['physics'] == document['physics']


def test_files_without_body_detail_keys_keep_working(tmp_path):
    source = _write(tmp_path / 'legacy.json', years=0.005)
    document = json.loads(source.read_text())
    del document['physics']['body_detail']
    del document['physics']['lasting_tides']
    source.write_text(json.dumps(document))
    assert main(['--build', str(source)]) == 0
    playback = json.loads(source.with_suffix('.sidereel').read_text())
    assert playback['physics']['body_detail'] == 'point_mass'
    assert playback['physics']['lasting_tides'] is False
