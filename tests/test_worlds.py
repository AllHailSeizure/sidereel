"""Controlled world comparisons, persisted batches, and recorded-only Qt views."""
import copy
from collections import Counter
import json
import os

import numpy as np
import pytest

from simulations.star_system import collisions
from simulations.star_system.experiment_file import (
    _decode, build_experiment, empty_experiment, load_experiment, main,
)
from simulations.star_system.player import Player, load_playback


def document(count=2, dimensions=2):
    result = empty_experiment()
    result['dimensions'] = dimensions
    first = result['worlds'][0]
    first['bodies']['catalog'] = ['sun', 'earth']
    result['worlds'] = [dict(copy.deepcopy(first), name=f'World {i + 1}') for i in range(count)]
    if count > 1:
        result['worlds'][1]['bodies']['catalog'] = ['jupiter', 'earth', 'sun']
        result['worlds'][1]['physics']['tides'] = True
    result['experiment']['fixed_duration'] = {'years': 0.002}
    result['experiment']['independent_variable'] = dict(parameter='speed', body='earth', start=1., stop=2., step=1.)
    return result


@pytest.mark.parametrize('dimensions', [2, 3])
def test_world_model_roundtrip_and_unshifted_shared_bodies(tmp_path, dimensions):
    source = tmp_path / 'worlds.json'
    source.write_text(json.dumps(document(dimensions=dimensions)))
    experiment = load_experiment(source)
    assert _decode(experiment.document()) == experiment
    assert len(experiment.worlds) == 2
    assert main(['--build', str(source)]) == 0
    playback = load_playback(source.with_suffix('.sidereel'))
    assert playback['schema'] == 'sidereel-playback-v2'
    assert len(playback['worlds']) == 2
    for index in range(2):
        a, b = [world['runs'][index] for world in playback['worlds']]
        assert a['variable'] == b['variable']
        assert a['variable']['value'] == index + 1
        for key in ('earth', 'sun'):
            left, right = a['samples'][0], b['samples'][0]
            for field in ('r', 'v'):
                np.testing.assert_array_equal(left[field][left['ids'].index(key)], right[field][right['ids'].index(key)])
        assert len(a['samples'][0]['ids']) == 2
        assert len(b['samples'][0]['ids']) == 3
    assert playback['worlds'][0]['physics']['tides'] is False
    assert playback['worlds'][1]['physics']['tides'] is True


def test_adaptive_world_sweep_retains_sparse_accepted_states(tmp_path):
    value = document(dimensions=3)
    visitor = dict(id='visitor', name='Visitor', mass=1e-7, radius=1e-5, r=[.8, 0., 0.], v=[-15., 0., 0.])
    for world in value['worlds']:
        world['bodies'] = {'catalog': ['sun'], 'new': [visitor]}
        world['physics']['collision'] = 'perfect_merge'
    value['experiment'].update(
        fixed_duration={'years': .035},
        independent_variable=dict(parameter='mass', body='visitor', start=1e-7, stop=2e-7, step=1e-7))

    source = tmp_path / 'adaptive-worlds.json'
    source.write_text(json.dumps(value))
    assert main(['--build', str(source)]) == 0
    output = source.with_suffix('.sidereel')
    dense = load_playback(output)

    value['experiment'].update(sample_stride=4, max_recording_mib=1)
    source.write_text(json.dumps(value))
    assert main(['--build', str(source)]) == 0
    sparse = load_playback(output)
    for thin_world, full_world in zip(sparse['worlds'], dense['worlds'], strict=True):
        for thin, full in zip(thin_world['runs'], full_world['runs'], strict=True):
            assert thin['solver']['adaptive'] and thin['solver']['path'] == 'formation'
            assert thin['status'] == full['status'] == 'complete'
            assert thin['variable'] == full['variable']
            assert thin['time_end'] == full['time_end'] >= .035
            assert thin['sample_stride'] == 4
            assert thin['completed_steps'] == full['completed_steps']
            assert thin['events'] == full['events']
            assert min(sample['dt'] for sample in full['samples'][1:]) < full['dt_max']
            expected = full['samples'][::4]
            if expected[-1] != full['samples'][-1]:
                expected.append(full['samples'][-1])
            assert thin['samples'] == expected
            assert len(thin['samples']) < len(full['samples'])


def test_world_sweep_shares_recording_budget(tmp_path, capsys):
    value = document(count=4)
    for world in value['worlds']:
        world['bodies']['catalog'] = ['sun', 'earth', 'jupiter']
        world['physics']['tides'] = False
    value['experiment'].update(max_recording_mib=1, fixed_duration={'years': .05},
                               independent_variable=dict(parameter='speed', body='earth', start=1., stop=1.9, step=.1))

    source = tmp_path / 'sweep-budget.json'
    source.write_text(json.dumps(value))
    output = source.with_suffix('.sidereel')
    assert main(['--build', str(source)]) == 2
    error = capsys.readouterr().err
    assert 'available' in error and 'stride' in error
    assert not output.exists()
    value['experiment']['sample_stride'] = 10
    source.write_text(json.dumps(value))
    assert main(['--build', str(source)]) == 0
    playback = load_playback(output)
    assert len(playback['worlds']) == 4
    assert all(len(world['runs']) == 10 for world in playback['worlds'])
    assert all(run['status'] == 'complete' and run['samples'][-1]['time'] == run['time_end']
               for world in playback['worlds'] for run in world['runs'])


def test_variable_missing_from_world_names_body_and_world(tmp_path, capsys):
    value = document()
    value['experiment']['independent_variable']['body'] = 'jupiter'
    source = tmp_path / 'bad.json'
    source.write_text(json.dumps(value))
    assert main(['--build', str(source)]) == 2
    error = capsys.readouterr().err
    assert 'jupiter' in error and 'World 1' in error
    assert not source.with_suffix('.sidereel').exists()


@pytest.mark.parametrize('change', [
    lambda d: d.update(worlds=[]),
    lambda d: d.update(worlds={}),
    lambda d: d['worlds'][1].update(name='World 1'),
    lambda d: d['worlds'][0].update(name=''),
    lambda d: d['worlds'][0].update(experiment={}),
    lambda d: d.update(experiments=[]),
])
def test_world_json_rejects_invalid_layout(change):
    value = document()
    change(value)
    with pytest.raises(ValueError):
        _decode(value)


def test_old_experiment_and_old_playback_still_load(tmp_path):
    value = document(1)
    world = value.pop('worlds')[0]
    value.update(bodies=world['bodies'], physics=world['physics'])
    source = tmp_path / 'legacy.json'
    source.write_text(json.dumps(value))
    experiment = load_experiment(source)
    playback = build_experiment(experiment)
    assert playback['schema'] == 'sidereel-playback-v1'
    output = tmp_path / 'legacy.sidereel'
    output.write_text(json.dumps(playback))
    assert len(load_playback(output)['runs']) == 2
    assert Player(load_playback(output)).current['variable']['value'] == 1


def test_worlds_record_each_gas_disk_with_its_catalog_primary():
    from simulations.star_system.data import CATALOG

    value = document()
    value['experiment']['independent_variable'] = None
    choices = [('sun', 'earth', 'annular'), ('proxima', 'jupiter', 'giant')]
    for world, (primary, planet, model) in zip(value['worlds'], choices):
        world['bodies']['catalog'] = [primary, planet]
        world['physics']['gas_dust_drag'] = {'enabled': True, 'disk': model}
    playback = load_playback(build_experiment(_decode(value)))
    for world, (primary, _, model) in zip(playback['worlds'], choices):
        disk = world['runs'][0]['gas_disk']
        assert disk['model'] == model
        assert disk['primary_id'] == primary
        assert disk['star_mass'] == CATALOG[primary].mass
        assert f"gas drag {model}" in world['physics']['note']


def test_world_recording_rejects_misaligned_values():
    playback = build_experiment(_decode(document()))
    playback['worlds'][1]['runs'][1]['variable']['value'] = 3
    with pytest.raises(ValueError, match='same variable values'):
        load_playback(playback)


def test_shared_clock_waits_for_longest_world():
    playback = build_experiment(_decode(document()))
    playback['worlds'][0]['runs'][0]['time_end'] = 0.0001
    player = Player(playback)
    player.advance(0.001)
    assert player.time == 0.001
    assert player.run_index == 0


def test_world_open_scan_keeps_values_aligned():
    value = document()
    value['experiment']['fixed_duration'] = None
    value['experiment']['watch_for'] = ['escape']
    value['experiment']['independent_variable'] = dict(parameter='speed', body='earth', start=2.)
    value['experiment']['open_scan'] = dict(increment=0.1, until='escape', years=0.002, max_runs=3)
    playback = build_experiment(_decode(value))
    assert playback['scan']['stopped_because'] == 'max_runs'
    assert [len(world['runs']) for world in playback['worlds']] == [3, 3]
    for world in playback['worlds']:
        assert [run['variable']['value'] for run in world['runs']] == pytest.approx([2., 2.1, 2.2])
        assert all(run['events'] == [] for run in world['runs'])


def test_qt_world_views_navigation_and_shared_selector(tmp_path, monkeypatch):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    from simulations.star_system.player_window import PlayerShell
    playback = build_experiment(_decode(document(6)))
    playback['worlds'][4]['runs'][0]['events'] = [
        dict(kind=kind, time=0., bodies=['earth'], message=kind)
        for kind in ('collision', 'capture', 'merger', 'escape')]
    path = tmp_path / 'worlds.sidereel'
    path.write_text(json.dumps(playback))

    def forbidden(*args, **kwargs):
        raise AssertionError('Playback called the integrator')

    monkeypatch.setattr('simulations.star_system.recording.Calculation.advance', forbidden)
    monkeypatch.setattr('simulations.star_system.formation.FormationExperiment.integrate', forbidden)
    app = QApplication.instance() or QApplication([])
    window = PlayerShell(path)
    window.timer.stop()
    window.show()
    app.processEvents()
    try:
        assert window.world_mode == 'panels'
        for slot, (panel, _, canvas) in enumerate(window.world_canvases):
            assert window.world_grid.getItemPosition(window.world_grid.indexOf(panel))[:2] == (slot // 2, slot % 2)
            assert 0.7 < canvas.width() / canvas.height() < 1.6
        assert sum(not panel.isHidden() for panel, _, _ in window.world_canvases) == 4
        window.run_slider.setValue(1)
        assert window.player.run_index == 1
        for _, _, canvas in window.world_canvases:
            assert canvas.figure.axes[0].get_title() == ''
        window.run_slider.setValue(0)
        window.world_canvases[1][1].click()
        assert window.world_mode == 'full' and window.full_world == 1
        assert sum(not panel.isHidden() for panel, _, _ in window.world_canvases) == 1
        window.list_action.trigger()
        assert window.world_mode == 'list'
        assert window.world_list.count() == 6
        assert all(f'{kind}: 1' in window.world_list.item(4).text()
                   for kind in ('collision', 'capture', 'merger', 'escape'))
        window.list_action.trigger()
        window._swap_world(2, 4)
        assert window.panel_worlds[2] == 4
        window.world_canvases[2][1].click()
        assert window.full_world == 4
        window.escape.activated.emit()
        assert window.world_mode == 'panels'
        window._scale_slot(2)
        assert window.panel_scales == ['fit', 'fit', 'inner', 'fit']
        assert window.distance_actions['labels'].isChecked()
        window.distance_actions['off'].trigger()
        assert all(canvas.figure.axes[0].get_xlabel() == '' for _, _, canvas in window.world_canvases)
        window.distance_actions['labels'].trigger()
        for slot, (_, _, canvas) in enumerate(window.world_canvases):
            axis = canvas.figure.axes[0]
            assert axis.get_xlabel() == 'x (AU)'
            if slot == 2:
                assert axis.get_xlim() == (-2., 2.)
            assert not any(t.get_gid() == 'duration' for t in axis.texts)
        assert not window.ancestry_controls.isVisible()
        assert all(label.text() for label in window.world_labels)
        assert all(button.toolTip() for button in window.swap_buttons)
        window.view_actions['overlay'].trigger()
        assert window.player.view == 'overlay'
    finally:
        window.close()
        app.processEvents()


def test_qt_world_keeps_branched_comparison_and_exact_sample_inspection(tmp_path, monkeypatch):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    from simulations.star_system import player_window
    playback = build_experiment(_decode(document()))
    for world in playback['worlds']:
        for index, run in enumerate(world['runs']):
            run['variable'] = None
            run['provenance'] = dict(parent_checkpoint_id='shared-checkpoint', run_id=f'branch-{index}')
            if index:
                run['branch_point'] = dict(time=0., body_id='earth', note='changed velocity')
    path = tmp_path / 'branches.sidereel'
    path.write_text(json.dumps(playback))
    app = QApplication.instance() or QApplication([])
    window = player_window.PlayerShell(path)
    window.timer.stop()
    try:
        branch = next(i for i, world in enumerate(window.worlds) if world['runs'][0].get('branch_point'))
        window._swap_world(1, branch)
        window._focus_slot(1)
        window._tick()
        assert 'shared-checkpoint' in window.inspection.toPlainText()
        assert 'changed velocity' in window.inspection.toPlainText()
        assert window.player.selected_body is None
        window._full_slot(1)
        assert not window.ancestry_controls.isHidden()
        seen = []
        original = player_window.render

        def inspect(player, figure):
            seen.append(player.sample_index)
            return original(player, figure)

        monkeypatch.setattr(player_window, 'render', inspect)
        window._scrub_state(0)
        assert seen[-1] == 0
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize('module', ['none', 'tides', 'gas_dust_drag', 'body_detail'])
@pytest.mark.parametrize('scan', [False, True])
def test_build_selects_one_solver_for_every_world(module, scan):
    value = document(dimensions=3)
    physics = value['worlds'][1]['physics']
    physics['tides'] = False
    if module != 'none':
        physics[module] = 'spin' if module == 'body_detail' else True
    if scan:
        value['experiment']['watch_for'] = ['escape']
        value['experiment']['fixed_duration'] = None
        value['experiment']['independent_variable'] = dict(parameter='speed', body='earth', start=1.)
        value['experiment']['open_scan'] = dict(increment=0.01, until='escape', years=0.002, max_runs=2)
    playback = build_experiment(_decode(value))
    expected = dict(path='yoshida', integrator='fixed-yoshida4-v1', adaptive=False,
                    collision_mode='none') if module == 'none' else dict(
        path='formation', integrator='positive-verlet-swept-parabola-v1', adaptive=True,
        collision_mode='stop_on_contact')
    for world in playback['worlds']:
        assert world['physics']['path'] == expected['path']
        assert world['physics']['integrator'] == expected['integrator']
        assert world['physics']['adaptive'] == expected['adaptive']
        assert world['physics']['engine_collision_mode'] == expected['collision_mode']
        assert len(world['runs']) == 2
        for run in world['runs']:
            assert run['solver'] == expected
            assert run['status'] == 'complete'


@pytest.mark.parametrize('module', [False, True])
def test_single_world_retains_solver_and_step_control(module):
    value = document(1, dimensions=3)
    value['worlds'][0]['physics']['gas_dust_drag'] = module
    playback = build_experiment(_decode(value))
    assert playback['runs'][0]['solver'] == dict(
        path='formation' if module else 'yoshida', adaptive=False,
        integrator='positive-verlet-swept-parabola-v1' if module else 'fixed-yoshida4-v1',
        collision_mode='stop_on_contact' if module else 'none')


@pytest.mark.parametrize('collision_first', [False, True])
def test_collision_only_worlds_take_identical_no_contact_steps(tmp_path, monkeypatch, collision_first):
    value = document()
    control, treatment = value['worlds']
    treatment['bodies'] = copy.deepcopy(control['bodies'])
    treatment['physics'].update(tides=None, collision='perfect_merge')
    value['experiment'].update(fixed_duration={'years': .1}, independent_variable=None)
    if collision_first:
        value['worlds'].reverse()

    steps = Counter()
    advance_verlet = collisions._advance_verlet

    def observe_step(prepared):
        steps[prepared.setup.collision_mode] += 1
        return advance_verlet(prepared)

    monkeypatch.setattr(collisions, '_advance_verlet', observe_step)
    source = tmp_path / 'collision-comparison.json'
    source.write_text(json.dumps(value))
    assert main(['--build', str(source)]) == 0
    playback = load_playback(source.with_suffix('.sidereel'))
    runs = [world['runs'][0] for world in playback['worlds']]
    assert steps == {'none': 60, 'perfect_merge': 60}
    for world, run in zip(playback['worlds'], runs):
        assert run['status'] == 'complete'
        assert run['completed_steps'] == 60
        assert not run.get('collision_events')
        assert run['events'] == []
        assert run['solver']['path'] == 'yoshida'
        assert world['physics']['integrator'] == run['solver']['integrator'] == 'positive-verlet-swept-parabola-v1'
        assert run['solver']['adaptive'] is False
    assert runs[0]['samples'] == runs[1]['samples']


@pytest.mark.parametrize('mode', ['perfect_merge', 'stop_on_contact'])
def test_collision_only_worlds_keep_their_contact_outcomes(mode):
    value = document()
    value['experiment'].update(fixed_duration={'years': .52}, independent_variable=None)
    bodies = dict(catalog=['sun'], new=[
        dict(id='visitor', name='Visitor', mass=1e-7, radius=.08, r=[10., 0.], v=[.5, 0.]),
        dict(id='target', name='Target', mass=1e-7, radius=.08, r=[10.5, .05], v=[-.5, 0.]),
    ])
    for world, collision in zip(value['worlds'], (None, mode)):
        world['bodies'] = bodies
        world['physics'].update(tides=None, collision=collision)

    playback = build_experiment(_decode(value))
    control, treatment = [world['runs'][0] for world in playback['worlds']]
    assert control['solver']['collision_mode'] == 'none'
    assert treatment['solver']['collision_mode'] == mode
    assert control['solver']['integrator'] == treatment['solver']['integrator'] == 'positive-verlet-swept-parabola-v1'
    assert control['status'] == 'complete'
    assert not control.get('collision_events')
    positions = np.asarray([sample['r'] for sample in control['samples']])
    assert np.linalg.norm(positions[:, 1] - positions[:, 2], axis=1).min() < .16
    assert control['samples'][-1]['ids'] == ['sun', 'visitor', 'target']
    contact, = [event for event in treatment['collision_events'] if event['kind'] in ('merge', 'stop')]
    assert set(contact['parent_ids']) == {'visitor', 'target'}
    assert contact['rule'] == mode
    if mode == 'perfect_merge':
        assert contact['kind'] == 'merge'
        assert treatment['status'] == 'complete'
        assert treatment['samples'][-1]['ids'] == ['sun', contact['remnant_id']]
    else:
        assert contact['kind'] == 'stop'
        assert treatment['status'] == 'stopped'
        assert treatment['time_end'] == contact['time']
        assert treatment['samples'][-1]['ids'] == control['samples'][-1]['ids']
