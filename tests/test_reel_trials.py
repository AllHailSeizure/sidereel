"""Add recorded trials without rebuilding the original reels."""

import json
from math import dist
from pathlib import Path

import pytest

from sidereel.experiment_file import _decode, _empty_single_world, build_experiment
from sidereel.playback.player import load_playback
from sidereel.reel_trials import add_trials, save_trials, trial_bodies, trial_parameter, trial_sources
from sidereel.sandbox import build_sandbox, empty_sandbox


def _recording():
    sandbox = empty_sandbox()
    sandbox['duration_years'] = .003
    sandbox['reels'].append({
        'name': 'Coarse',
        'conditions': [dict(kind='sweep', body='earth', start=50, stop=60, step=10, composite=True)],
    })
    return build_sandbox(sandbox)


def test_refinement_replaces_just_the_selected_mass_and_retains_every_original_reel():
    original = _recording()
    document, comparison = add_trials(
        original, ('Coarse (earth +50%)', 0), 'Fine', 'earth', 151, 154, 1, composite=True)
    assert comparison == ('Coarse (earth +50%)', 'Fine')
    assert document['worlds'][:3] == original['worlds']
    assert document['sandbox'] == original['sandbox']
    assert document['composites'] == [original['composites'][0], {
        'name': 'Fine', 'reels': [f'Fine (Earth {value}%)' for value in range(151, 155)],
    }]
    initial = original['worlds'][1]['runs'][0]['samples'][0]
    original_mass = original['worlds'][0]['runs'][0]['samples'][0]['mass'][1]
    for value, world in zip(range(151, 155), document['worlds'][3:]):
        run = world['runs'][0]
        assert run['samples'][0]['r'] == initial['r']
        assert run['samples'][0]['v'] == initial['v']
        assert run['samples'][0]['mass'][1] == pytest.approx(original_mass * value / 100)
        assert run['trial_from'] == 'Coarse (earth +50%)'
    second, _ = add_trials(document, ('Fine (Earth 154%)', 0), 'Second Axis', 'sun', 100, 90, -10)
    for world in second['worlds'][-2:]:
        assert world['runs'][0]['samples'][0]['mass'][1] == pytest.approx(original_mass * 1.54)
    assert load_playback(second)['worlds'][-1]['name'] == 'Second Axis (Sun 90%)'


def test_append_to_legacy_world_recording_keeps_samples_and_fixed_value():
    template = _empty_single_world()
    physics = template['physics']
    options = dict(template['experiment'], fixed_duration={'years': .003},
                   independent_variable=dict(parameter='mass', body='sun', start=1.5, stop=1.6, step=.1))
    settings = {
        'schema': template['schema'], 'dimensions': 2, 'experiment': options,
        'worlds': [
            dict(name='Plain', bodies=['sun', 'earth'], physics=physics),
            dict(name='Tides', bodies=['sun', 'earth'], physics=dict(physics, tides=True)),
        ],
    }
    original = build_experiment(_decode(settings))
    appended, comparison = add_trials(original, ('Tides', 1), 'Vary Earth', 'earth', 100, 80, -10)
    flattened = [run for world in original['worlds'] for run in world['runs']]
    assert flattened == [world['runs'][0] for world in appended['worlds'][:4]]
    assert appended['experiment'] == original['experiment']
    assert [group['name'] for group in appended['composites']] == ['Plain', 'Tides']
    new = appended['worlds'][-1]
    assert new['physics']['tides'] is True
    assert new['runs'][0]['samples'][0]['mass'][0] == pytest.approx(1.6)
    assert new['runs'][0]['samples'][0]['r'] == original['worlds'][1]['runs'][1]['samples'][0]['r']
    assert comparison[0] == appended['composites'][1]['reels'][1]
    again, _ = add_trials(appended, (new['name'], 0), 'Repeat', 'sun', 150, 150, 1)
    assert again['worlds'][-1]['runs'][0]['samples'][0]['mass'][0] == pytest.approx(1.5)
    assert again['worlds'][-1]['runs'][0]['samples'][0]['mass'][1] == new['runs'][0]['samples'][0]['mass'][1]


def test_distance_and_speed_trials_keep_the_previously_selected_value():
    original = _recording()
    distances, _ = add_trials(original, ('Coarse (earth +60%)', 0), 'Distance', 'earth', 110, 120, 10,
                              parameter='distance')
    source = ('Distance (Earth distance 120%)', 0)
    assert trial_parameter(load_playback(distances), source) == 'distance'
    assert trial_bodies(load_playback(distances), source, 'distance')[0][2] == pytest.approx(120)
    speeds, _ = add_trials(distances, source, 'Speed', 'earth', 90, 90, 1, parameter='speed')
    recorded = speeds['worlds'][-1]['runs'][0]['samples'][0]
    base = original['worlds'][0]['runs'][0]['samples'][0]
    assert dist(*recorded['r']) == pytest.approx(dist(*base['r']) * 1.2)
    assert dist(*recorded['v']) == pytest.approx(dist(*base['v']) * .9)
    assert recorded['mass'][1] == pytest.approx(base['mass'][1] * 1.6)


def test_append_retains_the_chosen_flyby_sequence():
    sandbox = empty_sandbox()
    sandbox['duration_years'] = .003
    sandbox['dimensions'] = 3
    sandbox['setup']['physics']['outside_pulls'] = {'flybys': {'seed': 42}}
    sandbox['reels'].append({'name': 'Candidate', 'conditions': []})
    original = build_sandbox(sandbox)
    selected = original['worlds'][1]['runs'][0]
    appended, _ = add_trials(original, ('Candidate', 0), 'Fine', 'earth', 151, 152, 1)
    for world in appended['worlds'][-2:]:
        run = world['runs'][0]
        assert run['index'] != selected['index']
        assert run['outside_pulls'] == selected['outside_pulls']


def test_save_detects_an_edit_made_while_trials_are_calculated(tmp_path, monkeypatch):
    from sidereel import reel_trials

    path = tmp_path / 'recording.sidereel'
    original = _recording()
    path.write_text(json.dumps(original), encoding='utf-8')
    changed = json.dumps(dict(original, source_name='An external edit'))
    add = reel_trials.add_trials

    def changed_while_calculating(*args, **kwargs):
        result = add(*args, **kwargs)
        path.write_text(changed, encoding='utf-8')
        return result

    monkeypatch.setattr(reel_trials, 'add_trials', changed_while_calculating)
    with pytest.raises(ValueError, match='changed during calculation'):
        save_trials(path, ('Coarse (earth +50%)', 0), 'Fine', 'earth', 151, 152, 1)
    assert path.read_text(encoding='utf-8') == changed


def test_qt_add_trials_compares_the_new_reel_alongside_its_source(tmp_path, monkeypatch):
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication
    from sidereel.playback.player_window import PlayerShell
    from sidereel.trial_window import TrialDialog

    app = QApplication.instance() or QApplication([])
    path = tmp_path / 'recording.sidereel'
    original = _recording()
    path.write_text(json.dumps(original), encoding='utf-8')
    player = PlayerShell(path)
    player.timer.stop()
    assert trial_bodies(player.player.playback, ('Coarse (earth +50%)', 0))[0][0] == 'earth'
    real_exec = TrialDialog.exec

    def submit(dialog):
        assert dialog.source.currentData() == ('Coarse (earth +50%)', 0)
        assert dialog.body.currentData()[0] == 'earth'
        dialog.name.setText('New Trials')
        dialog.composite.setChecked(True)
        dialog.start.setValue(151)
        dialog.stop.setValue(152)
        QTimer.singleShot(0, dialog._build)
        return real_exec(dialog)

    monkeypatch.setattr(TrialDialog, 'exec', submit)
    try:
        player.add_trials.click()
        assert player.worlds[player.panel_worlds[0]]['name'] == 'Coarse (earth +50%)'
        assert player.worlds[player.panel_worlds[1]]['name'] == 'New Trials'
        assert 'New Trials (Earth 152%)' in player.inspection.toPlainText()
        assert 'Trial from: Coarse (earth +50%)' in player.inspection.toPlainText()
        saved = json.loads(path.read_text(encoding='utf-8'))
        assert saved['worlds'][:3] == original['worlds']
        assert len(saved['worlds']) == 5
    finally:
        player.timer.stop()
        player.close()
        app.processEvents()


@pytest.mark.parametrize('parameter', ['distance', 'speed'])
def test_qt_add_trials_uses_the_catalogue_primary(tmp_path, monkeypatch, parameter):
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication
    from sidereel.playback.player_window import PlayerShell
    from sidereel.trial_window import TrialDialog

    app = QApplication.instance() or QApplication([])
    settings = json.loads((Path(__file__).resolve().parents[1] / 'experiments/trappist-1.json').read_text(
        encoding='utf-8'))
    original = build_experiment(_decode(settings))
    path = tmp_path / 'trappist-1.sidereel'
    path.write_text(json.dumps(original), encoding='utf-8')
    player = PlayerShell(path)
    player.timer.stop()
    real_exec = TrialDialog.exec

    def submit(dialog):
        dialog.parameter.setCurrentIndex(dialog.parameter.findData(parameter))
        planet = next(i for i in range(dialog.body.count()) if dialog.body.itemData(i)[0] == 'planet_b')
        dialog.body.setCurrentIndex(planet)
        assert dialog.body.currentData()[1] == pytest.approx(100)
        dialog.start.setValue(100)
        dialog.stop.setValue(100)
        QTimer.singleShot(0, dialog._build)
        return real_exec(dialog)

    # Exercise the target lookup directly too, so an exception from a Qt slot
    # fails this test normally instead of being routed to Qt's exception hook.
    try:
        source, = trial_sources(player.player.playback)
        assert any(body[0] == 'planet_b' for body in trial_bodies(player.player.playback, source[0], parameter))
        monkeypatch.setattr(TrialDialog, 'exec', submit)
        player.add_trials.click()
        worlds = load_playback(path)['worlds']
        before = worlds[0]['runs'][0]['samples'][0]
        after = worlds[1]['runs'][0]['samples'][0]
        assert after['ids'] == before['ids']
        assert after['mass'] == before['mass']
        for axis in ('r', 'v'):
            for value, expected in zip(after[axis], before[axis], strict=True):
                assert value == pytest.approx(expected)
    finally:
        player.timer.stop()
        player.close()
        app.processEvents()


@pytest.mark.parametrize('dimensions', [2, 3])
def test_save_moon_mass_trials_keeps_the_recorded_host_relative_state(tmp_path, dimensions):
    settings = _empty_single_world()
    settings['dimensions'] = dimensions
    expected_r, expected_v = [0.002, 0.0], [0.0, 4.3]
    if dimensions == 3:
        expected_r.append(.0002)
        expected_v.append(.1)
    settings['bodies'] = ['sun', 'jupiter', dict(
        id='icy_moon', catalog='enceladus', reference_id='jupiter', r=expected_r, v=expected_v)]
    settings['experiment']['fixed_duration'] = {'years': .003}
    original = build_experiment(_decode(settings))
    path = tmp_path / 'enceladus.sidereel'
    path.write_text(json.dumps(original), encoding='utf-8')
    playback = load_playback(path)
    (source, _), = trial_sources(playback)
    for parameter in ('distance', 'speed'):
        assert 'icy_moon' not in {body_id for body_id, _, _ in trial_bodies(playback, source, parameter)}

    _, child = save_trials(path, source, 'Moon mass', 'icy_moon', 110, 110, 1)
    save_trials(path, (child, 0), 'Repeat moon mass', 'icy_moon', 120, 120, 1)
    worlds = load_playback(path)['worlds']
    baseline = worlds[0]['runs'][0]['samples'][0]
    assert baseline == original['runs'][0]['samples'][0]
    moon, host = (baseline['ids'].index(key) for key in ('icy_moon', 'jupiter'))
    for axis, expected in (('r', expected_r), ('v', expected_v)):
        relative = [a - b for a, b in zip(baseline[axis][moon], baseline[axis][host], strict=True)]
        assert relative == pytest.approx(expected)
    for world, factor in zip(worlds[1:], (1.1, 1.2), strict=True):
        sample = world['runs'][0]['samples'][0]
        assert sample['ids'] == baseline['ids']
        assert sample['mass'][moon] == pytest.approx(baseline['mass'][moon] * factor)
        for axis in ('r', 'v'):
            for value, expected in zip(sample[axis], baseline[axis], strict=True):
                assert value == pytest.approx(expected)
