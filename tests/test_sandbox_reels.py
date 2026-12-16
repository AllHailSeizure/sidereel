"""Reel creation, scheduled physics, shared transport, and desktop authoring."""

import json

import pytest

from sidereel.experiment_file import main
from sidereel.inspector import sections
from sidereel.playback.player import Player, export_overlay_csv, load_playback
from sidereel.reels import DAYS_PER_YEAR, REEL_PLAYBACK_SCHEMA
from sidereel.sandbox import build_sandbox, empty_sandbox


def _sandbox():
    document = empty_sandbox()
    document['duration_years'] = 0.003
    return document


def _reel(name, *conditions):
    return {'name': name, 'conditions': list(conditions)}


def _sweep(start, stop, composite):
    return dict(kind='sweep', body='earth', start=start, stop=stop, step=10, composite=composite)


def _run(ends):
    return {
        'status': 'stopped' if ends < 3 else 'complete',
        'requested_years': 3,
        'time_end': ends,
        'samples': [dict(time=t, ids=['sun'], r=[[0, 0]]) for t in (0, ends)],
    }


def _recordings():
    return {
        'schema': REEL_PLAYBACK_SCHEMA,
        'requested_years': 3,
        'worlds': [{'name': name, 'runs': [_run(ends)]} for name, ends in [
            ('A1', 3), ('A2', 3), ('A3', 2), ('A4', 3), ('A5', 3),
            ('B1', 2), ('B2', 3), ('B3', 2), ('Unassigned', 3),
        ]],
        'composites': [
            {'name': 'A', 'reels': ['A1', 'A2', 'A3', 'A4', 'A5']},
            {'name': 'B', 'reels': ['B1', 'B2', 'B3']},
        ],
    }


def test_sandbox_cli_builds_shared_setup_ordered_groups_and_individuals(tmp_path):
    document = _sandbox()
    document['reels'].extend([
        _reel('Grouped', _sweep(10, 30, True), dict(kind='mass', body='sun', percent=40)),
        _reel('Individuals', _sweep(20, 30, False)),
    ])
    document['composites'].append({'name': 'Handmade', 'reels': ['Individuals (earth +30%)', 'Starting Setup']})
    source = tmp_path / 'sandbox.json'
    source.write_text(json.dumps(document), encoding='utf-8')
    assert main(['--build', str(source)]) == 0
    playback = load_playback(source.with_suffix('.sidereel'))
    assert playback['composites'] == [
        {'name': 'Handmade', 'reels': ['Individuals (earth +30%)', 'Starting Setup']},
        {'name': 'Grouped', 'reels': [
            'Grouped (earth +10%)', 'Grouped (earth +20%)', 'Grouped (earth +30%)',
        ]},
    ]
    reels = [world['runs'][0] for world in playback['worlds']]
    base, first = reels[:2]
    assert first['samples'][0]['r'] == base['samples'][0]['r']
    assert first['samples'][0]['v'] == base['samples'][0]['v']
    assert first['samples'][0]['mass'] == pytest.approx(
        [base['samples'][0]['mass'][0] * 1.4, base['samples'][0]['mass'][1] * 1.1])
    assert all(reel['time_end'] == reel['requested_years'] == document['duration_years'] for reel in reels)


def test_mixed_sweeps_group_checked_values_for_each_unchecked_value():
    document = _sandbox()
    document['reels'].append(_reel('Mixed', _sweep(10, 20, True), dict(_sweep(30, 40, False), body='sun')))
    playback = build_sandbox(document)
    assert playback['composites'] == [
        {'name': 'Mixed (sun +30%)', 'reels': ['Mixed (earth +10%, sun +30%)', 'Mixed (earth +20%, sun +30%)']},
        {'name': 'Mixed (sun +40%)', 'reels': ['Mixed (earth +10%, sun +40%)', 'Mixed (earth +20%, sun +40%)']},
    ]


def test_composite_wraps_each_panel_and_uses_longest_recording_without_planned_tail():
    player = Player(_recordings())
    a, b, a1 = player.sequences[:3]
    player.set_sequences([a, b])
    player.set_runs_per_second(1)
    for step, a_member, b_member, end in [
        (0, 0, 0, 3), (1, 1, 1, 3), (2, 2, 2, 2), (3, 3, 0, 3), (4, 4, 1, 3), (5, 0, 2, 3),
    ]:
        assert player.run_index == step
        assert player.shared_runs() == [a['runs'][a_member], b['runs'][b_member]]
        assert player.interval() == (0, end)
        assert player.time == 0
        player.advance(end)
    player.advance(player.interval()[1] + 0.125)
    assert player.run_index == 7
    assert player.time == pytest.approx(0.125)

    player.set_sequences([a, a1])
    for step in range(5):
        player.set_run(step)
        assert player.shared_runs()[1] is a1['runs'][0]
    player.seek(3)
    assert player.time == 3


@pytest.mark.parametrize('formation', [False, True])
def test_timed_conditions_change_recorded_mass_and_remove_star_at_exact_time(formation):
    document = _sandbox()
    physics = [dict(kind='physics', settings={'gas_dust_drag': True})] if formation else []
    document['reels'].append(_reel('Interventions',
        dict(kind='mass_ramp', body='earth', start_years=0, end_years=0.001, percent=50),
        dict(kind='remove', body='sun', at_years=0.0017),
        *physics,
    ))
    _, edited = load_playback(build_sandbox(document))['worlds']
    run = edited['runs'][0]
    removal = [sample for sample in run['samples'] if sample['time'] == 0.0017 and sample['phase']]
    assert [(sample['phase'], sample['ids']) for sample in removal] == [('pre', ['sun', 'earth']), ('post', ['earth'])]
    last = run['samples'][-1]
    assert last['ids'] == ['earth']
    post = removal[-1]
    elapsed = last['time'] - post['time']
    assert last['r'][0] == pytest.approx([r + v * elapsed for r, v in zip(post['r'][0], post['v'][0])])
    assert last['mass'][0] == pytest.approx(run['samples'][0]['mass'][1] * 1.5)
    assert run['status'] == 'complete'
    assert run['time_end'] == document['duration_years']
    assert any(event['kind'] == 'scheduled_removal' and event['time'] == 0.0017 for event in run['events'])


def test_contact_stop_keeps_sandbox_duration_and_actual_end_in_inspector():
    document = _sandbox()
    document['duration_years'] = 3 / DAYS_PER_YEAR
    document['setup']['bodies'] = {
        'catalog': ['sun'],
        'new': [dict(id='visitor', name='Visitor', mass=1e-8, radius=.001, r=[.04, 0], v=[-10, 0])],
    }
    document['reels'][0]['conditions'] = [dict(kind='physics', settings={'collision': 'stop_on_contact'})]
    run = build_sandbox(document)['worlds'][0]['runs'][0]
    assert run['status'] == 'stopped'
    assert run['requested_years'] == 3 / DAYS_PER_YEAR
    assert 0 < run['time_end'] < run['requested_years']
    rows = sections(run, 'Starting Setup')[0].rows
    assert 'of 3 · Stopped' in rows[0].text
    assert 'Sun and Visitor' in rows[1].text


def test_bad_composite_reference_rejected():
    recording = _recordings()
    recording['composites'][0]['reels'].append('Unrecorded')
    with pytest.raises(ValueError, match='reference'):
        load_playback(recording)


def test_qt_build_animation_plays_and_stops_on_failure(qt_app, tmp_path, monkeypatch):
    from threading import Event

    from PyQt6.QtGui import QMovie
    from PyQt6.QtTest import QSignalSpy
    from PyQt6.QtWidgets import QFileDialog
    from sidereel import sandbox_window

    release = Event()

    def fail_build(_document):
        release.wait(timeout=5)
        raise ValueError('Test build failure')

    monkeypatch.setattr(sandbox_window, 'build_sandbox', fail_build)
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_: (str(tmp_path / 'sandbox.sidereel'), ''))
    author = sandbox_window.SandboxDialog()
    author.show()
    movie = author._build_movie
    assert not author._build_page.isVisible()
    assert movie.state() == QMovie.MovieState.NotRunning
    author._build()
    frames = QSignalSpy(movie.frameChanged)
    finished = QSignalSpy(author._builder.finished)
    try:
        assert author._build_page.isVisible()
        assert not author.tabs.isVisible()
        assert movie.state() == QMovie.MovieState.Running
        assert frames.wait(1500)
        assert frames[0][0] > 0
    finally:
        release.set()
        if not finished:
            finished.wait(5000)
        author.close()

    assert finished
    assert movie.state() == QMovie.MovieState.NotRunning
    assert author._pages.currentWidget() is author.tabs
    assert author.buttons.isEnabled()
    assert author.status.text() == 'Test build failure'


def test_qt_build_pin_and_save_composite(qt_app, tmp_path, monkeypatch):
    from PyQt6.QtCore import QTimer
    from PyQt6.QtGui import QMovie
    from PyQt6.QtWidgets import QDialog, QFileDialog, QInputDialog, QListWidget, QPushButton
    from sidereel.playback.player_window import PlayerShell
    from sidereel.sandbox_window import SandboxDialog

    path = tmp_path / 'sandbox.sidereel'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_: (str(path), ''))
    author = SandboxDialog()
    author.duration.setValue(1)
    author.document['reels'].extend([_reel('Sweep', _sweep(10, 30, True))])
    QTimer.singleShot(0, author._build)
    assert author.exec() == QDialog.DialogCode.Accepted
    assert author.recording_path == str(path)
    assert author._build_movie.state() == QMovie.MovieState.NotRunning

    window = PlayerShell(path)
    window.timer.stop()
    try:
        assert window.world_labels[0].toolTip() == 'Sweep · earth +10%'
        window._swap_menu(0)
        submenu = window.swap_menu.actions()[0].menu()
        submenu.actions()[3].trigger()
        assert window.world_labels[0].toolTip() == 'Sweep (earth +20%)'
        window._pick_world(0)
        window.list_members.setCurrentIndex(0)
        window._show_list_reel()
        assert window.world_labels[0].toolTip() == 'Sweep · earth +10%'

        monkeypatch.setattr(QInputDialog, 'getText', lambda *_: ('My Playback Order', True))
        with monkeypatch.context() as dialogs:
            def add_members(dialog):
                members = dialog.findChild(QListWidget)
                add = next(button for button in dialog.findChildren(QPushButton) if button.text() == 'Add Reel')
                add.click()
                members.addItem('Sweep (earth +30%)')
                return QDialog.DialogCode.Accepted
            dialogs.setattr(QDialog, 'exec', add_members)
            window._create_composite()
        saved = load_playback(path)
        assert saved['composites'][-1] == {
            'name': 'My Playback Order', 'reels': ['Starting Setup', 'Sweep (earth +30%)'],
        }
        assert len(saved['worlds']) == 4
        assert 'Sweep (earth +20%)' in window.inspection.toPlainText()
        csv_path = tmp_path / 'reels.csv'
        export_overlay_csv(window.player, csv_path)
        assert 'Sweep (earth +20%)' in csv_path.read_text(encoding='utf-8')
    finally:
        window.timer.stop()
        window.close()


@pytest.fixture
def qt_app():
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_qt_author_reel_without_editing_json(qt_app, tmp_path, monkeypatch):
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QDialog, QFileDialog, QInputDialog, QPushButton
    from sidereel.playback.player_window import PlayerShell
    from sidereel.sandbox_window import SandboxDialog, _ConditionDialog

    path = tmp_path / 'sandbox.sidereel'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_: (str(path), ''))
    monkeypatch.setattr(QInputDialog, 'getText', lambda *_: ('Comparison', True))
    author = SandboxDialog()
    author.duration.setValue(1)

    def click(page, label):
        next(button for button in page.findChildren(QPushButton) if button.text() == label).click()

    click(author.tabs.widget(0), 'Add Body')
    author.tabs.setCurrentIndex(1)
    page = author.tabs.currentWidget()
    click(page, 'Add Reel…')

    def edit_condition(dialog):
        if not author.conditions.count():
            dialog.kind.setCurrentIndex(dialog.kind.findData('physics'))
            dialog.settings['relativistic_corrections'].setCurrentIndex(
                dialog.settings['relativistic_corrections'].findData(True))
        else:
            dialog.kind.setCurrentIndex(dialog.kind.findData('sweep'))
            dialog.body.setCurrentText('jupiter')
            dialog.start_percent.setValue(10)
            dialog.stop_percent.setValue(50)
            dialog.step_percent.setValue(20)
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(_ConditionDialog, 'exec', edit_condition)
    click(page, 'Add Condition…')
    click(page, 'Add Condition…')
    assert author.conditions.item(0).text() == 'Physics · Relativistic Corrections: On'
    assert 'step +20 percentage points' in author.conditions.item(1).text()
    QTimer.singleShot(0, lambda: click(author, 'Build and Open…'))
    assert author.exec() == QDialog.DialogCode.Accepted
    assert author.recording_path == str(path)

    playback = load_playback(path)
    worlds = playback['worlds']
    assert [world['name'] for world in worlds] == [
        'Starting Setup', 'Comparison (jupiter +10%)', 'Comparison (jupiter +30%)',
        'Comparison (jupiter +50%)',
    ]
    base = worlds[0]['runs'][0]['samples'][0]
    assert worlds[0]['runs'][0]['physics']['relativistic_corrections'] is False
    jupiter = base['ids'].index('jupiter')
    for world, factor in zip(worlds[1:], (1.1, 1.3, 1.5), strict=True):
        assert world['runs'][0]['physics']['relativistic_corrections'] is True
        initial = world['runs'][0]['samples'][0]
        assert initial['r'] == base['r']
        assert initial['v'] == base['v']
        expected_masses = list(base['mass'])
        expected_masses[jupiter] *= factor
        assert initial['mass'] == pytest.approx(expected_masses)
    window = PlayerShell(path)
    window.timer.stop()
    window.close()


def test_qt_reel_condition_summaries_differentiate_settings():
    pytest.importorskip('PyQt6')
    from sidereel.sandbox_window import _condition_text

    assert _condition_text({'kind': 'physics', 'settings': {'tides': False, 'body_detail': 'fixed_oblateness'}}) == (
        'Physics · Tides: Off, Body Detail: Fixed Oblateness')
    ramp = dict(kind='mass_ramp', body='sun', percent=-20, start_years=2 / DAYS_PER_YEAR,
                end_years=8 / DAYS_PER_YEAR)
    assert _condition_text(ramp) == 'Gradual Mass Change · sun -20% from day 2 to day 8'
