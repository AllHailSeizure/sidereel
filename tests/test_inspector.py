"""Inspector formatting uses stored data and does not require Qt."""
import json

from simulations.star_system.inspector import recorded_events, sections
from test_experiment_file import _approaching_planets, _build
from test_player import _run


def texts(section):
    return '\n'.join(row.text for row in section.rows)


def test_status_and_empty_states():
    result = sections(_run(0), 'Base')
    assert [section.title for section in result] == ['Status', 'Events', 'Run', 'Assumptions', 'Provenance']
    assert 'Finished · 1.00 yr' in texts(result[0])
    assert texts(result[1]) == 'No events recorded'
    assert texts(result[3]) == 'None recorded for this run'
    assert texts(result[4]) == 'None recorded for this run'
    for status, reason in [('halted', 'Close encounter unresolved'), ('stopped', 'Stop on contact'),
                           ('cancelled', '')]:
        result = sections(_run(0, status=status, reason=reason, end=.5), 'Base',
                          scan={'stopped_because': 'max_runs'})
        assert 'Ended early at 0.50 yr of 1.00 yr' in texts(result[0])
        assert (reason or 'Cancelled') in texts(result[0])
        assert 'maximum run count reached' in texts(result[0])


def test_events_assumptions_and_flattened_provenance():
    run = _run(0, events=[dict(time=.8, kind='escape', bodies=['earth'], message='Left')])
    run['formation_events'] = [dict(time=.2, kind='close_encounter', parent_ids=['sun', 'earth'], message='Near'),
                               dict(time=.8, kind='tide', parent_ids=['earth'], message='Energy lost')]
    run['assumptions'] = ['First assumption', 'Second assumption']
    run['solver'] = dict(path='formation', adaptive=False, collision_mode='stop_on_contact')
    run['provenance'] = dict(setup_digest='a' * 64, execution_environment={'numpy': 'test'},
                             parent_checkpoint_id='checkpoint', change={'delta_v': [.1, 0]})
    run['branch_point'] = dict(time=0, note='kick')
    before = json.dumps(run)
    result = sections(run, '<World>', dict(parameter='distance', body='earth', value=2, unit='AU'))
    assert [event['kind'] for event in recorded_events(run)] == ['branch', 'close_encounter', 'tide', 'escape']
    assert 'sun • 0.20 yr • <World> @ 2 AU earth distance' in texts(result[1])
    assert [row.event_index for row in result[1].rows] == [1, 2, 3, 4]
    assert '2 AU' in texts(result[2])
    assert 'Solver / Adaptive: No' in texts(result[2])
    assert [row.text for row in result[3].rows] == run['assumptions']
    assert 'Execution environment / Numpy: test' in texts(result[4])
    assert 'Change / Delta v / 1: 0.1' in texts(result[4])
    assert 'Branch change / Note: kick' in texts(result[4])
    assert result[4].rows[0].tooltip == 'Setup digest: ' + 'a' * 64
    assert json.dumps(run) == before


def test_qt_focused_panel_updates_inspector_and_event_link(tmp_path):
    from PyQt6.QtCore import QUrl
    from PyQt6.QtWidgets import QApplication
    from simulations.star_system.player_window import PlayerShell
    app = QApplication.instance() or QApplication([])
    left, right = _run(0), _run(0, status='halted', reason='Close encounter unresolved', end=.5,
                                   events=[dict(time=.25, kind='flyby', bodies=['earth'], message='<near>')])
    right['setup_digest'] = 'd' * 64
    path = tmp_path / 'focus.sidereel'
    path.write_text(json.dumps(dict(schema='sidereel-playback-v1', runs=[left], worlds=[
        dict(name='Finished world', physics={}, runs=[left]),
        dict(name='Halted world', physics={}, runs=[right]) ])))
    window = PlayerShell(path)
    window.timer.stop()
    try:
        window._focus_slot(0)
        assert 'World: Finished world' in window.inspection.toPlainText()
        window._focus_slot(1)
        assert 'World: Halted world' in window.inspection.toPlainText()
        assert 'Ended early at 0.50 yr' in window.inspection.toPlainText()
        assert 'earth • 0.25 yr • Halted world' in window.inspection_pages['Flyby'].toPlainText()
        cursor = window.inspection.document().find('Setup digest: ' + 'd' * 12)
        assert cursor.charFormat().toolTip() == 'Setup digest: ' + 'd' * 64
        window.inspection.verticalScrollBar().setValue(window.inspection.verticalScrollBar().maximum())
        revision = window.inspection.document().revision()
        window._focus_slot(0)
        assert window.inspection.document().revision() == revision
        assert window.inspection.verticalScrollBar().value() == window.inspection.verticalScrollBar().maximum()
        assert 'World: Halted world' in window.inspection.toPlainText()
        assert 'earth • 0.25 yr • Halted world' in window.inspection_pages['Flyby'].toPlainText()
        window._focus_slot(1)
        window.inspection_pages['Flyby'].anchorClicked.emit(QUrl('event/1/0/1'))
        assert window.player.time == .25
    finally:
        window.close()
        app.processEvents()


def test_qt_contact_stops_are_collisions_and_numerical_halts_are_errors(tmp_path):
    from PyQt6.QtCore import QUrl
    from PyQt6.QtWidgets import QApplication
    from simulations.star_system.player_window import PlayerShell

    contact_playback, _ = _build(tmp_path, bodies=('sun',), collision='stop_on_contact', years=.32,
                                 watch=('collision',), custom=_approaching_planets(.1, 0.))
    contact, = contact_playback['runs']
    assert contact['status'] == 'stopped'
    event, = contact['collision_events']
    assert recorded_events(contact) == [event]
    legacy_stop = dict(contact, status='halted')
    del legacy_stop['collision_events']

    halt_playback, _ = _build(tmp_path, bodies=('sun',), years=.6, watch=('collision',),
                              custom=_approaching_planets(1e-5, .05))
    halt, = halt_playback['runs']
    assert halt['status'] == 'halted' and 'unresolved' in halt['reason']
    assert not halt['events']
    # Older files projected this numerical failure into the collision watch.
    legacy_halt = dict(halt, events=[dict(time=halt['time_end'], kind='collision', bodies=[], message=halt['reason'])])
    path = tmp_path / 'outcomes.sidereel'
    worlds = [dict(name=name, physics=playback['physics'], runs=[run]) for name, playback, run in (
        ('Contact world', contact_playback, contact), ('Older stop', contact_playback, legacy_stop),
        ('Numerical halt', halt_playback, halt), ('Older halt', halt_playback, legacy_halt))]
    path.write_text(json.dumps(dict(schema='sidereel-playback-v2', worlds=worlds)), encoding='utf-8')

    app = QApplication.instance() or QApplication([])
    window = PlayerShell(path)
    window.timer.stop()
    try:
        collisions = window.inspection_pages['Collisions']
        shown = collisions.toPlainText()
        assert shown.count('Contact world') == shown.count('Older stop') == 1
        assert 'Numerical halt' not in shown and 'Older halt' not in shown
        collisions.anchorClicked.emit(QUrl('event/0/0/1'))
        assert window.player.time == event['time']

        errors = window.inspection_pages['Run errors'].toPlainText()
        assert f'Numerical halt · {halt["reason"]}' in errors
        assert f'Older halt · {halt["reason"]}' in errors
        assert 'Contact world' not in errors and 'Older stop' not in errors
        assert 'Older stop · Status\nEnded early at 0.30 yr of 0.32 yr · Stopped' in window.inspection.toPlainText()
    finally:
        window.close()
        app.processEvents()


def test_qt_inspector_includes_offscreen_world_and_all_runs(tmp_path):
    from PyQt6.QtCore import QUrl
    from PyQt6.QtWidgets import QApplication
    from simulations.star_system.player_window import PlayerShell
    app = QApplication.instance() or QApplication([])
    worlds = [dict(name=f'World {i + 1}', physics={}, runs=[_run(0), _run(1)]) for i in range(5)]
    worlds[4]['runs'][1] = _run(1, status='halted', reason='Fifth world stopped early', end=.5,
                               events=[dict(time=.25, kind='escape', bodies=['mars'], message='Left fifth world')])
    path = tmp_path / 'five.sidereel'
    path.write_text(json.dumps(dict(schema='sidereel-playback-v1', runs=worlds[0]['runs'], worlds=worlds)))
    window = PlayerShell(path)
    window.timer.stop()
    try:
        assert window.panel_worlds == [0, 1, 2, 3]
        browser = window.inspection_pages['Escapes']
        assert 'Mars • 0.25 yr • World 5' in browser.toPlainText()
        assert 'World 5 · Fifth world stopped early' in window.inspection_pages['Run errors'].toPlainText()
        assert 'Fifth world stopped early' in window.inspection.toPlainText()
        browser.anchorClicked.emit(QUrl('event/4/1/1'))
        assert window.player.time == .25
        assert window.player.run_index == 1
        assert window.full_world == 4
        assert window.panel_worlds[window.focused_slot] == 4
        # Recorded content can change without changing the focused run.
        window.worlds[4]['runs'][1]['reason'] = 'Updated stop reason'
        window._refresh_inspection()
        assert 'Updated stop reason' in window.inspection_pages['Run errors'].toPlainText()
    finally:
        window.close()
        app.processEvents()


def test_qt_names_each_scenario_value_and_styles_event_links(tmp_path):
    from PyQt6.QtGui import QTextCursor
    from PyQt6.QtWidgets import QApplication
    from simulations.star_system.player_window import PlayerShell
    app = QApplication.instance() or QApplication([])
    runs = [_run(i, variable=dict(body='visitor', parameter='mass', value=value),
                 events=[dict(kind='capture', time=.25, bodies=['visitor', 'sun'], message='Captured by Sun'),
                         dict(kind='capture', time=.25, bodies=['visitor', 'jupiter'], message='Captured by Jupiter')])
            for i, value in enumerate((5e-7, 1e-6))]
    experiment = dict(worlds=[dict(name='+ Tides', bodies=dict(new=[dict(id='visitor', name='Visitor', mass=1e-6)]))])
    for run in runs:
        run['bodies'][0]['name'] = 'Sun'
        run['bodies'].append(dict(id='visitor', name='Visitor'))
    path = tmp_path / 'names.sidereel'
    path.write_text(json.dumps(dict(schema='sidereel-playback-v2', experiment=experiment,
                                    worlds=[dict(name='+ Tides', physics={}, runs=runs)])))
    window = PlayerShell(path)
    window.timer.stop()
    try:
        for percent in (50, 100):
            assert f'+ Tides @ {percent}% Visitor mass · Status' in window.inspection.toPlainText()
        title = '+ Tides @ 50% Visitor mass'
        assert window.world_labels[0].text() == title
        assert window.world_labels[0].toolTip() == title
        line = 'Visitor captured by Sun • 0.25 yr • ' + title
        assert window.event_menu.actions()[0].text() == line
        browser = window.inspection_pages['Captures']
        assert line in browser.toPlainText()
        assert 'Visitor captured by Jupiter • 0.25 yr • ' + title in browser.toPlainText()
        cursor = browser.document().find('Visitor')
        cursor.movePosition(QTextCursor.MoveOperation.Right, QTextCursor.MoveMode.KeepAnchor, 1)
        assert cursor.charFormat().foreground().color().name() == '#e6c36a'
        assert not cursor.charFormat().fontUnderline()
    finally:
        window.close()
        app.processEvents()
