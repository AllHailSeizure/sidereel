"""Inspector formatting uses stored data and does not require Qt."""
import json

from simulations.star_system.inspector import recorded_events, sections
from test_player import _run


def texts(section):
    return '\n'.join(row.text for row in section.rows)


def test_status_and_empty_states():
    result = sections(_run(0), 'Base')
    assert [section.title for section in result] == ['Status', 'Events', 'Run', 'Assumptions', 'Provenance']
    assert 'Finished · 1 yr' in texts(result[0])
    assert texts(result[1]) == 'No events recorded'
    assert texts(result[3]) == 'None recorded for this run'
    assert texts(result[4]) == 'None recorded for this run'
    for status, reason in [('halted', 'Close encounter unresolved'), ('stopped', 'Stop on contact'),
                           ('cancelled', '')]:
        result = sections(_run(0, status=status, reason=reason, end=.5), 'Base',
                          scan={'stopped_because': 'max_runs'})
        assert 'Ended early at 0.5 yr of 1 yr' in texts(result[0])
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
    assert '0.2 yr - Close encounter - sun, earth - Near' in texts(result[1])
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
        assert 'Ended early at 0.5 yr' in window.inspection.toPlainText()
        assert '<near>' in window.inspection_pages['Flyby'].toPlainText()
        cursor = window.inspection.document().find('Setup digest: ' + 'd' * 12)
        assert cursor.charFormat().toolTip() == 'Setup digest: ' + 'd' * 64
        window.inspection.verticalScrollBar().setValue(window.inspection.verticalScrollBar().maximum())
        window._focus_slot(0)
        assert window.inspection.verticalScrollBar().value() == 0
        window._focus_slot(1)
        window.inspection_pages['Flyby'].anchorClicked.emit(QUrl('1'))
        assert window.player.time == .25
    finally:
        window.close()
        app.processEvents()
