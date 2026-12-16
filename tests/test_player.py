"""Headless player: recorded samples, views, and the control-board transport."""
import csv
import json
from math import hypot, isnan
from pathlib import Path

import pytest
from matplotlib.figure import Figure

from sidereel.playback.player import (
    GOLD, INNER_LIMIT_AU, OUTER_LIMIT_AU, VIEW_INNER_OUTER, VIEW_SWEEP, VIEW_OVERLAY,
    Player, export_overlay_csv, export_overlay_png, export_overlay_svg,
    export_split_gif, export_split_png, load_playback, render, run_caption, run_notes,
)


def _body(body_id, kind, color):
    return {'id': body_id, 'name': body_id, 'kind': kind, 'color': color}


def _run(index, *, status='complete', reason='', end=1.0, variable=None, events=(), z=None, earth_x=1.0):
    def point(x, y):
        return [x, y, z] if z is not None else [x, y]

    samples = []
    for step in range(5):
        time = end * step / 4
        samples.append({
            'time': time,
            'ids': ['sun', 'earth'],
            'mass': [1.0, 3e-6],
            'r': [point(0.0, 0.0), point(earth_x + 0.1 * index, time)],
            'v': [[0.0, 0.0], [0.0, 1.0]],
        })
    return {
        'index': index,
        'status': status,
        'reason': reason,
        'requested_years': 1.0,
        'duration_years': end,
        'time_start': 0.0,
        'time_end': end,
        'variable': variable,
        'bodies': [_body('sun', 'star', '#fff0d9'), _body('earth', 'planet', '#51a9ef')],
        'samples': samples,
        'events': list(events),
    }


def _playback(*runs):
    return {'schema': 'sidereel-playback-v1', 'runs': list(runs)}


def _texts(figure):
    return [artist.get_text() for artist in figure.findobj(lambda artist: hasattr(artist, 'get_text')) if artist.get_text()]


def test_playback_rejects_a_file_that_is_not_the_recording_schema():
    with pytest.raises(ValueError, match='sidereel-playback-v1'):
        load_playback({'schema': 'sidereel-experiment-v1', 'runs': []})


@pytest.mark.parametrize('schema', ['v1', 'v2'])
def test_legacy_playback_infers_missing_bounds_and_preserves_contact_samples(schema):
    runs = [
        {'status': 'complete', 'samples': [
            {'time': 2., 'ids': ['sun', 'earth'], 'r': [[0, 0, 0], [1, 0, 0]], 'phase': 'pre',
             'v': [[0, 0], [0, 1]], 'mass': [1., None]},
            {'time': 2., 'ids': ['sun'], 'r': [[0, 0, 0]], 'phase': 'post', 'v': None, 'mass': []},
            {'time': 3., 'ids': ['sun'], 'r': [[0, 0, 0]]},
        ]},
        {'status': 'complete', 'time_start': 2., 'samples': [
            {'time': 2., 'ids': ['sun'], 'r': [[0, 0, 0]]},
            {'time': 3., 'ids': ['sun'], 'r': [[0, 0, 0]]},
        ]},
    ]
    playback = (_playback(*runs) if schema == 'v1' else
                dict(schema='sidereel-playback-v2', worlds=[dict(name='Legacy', runs=runs)]))
    player = Player(playback)
    assert player.interval() == (2., 3.)
    assert player.transport_times() == [2., 3.]
    assert [sample['phase'] for sample in player.current['samples'][:2]] == ['pre', 'post']
    assert player.comparison().common_start == 2.
    assert player.comparison().common_end == 3.
    assert 'time_start' not in runs[0] and 'time_end' not in runs[0] and 'time_end' not in runs[1]


@pytest.mark.parametrize('fields, message', [
    ({'time': float('inf')}, 'time must be a finite number'),
    ({'time': -.1}, 'sample times must be nondecreasing'),
    ({'ids': ['sun', 'sun']}, 'unique body IDs'),
    ({'ids': ['sun', 1]}, 'unique body IDs'),
    ({'r': [[0, 0]]}, 'positions'),
    ({'r': [[0, 0], [1, 0, 0]]}, 'positions'),
    ({'r': [[0, 0, 0], [1, 0, 0]]}, 'positions'),
    ({'r': [[0, 0], [1, float('nan')]]}, 'positions'),
    ({'v': [[0, 0]]}, 'velocities'),
    ({'v': [[0, 0], [0, 'fast']]}, 'velocities'),
    ({'mass': [1.]}, 'mass'),
])
def test_playback_rejects_malformed_samples_in_any_world(fields, message):
    worlds = [dict(name=name, runs=[_run(0), _run(1)]) for name in ('Baseline', 'Hidden')]
    worlds[1]['runs'][1]['samples'][1].update(fields)
    playback = dict(schema='sidereel-playback-v2', worlds=worlds)
    with pytest.raises(ValueError, match=f"World 'Hidden', run 2, sample 2: .*{message}"):
        load_playback(playback)


@pytest.mark.parametrize('fields, message', [
    ({'time_start': float('nan')}, 'time_start must be a finite number'),
    ({'time_end': True}, 'time_end must be a finite number'),
    ({'time_end': -1.}, 'finite, ordered span'),
    ({'duration_years': 'one'}, 'duration_years must be a finite number'),
    ({'variable': 'mass'}, 'variable must be an object'),
    ({'bodies': [{'name': 'Sun'}]}, 'body definition with an id'),
    ({'formation_events': [{'kind': 'merge'}]}, 'formation_events entry 1: an event needs a kind and finite time'),
    ({'collision_events': [{'kind': 'stop', 'time': .5, 'parent_ids': 'sun'}]}, 'parent_ids must be a list'),
    ({'branch_point': {'kind': 'branch'}}, 'branch_point: an event needs a kind and finite time'),
])
def test_playback_rejects_invalid_transport_or_plotting_metadata(fields, message):
    run = _run(0)
    run.update(fields)
    with pytest.raises(ValueError, match=f"World 'Recorded world', run 1.*{message}"):
        load_playback(_playback(run))


def test_qt_rejected_open_preserves_player_and_movie_source(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox
    from sidereel import export_dialog
    from sidereel.playback.player_window import PlayerShell

    first = tmp_path / 'valid.sidereel'
    first.write_text(json.dumps(_playback(_run(0))), encoding='utf-8')
    rejected = tmp_path / 'invalid.sidereel'
    rejected.write_text(json.dumps(_playback(dict(status='complete', samples=[
        dict(time=0., ids=['sun'], r=[[0, 0]]),
        dict(time=1., ids=['sun', 'earth'], r=[[0, 0]]),
    ]))), encoding='utf-8')
    warnings, exported = [], []

    class CaptureExport:
        def __init__(self, source, playback, window, **kwargs):
            exported.append((source, playback))

        def exec(self):
            pass

    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(rejected), ''))
    monkeypatch.setattr(QMessageBox, 'warning', lambda window, title, message: warnings.append(message))
    monkeypatch.setattr(export_dialog, 'ExportDialog', CaptureExport)
    app = QApplication.instance() or QApplication([])
    window = PlayerShell(first)
    window.timer.stop()
    try:
        active = window.player
        active.seek(.5)
        window._choose_file()
        assert len(warnings) == 1 and 'run 1, sample 2: positions' in warnings[0]
        assert window.player is active and active.time == .5 and active.paused
        assert window.playback_path == first
        assert window.export_action.isEnabled()
        window.export_action.trigger()
        assert exported == [(first, load_playback(first))]
    finally:
        window.close()
        app.processEvents()


def test_transport_selects_samples_and_does_not_change_the_recording():
    sun_mass = {'parameter': 'mass', 'body': 'sun', 'value': 1.3, 'unit': 'solar_mass'}
    playback = _playback(_run(0, variable=sun_mass), _run(1, variable=dict(sun_mass, value=1.4)))
    before = json.dumps(playback)
    player = Player(playback)
    assert run_caption(player.current) == '130% sun mass'
    player.years_per_second = 1
    player.runs_per_second = 2
    player.advance(0.25)
    assert player.run_index == 0
    assert player.time == pytest.approx(0.25)
    player.advance(1.25)
    assert player.run_index == 1
    assert player.time == pytest.approx(0.0)
    assert json.dumps(playback) == before


def test_pause_holds_the_playhead_and_the_last_run_stops():
    player = Player(_playback(_run(0), _run(1)))
    player.pause()
    player.advance(2)
    assert player.time == 0
    player.play()
    player.years_per_second = 100
    player.runs_per_second = 10
    player.advance(10)
    assert player.paused
    assert player.run_index == 1


def test_reset_checkbox_keeps_the_timestamp_when_it_is_off():
    player = Player(_playback(_run(0), _run(1)))
    player.reset_each_run = False
    player.years_per_second = 1
    player.runs_per_second = 2
    player.advance(1.5)
    assert player.run_index == 1
    assert player.time == pytest.approx(1.0)


def test_run_slider_switches_member_without_recalculating():
    playback = _playback(_run(0), _run(1))
    player = Player(playback)
    player.time = 0.4
    player.set_run(1)
    assert player.run_index == 1
    assert player.left_index == 1
    assert player.time == 0
    assert playback['runs'][1]['samples'][-1]['r'][1][0] == pytest.approx(1.1)


def test_a_finished_collision_is_not_an_early_end_and_a_halt_is():
    collision = {'time': 0.2, 'kind': 'collision', 'bodies': ['venus', 'earth'], 'message': 'Venus and Earth met'}
    finished = _run(0, events=[collision])
    halted = _run(1, status='halted', reason='step below the floor', end=0.3)
    assert not any(note.startswith('Ended early') for note in run_notes(finished))
    assert any(note.startswith('Collision at 0.2 yr') for note in run_notes(finished))
    assert run_notes(halted)[0].startswith('Ended early (halted)')


def test_sweep_is_one_plot_without_axis_values_and_a_duration():
    player = Player(_playback(_run(0, variable={'parameter': 'mass', 'body': 'sun', 'value': 1, 'unit': 'solar_mass'})))
    player.time = 1
    figure = Figure()
    render(player, figure)
    assert player.view == VIEW_SWEEP
    assert len(figure.axes) == 1
    axis = figure.axes[0]
    assert axis.get_xticks().size == 0
    assert axis.get_yticks().size == 0
    assert axis.title.get_color() == GOLD
    assert axis.title.get_text() == 'Recorded world @ 100% sun mass'
    assert any(text.startswith('Duration') and 'yr' in text for text in _texts(figure))
    assert list(axis.lines[1].get_xdata()) == pytest.approx([1.0, 1.0, 1.0, 1.0, 1.0])


def test_three_dimensional_playback_draws_the_horizontal_projection():
    player = Player(_playback(_run(0, z=5.0)))
    player.time = 1
    figure = Figure()
    render(player, figure)
    earth = figure.axes[0].lines[1]
    assert list(earth.get_xdata()) == pytest.approx([1.0] * 5)
    assert max(earth.get_ydata()) == pytest.approx(1.0)
    assert all(value != pytest.approx(5.0) for value in list(earth.get_xdata()) + list(earth.get_ydata()))


@pytest.mark.parametrize(
    'primary_r,primary_v,offset,delta_v,radius,speed',
    [
        ((0, 0, 8), (0, 0, 2), (0, 0, 4), (0, 0, 3), 4, 3),
        ((7, -4, 8), (5, -4, 2), (-3, 4, 12), (-2, 3, 6), 13, 7),
        ((7, -4), (5, -4), (-3, 4), (-5, 12), 5, 13),
    ],
    ids=['vertical', 'spatial', 'planar'],
)
def test_overlay_and_csv_use_full_primary_relative_frame(tmp_path, primary_r, primary_v, offset, delta_v, radius, speed):
    run = _run(0)
    for sample in run['samples']:
        origin = [position + velocity * sample['time'] for position, velocity in zip(primary_r, primary_v)]
        sample.update(
            ids=['earth', 'sun'],
            mass=[3e-6, 1.0],
            r=[[position + delta for position, delta in zip(origin, offset)], origin],
            v=[[velocity + delta for velocity, delta in zip(primary_v, delta_v)], primary_v],
        )
    player = Player(_playback(run))
    player.set_view(VIEW_OVERLAY)
    player.time = run['time_end']
    times = [sample['time'] for sample in run['samples']]
    figure = Figure()
    for observable, expected in [('radius', radius), ('speed', speed)]:
        player.observable = observable
        render(player, figure)
        earth_trail = figure.axes[0].lines[1]
        assert earth_trail.get_xdata() == pytest.approx([offset[0]] * len(times))
        assert earth_trail.get_ydata() == pytest.approx([offset[1]] * len(times))
        (scalar_line,) = figure.axes[1].lines
        assert scalar_line.get_xdata() == pytest.approx(times)
        assert scalar_line.get_ydata() == pytest.approx([expected] * len(times))

    path = tmp_path / 'overlay.csv'
    export_overlay_csv(player, path)
    with path.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert {row['world'] for row in rows} == {'Recorded world'}
    fields = ('x_au', 'y_au', 'z_au', 'radius_au', 'speed_au_per_year')
    earth_z = str(offset[2]) if len(offset) == 3 else ''
    sun_z = '0' if len(offset) == 3 else ''
    earth_rows = [row for row in rows if row['body_id'] == 'earth']
    sun_rows = [row for row in rows if row['body_id'] == 'sun']
    assert [float(row['time_years']) for row in earth_rows] == times
    assert [tuple(row[field] for field in fields) for row in earth_rows] == [
        (str(offset[0]), str(offset[1]), earth_z, str(radius), str(speed)),
    ] * len(times)
    assert [tuple(row[field] for field in fields) for row in sun_rows] == [('0', '0', sun_z, '0', '0')] * len(times)


def test_overlay_omits_a_shorter_run_and_exports_it_as_not_equal_time(tmp_path):
    finished = _run(0, variable={'parameter': 'mass', 'body': 'sun', 'value': 1.0, 'unit': 'solar_mass'})
    other = _run(1, variable={'parameter': 'mass', 'body': 'sun', 'value': 1.1, 'unit': 'solar_mass'})
    halted = _run(2, status='cancelled', reason='cancelled', end=0.2,
                  variable={'parameter': 'mass', 'body': 'sun', 'value': 1.2, 'unit': 'solar_mass'})
    player = Player(_playback(finished, other, halted))
    player.set_view(VIEW_OVERLAY)
    player.time = 1
    figure = Figure()
    render(player, figure)
    labels = figure.axes[0].get_legend().get_texts()
    assert [text.get_text() for text in labels] == ['Recorded world @ 100% sun mass', 'Recorded world @ 110% sun mass']
    assert any('Not an equal-time result' in text and '120%' in text for text in _texts(figure))
    png = tmp_path / 'overlay.png'
    svg = tmp_path / 'overlay.svg'
    csv_path = tmp_path / 'overlay.csv'
    export_overlay_png(player, png)
    export_overlay_svg(player, svg)
    export_overlay_csv(player, csv_path)
    assert png.read_bytes().startswith(b'\x89PNG')
    assert b'<svg' in svg.read_bytes()
    rows = csv_path.read_text(encoding='utf-8').splitlines()
    assert rows[0].split(',')[:3] == ['run_index', 'status', 'equal_time']
    assert any(row.split(',')[2] == 'no' and 'Ended early' in row for row in rows[1:])
    assert any(row.split(',')[2] == 'yes' for row in rows[1:])


def test_built_unequal_step_sweep_compares_at_the_shared_endpoint(tmp_path):
    from PyQt6.QtWidgets import QApplication
    from sidereel.experiment_file import empty_experiment, main
    from sidereel.playback.player_window import PlayerShell

    document = empty_experiment()
    document['dimensions'] = 2
    document['worlds'][0]['bodies'] = {'catalog': ['sun'], 'new': [dict(
        id='probe', name='Probe', kind='planet', mass=1e-6, radius=1e-5, r=[1, 0], v=[0, 6])]}
    document['experiment']['independent_variable'] = dict(
        parameter='distance', body='probe', start=.08, stop=1., step=.92)
    document['experiment']['fixed_duration'] = {'years': .002}
    source = tmp_path / 'unequal.json'
    source.write_text(json.dumps(document), encoding='utf-8')
    assert main(['--build', str(source)]) == 0

    app = QApplication.instance() or QApplication([])
    window = PlayerShell(source.with_suffix('.sidereel'))
    window.timer.stop()
    try:
        player = window.player
        inner, outer = player.runs
        assert [run['status'] for run in player.runs] == ['complete', 'complete']
        assert [run['completed_steps'] for run in player.runs] == [12, 1]
        assert inner['time_end'] == pytest.approx(.002160766)
        assert outer['time_end'] == pytest.approx(.01)
        inner_end, outer_end = inner['time_end'], outer['time_end']
        window.run_slider.setValue(1)
        window.state_slider.setValue(window.state_slider.maximum())
        assert player.time == outer_end
        window.view_actions['overlay'].trigger()
        assert player.time == outer_end

        def relative(sample, field):
            sun, probe = (sample[field][sample['ids'].index(key)] for key in ('sun', 'probe'))
            return [b - a for a, b in zip(sun, probe)]

        def common_value(field):
            before, after = (relative(sample, field) for sample in outer['samples'])
            return [a + inner_end / outer_end * (b - a) for a, b in zip(before, after)]

        shared_xy = [relative(inner['samples'][-1], 'r'), common_value('r')]
        shared_speed = [hypot(*relative(inner['samples'][-1], 'v')), hypot(*common_value('v'))]
        _, _, canvas = window.world_canvases[0]
        view, radius_chart = canvas.figure.axes
        assert f'shared time {inner_end:.9g} yr' in view.title.get_text()
        assert f'playhead {outer_end:.9g} yr' in view.title.get_text()
        assert any('interpolated from 0–0.01 yr' in label.get_text() for label in view.get_legend().get_texts())
        for line, xy in zip(view.lines[1::2], shared_xy, strict=True):
            assert (line.get_xdata()[-1], line.get_ydata()[-1]) == pytest.approx(xy)
        for line, xy in zip(radius_chart.lines, shared_xy, strict=True):
            assert line.get_xdata()[-1] == inner_end
            assert line.get_ydata()[-1] == pytest.approx(hypot(*xy))
        player.set_observable('speed')
        window._redraw()
        for line, speed in zip(canvas.figure.axes[1].lines, shared_speed, strict=True):
            assert line.get_xdata()[-1] == inner_end
            assert line.get_ydata()[-1] == pytest.approx(speed)

        destination = tmp_path / 'unequal.csv'
        export_overlay_csv(player, destination)
        with destination.open(encoding='utf-8', newline='') as handle:
            rows = [row for row in csv.DictReader(handle) if row['body_id'] == 'probe']
        for index, (run, xy, speed) in enumerate(zip(player.runs, shared_xy, shared_speed, strict=True)):
            member = [row for row in rows if row['run_index'] == str(index)]
            assert [float(row['time_years']) for row in member if row['row_type'] == 'native'] == [
                sample['time'] for sample in run['samples']]
            assert {float(row['comparison_time_years']) for row in member} == {inner_end}
            (comparison,) = [row for row in member if row['equal_time'] == 'yes']
            assert float(comparison['time_years']) == inner_end
            assert [float(comparison[field]) for field in ('x_au', 'y_au')] == pytest.approx(xy)
            assert float(comparison['radius_au']) == pytest.approx(hypot(*xy))
            assert float(comparison['speed_au_per_year']) == pytest.approx(speed)
            assert comparison['comparison_method'] == ('recorded' if index == 0 else 'interpolated')
            assert comparison['row_type'] == ('native' if index == 0 else 'comparison')
        assert float(comparison['comparison_sample_start_years']) == 0
        assert float(comparison['comparison_sample_end_years']) == outer_end
    finally:
        window.close()
        app.processEvents()


def test_overlay_uses_both_contact_sides_and_selects_post_contact_at_the_epoch(tmp_path):
    run = _run(0, events=[dict(time=.5, kind='graze')])
    initial, pre, post, final = (run['samples'][index] for index in (0, 2, 3, 4))
    run['samples'] = [initial, pre, post, final]
    pre['phase'] = 'pre'
    post.update(phase='post', time=.5)
    pre['v'][1][1] = 2
    post['v'][1][1] = 8
    final['v'][1][1] = 9
    player = Player(_playback(run))
    player.set_view(VIEW_OVERLAY)
    player.set_observable('speed')
    figure = Figure()
    player.seek(.25)
    render(player, figure)
    (speed,) = figure.axes[1].lines
    assert speed.get_xdata()[-1] == .25
    assert speed.get_ydata()[-1] == pytest.approx(1.5)

    player.seek_sample(1)
    render(player, figure)
    (speed,) = figure.axes[1].lines
    assert list(speed.get_xdata()) == [0., .5, .5]
    assert list(speed.get_ydata()) == [1., 2., 8.]
    assert 'after contact' in figure.axes[0].get_legend().get_texts()[0].get_text()
    destination = tmp_path / 'contact.csv'
    export_overlay_csv(player, destination)
    with destination.open(encoding='utf-8', newline='') as handle:
        contact = [row for row in csv.DictReader(handle) if row['body_id'] == 'earth' and float(row['time_years']) == .5]
    assert [(row['sample_phase'], row['equal_time'], float(row['speed_au_per_year'])) for row in contact] == [
        ('pre', 'no', 2.), ('post', 'yes', 8.)]

    player.seek(.75)
    render(player, figure)
    (speed,) = figure.axes[1].lines
    assert speed.get_xdata()[-1] == .75
    assert speed.get_ydata()[-1] == pytest.approx(8.5)

    player.set_view(VIEW_SWEEP)
    player.seek_sample(1)
    render(player, figure)
    assert figure.axes[0].lines[1].get_ydata()[-1] == pre['r'][1][1]
    player.seek_sample(2)
    render(player, figure)
    assert figure.axes[0].lines[1].get_ydata()[-1] == post['r'][1][1]


def test_overlay_and_csv_disclose_held_state_when_contact_has_no_matching_frames(tmp_path):
    run = _run(0, events=[dict(time=.5, kind='graze')])
    player = Player(_playback(run))
    player.set_view(VIEW_OVERLAY)
    player.seek(.4)
    figure = Figure()
    render(player, figure)
    assert 'shared time 0.4 yr' in figure.axes[0].title.get_text()
    assert 'held at 0.25 yr' in figure.axes[0].get_legend().get_texts()[0].get_text()
    (radius,) = figure.axes[1].lines
    assert radius.get_xdata()[-1] == .25
    destination = tmp_path / 'held.csv'
    export_overlay_csv(player, destination)
    with destination.open(encoding='utf-8', newline='') as handle:
        (state,) = [row for row in csv.DictReader(handle) if row['row_type'] == 'comparison' and row['body_id'] == 'earth']
    assert state['comparison_method'] == 'held'
    assert float(state['comparison_time_years']) == .4
    assert float(state['time_years']) == float(state['comparison_sample_start_years']) == .25
    assert state['equal_time'] == 'no'


def test_overlay_and_csv_do_not_compare_members_with_disjoint_recordings(tmp_path):
    first, second = _run(0), _run(1)
    second.update(time_start=2., time_end=3.)
    for sample in second['samples']:
        sample['time'] += 2.
    player = Player(_playback(first, second))
    player.set_view(VIEW_OVERLAY)
    figure = Figure()
    render(player, figure)
    assert 'no shared recorded time' in figure.axes[0].title.get_text()
    assert not any(axis.lines for axis in figure.axes)
    destination = tmp_path / 'disjoint.csv'
    export_overlay_csv(player, destination)
    with destination.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 20
    assert {(row['row_type'], row['equal_time'], row['comparison_time_years'], row['comparison_method'])
            for row in rows} == {('native', 'no', '', 'no shared interval')}


def test_qt_analysis_csv_covers_hidden_world_and_every_member(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QApplication, QFileDialog
    from sidereel.playback.player_window import PlayerShell

    app = QApplication.instance() or QApplication([])
    worlds = []
    for number in range(1, 6):
        runs = [_run(index, variable={'parameter': 'mass', 'body': 'sun', 'value': index + 1})
                for index in range(2)]
        worlds.append(dict(name=f'World {number}', physics={}, runs=runs))
    hidden_member = worlds[-1]['runs'][1]
    hidden_member['branch_point'] = {'time': .5}
    hidden_member['bodies'][1]['id'] = 'hidden-planet'
    for sample in hidden_member['samples']:
        sample['ids'][1] = 'hidden-planet'
    source = tmp_path / 'worlds.sidereel'
    source.write_text(json.dumps(dict(schema='sidereel-playback-v2', worlds=worlds)))
    destination = tmp_path / 'analysis.csv'
    monkeypatch.setattr(PlayerShell, '_redraw', lambda self: None)
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(destination), 'CSV (*.csv)'))
    window = PlayerShell(source)
    window.timer.stop()
    try:
        assert window.panel_worlds == [0, 1, 2, 3]
        analysis_menu = window.menus['File'].actions()[2].menu()
        export = next(action for action in analysis_menu.actions() if action.text() == 'Overlay CSV...')
        export.trigger()
        original = destination.read_bytes()
        with destination.open(encoding='utf-8', newline='') as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 100
        assert {(row['world'], row['run_index']) for row in rows if row['body_id'] == 'sun'} == {
            (world['name'], str(index)) for world in worlds for index in range(2)
        }
        assert {(row['world'], row['run_index'], row['swept_value'])
                for row in rows if row['body_id'] == 'hidden-planet'} == {('World 5', '1', '2')}
        assert window.worlds[5]['name'] == 'World 5 · branch 2'
        window._swap_world(0, 5)
        export.trigger()
        assert destination.read_bytes() == original
    finally:
        window.close()
        app.processEvents()


def test_inner_outer_limits_stay_fixed_and_export(tmp_path):
    player = Player(_playback(_run(0, earth_x=10.0), _run(1, earth_x=12.0)))
    with pytest.raises(ValueError):
        player.set_view(VIEW_INNER_OUTER)
    player.axis_limit = INNER_LIMIT_AU
    player.axes_grid = True
    player.panel_render = True
    player.time = 1
    figure = Figure()
    render(player, figure)
    assert figure.axes[0].get_xlim() == (-INNER_LIMIT_AU, INNER_LIMIT_AU)
    player.axis_limit = OUTER_LIMIT_AU
    player.set_run(1)
    render(player, figure)
    assert figure.axes[0].get_xlim() == (-OUTER_LIMIT_AU, OUTER_LIMIT_AU)
    assert figure.axes[0].get_xlabel() == 'x (AU)'
    assert not any(text.get_gid() == 'duration' for text in figure.axes[0].texts)
    png = tmp_path / 'split.png'
    gif = tmp_path / 'split.gif'
    export_split_png(player, png)
    export_split_gif(player, gif)
    assert png.read_bytes().startswith(b'\x89PNG')
    assert gif.read_bytes().startswith(b'GIF')
    assert player.run_index == 1


def test_comparison_splits_one_chosen_run_from_another():
    player = Player(_playback(
        _run(0, variable={'parameter': 'mass', 'body': 'sun', 'value': 1.0, 'unit': 'solar_mass'}),
        _run(1, variable={'parameter': 'mass', 'body': 'sun', 'value': 2.0, 'unit': 'solar_mass'})))
    player.comparing = True
    player.set_right(1)
    player.time = 1
    figure = Figure()
    render(player, figure)
    assert len(figure.axes) == 2
    assert figure.axes[0].title.get_text().startswith('Left ·')
    assert figure.axes[1].title.get_text().startswith('Right ·')
    assert '100%' in figure.axes[0].title.get_text()
    assert '200%' in figure.axes[1].title.get_text()
    assert figure.axes[0].get_xticks().size == 0


def test_player_window_opens_a_file_on_sweep_with_the_control_board(tmp_path, monkeypatch):
    import os
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    from PyQt6.QtWidgets import QApplication, QLabel
    from sidereel.playback.player_window import PlayerShell, launch
    playback = _playback(
        _run(0, variable={'parameter': 'mass', 'body': 'sun', 'value': 1.0, 'unit': 'solar_mass'}),
        _run(1, variable={'parameter': 'mass', 'body': 'sun', 'value': 1.1, 'unit': 'solar_mass'}))
    path = tmp_path / 'sweep.sidereel'
    path.write_text(json.dumps(playback), encoding='utf-8')
    application = QApplication.instance() or QApplication([])
    window = PlayerShell(path)
    window.timer.stop()
    window.player.pause()
    window.show()
    application.processEvents()
    assert list(window.view_actions) == ['sweep', 'overlay']
    assert window.view_actions['sweep'].isChecked()
    assert window.reset_each.isChecked()
    assert window.pause_button.text() == 'Pause'
    assert window.run_slider.isVisible()
    assert window.run_slider.maximum() == 1
    assert not hasattr(window, 'compare_check')
    assert window.within_speed.suffix() == ' yr/s'
    assert window.between_speed.suffix() == ' runs/s'
    window.run_slider.setValue(1)
    application.processEvents()
    assert window.player.run_index == 1
    window.view_actions['overlay'].trigger()
    application.processEvents()
    assert window.player.view == 'overlay'
    assert not window.view_actions['sweep'].isChecked()
    window.close()
    monkeypatch.chdir(tmp_path)
    home = PlayerShell(None)
    home.show()
    application.processEvents()
    assert home.player is None
    assert home.stack.currentWidget() is home.home
    assert home.open_button.text() == 'Open playback file'
    from sidereel.preset_sweeps import PRESETS
    assert home.preset_list.count() == len(PRESETS)
    home.preset_list.setCurrentRow(1)
    assert home.preset_summary.text() == PRESETS[1].summary
    labels = [label.text() for label in home.home.findChildren(QLabel)]
    assert 'Open a finished .sidereel playback file.' in labels
    assert [label for label in labels if label.startswith('sidereel --build ')] == [
        'sidereel --build "path/to/experiment.json"',
    ]
    assert 'Example experiment files from the source checkout' in labels
    home.close()
    assert launch(['--help']) == 0
    assert launch([str(tmp_path / 'notes.json')]) == 2


def test_cli_help_does_not_import_the_qt_desktop():
    import sys
    from sidereel.__main__ import main
    sys.modules.pop('sidereel.desktop', None)
    with pytest.raises(SystemExit) as caught:
        main(['--help'])
    assert caught.value.code == 0
    assert 'sidereel.desktop' not in sys.modules


def test_module_entry_sends_a_playback_path_to_the_player(tmp_path):
    from sidereel.__main__ import main
    notes = tmp_path / 'notes.json'
    notes.write_text('{}', encoding='utf-8')
    assert main([str(notes)]) == 2


def test_player_source_does_not_call_the_integrator():
    source = Path(__import__('sidereel.playback.player', fromlist=['player']).__file__).read_text(encoding='utf-8')
    assert 'Calculation' not in source
    assert 'build_experiment' not in source
    assert 'from .recording' not in source


@pytest.mark.parametrize('unit,value,expected', [
    ('scale', .5, '50% visitor speed'),
    ('percentage', 75, '75% visitor speed'),
    ('AU/Julian_year', 2, '2 AU/yr visitor speed'),
])
def test_swept_units_fall_back_to_recorded_units(unit, value, expected):
    run = _run(0, variable=dict(parameter='speed', body='visitor', value=value, unit=unit))
    assert run_caption(run) == expected


def test_custom_mass_sweep_uses_disclosed_base_only():
    run = _run(0, variable=dict(parameter='mass', body='visitor', value=5e-7, unit='solar_mass'))
    experiment = dict(worlds=[dict(bodies=dict(new=[dict(id='visitor', mass=1e-6)]))])
    assert run_caption(run, experiment) == '50% visitor mass'
    assert run_caption(run) == '5e-07 solar masses visitor mass'


def test_decluttered_settings_notes_and_full_screen_scale(tmp_path):
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QApplication, QGroupBox, QLabel
    from sidereel.playback.player_window import PlayerShell
    app = QApplication.instance() or QApplication([])
    run = _run(0)
    run['reason'] = 'Long end note ' * 50
    run['status'] = 'halted'
    path = tmp_path / 'notes.sidereel'
    path.write_text(json.dumps(_playback(run)))
    window = PlayerShell(path)
    window.timer.stop()
    window.show()
    app.processEvents()
    try:
        assert list(window.menus) == ['File', 'View', 'Help']
        assert window.list_action.shortcut().toString() == 'Ctrl+L'
        assert window.distance_actions['labels'].isChecked()
        assert window.distance_mode == 'labels'
        assert window.world_canvases[0][2].figure.axes[0].get_xlabel() == 'x (AU)'
        window.distance_actions['off'].trigger()
        assert window.distance_mode == 'off'
        assert window.world_canvases[0][2].figure.axes[0].get_xlabel() == ''
        window.distance_actions['labels'].trigger()
        assert window.distance_actions['labels'].isChecked()
        assert not hasattr(window, 'default_scale')
        assert window.state_slider.isVisible()
        assert not window.settings.isAncestorOf(window.state_slider)
        assert not window.event_menu.isEnabled()
        assert not hasattr(window, 'event_combo')
        assert not hasattr(window, 'state_label')
        assert window.settings.isHidden()
        assert isinstance(window.world_labels[0], QLabel)
        assert window.world_labels[0].textFormat() == Qt.TextFormat.PlainText
        assert not any(group.title() == 'Inspector' for group in window.findChildren(QGroupBox))
        for old in ('world_picker', 'world_slots', 'replace_slot', 'assign_world', 'compare_check', 'view_combo'):
            assert not hasattr(window, old)
        assert run['reason'].strip() in window.world_canvases[0][0].toolTip()
        assert run['reason'].strip() in window.inspection.toPlainText()
        window._full_slot(0)
        window._scale_slot(0)
        assert window.world_canvases[0][2].figure.axes[0].get_xlim() == (-2, 2)
        window.world_canvases[0][1].click()
        assert window.world_mode == 'panels'
        assert window.panel_scales[0] == 'inner'
        window._show_settings()
        app.processEvents()
        assert not hasattr(window, 'grid_check')
        assert not window.ancestry_controls.isVisible()
    finally:
        window.close()
        app.processEvents()


def test_main_progress_event_menu_and_scale_override_across_runs(tmp_path):
    from PyQt6.QtWidgets import QApplication
    from sidereel.playback.player_window import PlayerShell
    app = QApplication.instance() or QApplication([])
    event = dict(time=.5, kind='capture', message='Captured planet')
    path = tmp_path / 'transport.sidereel'
    path.write_text(json.dumps(_playback(_run(0, events=[event]), _run(1, earth_x=10))))
    window = PlayerShell(path)
    window.timer.stop()
    window.show()
    app.processEvents()
    try:
        assert window.state_slider.isVisible()
        assert window.run_slider.isVisible()
        assert window.event_menu.isEnabled()
        action, = window.event_menu.actions()
        assert action.text() == 'No body recorded • 0.50 yr • Recorded world'
        action.trigger()
        assert window.player.paused
        assert window.player.time == .5
        assert window.state_slider.value() == 2
        assert window.shared_time.text() == '0.50 / 1.00 yr'
        window.state_slider.setValue(3)
        assert window.player.time == .75
        assert window.shared_time.text() == '0.75 / 1.00 yr'
        assert window.panel_scales[0] == 'fit'
        window.run_slider.setValue(1)
        assert window.panel_scales[0] == 'fit'
        assert not window.event_menu.isEnabled()
        assert not window.event_menu.actions()
        window._scale_slot(0)
        assert window.panel_scales[0] == 'inner'
        window.run_slider.setValue(0)
        window.run_slider.setValue(1)
        assert window.panel_scales[0] == 'inner'
        assert window.world_canvases[0][2].figure.axes[0].get_xlim() == (-2, 2)
        window._scale_slot(0)
        assert window.panel_scales[0] == 'outer'
        assert window.world_canvases[0][2].figure.axes[0].get_xlim() == (-35, 35)
        window.run_slider.setValue(0)
        assert window.panel_scales[0] == 'outer'
        window._scale_slot(0)
        assert window.panel_scales == ['fit'] * 4
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize('grid', [False, True])
def test_panel_fit_preserves_sweep_autofit_and_midrun_trails(grid):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    player = Player(_playback(_run(0, earth_x=5.2)))
    player.seek(.85)
    figures = [Figure(figsize=(5, 4)), Figure(figsize=(5, 4))]
    for figure in figures:
        FigureCanvasAgg(figure)
    render(player, figures[0])
    player.panel_render = True
    player.axis_limit = None
    player.axes_grid = grid
    render(player, figures[1])
    for figure in figures:
        figure.canvas.draw()
    # The same auto-fit algorithm and margins, allowing for panel plot aspect.
    panel = figures[1].axes[0]
    assert panel.get_aspect() == figures[0].axes[0].get_aspect()
    assert panel.get_adjustable() == 'datalim'
    assert panel.margins() == figures[0].axes[0].margins()
    for expected, actual in zip(figures[0].axes[0].lines, panel.lines):
        np.testing.assert_array_equal(actual.get_xydata(), expected.get_xydata())
        assert len(actual.get_xydata()) == 4
        assert actual.get_linewidth() > 0
    planet = panel.lines[1].get_xydata()
    assert np.ptp(planet[:, 1]) > 0
    assert panel.get_xlim()[0] < planet[0, 0] < panel.get_xlim()[1]
    assert panel.get_ylim()[0] < planet[0, 1] < planet[-1, 1] < panel.get_ylim()[1]


@pytest.mark.parametrize('planned,recorded,expected', [(2, .93, 2), (1, 2, 2), (None, 1, 1)])
def test_shared_interval_covers_plan_and_recording(planned, recorded, expected):
    playback = _playback(_run(0, end=recorded))
    playback['experiment'] = {'fixed_duration': {'years': planned} if planned else None,
                              'open_scan': {'years': 10}}
    player = Player(playback)
    assert player.interval() == (0, expected)
    player.seek(100)
    assert player.time == expected
    player.seek(0)
    player.play()
    player.advance(expected)
    assert player.time == expected
    assert player.paused


def test_shared_transport_outlasts_focused_early_world(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QApplication
    import sidereel.playback.player_window as module
    app = QApplication.instance() or QApplication([])
    short = _run(0, status='halted', reason='step floor', end=.93)
    playback = dict(schema='sidereel-playback-v2', experiment={'fixed_duration': {'years': 2}},
                    worlds=[dict(name='Baseline', physics={}, runs=[_run(0, end=1.5)]),
                            dict(name='+Tides', physics={}, runs=[short])])
    path = tmp_path / 'early.sidereel'
    path.write_text(json.dumps(playback))
    window = module.PlayerShell(path)
    window.timer.stop()
    rendered = []
    original = module.render

    def capture(player, figure):
        rendered.append((player.current['time_end'], player.time))
        original(player, figure)

    monkeypatch.setattr(module, 'render', capture)
    try:
        window.player.seek(.85)
        window._focus_slot(1)
        assert window.shared_time.text() == '0.85 / 2.00 yr'
        assert 'Ended early at 0.93 yr' in window.inspection.toPlainText()
        window.state_slider.setValue(window.state_slider.maximum())
        assert window.player.time == 2
        assert window.shared_time.text() == '2.00 / 2.00 yr'
        assert (.93, .93) in rendered
        window.player.seek(.85)
        window.player.play()
        window.player.advance(1)
        window._redraw()
        assert window.player.time == pytest.approx(1.85)
        assert not window.player.paused
        assert window.shared_time.text() == '1.85 / 2.00 yr'
        window.player.advance(.2)
        assert window.player.time == 2
        assert window.player.paused
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize('view', ['sweep', 'overlay'])
def test_distance_modes_and_side_inspector(tmp_path, view):
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QApplication
    from sidereel.playback.player_window import PlayerShell
    app = QApplication.instance() or QApplication([])
    path = tmp_path / 'distance.sidereel'
    path.write_text(json.dumps(_playback(_run(0))))
    window = PlayerShell(path)
    window.timer.stop()
    window.show()
    app.processEvents()
    try:
        assert window.distance_mode == 'labels'
        assert not hasattr(window, 'grid_check')
        assert '#2E2722' in window.inspector_tabs.styleSheet()
        assert [window.inspector_tabs.tabText(i) for i in range(window.inspector_tabs.count())] == [
            'Status', 'Captures', 'Collisions', 'Close encounters', 'Escapes', 'Run errors', 'Color']
        inspector_left = window.inspector_tabs.mapTo(window.board, window.inspector_tabs.rect().topLeft()).x()
        assert window.world_stack.mapTo(window.board, window.world_stack.rect().topRight()).x() < inspector_left
        assert window.state_slider.mapTo(window.board, window.state_slider.rect().topRight()).x() < inspector_left
        window._set_view(view)
        for mode in ('graph', 'off', 'labels'):
            window.distance_actions[mode].trigger()
            app.processEvents()
            assert sum(action.isChecked() for action in window.distance_actions.values()) == 1
            _, _, canvas = window.world_canvases[0]
            axis = canvas.figure.axes[0]
            assert axis.get_xlabel() == ('' if mode == 'off' else 'x (AU)')
            assert axis.get_ylabel() == ('' if mode == 'off' else 'y (AU)')
            if mode != 'off':
                from matplotlib.colors import to_rgba
                assert all(spine.get_edgecolor() == to_rgba('#31485f') for spine in axis.spines.values())
            assert bool(len(axis.get_xticks())) == (mode != 'off')
            assert bool(len(axis.get_yticks())) == (mode != 'off')
            assert any(line.get_visible() for line in axis.get_xgridlines()) == (mode == 'graph')
            assert any(line.get_visible() for line in axis.get_ygridlines()) == (mode == 'graph')
        header = window.panel_headers[0]
        label = window.world_labels[0]
        assert label.alignment() == Qt.AlignmentFlag.AlignCenter
        bounds = canvas.figure.axes[0].get_position()
        assert abs(header.contentsRect().right() - canvas.width() * bounds.x1) <= 2
        assert abs(label.geometry().center().x() - canvas.width() * (bounds.x0 + bounds.x1) / 2) <= 2
        for title in ('Status', 'Run', 'Assumptions', 'Provenance'):
            assert title in window.inspection.toPlainText()
    finally:
        window.close()
        app.processEvents()


def test_inspector_event_categories_keep_seek_links(tmp_path):
    from PyQt6.QtCore import QUrl
    from PyQt6.QtWidgets import QApplication
    from sidereel.playback.player_window import PlayerShell, event_category
    app = QApplication.instance() or QApplication([])
    kinds = ['capture', 'collision', 'merger', 'merge', 'graze', 'fragment', 'absorption',
             'unmodeled', 'close_encounter', 'escape', 'stop', 'branch', 'orbital_change']
    assert all(event_category(kind) == 'Collisions' for kind in kinds[1:8])
    run = _run(0, status='halted', reason='Unresolved calculation', events=[
        {'kind': kind, 'time': (index + 1) / 20, 'bodies': ['earth'], 'message': kind}
        for index, kind in enumerate(kinds)])
    path = tmp_path / 'events.sidereel'
    path.write_text(json.dumps(_playback(run)))
    window = PlayerShell(path)
    window.timer.stop()
    try:
        for index, kind in enumerate(kinds):
            browser = window.inspection_pages[event_category(kind)]
            assert f'earth • {(index + 1) / 20:.2f} yr • Recorded world' in browser.toPlainText()
            browser.anchorClicked.emit(QUrl(f'event/0/0/{index + 1}'))
            assert window.player.time == (index + 1) / 20
        assert 'Unresolved calculation' in window.inspection_pages['Run errors'].toPlainText()
        assert 'Close encounter' not in window.inspection_pages['Run errors'].toPlainText()
    finally:
        window.close()
        app.processEvents()


def test_body_colors_union_and_shared_rendering():
    from copy import deepcopy
    from matplotlib.colors import to_hex
    from sidereel.panel_visuals import body_color, body_colors
    from sidereel.export import MovieScene
    run = _run(0)
    run['bodies'] = [
        _body('sun', 'star', '#ffffff'), _body('jupiter', 'planet', '#ffffff'),
        _body('visitor', 'planet', '#ffffff')]
    run['samples'] = [dict(sample, ids=['sun', 'visitor']) for sample in run['samples']]
    other = deepcopy(run)
    other['bodies'].append(_body('saturn', 'planet', '#123456'))
    other['bodies'].append(dict(_body('other-visitor', 'planet', '#000000'), name='visitor'))
    playback = _playback(run)
    playback['worlds'] = [{'runs': [run]}, {'runs': [other, run]}]
    defaults = body_colors(playback)
    assert list(defaults) == ['sun', 'jupiter', 'visitor', 'saturn']
    assert defaults == dict(sun='#ffd56a', jupiter='#d5aa85', visitor='#7ed0ff', saturn='#123456')
    overrides = {'visitor': '#ff4ad2'}
    assert body_color('visitor', '#ffffff', overrides, name='visitor') == '#ff4ad2'
    assert body_color('sun', '#ffffff', overrides, name='sun') == defaults['sun']
    before = json.dumps(playback)
    player = Player(playback)
    player.body_color_overrides.update(overrides)
    player.time = 1
    figure = Figure()
    render(player, figure)
    dot = next(a for a in figure.axes[0].collections if a.get_gid() == 'body:visitor')
    assert to_hex(dot.get_facecolors()[0]) == '#ff4ad2'
    scene = MovieScene([('World', run)], body_color_overrides=overrides)
    scene.draw(1)
    trail, dot = scene.panels[0][1]['visitor']
    assert to_hex(dot.get_facecolors()[0]) == '#ff4ad2'
    assert trail.get_color() == '#ff4ad2'
    assert json.dumps(playback) == before


def test_qt_body_color_picker_is_render_only_and_resets(tmp_path, monkeypatch):
    import os
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    from PyQt6.QtGui import QColor
    from PyQt6.QtWidgets import QApplication, QColorDialog
    from matplotlib.colors import to_hex
    from sidereel.playback.player_window import PlayerShell
    app = QApplication.instance() or QApplication([])
    path = tmp_path / 'colors.sidereel'
    from copy import deepcopy
    run = _run(0)
    other = deepcopy(run)
    other['bodies'].append(_body('mars', 'planet', '#cc5533'))
    playback = _playback(run)
    playback['worlds'] = [
        dict(name='Visible', runs=[run], physics={}),
        dict(name='Other', runs=[other], physics={}),
    ]
    path.write_text(json.dumps(playback))
    window = PlayerShell(path)
    window.timer.stop()
    try:
        window.panel_worlds = [0, -1, -1, -1]
        window._redraw()
        window.show()
        window.inspector_tabs.setCurrentWidget(window.body_colors_page)
        app.processEvents()
        assert set(window.body_color_buttons) == {'sun', 'earth', 'mars'}
        assert 'Color' not in window.inspection_pages
        assert all(window.body_colors_page.isAncestorOf(b) for b in window.body_color_buttons.values())
        assert all(not window.settings.isAncestorOf(b) for b in window.body_color_buttons.values())
        assert window.body_color_buttons['mars'].isVisible()
        window._swap_world(0, 1)
        window._swap_world(0, 0)
        assert set(window.body_color_buttons) == {'sun', 'earth', 'mars'}
        before = json.dumps(window.player.playback)
        current = window.player.current
        samples = current['samples']
        monkeypatch.setattr(QColorDialog, 'getColor', lambda *a: QColor('#ff4ad2'))
        window.body_color_buttons['earth'].click()
        app.processEvents()
        dot = next(a for a in window.world_canvases[0][2].figure.axes[0].collections
                   if a.get_gid() == 'body:earth')
        assert to_hex(dot.get_facecolors()[0]) == '#ff4ad2'
        assert window.player.current is current
        assert current['samples'] is samples
        assert json.dumps(window.player.playback) == before
        window.open_playback(path)
        assert window.player.body_color_overrides == {}
        assert window.body_color_buttons['earth'].text() == '#51a9ef'
    finally:
        window.close()
        app.processEvents()


def test_overlay_and_csv_keep_the_recording_frame_when_the_last_star_is_removed(tmp_path, monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication

    from sidereel.playback.player_window import PlayerShell
    from sidereel.sandbox import build_sandbox, empty_sandbox

    document = empty_sandbox()
    document['duration_years'] = .5
    document['reels'] = [
        {'name': 'Control', 'conditions': []},
        {'name': 'Remove Sun', 'conditions': [{'kind': 'remove', 'body': 'sun', 'at_years': .25}]},
    ]
    path = tmp_path / 'remove-sun.sidereel'
    path.write_text(json.dumps(build_sandbox(document)), encoding='utf-8')
    app = QApplication.instance() or QApplication([])
    window = PlayerShell(path)
    window.timer.stop()
    try:
        player = window.player
        run = player.recorded_worlds[1]['runs'][0]
        previous, last = run['samples'][-2:]
        mid = (previous['time'] + last['time']) / 2
        expected_mid = [(a + b) / 2 for a, b in zip(previous['r'][0], last['r'][0], strict=True)]

        window._set_view('overlay')
        player.seek(mid)
        canvas = window.world_canvases[window.panel_worlds.index(1)][2]
        for observable in ('radius', 'speed'):
            player.set_observable(observable)
            window._redraw()
            trajectory, scalar = canvas.figure.axes
            earth = trajectory.lines[-1]
            assert (earth.get_xdata()[-1], earth.get_ydata()[-1]) == pytest.approx(expected_mid[:2])
            (earth_scalar,) = scalar.lines
            assert earth_scalar.get_ydata()[0] > 0
            assert isnan(earth_scalar.get_ydata()[-1])
            assert earth_scalar.get_marker() in (None, 'None')
            assert any('No star remains' in label.get_text() for label in trajectory.get_legend().get_texts())

        output = tmp_path / 'overlay.csv'
        export_overlay_csv(player, output)
        with output.open(encoding='utf-8', newline='') as handle:
            rows = [row for row in csv.DictReader(handle) if row['body_id'] == 'earth']
        removed = [row for row in rows if row['world'] == 'Remove Sun']
        pre, post = [row for row in removed if float(row['time_years']) == .25
                     and row['sample_phase'] in ('pre', 'post')]
        assert (pre['sample_phase'], post['sample_phase']) == ('pre', 'post')
        assert pre['reference_frame'] == 'body:sun'
        assert float(pre['speed_au_per_year']) > 6
        (native,) = [row for row in removed if float(row['time_years']) == last['time']]
        (comparison,) = [row for row in removed if row['row_type'] == 'comparison']
        assert comparison['comparison_method'] == 'interpolated'
        for row, expected in [(post, next(s['r'][0] for s in run['samples'] if s.get('phase') == 'post')),
                              (native, last['r'][0]), (comparison, expected_mid)]:
            assert row['reference_frame'] == 'recorded'
            assert (row['radius_au'], row['speed_au_per_year']) == ('', '')
            assert [float(row[k]) for k in ('x_au', 'y_au')] == pytest.approx(expected[:2])
        control = [row for row in rows if row['world'] == 'Control']
        assert all(row['reference_frame'] == 'body:sun' and float(row['speed_au_per_year']) > 6 for row in control)
    finally:
        window.close()
        app.processEvents()


def test_overlay_preserves_first_body_reference_in_a_reel_without_stars(tmp_path):
    run = _run(0)
    run['bodies'][0] = _body('origin', 'planet', '#fff0d9')
    for sample in run['samples']:
        sample['ids'][0] = 'origin'
        sample['r'][0] = [-2., 0.]
        sample['v'][0] = [0., -1.]
    player = Player(_playback(run))
    player.seek(.125)
    output = tmp_path / 'overlay.csv'
    export_overlay_csv(player, output)
    with output.open(encoding='utf-8', newline='') as handle:
        row, = [row for row in csv.DictReader(handle)
                if row['body_id'] == 'earth' and row['row_type'] == 'comparison']
    assert row['reference_frame'] == 'body:origin'
    assert float(row['radius_au']) == pytest.approx(hypot(3., .125))
    assert float(row['speed_au_per_year']) == 2
