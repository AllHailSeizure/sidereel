"""Offline movie data, encoding, CLI and Qt integration."""
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from simulations.star_system.export import (
    MovieScene, export_movie, interpolate_positions, panel_shape, select_runs,
)
from simulations.star_system.player import load_playback


def recording():
    runs = []
    for value in (1., 2.):
        runs.append({'index': len(runs), 'status': 'complete', 'time_start': 0., 'time_end': 1.,
                     'variable': {'parameter': 'mass', 'body': 'sun', 'value': value},
                     'bodies': [{'id': 'sun', 'kind': 'star', 'color': '#ffdd88'}],
                     'samples': [{'time': 0., 'ids': ['sun', 'old'], 'r': [[0, 0], [1, 0]]},
                                 {'time': 1., 'ids': ['sun', 'new'], 'r': [[2, 2], [3, 0]]}]})
    return {'schema': 'sidereel-playback-v2',
            'worlds': [{'name': name, 'runs': runs} for name in ('A', 'B', 'C', 'D')]}


def test_interpolation_lifetimes_and_event_states():
    samples = recording()['worlds'][0]['runs'][0]['samples']
    middle = interpolate_positions(samples, .5)
    np.testing.assert_allclose(middle['sun'], [1, 1])
    assert 'old' in middle and 'new' not in middle
    assert 'old' not in interpolate_positions(samples, 1.)
    assert 'new' in interpolate_positions(samples, 1.)
    samples.insert(1, {'time': 1., 'ids': ['old'], 'r': [[9, 9]]})
    assert 'new' in interpolate_positions(samples, 1.)
    assert 'new' in interpolate_positions(samples, 2.)
    np.testing.assert_allclose(interpolate_positions(samples, -1.)['sun'], [0, 0])


def test_layout_and_shared_variable_selection():
    playback = load_playback(recording())
    assert panel_shape(4) == (2, 2)
    assert panel_shape(5) == (2, 3)
    assert panel_shape(1, 'single') == (1, 1)
    for layout in ('single', '1x1', '0x2', 'bad'):
        with pytest.raises(ValueError):
            panel_shape(4, layout)
    selected = select_runs(playback, ['D', 'B'], 2.)
    assert [name for name, _ in selected] == ['D', 'B']
    assert all(run['variable']['value'] == 2 for _, run in selected)
    for worlds, value in [([], None), (['missing'], None), (['A', 'A'], None), (None, 3.)]:
        with pytest.raises(ValueError):
            select_runs(playback, worlds, value)
    scene = MovieScene(selected, size=(400, 400))
    scene.draw(.5)
    assert len(scene.figure.axes) == 2
    assert len(scene.figure.texts) == 1
    assert '0.5000' in scene.clock.get_text()
    scene.figure.clear()


@pytest.mark.parametrize('format', ['gif', 'mp4'])
def test_movie_written(tmp_path, format):
    if format == 'mp4' and not shutil.which('ffmpeg'):
        pytest.skip('ffmpeg is not installed')
    output = tmp_path / ('movie.' + format)
    export_movie(recording(), output, fps=24, years_per_frame=.25, size=(400, 400))
    assert output.stat().st_size > 1000
    if format == 'gif':
        with Image.open(output) as image:
            assert image.size == (400, 400)
            assert image.n_frames == 5


def test_legacy_single_world_and_cli(tmp_path):
    from simulations.star_system.__main__ import main
    doc = {'schema': 'sidereel-playback-v1', 'runs': recording()['worlds'][0]['runs']}
    source = tmp_path / 'input.sidereel'
    source.write_text(json.dumps(doc))
    output = tmp_path / 'single.gif'
    assert main(['--export', str(source), '--output', str(output), '--format', 'gif',
                 '--layout', 'single', '--variable-value', '2', '--fps', '30',
                 '--years-per-frame', '.5', '--width', '300', '--height', '300']) == 0
    assert output.exists()
    with pytest.raises(SystemExit):
        main(['--export', str(source)])


def test_invalid_options_and_missing_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, 'which', lambda _: None)
    with pytest.raises(ValueError, match='ffmpeg on PATH'):
        export_movie(recording(), tmp_path / 'a.mp4')
    for options in ({'fps': 0}, {'years_per_frame': float('nan')}, {'size': (0, 100)}, {'format': 'png'},
                    {'format': 'mp4', 'size': (301, 300)}):
        with pytest.raises(ValueError):
            export_movie(recording(), tmp_path / 'a.gif', **options)


def test_qt_export_menu_and_dialog(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QApplication, QMenuBar
    from simulations.star_system.export_dialog import ExportDialog
    from simulations.star_system.player_window import PlayerShell
    app = QApplication.instance() or QApplication([])
    source = tmp_path / 'input.sidereel'
    source.write_text(json.dumps(recording()))
    shell = PlayerShell()
    assert isinstance(shell.menuBar(), QMenuBar)
    assert [a.text() for a in shell.menus['File'].actions()] == ['Open...', 'Export...', 'Export analysis', 'Quit']
    assert shell.export_action.text() == 'Export...'
    assert not shell.export_action.isEnabled()
    # Avoid unrelated live rendering of the minimal fixture.
    monkeypatch.setattr(shell, '_redraw', lambda: None)
    shell.open_playback(source)
    shell.timer.stop()
    assert shell.export_action.isEnabled()
    called = []
    monkeypatch.setattr(ExportDialog, 'exec', lambda self: called.append(self.worlds.count()))
    shell.export_action.trigger()
    assert called == [4]
    dialog = ExportDialog(source, load_playback(source), shell)
    assert dialog.variable.count() == 2
    assert dialog.format.count() == 2
    calls = []
    monkeypatch.setattr('simulations.star_system.export_dialog.export_movie', lambda *a, **kw: calls.append(kw))
    dialog.output.setText(str(tmp_path / 'movie.gif'))
    dialog._export()
    assert calls[0]['worlds'] == ['A', 'B', 'C', 'D']
    assert calls[0]['years_per_frame'] == .01
    shell.close()
    app.processEvents()


@pytest.mark.parametrize('end, expected', [(1.0000000000000002, [0., .5, 1.]), (.9, [0., .5, .9])])
def test_clock_includes_endpoint_without_float_duplicate(tmp_path, monkeypatch, end, expected):
    from contextlib import contextmanager
    times = []

    class Writer:
        def __init__(self, **kwargs):
            pass

        @contextmanager
        def saving(self, *args, **kwargs):
            yield

        def grab_frame(self):
            pass

    doc = recording()
    for world in doc['worlds']:
        for run in world['runs']:
            run['samples'][-1]['time'] = end
    monkeypatch.setattr('simulations.star_system.export.PillowWriter', Writer)
    monkeypatch.setattr(MovieScene, 'draw', lambda self, time: times.append(time))
    export_movie(doc, tmp_path / 'clock.gif', years_per_frame=.5)
    assert times == pytest.approx(expected)
