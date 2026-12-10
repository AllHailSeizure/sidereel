"""Offline movie data, encoding, CLI and Qt integration."""
import json
import shutil
import sys

import matplotlib
import numpy as np
import pytest
from PIL import Image

from sidereel.export import (
    MovieScene, export_movie, interpolate_positions, panel_shape, select_runs,
)
from sidereel.playback.player import load_playback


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
    output = tmp_path / ('movie.' + format)
    export_movie(recording(), output, fps=24, years_per_frame=.25, size=(400, 400))
    assert output.stat().st_size > 1000
    if format == 'gif':
        with Image.open(output) as image:
            assert image.size == (400, 400)
            assert image.n_frames == 5


def assert_mp4(output):
    assert output.stat().st_size > 1000
    assert output.read_bytes()[4:8] == b'ftyp'


def test_mp4_without_system_ffmpeg(tmp_path, monkeypatch):
    import imageio_ffmpeg
    # No system encoder or environment override may supply the packaged binary.
    monkeypatch.delenv('IMAGEIO_FFMPEG_EXE', raising=False)
    monkeypatch.setenv('PATH', '')
    monkeypatch.setattr(shutil, 'which', lambda _: None)
    assert imageio_ffmpeg.get_ffmpeg_exe()
    previous = matplotlib.rcParams['animation.ffmpeg_path']
    output = tmp_path / 'bundled.mp4'
    export_movie(recording(), output, years_per_frame=.5, size=(200, 200))
    assert_mp4(output)
    assert matplotlib.rcParams['animation.ffmpeg_path'] == previous


@pytest.mark.parametrize('failure', ['unavailable', 'lookup', 'binary'])
def test_mp4_system_fallback(tmp_path, monkeypatch, failure):
    from types import SimpleNamespace
    executable = shutil.which('ffmpeg')
    if not executable:
        import imageio_ffmpeg
        # A packaged encoder also works as a portable stand-in on Windows CI.
        executable = imageio_ffmpeg.get_ffmpeg_exe()

    def broken_lookup():
        raise RuntimeError('Bundled encoder unavailable')

    package = None if failure == 'unavailable' else SimpleNamespace(
        get_ffmpeg_exe=broken_lookup if failure == 'lookup' else lambda: str(tmp_path / 'missing-ffmpeg'))
    monkeypatch.setitem(sys.modules, 'imageio_ffmpeg', package)
    monkeypatch.setattr(shutil, 'which', lambda name: executable if name == 'ffmpeg' else None)
    output = tmp_path / 'fallback.mp4'
    export_movie(recording(), output, years_per_frame=.5, size=(200, 200))
    assert_mp4(output)


def test_broken_encoders_raise_friendly_error(tmp_path, monkeypatch):
    from types import SimpleNamespace
    missing = str(tmp_path / 'missing-ffmpeg')
    monkeypatch.setitem(sys.modules, 'imageio_ffmpeg', SimpleNamespace(get_ffmpeg_exe=lambda: missing))
    monkeypatch.setattr(shutil, 'which', lambda _: missing)
    with pytest.raises(ValueError, match='working FFmpeg.*choose GIF'):
        export_movie(recording(), tmp_path / 'broken.mp4')


def test_legacy_single_world_and_cli(tmp_path):
    from sidereel.__main__ import main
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
    monkeypatch.setitem(sys.modules, 'imageio_ffmpeg', None)
    monkeypatch.setattr(shutil, 'which', lambda _: None)
    with pytest.raises(ValueError, match='working FFmpeg.*choose GIF'):
        export_movie(recording(), tmp_path / 'a.mp4')
    for options in ({'fps': 0}, {'years_per_frame': float('nan')}, {'size': (0, 100)}, {'format': 'png'},
                    {'format': 'mp4', 'size': (301, 300)}):
        with pytest.raises(ValueError):
            export_movie(recording(), tmp_path / 'a.gif', **options)


def test_qt_export_menu_and_dialog(tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QApplication, QMenuBar
    from sidereel.export_dialog import ExportDialog
    from sidereel.playback.player_window import PlayerShell
    app = QApplication.instance() or QApplication([])
    source = tmp_path / 'input.sidereel'
    source.write_text(json.dumps(recording()))
    shell = PlayerShell()
    assert isinstance(shell.menuBar(), QMenuBar)
    assert [a.text() for a in shell.menus['File'].actions()] == [
        'Open...', 'Export...', 'Export analysis', 'New Sandbox…', 'Quit',
    ]
    assert shell.export_action.text() == 'Export...'
    assert not shell.export_action.isEnabled()
    # Avoid unrelated live rendering of the minimal fixture.
    monkeypatch.setattr(shell, '_redraw', lambda: None)
    shell.open_playback(source)
    shell.timer.stop()
    assert shell.export_action.isEnabled()
    called = []
    shell.set_body_color(next(iter(shell.body_color_buttons)), '#ff4ad2')
    monkeypatch.setattr(ExportDialog, 'exec',
                        lambda self: called.append((self.worlds.count(), self.body_color_overrides)))
    shell.export_action.trigger()
    assert called == [(4, shell.player.body_color_overrides)]
    dialog = ExportDialog(source, load_playback(source), shell,
                          body_color_overrides=shell.player.body_color_overrides)
    assert dialog.variable.count() == 2
    assert dialog.format.count() == 2
    calls = []
    monkeypatch.setattr('sidereel.export_dialog.export_movie', lambda *a, **kw: calls.append(kw))
    dialog.output.setText(str(tmp_path / 'movie.gif'))
    dialog._export()
    assert calls[0]['worlds'] == ['A', 'B', 'C', 'D']
    assert calls[0]['years_per_frame'] == .01
    assert calls[0]['body_color_overrides'] is shell.player.body_color_overrides

    def fail_export(*args, **kwargs):
        raise ValueError('MP4 export could not find a working FFmpeg encoder. Choose GIF.')

    warnings = []
    monkeypatch.setattr('sidereel.export_dialog.export_movie', fail_export)
    monkeypatch.setattr('sidereel.export_dialog.QMessageBox.warning',
                        lambda parent, title, message: warnings.append(message))
    dialog._export()
    assert warnings == ['MP4 export could not find a working FFmpeg encoder. Choose GIF.']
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
    monkeypatch.setattr('sidereel.export.PillowWriter', Writer)
    monkeypatch.setattr(MovieScene, 'draw', lambda self, time: times.append(time))
    export_movie(doc, tmp_path / 'clock.gif', years_per_frame=.5)
    assert times == pytest.approx(expected)


def legend_rows(scene):
    return scene.legend.get_child().get_children()


def legend_entries(scene):
    """Read actual packed swatch/label pairs, excluding separator text."""
    from matplotlib.offsetbox import HPacker
    return [(entry.get_children()[1].get_text(),
             entry.get_children()[0].get_children()[0])
            for row in legend_rows(scene) for entry in row.get_children()
            if isinstance(entry, HPacker)]


def test_single_panel_movie_footer_uses_all_worlds_and_members(tmp_path, monkeypatch):
    from copy import deepcopy
    from matplotlib.colors import to_rgba
    from sidereel.panel_visuals import GAS_DISK_ALPHA, GAS_DISK_COLOR

    doc = recording()
    first_world = doc['worlds'][0]
    first_world['runs'] = deepcopy(first_world['runs'])
    first_world['runs'][1]['samples'][-1]['ids'].append('sweep-only')
    first_world['runs'][1]['samples'][-1]['r'].append([100, 0])
    hidden_runs = deepcopy(doc['worlds'][1]['runs'])
    hidden_runs[0]['bodies'].append({'id': 'hidden-planet', 'name': 'Hidden planet', 'color': '#123456'})
    hidden_runs[0]['samples'][-1]['ids'].append('hidden-planet')
    hidden_runs[0]['samples'][-1]['r'].append([200, 0])
    hidden_runs[0]['samples'][-1]['time'] = hidden_runs[0]['time_end'] = 4.
    hidden_runs[1]['gas_disk'] = {'inner_au': 2., 'outer_au': 7., 'primary_id': 'sun'}
    doc['worlds'].append({'name': 'E', 'runs': hidden_runs})

    def capture_scene(*args, **kwargs):
        scene = MovieScene(*args, **kwargs)
        entries = legend_entries(scene)
        assert [name for name, _ in entries] == ['Sun', 'old', 'new', 'sweep-only', 'Hidden planet', 'Gas disk']
        assert dict(entries)['Hidden planet'].get_facecolor() == to_rgba('#ab5432')
        assert dict(entries)['Gas disk'].get_facecolor() == to_rgba(GAS_DISK_COLOR, GAS_DISK_ALPHA)
        (axis,) = scene.figure.axes
        assert axis.get_title().startswith('A @ ')
        assert axis.get_xlim()[1] < 10
        assert set(scene.panels[0][1]) == {'sun', 'old', 'new'}
        assert scene.visuals[0].disk is None
        return scene

    monkeypatch.setattr('sidereel.export.MovieScene', capture_scene)
    output = tmp_path / 'one-world.gif'
    export_movie(doc, output, worlds=['A'], layout='single', years_per_frame=.5, size=(400, 400),
                 body_color_overrides={'Hidden planet': '#ab5432'})
    with Image.open(output) as image:
        assert image.n_frames == 3


@pytest.mark.parametrize('drag', [False, True])
def test_footer_union_colors_and_conditional_disk(drag):
    from copy import deepcopy
    from matplotlib.colors import to_rgba
    from sidereel.display_names import display_name

    first = recording()['worlds'][0]['runs'][0]
    first['bodies'].extend([{'id': 'Jupiter', 'color': 'red'},
                            {'id': 'Visitor', 'color': 'red'}])
    for sample in first['samples']:
        sample['ids'].extend(['Jupiter', 'Visitor'])
        sample['r'].extend([[5, 0], [7, 0]])
    second = deepcopy(first)
    second['physics'] = {'gas_dust_drag': drag}
    second['bodies'].append({'id': 'saturn', 'name': 'Ringed Saturn', 'color': '#dec799'})
    # Appears only in the second world's final sample.
    second['samples'][-1]['ids'].append('saturn')
    second['samples'][-1]['r'].append([9, 0])
    scene = MovieScene([('First', first), ('Second', second)])
    scene.figure.canvas.draw()
    entries = legend_entries(scene)
    names = [name for name, _ in entries]
    assert names.count(display_name('sun')) == 1
    assert names == [display_name(key) for key in ('sun', 'old', 'Jupiter', 'Visitor', 'new')] + [
        'Ringed Saturn'] + (['Gas disk'] if drag else [])
    for key, expected_color in [('sun', '#ffd56a'), ('Jupiter', '#d5aa85'),
                                 ('Visitor', '#7ed0ff'), ('saturn', '#dec799'), ('old', '#80cfcb')]:
        label = 'Ringed Saturn' if key == 'saturn' else display_name(key)
        swatch = next(swatch for name, swatch in entries if name == label)
        panel = scene.panels[1 if key == 'saturn' else 0][1]
        np.testing.assert_allclose(swatch.get_facecolor(), panel[key][1].get_facecolors()[0])
        np.testing.assert_allclose(swatch.get_facecolor(), to_rgba(expected_color))
    if drag:
        disk_swatch = next(swatch for name, swatch in entries if name == 'Gas disk')
        np.testing.assert_allclose(disk_swatch.get_facecolor(), scene.visuals[1].disk.get_facecolor())
    scene.figure.clear()


@pytest.mark.parametrize('size', [(300, 500), (100, 100)])
def test_footer_deduplicates_name_and_color_and_wraps(size):
    from copy import deepcopy
    first = recording()['worlds'][0]['runs'][0]
    first['bodies'].append({'id': 'old', 'name': 'Shared body', 'color': '#ff0000'})
    second = deepcopy(first)
    second['bodies'][-1]['color'] = 'red'  # Same plotted RGBA, different spelling.
    third = deepcopy(first)
    third['bodies'][-1]['color'] = 'blue'
    third['bodies'][0]['name'] = 'Authored star'
    scene = MovieScene([('A', first), ('B', second), ('C', third)], size=size)
    scene.figure.canvas.draw()
    entries = legend_entries(scene)
    assert [name for name, _ in entries].count('Shared body') == 2
    assert 'Authored star' in [name for name, _ in entries]
    assert len(legend_rows(scene)) > 1
    renderer = scene.figure.canvas.get_renderer()
    for row in legend_rows(scene):
        bounds = row.get_window_extent(renderer)
        assert bounds.x0 >= 0
        assert bounds.x1 <= scene.figure.bbox.width
        assert (bounds.x0 + bounds.x1) / 2 == pytest.approx(scene.figure.bbox.width / 2)
    scene.figure.clear()


def test_movie_titles_use_full_scenario_label_and_authored_base():
    run = recording()['worlds'][0]['runs'][0]
    run['variable'] = dict(body='visitor', parameter='mass', value=5e-7)
    experiment = dict(worlds=[dict(name='+ Tides', bodies=dict(new=[dict(id='visitor', name='Visitor', mass=1e-6)]))])
    scene = MovieScene([('+ Tides', run)], experiment=experiment)
    assert scene.figure.axes[0].get_title() == '+ Tides @ 50% Visitor mass'
    scene.figure.clear()
