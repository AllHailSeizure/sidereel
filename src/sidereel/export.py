"""Offline, interpolated movie rendering from validated playback data."""
from bisect import bisect_right
import math
from pathlib import Path
import shutil
import subprocess

import matplotlib
import numpy as np
from matplotlib.animation import FFMpegWriter, PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.colors import to_rgba
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import Circle

from .display_names import display_name
from .playback.player import _bodies, load_playback, run_label
from .panel_visuals import (
    AXIS, BACKGROUND, FOOTER_INK, GAS_DISK_ALPHA, GAS_DISK_COLOR, PanelVisuals, TITLE,
    body_color, body_dot, gas_disk_bounds,
)


def interpolate_positions(samples, time):
    """Interpolate persistent IDs; births/removals switch at the next sample.

    Rightmost equal-time samples win, preserving post-event states. Never
    bridge a missing ID or interpolate a parent into its merger remnant.
    """
    times = [sample['time'] for sample in samples]
    index = max(0, bisect_right(times, time) - 1)
    left = samples[index]
    positions = {key: np.asarray(row[:2], dtype=float) for key, row in zip(left['ids'], left['r'])}
    if index + 1 < len(samples) and time >= times[0]:
        right = samples[index + 1]
        fraction = (time - left['time']) / (right['time'] - left['time'])
        for key, row in zip(right['ids'], right['r']):
            if key in positions:
                positions[key] = positions[key] + fraction * (np.asarray(row[:2]) - positions[key])
    return positions


def panel_shape(count, layout='auto'):
    if layout == 'single':
        if count != 1:
            raise ValueError('Single layout requires exactly one selected world.')
        return 1, 1
    if layout == 'auto':
        columns = math.ceil(math.sqrt(count))
        return math.ceil(count / columns), columns
    try:
        rows, columns = map(int, layout.lower().split('x'))
    except (ValueError, AttributeError):
        raise ValueError('Layout must be auto, single, or ROWSxCOLUMNS (for example 2x2).') from None
    if rows < 1 or columns < 1 or rows * columns < count:
        raise ValueError('Layout must have enough panels for every selected world.')
    return rows, columns


def select_runs(playback, worlds=None, variable_value=None, run_index=0):
    available = playback.get('worlds') or [{'name': playback.get('name', 'World'), 'runs': playback['runs']}]
    names = [world['name'] for world in available] if worlds is None else list(worlds)
    if not names or len(set(names)) != len(names) or any(name not in [w['name'] for w in available] for name in names):
        raise ValueError('Select unique world names present in the playback.')
    runs = available[0]['runs']
    if variable_value is not None:
        matches = [i for i, run in enumerate(runs) if (run.get('variable') or {}).get('value') == variable_value]
        if len(matches) != 1:
            raise ValueError('Variable value must match exactly one recorded run.')
        run_index = matches[0]
    if not 0 <= run_index < len(runs):
        raise ValueError('Run index is outside the recorded variable choices.')
    return [(name, next(w for w in available if w['name'] == name)['runs'][run_index]) for name in names]


def footer_legend(figure, entries):
    """Center wrapped rows of swatches, keeping each swatch with its label."""
    renderer = figure.canvas.get_renderer()

    def text(value):
        area = TextArea(value, textprops={'color': FOOTER_INK, 'fontsize': 7})
        area.set_figure(figure)
        return area

    separator_width = text(' • ').get_window_extent(renderer).width
    rows, row, width = [], [], 0
    for name, color in entries:
        swatch = DrawingArea(8, 8, 0, 0)
        swatch.add_artist(Circle((4, 4), 3, facecolor=color, edgecolor='none'))
        entry = HPacker(children=[swatch, text(name)], align='center', pad=0, sep=3)
        entry.set_figure(figure)
        entry_width = entry.get_window_extent(renderer).width
        if row and width + separator_width + entry_width > figure.bbox.width * .94:
            rows.append(HPacker(children=row, align='center', pad=0, sep=0))
            row, width = [], 0
        if row:
            row.append(text(' • '))
            width += separator_width
        row.append(entry)
        width += entry_width
    if row:
        rows.append(HPacker(children=row, align='center', pad=0, sep=0))
    content = VPacker(children=rows, align='center', pad=0, sep=3)
    legend = AnchoredOffsetbox(loc='lower center', child=content, frameon=False,
                               bbox_to_anchor=(.5, .015), bbox_transform=figure.transFigure,
                               pad=0, borderpad=0)
    legend.set_gid('panel-legend')
    figure.add_artist(legend)
    return legend


def _sample_body_ids(run):
    return dict.fromkeys(key for sample in run['samples'] for key in sample['ids'])


def _legend_entries(runs, overrides):
    entries = {}
    has_disk = False
    for run in runs:
        metadata = _bodies(run)
        for key in _sample_body_ids(run) | metadata:
            body = metadata.get(key, {})
            name = display_name(key, metadata)
            color = body_color(key, body.get('color') or '#80cfcb', overrides, name=name)
            entries[name, to_rgba(color)] = None
        has_disk = has_disk or gas_disk_bounds(run) is not None
    if has_disk:
        entries['Gas disk', to_rgba(GAS_DISK_COLOR, GAS_DISK_ALPHA)] = None
    return entries


class MovieScene:
    """Reusable Agg scene; axes stay fixed throughout the recording."""

    def __init__(self, selected, layout='auto', size=(960, 960), body_color_overrides=None, experiment=None,
                 *, recorded_runs=None):
        self.selected = selected
        self.figure = Figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor=BACKGROUND)
        FigureCanvasAgg(self.figure)
        rows, columns = panel_shape(len(selected), layout)
        axes = list(self.figure.subplots(rows, columns, squeeze=False).flat)
        self.panels = []
        self.visuals = []
        points = np.asarray([row[:2] for _, run in selected for sample in run['samples'] for row in sample['r']])
        low, high = points.min(axis=0), points.max(axis=0)
        margin = max(float(max(high - low)) * .06, .1)
        for ax, (name, run) in zip(axes, selected):
            visuals = PanelVisuals(ax, run)
            ax.set(xlim=(low[0] - margin, high[0] + margin), ylim=(low[1] - margin, high[1] + margin),
                   xlabel='x (AU)', ylabel='y (AU)', aspect='equal')
            ax.set_title(run_label(name, run, experiment), color=TITLE, fontsize=10)
            ax.tick_params(colors=AXIS, labelsize=7)
            ax.xaxis.label.set_color(AXIS)
            ax.yaxis.label.set_color(AXIS)
            metadata = _bodies(run)
            artists = {}
            for key in _sample_body_ids(run):
                body = metadata.get(key, {})
                color = body_color(key, body.get('color') or '#80cfcb', body_color_overrides,
                                   name=display_name(key, metadata))
                trail, = ax.plot([], [], color=color, alpha=.5, linewidth=.9)
                dot = body_dot(ax, key, body, body_color_overrides)
                artists[key] = trail, dot
            self.panels.append((run, artists))
            self.visuals.append(visuals)
        for ax in axes[len(selected):]:
            ax.set_visible(False)
        if recorded_runs is None:
            recorded_runs = (run for _, run in selected)
        self.legend = footer_legend(self.figure, _legend_entries(recorded_runs, body_color_overrides))
        footer_height = self.legend.get_window_extent(self.figure.canvas.get_renderer()).height
        bottom = min(.85, max(.08, .015 + (footer_height + 45) / size[1]))
        self.clock = self.figure.suptitle('', color=TITLE)
        self.figure.subplots_adjust(left=.09, right=.97, bottom=bottom, top=.90, hspace=.35, wspace=.30)

    def draw(self, time):
        self.clock.set_text(f'Time {time:.4f} yr')
        for (run, artists), visuals in zip(self.panels, self.visuals):
            positions = interpolate_positions(run['samples'], time)
            visuals.update(time, positions)
            for key, (trail, dot) in artists.items():
                position = positions.get(key)
                dot.set_offsets(np.empty((0, 2)) if position is None else [position])
                points = []
                for sample in run['samples']:
                    if sample['time'] > time:
                        break
                    points.append(sample['r'][sample['ids'].index(key)][:2] if key in sample['ids'] else [np.nan, np.nan])
                if position is not None:
                    points.append(position)
                trail.set_data(np.asarray(points).T if points else [[], []])


def _ffmpeg_executable():
    """Prefer the packaged encoder, falling back to a working PATH executable."""
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        bundled = get_ffmpeg_exe()
    except (ImportError, RuntimeError, OSError):
        bundled = None
    for executable in (bundled, shutil.which('ffmpeg')):
        if not executable:
            continue
        try:
            subprocess.run([executable, '-version'], check=True, timeout=5,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            continue
        return executable
    raise ValueError('MP4 export could not find a working FFmpeg encoder. '
                     'Reinstall imageio-ffmpeg, install ffmpeg on PATH, or choose GIF.')


def export_movie(source, output, *, format=None, layout='auto', worlds=None, variable_value=None,
                 run_index=0, fps=24, years_per_frame=.01, size=(960, 960), body_color_overrides=None):
    """Write a GIF (Pillow) or MP4 (ffmpeg), without running any physics."""
    output = Path(output)
    format = (format or output.suffix.lstrip('.')).lower()
    if format not in ('gif', 'mp4'):
        raise ValueError('Export format must be gif or mp4.')
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(years_per_frame) or years_per_frame <= 0:
        raise ValueError('FPS and years per frame must be positive and finite.')
    if len(size) != 2 or any(type(value) is not int or value < 100 for value in size):
        raise ValueError('Output width and height must be integers of at least 100 pixels.')
    if format == 'mp4' and any(value % 2 for value in size):
        raise ValueError('MP4 width and height must be even for yuv420p encoding.')
    ffmpeg = _ffmpeg_executable() if format == 'mp4' else None
    playback = load_playback(source)
    selected = select_runs(playback, worlds, variable_value, run_index)
    recorded_runs = (run for world in playback.get('worlds') or [playback] for run in world['runs'])
    scene = MovieScene(selected, layout, size, body_color_overrides, experiment=playback.get('experiment'),
                       recorded_runs=recorded_runs)
    start = min(run['samples'][0]['time'] for _, run in selected)
    end = max(run['samples'][-1]['time'] for _, run in selected)
    intervals = (end - start) / years_per_frame
    nearest = round(intervals)
    # Floating-point recording times must not add a duplicate final frame.
    if math.isclose(intervals, nearest, rel_tol=1e-12, abs_tol=1e-12):
        intervals = nearest
    count = math.ceil(intervals) + 1
    writer = PillowWriter(fps=fps) if format == 'gif' else FFMpegWriter(fps=fps, extra_args=['-pix_fmt', 'yuv420p'])
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with matplotlib.rc_context({'animation.ffmpeg_path': ffmpeg} if ffmpeg else {}), \
                writer.saving(scene.figure, str(output), dpi=100):
            for index in range(count):
                scene.draw(min(start + index * years_per_frame, end))
                writer.grab_frame()
    except subprocess.CalledProcessError as exc:
        raise ValueError(f'ffmpeg could not encode the MP4: {exc.stderr or exc}') from exc
    finally:
        scene.figure.clear()
    return output
