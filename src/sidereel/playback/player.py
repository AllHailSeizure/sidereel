"""Play a finished ``.sidereel`` recording without calling the integrator.

Sweep selects recorded samples on a shared clock. Overlay compares sweep
members at a common time, interpolating between compatible samples.
Trajectories use the top-down projection.
"""
from bisect import bisect_right
import csv
from copy import copy
from dataclasses import dataclass
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np
from matplotlib.colors import is_color_like
from matplotlib.figure import Figure

from ..data import CATALOG
from ..display_names import display_name
from ..panel_visuals import BACKGROUND, GRID
from ..reels import REEL_PLAYBACK_SCHEMA, default_sequences, reel_sequences, validate_composites

PLAYBACK_SCHEMA = 'sidereel-playback-v1'
VIEW_SWEEP = 'sweep'
VIEW_OVERLAY = 'overlay'
VIEW_INNER_OUTER = 'inner-outer'
VIEW_CHOICES = (
    (VIEW_SWEEP, 'Sweep'),
    (VIEW_OVERLAY, 'Overlay'),
)
OBSERVABLES = ('trajectory', 'radius', 'speed')
OBSERVABLE_LABELS = {
    'trajectory': 'Trajectories',
    'radius': 'Heliocentric distance',
    'speed': 'Speed',
}
# Inner panel covers Mercury through Mars. Outer panel covers Jupiter through Neptune.
# The limits stay fixed so one run of a sweep can be compared with another.
INNER_LIMIT_AU = 2.0
OUTER_LIMIT_AU = 35.0
GOLD = '#e6c36a'
DURATION = '#d5dde8'
NOTE = '#dfbd80'
MUTED = '#9eb2c6'
_COLLISION_KINDS = ('collision', 'merger', 'graze', 'fragment', 'absorption', 'unmodeled')
_PALETTE = ('#8ecae6', '#f4a261', '#e9c46a', '#90be6d', '#f2cc8f', '#bde0fe', '#ffb4a2', '#cdb4db')


def load_playback(source):
    """Validate a playback document or path and recover bounds for older runs."""
    if isinstance(source, (str, Path)):
        try:
            document = json.loads(Path(source).read_text(encoding='utf-8'))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f'Invalid playback file: {exc}') from exc
    elif isinstance(source, dict):
        document = dict(source)
    else:
        raise ValueError('Playback must be a .sidereel path or a document.')
    schema = document.get('schema') if isinstance(document, dict) else None
    if schema not in (PLAYBACK_SCHEMA, 'sidereel-playback-v2', REEL_PLAYBACK_SCHEMA):
        raise ValueError(f'Unsupported playback schema. Expected {PLAYBACK_SCHEMA}.')

    context = 'Playback'
    for field in ('source_name', 'name'):
        _optional_text(document, field, context)
    _optional_object(document, 'scan', context)
    physics = _optional_object(document, 'physics', context)
    authored = _optional_object(document, 'experiment', context)
    _validate_experiment(authored)
    worlds = document.get('worlds')
    legacy = schema == PLAYBACK_SCHEMA
    sandbox = schema == REEL_PLAYBACK_SCHEMA
    if legacy:
        name = document.get('source_name') or document.get('name') or 'Recorded world'
        runs = _load_runs(document.get('runs'), f'World {name!r}', physics, authored)
        document['runs'] = runs
        if worlds is None or worlds == []:
            return document

    if not isinstance(worlds, list) or not worlds:
        raise ValueError('A world playback needs a nonempty worlds list.')
    authored_worlds = {world.get('name'): world for world in authored.get('worlds') or ()}
    loaded = []
    names = set()
    values = None
    for ordinal, world in enumerate(worlds, 1):
        if not isinstance(world, dict):
            raise ValueError(f'World {ordinal}: expected an object.')
        name = world.get('name', f'World {ordinal}' if legacy else None)
        if not _body_id(name):
            raise ValueError(f'World {ordinal} needs a name.')
        context = f'World {name!r}'
        if name in names:
            raise ValueError(f'{context}: recorded world names must be unique.')
        names.add(name)
        physics = _optional_object(world, 'physics', context)
        runs = _load_runs(world.get('runs'), context, physics, authored_worlds.get(name, {}),
                          world_physics='physics' in world)
        member_values = [run.get('variable') for run in runs]
        if sandbox and len(runs) != 1:
            raise ValueError(f'{context}: a reel must have exactly one recording.')
        if not legacy and not sandbox and values is not None and member_values != values:
            raise ValueError(f'{context}: worlds must record the same variable values in the same order.')
        values = member_values
        loaded.append(dict(world, name=name, runs=runs))
    if sandbox:
        duration = document.get('requested_years')
        if not _finite_number(duration) or duration <= 0:
            raise ValueError('A sandbox recording needs a positive requested duration.')
        composites = document.setdefault('composites', [])
        validate_composites(loaded, composites)
    return dict(document, worlds=loaded, runs=document['runs'] if legacy else loaded[0]['runs'])


def _load_runs(runs, world, physics, authored, *, world_physics=False):
    if not isinstance(runs, list) or not runs:
        raise ValueError(f'{world}: a playback needs at least one run.')
    loaded = []
    for ordinal, original in enumerate(runs, 1):
        context = f'{world}, run {ordinal}'
        if not isinstance(original, dict):
            raise ValueError(f'{context}: expected an object.')
        run = dict(original)
        if run.get('status') not in ('complete', 'halted', 'cancelled', 'stopped', 'running'):
            raise ValueError(f'{context}: status must be complete, halted, cancelled, stopped, or running.')
        samples = run.get('samples')
        if not isinstance(samples, list) or not samples:
            raise ValueError(f'{context}: expected at least one recorded sample.')
        previous = -math.inf
        dimensions = (2, 3)
        for index, sample in enumerate(samples, 1):
            previous, size = _validate_sample(sample, previous, dimensions, f'{context}, sample {index}')
            dimensions = (size,)

        start = run.setdefault('time_start', samples[0]['time'])
        end = run.setdefault('time_end', samples[-1]['time'])
        for field, value in (('time_start', start), ('time_end', end)):
            if not _finite_number(value):
                raise ValueError(f'{context}: {field} must be a finite number.')
        if end < start or not _finite_number(end - start):
            raise ValueError(f'{context}: time_start and time_end must form a finite, ordered span.')
        _validate_run_metadata(run, context)
        stored_physics = _optional_object(run, 'physics', context)
        run['physics'] = physics if world_physics or 'physics' not in run else stored_physics
        _legacy_gas_disk(run, authored)
        loaded.append(run)
    return loaded


def _finite_number(value):
    if type(value) not in (int, float) and (not isinstance(value, Real) or isinstance(value, bool)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _body_id(value):
    return isinstance(value, str) and bool(value.strip())


def _validate_sample(sample, previous, dimensions, context):
    if not isinstance(sample, dict):
        raise ValueError(f'{context}: expected an object.')
    time = sample.get('time')
    if not _finite_number(time):
        raise ValueError(f'{context}: time must be a finite number.')
    if time < previous:
        raise ValueError(f'{context}: sample times must be nondecreasing.')
    ids = sample.get('ids')
    if (not isinstance(ids, (list, tuple)) or not ids or not all(_body_id(key) for key in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError(f'{context}: ids must be a nonempty list of unique body IDs.')
    size = _validate_vectors(sample.get('r'), len(ids), dimensions, 'positions (r)', context)
    velocities = sample.get('v')
    if _has_rows(velocities):
        # Older spatial recordings can carry only the horizontal velocities.
        _validate_vectors(velocities, len(ids), (2, size), 'velocities (v)', context)
    masses = sample.get('mass')
    if _has_rows(masses) and (
            not isinstance(masses, (list, tuple)) or len(masses) != len(ids)
            or not all(mass is None or _finite_number(mass) for mass in masses)):
        raise ValueError(f'{context}: mass must contain one finite value or null per body ID.')
    return time, size


def _has_rows(value):
    return value is not None and (not isinstance(value, (tuple, list)) or bool(value))


def _validate_vectors(rows, count, dimensions, label, context):
    if (not isinstance(rows, (list, tuple)) or len(rows) != count or not isinstance(rows[0], (list, tuple))
            or len(rows[0]) not in dimensions):
        raise ValueError(f'{context}: {label} must align with ids and the recording dimensions.')
    size = len(rows[0])
    if any(not isinstance(row, (list, tuple)) or len(row) != size
           or not all(_finite_number(value) for value in row) for row in rows):
        raise ValueError(f'{context}: {label} must have matching rows of finite components.')
    return size


def _optional_object(owner, field, context):
    value = owner.get(field)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f'{context}: {field} must be an object when present.')
    return value


def _optional_text(owner, field, context):
    value = owner.get(field)
    if value is not None and not isinstance(value, str):
        raise ValueError(f'{context}: {field} must be text when present.')


def _validate_variable(variable, context):
    for field in ('parameter', 'body', 'unit'):
        _optional_text(variable, field, context)
    value = variable.get('value')
    if value is not None and not _finite_number(value):
        raise ValueError(f'{context}: variable value must be a finite number.')


def _validate_run_metadata(run, context):
    _optional_text(run, 'reason', context)
    _validate_variable(_optional_object(run, 'variable', context), context)
    for field in ('duration_years', 'requested_years'):
        value = run.get(field)
        if (value is not None or (field == 'duration_years' and field in run)) and not _finite_number(value):
            raise ValueError(f'{context}: {field} must be a finite number.')
    if 'provenance' in run:
        run['provenance'] = _optional_object(run, 'provenance', context)
    _validate_body_definitions(run.get('bodies', ()), context)
    assumptions = run.get('assumptions')
    if assumptions is not None and (not isinstance(assumptions, (list, tuple))
                                    or not all(isinstance(note, str) for note in assumptions)):
        raise ValueError(f'{context}: assumptions must be a list of text entries.')
    disk = run.get('gas_disk')
    if isinstance(disk, dict):
        _optional_text(disk, 'primary_id', f'{context}, gas_disk')
    for field in ('formation_events', 'collision_events', 'events'):
        events = run.get(field)
        if events is None:
            continue
        if not isinstance(events, (list, tuple)):
            raise ValueError(f'{context}: {field} must be a list of events.')
        for index, event in enumerate(events, 1):
            _validate_event(event, f'{context}, {field} entry {index}')
    branch = _optional_object(run, 'branch_point', context)
    if branch:
        _validate_event(dict(branch, kind='branch'), f'{context}, branch_point')


def _validate_body_definitions(bodies, context, *, authored=False):
    if not isinstance(bodies, (list, tuple)):
        raise ValueError(f'{context}: bodies must be a list of body definitions.')
    for index, body in enumerate(bodies, 1):
        if authored and isinstance(body, str):
            continue
        location = f'{context}, body {index}'
        if not isinstance(body, dict) or not _body_id(body.get('id')):
            raise ValueError(f'{location}: expected a body definition with an id.')
        _optional_text(body, 'name', location)
        color = body.get('color')
        if not authored and color not in (None, '') and (not isinstance(color, str) or not is_color_like(color)):
            raise ValueError(f'{location}: color must be a valid color string.')


def _validate_event(event, context):
    if not isinstance(event, dict) or not _finite_number(event.get('time')) or not _body_id(event.get('kind')):
        raise ValueError(f'{context}: an event needs a kind and finite time.')
    for field in ('message', 'body_id'):
        _optional_text(event, field, context)
    for field in ('parent_ids', 'bodies'):
        ids = event.get(field)
        if ids is not None and (not isinstance(ids, (list, tuple)) or not all(_body_id(key) for key in ids)):
            raise ValueError(f'{context}: {field} must be a list of body IDs.')


def _validate_experiment(authored):
    context = 'Playback experiment'
    section = _optional_object(authored, 'experiment', context)
    _validate_variable(_optional_object(section, 'independent_variable', context), context)
    fixed = _optional_object(authored, 'fixed_duration', context)
    if fixed.get('years') is not None and not _finite_number(fixed['years']):
        raise ValueError(f'{context}: fixed_duration.years must be a finite number.')
    worlds = authored.get('worlds')
    if worlds is not None and (not isinstance(worlds, (list, tuple))
                               or any(not isinstance(world, dict) for world in worlds)):
        raise ValueError(f'{context}: worlds must be a list of world definitions.')
    for world in worlds or (authored,):
        _optional_text(world, 'name', context)
        bodies = world.get('bodies') or ()
        if isinstance(bodies, dict):
            for field in ('catalog', 'new'):
                _validate_body_definitions(bodies.get(field) or (), context, authored=True)
        else:
            _validate_body_definitions(bodies, context, authored=True)


def _legacy_gas_disk(run, authored):
    """Recover the profile from the embedded experiment when no disk state was recorded."""
    physics = run.get('physics')
    if 'gas_disk' in run or not isinstance(physics, dict) or not physics.get('gas_dust_drag'):
        return
    authored_physics = authored.get('physics')
    if not isinstance(authored_physics, dict):
        return
    drag = authored_physics.get('gas_dust_drag')
    if drag is True:
        run['physics'] = dict(physics, gas_disk_model='annular')
    elif isinstance(drag, dict) and drag.get('enabled') is True and drag.get('disk') in ('annular', 'giant'):
        run['physics'] = dict(physics, gas_disk_model=drag['disk'])


def run_notes(run):
    """Collision marks, and an early-end mark when the recording itself stopped."""
    notes = []
    if run.get('status') == 'running':
        notes.append('Recorded calculation in progress (snapshot)')
    elif run.get('status') != 'complete':
        reason = (run.get('reason') or '').strip()
        status = run.get('status') or 'incomplete'
        notes.append(f'Ended early ({status}): {reason}' if reason else f'Ended early ({status})')
    for event in run.get('events') or ():
        if event.get('kind') not in _COLLISION_KINDS:
            continue
        message = event.get('message') or event.get('kind')
        notes.append(f'Collision at {float(event.get("time", 0)):.4g} yr: {message}')
    return tuple(notes)


def run_caption(run, experiment=None, scenario_name=None):
    """Shared swept-value caption, relative to the authored scenario's base."""
    variable = run.get('variable')
    if not variable:
        return ''
    metadata = ((experiment or {}).get('experiment') or {}).get('independent_variable') or {}
    variable = dict(metadata, **variable)
    parameter = variable.get('parameter') or 'value'
    body = str(variable.get('body') or 'body')
    names = {item['id']: item for item in run.get('bodies', [])}
    # Legacy recordings may omit the experiment but still sweep a catalog body.
    base = getattr(CATALOG.get(body), parameter, None) if not experiment else None
    if experiment:
        worlds = experiment.get('worlds') or [experiment]
        world = next((world for world in worlds if world.get('name') == scenario_name),
                     worlds[0] if scenario_name is None else {})
        definitions = world.get('bodies') or ()
        if isinstance(definitions, dict):
            definitions = [*(definitions.get('catalog') or ()), *(definitions.get('new') or ())]
        for item in definitions:
            if isinstance(item, str):
                spec = CATALOG.get(item)
                if item == body and spec is not None:
                    base = getattr(spec, parameter, None)
            elif isinstance(item, dict):
                names[item['id']] = item
                if item['id'] == body:
                    base = item.get(parameter)
    name = display_name(body, names)
    value = variable.get('value')
    unit = variable.get('unit') or ''
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return f'{name} {parameter}'
    if isinstance(base, (int, float)) and math.isfinite(base) and base != 0:
        shown = f'{value / base * 100:.6g}%'
    elif unit in ('scale', 'factor', 'percentage', '%'):
        shown = f"{value if unit in ('percentage', '%') else value * 100:.6g}%"
    else:
        units = {'mass': 'solar masses', 'distance': 'AU', 'speed': 'AU/yr' if unit == 'AU/Julian_year' else '× catalog'}
        shown = f'{value:.6g} {units.get(parameter, unit)}'.strip()
    return f'{shown} {name} {parameter}'


def run_label(scenario_name, run, experiment=None):
    """Name one scenario/value pair using the original experiment when available."""
    caption = run_caption(run, experiment, scenario_name)
    return f'{scenario_name} @ {caption}' if caption else scenario_name


def playback_run_label(playback, run):
    """Resolve a recorded run's scenario for plots and still-image exports."""
    scenario = next((world['name'] for world in playback.get('worlds', [])
                     if any(member is run for member in world['runs'])),
                    playback.get('source_name') or playback.get('name') or 'Recorded world')
    return scenario if playback.get('schema') == REEL_PLAYBACK_SCHEMA else run_label(scenario, run, playback.get('experiment'))


class Player:
    """Transport over recorded runs. Speeds choose samples; they do not integrate."""

    def __init__(self, playback):
        self.playback = load_playback(playback)
        # The window can replace the active runs and add branch entries for navigation.
        self.recorded_worlds = self.playback.get('worlds') or [{
            'name': self.playback.get('source_name') or self.playback.get('name') or 'Recorded world',
            'runs': self.playback['runs'],
            'physics': self.playback.get('physics') or {},
        }]
        self.body_color_overrides = {}
        self.sandbox = self.playback['schema'] == REEL_PLAYBACK_SCHEMA
        self.sequences = []
        self.active_sequences = []
        if self.sandbox:
            self.sequences = reel_sequences(self.recorded_worlds, self.playback['composites'])
            self.active_sequences = [self.sequences[i] for i in default_sequences(self.sequences)]
        self.runs = self.active_sequences[0]['runs'] if self.sandbox else self.playback['runs']
        self.view = VIEW_SWEEP
        self.observable = 'radius'
        self.run_index = 0
        self.time = float(self.runs[0]['time_start'])
        self.paused = False
        self.years_per_second = 1.0
        self.runs_per_second = 1.0
        self.reset_each_run = True
        self.comparing = False
        self.left_index = 0
        self.right_index = 1 if len(self.runs) > 1 else 0
        self._dwell = 0.0
        self.selected_body = None
        self.sample_index = None
        self._comparison = None
        self._comparison_key = None

    @property
    def current(self):
        return self.runs[self.current_index]

    @property
    def current_index(self):
        return self.run_index % len(self.runs) if self.sandbox else self.run_index

    def set_sequences(self, sequences):
        self.active_sequences = list(sequences)
        start, end = self.interval()
        self.time = min(max(self.time, start), end)
        self.sample_index = None

    def comparison(self):
        from ..observatory import RecordedComparison
        key = (self.left_index, self.right_index)
        if self._comparison_key != key:
            self._comparison = RecordedComparison(self.runs[key[0]], self.runs[key[1]])
            self._comparison_key = key
        return self._comparison

    def interval(self):
        if self.comparing:
            comparison = self.comparison()
            return comparison.common_start, comparison.common_end
        members = self.shared_runs()
        start = min(float(run['time_start']) for run in members)
        end = max(float(run['time_end']) for run in members)
        if self.sandbox:
            return start, end
        fixed = (self.playback.get('experiment') or {}).get('fixed_duration') or {}
        planned = fixed.get('years')
        if isinstance(planned, (int, float)) and not isinstance(planned, bool) and math.isfinite(planned):
            end = max(end, planned)
        return start, end

    def shared_runs(self):
        """Recorded members of the current shared transport interval."""
        if self.sandbox:
            return [sequence['runs'][self.run_index % len(sequence['runs'])]
                    for sequence in self.active_sequences]
        worlds = self.playback.get('worlds')
        return [world['runs'][self.run_index] for world in worlds] if worlds else [self.current]

    def transport_times(self):
        """Shared scrubber checkpoints, including any unrecorded planned tail."""
        start, end = self.interval()
        return sorted({start, end} | {
            float(sample['time']) for run in self.shared_runs() for sample in run['samples']
            if start <= float(sample['time']) <= end
        })

    def seek(self, time):
        if not math.isfinite(time):
            raise ValueError('Playback time must be finite.')
        start, end = self.interval()
        self.time = min(max(float(time), start), end)
        self.sample_index = None
        self.pause()
        if self.comparing:
            self.comparison().seek(self.time)

    def seek_sample(self, index):
        if index < 0 or index >= len(self.current['samples']):
            raise ValueError('Sample index is outside the recording.')
        self.seek(float(self.current['samples'][index]['time']))
        if not self.comparing:
            self.sample_index = index

    def set_view(self, view):
        if view not in {key for key, _label in VIEW_CHOICES}:
            raise ValueError(f'Unknown view {view!r}.')
        self.view = view

    def set_observable(self, name):
        if name not in OBSERVABLES:
            raise ValueError(f'Unknown observable {name!r}.')
        self.observable = name

    def set_years_per_second(self, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('Speed within a run must be a positive finite number of years per second.')
        self.years_per_second = float(value)

    def set_runs_per_second(self, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('Speed between runs must be a positive finite number of runs per second.')
        self.runs_per_second = float(value)

    def set_run(self, index):
        if self.sandbox and isinstance(index, int) and not isinstance(index, bool) and index >= 0:
            self._enter(index)
        else:
            self._enter(self._index(index))
        self._dwell = 0.0

    def set_right(self, index):
        self.right_index = self._index(index)

    def pause(self):
        self.paused = True

    def play(self):
        self.paused = False

    def advance(self, wall_seconds):
        """Move the playhead across the current shared interval and subsequent steps."""
        if isinstance(wall_seconds, bool) or not isinstance(wall_seconds, (int, float)) or not math.isfinite(wall_seconds) or wall_seconds < 0:
            raise ValueError('Elapsed wall seconds must be nonnegative and finite.')
        if self.paused or wall_seconds == 0:
            return
        self.set_years_per_second(self.years_per_second)
        self.set_runs_per_second(self.runs_per_second)
        self.sample_index = None
        if self.comparing:
            comparison = self.comparison()
            comparison.seek(min(max(self.time, comparison.common_start), comparison.common_end))
            comparison.play()
            self.time = comparison.advance(wall_seconds, self.years_per_second).time
            self.paused = not comparison.playing
            return
        remaining = float(wall_seconds)
        for _ in range(10000):
            if remaining <= 0:
                return
            start, end = self.interval()
            if self.time < end:
                self._dwell = 0.0
                need = (end - self.time) / self.years_per_second
                if remaining < need:
                    self.time += remaining * self.years_per_second
                    return
                self.time = end
                remaining -= need
            if not self.sandbox and self.run_index + 1 >= len(self.runs):
                self.paused = True
                return
            dwell = 0.0 if self.sandbox and end > start else 1.0 / self.runs_per_second
            dwell_need = dwell - self._dwell
            if remaining < dwell_need:
                self._dwell += remaining
                return
            remaining -= max(dwell_need, 0.0)
            self._dwell = 0.0
            self._enter(self.run_index + 1)

    def _index(self, index):
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise ValueError('Run index must be an integer.')
        index = int(index)
        if index < 0 or index >= len(self.runs):
            raise ValueError('Run index is outside this playback.')
        return index

    def _enter(self, index):
        self.sample_index = None
        self.selected_body = None
        self.run_index = index
        self.left_index = self.current_index
        if self.comparing:
            start, end = float(self.current['time_start']), float(self.current['time_end'])
        else:
            start, end = self.interval()
        if self.sandbox or self.reset_each_run:
            self.time = start
        else:
            self.time = min(max(self.time, start), end)

    def _snapshot(self):
        return (self.run_index, self.time, self.view, self.paused, self._dwell, self.left_index, self.comparing)

    def _restore(self, snapshot):
        (self.run_index, self.time, self.view, self.paused, self._dwell, self.left_index, self.comparing) = snapshot


def _distance_mode(player):
    return getattr(player, 'distance_mode', 'graph' if getattr(player, 'axes_grid', False) else 'off')


def _render(player, figure):
    """Draw the current view onto ``figure``. Comparison splits Sweep or the inner/outer split."""
    if player.comparing and player.view != VIEW_OVERLAY:
        start, end = player.interval()
        player.time = min(max(player.time, start), end)
        player.comparison().seek(player.time)
    figure.clear()
    figure.patch.set_facecolor(BACKGROUND)
    if player.comparing and player.view == VIEW_INNER_OUTER:
        _comparison_split(figure, player)
        return
    if player.comparing and player.view == VIEW_SWEEP:
        _comparison_sweep(figure, player)
        return
    if player.view == VIEW_OVERLAY:
        _overlay(figure, player)
        if getattr(player, 'panel_render', False):
            trail = figure.axes[0]
            limit = getattr(player, 'axis_limit', None) or OUTER_LIMIT_AU
            trail.set_aspect('equal', adjustable='box')
            trail.set_xlim(-limit, limit)
            trail.set_ylim(-limit, limit)
            if _distance_mode(player) != 'off':
                trail.grid(False)
                if _distance_mode(player) == 'graph':
                    trail.grid(True, color=GRID, linewidth=0.5)
                trail.set_xlabel('x (AU)', color=MUTED)
                trail.set_ylabel('y (AU)', color=MUTED)
            else:
                trail.set_xticks([])
                trail.set_yticks([])
                trail.set_xlabel('')
                trail.set_ylabel('')
            figure.subplots_adjust(left=0.12, right=0.96, bottom=0.24)
        return
    if player.view == VIEW_INNER_OUTER:
        _split(figure, player.current, _shown_time(player.current, player.time),
               playback_run_label(player.playback, player.current), player.body_color_overrides)
        return
    figure.subplots_adjust(left=0.04, right=0.98, top=0.9, bottom=0.14)
    axis = figure.add_subplot(1, 1, 1)
    _draw_run(axis, player.current, _shown_time(player.current, player.time), axes_values=_distance_mode(player) != 'off',
              title=playback_run_label(player.playback, player.current), stamp=not getattr(player, 'panel_render', False),
              limits=getattr(player, 'axis_limit', None), overrides=player.body_color_overrides,
              center=getattr(player, 'center_body', None))
    if getattr(player, 'panel_render', False):
        figure.subplots_adjust(left=0.12, right=0.96, top=0.94, bottom=0.24)
        axis.set_title('')
        grid = _distance_mode(player) != 'off'
        if grid:
            axis.grid(False)
            if _distance_mode(player) == 'graph':
                axis.grid(True, color=GRID, linewidth=0.5)
        else:
            axis.grid(False)
        if grid:
            prefix = 'Planet-relative ' if getattr(player, 'center_body', None) else ''
            axis.set_xlabel(f'{prefix}x (AU)', color=MUTED)
            axis.set_ylabel(f'{prefix}y (AU)', color=MUTED)
        else:
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_xlabel('')
            axis.set_ylabel('')


def render(player, figure):
    from ..observatory import carriers
    # Cache belongs to the figure, since world previews are short-lived copies.
    reusable = (player.view == VIEW_SWEEP and not player.comparing
                and player.selected_body is None)
    run = player.current
    if reusable and player.sample_index is not None:
        run = dict(run, samples=run['samples'][:player.sample_index + 1])
    key = (id(player.current), player.view, getattr(player, 'panel_render', False),
           getattr(player, 'axis_limit', None), getattr(player, 'center_body', None), _distance_mode(player),
           tuple(sorted(player.body_color_overrides.items())),
           tuple(_samples_until(run, player.time)[-1]['ids'])) if reusable else None
    previous = getattr(figure, '_playback_key', None)
    figure._playback_key = None
    if key is not None and key == previous and len(figure.axes) == 1:
        retained, _, _ = figure.axes[0]._playback_artists
        if all(body_id in retained for body_id in _plot_ids(run)):
            _update_run(figure.axes[0], run, _shown_time(run, player.time),
                        center=getattr(player, 'center_body', None))
            figure._playback_key = key
            return
    if player.sample_index is None or player.comparing or player.view == VIEW_OVERLAY:
        _render(player, figure)
    else:
        preview = copy(player)
        preview.runs = list(player.runs)
        preview.runs[player.current_index] = dict(
            player.current, samples=player.current['samples'][:player.sample_index + 1])
        _render(preview, figure)
    figure._playback_key = key
    if player.selected_body is None or player.view == VIEW_OVERLAY:
        return
    runs = [player.current]
    if player.comparing:
        runs = [player.runs[player.left_index], player.runs[player.right_index]]
    for i, axis in enumerate(figure.axes):
        run = runs[i // 2 if player.view == VIEW_INNER_OUTER and player.comparing else i % len(runs)]
        samples = _samples_until(run, player.time)
        sample = samples[-1]
        if run is player.current and player.sample_index is not None and not player.comparing:
            sample = run['samples'][player.sample_index]
        points = _projected(sample, _bodies(run), getattr(player, 'center_body', None))
        selected = set(carriers(run, sample, player.selected_body)) | {player.selected_body}
        indices = [j for j, key in enumerate(sample['ids']) if key in selected]
        if indices:
            axis.scatter(points[indices, 0], points[indices, 1], s=100, facecolors='none',
                         edgecolors='#ffffff', linewidths=2, zorder=5, gid='ancestry')


def export_overlay_png(player, path):
    _export_view(player, path, VIEW_OVERLAY)


def export_overlay_svg(player, path):
    _export_view(player, path, VIEW_OVERLAY)


def export_split_png(player, path):
    _export_view(player, path, VIEW_INNER_OUTER)


def export_overlay_csv(player, path):
    """Export every native sample and the overlay selection for its member."""
    path = Path(path)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow([
            'run_index', 'status', 'equal_time', 'parameter', 'swept_body', 'swept_value',
            'time_years', 'body_id', 'x_au', 'y_au', 'z_au', 'radius_au', 'speed_au_per_year', 'notes', 'world',
            'row_type', 'sample_phase', 'comparison_time_years', 'comparison_method',
            'comparison_sample_start_years', 'comparison_sample_end_years', 'reference_frame'])
        for world in player.recorded_worlds:
            when = _overlay_time(world['runs'], player.time)
            for run in world['runs']:
                _write_overlay_run(writer, world['name'], run, when)


def _write_overlay_run(writer, world_name, run, when):
    if run.get('status') != 'complete':
        comparison, state = ('', 'excluded', '', ''), None
    elif when is None:
        comparison, state = ('', 'no shared interval', '', ''), None
    else:
        state = _overlay_state(run, when)
        comparison = (when, state.method, state.source_time, state.next_time)
    variable = run.get('variable') or {}
    notes = ' | '.join(run_notes(run))
    value = variable.get('value')
    bodies = _bodies(run)

    def write_sample(sample, row_type, equal_time):
        primary = _primary_row(sample, bodies)
        positions = _relative_positions(sample, primary)
        velocities = None if primary is None else _relative_velocities(sample, primary)
        reference = 'recorded' if primary is None else f"body:{sample['ids'][primary]}"
        for index, body_id in enumerate(sample['ids']):
            position = positions[index]
            speed = ''
            if velocities is not None and index < len(velocities):
                speed = f'{np.linalg.norm(velocities[index]):.8g}'
            writer.writerow([
                run.get('index', ''),
                run.get('status', ''),
                'yes' if equal_time else 'no',
                variable.get('parameter', ''),
                variable.get('body', ''),
                '' if value is None else f'{float(value):.8g}',
                float(sample['time']),
                body_id,
                f'{position[0]:.8g}',
                f'{position[1]:.8g}',
                '' if len(position) == 2 else f'{position[2]:.8g}',
                '' if primary is None else f'{np.linalg.norm(position):.8g}',
                speed,
                notes,
                world_name,
                row_type,
                sample.get('phase'),
                *comparison,
                reference,
            ])

    for sample_index, sample in enumerate(run['samples']):
        equal_time = state is not None and state.method == 'recorded' and sample_index == state.index
        write_sample(sample, 'native', equal_time)
    if state is not None and state.method != 'recorded':
        write_sample(state.sample, 'comparison', state.method == 'interpolated')


def export_split_gif(player, path):
    """One inner/outer frame per run, at the end of that recording, then the player is restored."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image
    snapshot = player._snapshot()
    images = []
    try:
        player.comparing = False
        player.view = VIEW_INNER_OUTER
        for index, run in enumerate(player.runs):
            player.set_run(index)
            player.time = float(run['time_end'])
            figure = Figure(figsize=(10.4, 5.2), dpi=80)
            render(player, figure)
            canvas = FigureCanvasAgg(figure)
            canvas.draw()
            buffer = np.asarray(canvas.buffer_rgba())
            images.append(Image.fromarray(buffer.copy(), 'RGBA'))
    finally:
        player._restore(snapshot)
    if not images:
        raise ValueError('A GIF needs at least one run.')
    frame_ms = max(50, int(round(1000.0 / player.runs_per_second)))
    images[0].save(path, save_all=True, append_images=images[1:], duration=frame_ms, loop=0, disposal=2)


def _export_view(player, path, view):
    saved = player.view
    player.view = view
    try:
        figure = Figure(figsize=(9.6, 5.4), dpi=120)
        render(player, figure)
        figure.savefig(path, facecolor=figure.get_facecolor())
    finally:
        player.view = saved


def _comparison_sweep(figure, player):
    figure.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.14, wspace=0.16)
    left_axis, right_axis = figure.subplots(1, 2)
    left = player.runs[player.left_index]
    right = player.runs[player.right_index]
    _draw_run(left_axis, left, _shown_time(left, player.time), axes_values=False,
              title='Left · ' + playback_run_label(player.playback, left), stamp=True, overrides=player.body_color_overrides)
    _draw_run(right_axis, right, _shown_time(right, player.time), axes_values=False,
              title='Right · ' + playback_run_label(player.playback, right), stamp=True, overrides=player.body_color_overrides)


def _comparison_split(figure, player):
    figure.subplots_adjust(left=0.06, right=0.98, top=0.9, bottom=0.08, wspace=0.28, hspace=0.38)
    axes = figure.subplots(2, 2)
    left = player.runs[player.left_index]
    right = player.runs[player.right_index]
    _draw_pair(axes[:, 0], left, _shown_time(left, player.time), 'Left · ' + playback_run_label(player.playback, left), player.body_color_overrides)
    _draw_pair(axes[:, 1], right, _shown_time(right, player.time), 'Right · ' + playback_run_label(player.playback, right), player.body_color_overrides)


@dataclass(frozen=True)
class _OverlayState:
    index: int
    sample: dict
    method: str
    source_time: float
    next_time: float | None = None


def _overlay_time(runs, requested):
    """Clamp the comparison clock to the intersection of completed recordings."""
    completed = [run['samples'] for run in runs if run.get('status') == 'complete']
    if completed:
        start = max(float(samples[0]['time']) for samples in completed)
        end = min(float(samples[-1]['time']) for samples in completed)
        if start <= end:
            return min(max(float(requested), start), end)
    return None


def _overlay_state(run, when):
    samples = run['samples']
    index = bisect_right(samples, when, key=lambda sample: float(sample['time'])) - 1
    left = samples[index]
    start = float(left['time'])
    # At contact, choose the last frame at this epoch (the post-contact side).
    # Approaching contact from below uses the first frame there, on the pre side.
    if start == when:
        return _OverlayState(index, left, 'recorded', start)
    right = samples[index + 1]
    end = float(right['time'])
    bodies = _bodies(run)
    left_primary = _primary_row(left, bodies)
    right_primary = _primary_row(right, bodies)
    if (set(left['ids']) != set(right['ids']) or len(left['r'][0]) != len(right['r'][0])
            or _reference_id(left, left_primary) != _reference_id(right, right_primary)
            or left.get('phase') == 'pre' or right.get('phase') in ('post', 'branch')
            or _unbracketed_contact(run, start, right)):
        return _OverlayState(index, left, 'held', start)

    fraction = (when - start) / (end - start)
    right_rows = {body_id: row for row, body_id in enumerate(right['ids'])}
    order = [right_rows[body_id] for body_id in left['ids']]

    def interpolate(first, second):
        return first + fraction * (second[order] - first)

    # Keep vectors relative to the same primary when available, or interpolate
    # the recorded coordinates directly once the stellar reference is gone.
    positions = interpolate(_relative_positions(left, left_primary), _relative_positions(right, right_primary))
    before_v = _relative_velocities(left, left_primary)
    after_v = _relative_velocities(right, right_primary)
    velocities = None
    if before_v is not None and after_v is not None and before_v.shape == after_v.shape and len(before_v) == len(positions):
        velocities = interpolate(before_v, after_v).tolist()
    sample = dict(left, time=when, phase=None, r=positions.tolist(), v=velocities)
    return _OverlayState(index, sample, 'interpolated', start, end)


def _unbracketed_contact(run, start, right):
    """Older recordings may log a discontinuity without its before/after frames."""
    end = float(right['time'])
    # A pre-contact sample at the upper endpoint still brackets the incoming side.
    upper_bound = math.nextafter(end, -math.inf) if right.get('phase') == 'pre' else end
    return any(start < float(event['time']) <= upper_bound
               for field in ('events', 'collision_events', 'formation_events')
               for event in run.get(field) or ()
               if 'time' in event and event.get('kind') in (*_COLLISION_KINDS, 'merge', 'stellar_merger', 'stop'))


def _overlay_label(player, run, state):
    label = playback_run_label(player.playback, run)
    if state.method == 'interpolated':
        label += f' · interpolated from {state.source_time:.9g}–{state.next_time:.9g} yr'
    elif state.method == 'held':
        label += f' · held at {state.source_time:.9g} yr'
    elif state.sample.get('phase') in ('pre', 'post'):
        label += ' · after contact' if state.sample['phase'] == 'post' else ' · before contact'
    if _primary_row(state.sample, _bodies(run)) is None:
        label += ' · No star remains; trajectory uses recorded coordinates'
    elif player.observable == 'speed' and not state.sample.get('v'):
        label += ' · speed unavailable'
    return label


def _overlay(figure, player):
    from ..panel_visuals import body_color
    if player.observable == 'trajectory':
        figure.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.14)
        trail_axis = figure.add_subplot(1, 1, 1)
        scalar_axis = None
    else:
        figure.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.12, hspace=0.45)
        trail_axis, scalar_axis = figure.subplots(2, 1)
    _style_dark(trail_axis, axes_values=True)
    trail_axis.set_aspect('equal', adjustable='datalim')
    trail_axis.set_xlabel('AU', color=MUTED)
    trail_axis.set_ylabel('AU', color=MUTED)
    excluded = []
    when = _overlay_time(player.runs, player.time)
    total = max(len(player.runs) - 1, 1)
    labeled = False
    for index, run in enumerate(player.runs):
        if run.get('status') != 'complete':
            excluded.append(playback_run_label(player.playback, run))
            continue
        if when is None:
            continue
        color = _run_color(index, total)
        first = True
        state = _overlay_state(run, when)
        samples = run['samples'][:state.index + 1]
        if state.method == 'interpolated':
            samples.append(state.sample)
        through = dict(run, samples=samples)
        bodies = _bodies(run)
        label = _overlay_label(player, run, state)
        endpoint_time = float(state.sample['time'])
        for body_id in _plot_ids(run):
            xs, ys, times = _series(through, when, body_id)
            if not xs:
                continue
            kind = (bodies.get(body_id) or {}).get('kind')
            name = display_name(body_id, bodies)
            chosen = (body_color(body_id, color, player.body_color_overrides, name=name)
                      if name in player.body_color_overrides else color)
            endpoint = body_id in state.sample['ids'] and times[-1] == endpoint_time
            trail_axis.plot(xs, ys, color=chosen, linewidth=0.45 if kind == 'particle' else 1.25,
                            label=label if first else None, solid_capstyle='round',
                            marker='.' if endpoint else None, markevery=[-1])
            first = False
            labeled = True
        if scalar_axis is not None:
            for body_id in _observable_ids(run):
                times, values = _scalar(through, when, body_id, player.observable)
                if times:
                    name = display_name(body_id, bodies)
                    chosen = (body_color(body_id, color, player.body_color_overrides, name=name)
                              if name in player.body_color_overrides else color)
                    endpoint = (body_id in state.sample['ids'] and times[-1] == endpoint_time
                                and math.isfinite(values[-1]))
                    scalar_axis.plot(times, values, color=chosen, linewidth=1.15,
                                     marker='.' if endpoint else None, markevery=[-1])
    if labeled:
        legend = trail_axis.legend(frameon=False, fontsize=8)
        for text in legend.get_texts():
            text.set_color(DURATION)
    if excluded:
        trail_axis.text(0.02, 0.02, 'Not an equal-time result:\n' + '\n'.join(excluded),
                        transform=trail_axis.transAxes, color=NOTE, fontsize=8, va='bottom')
    title = 'Overlay · no shared recorded time' if when is None else f'Overlay · shared time {when:.9g} yr'
    if when is not None and when != player.time:
        title += f' (playhead {player.time:.9g} yr)'
    trail_axis.set_title(title, color=GOLD, fontsize=13)
    if scalar_axis is not None:
        _style_dark(scalar_axis, axes_values=True)
        scalar_axis.set_xlabel('yr', color=MUTED)
        scalar_axis.set_ylabel('AU' if player.observable == 'radius' else 'AU/yr', color=MUTED)
        scalar_axis.set_title(OBSERVABLE_LABELS[player.observable], color=DURATION, fontsize=11)


def _split(figure, run, time, title, overrides=None):
    figure.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.14, wspace=0.22)
    inner, outer = figure.subplots(1, 2)
    _draw_pair((inner, outer), run, time, '', overrides)
    figure.suptitle(title, color=GOLD, fontsize=14)
    figure.text(0.5, 0.02, _duration_text(run, time), ha='center', va='bottom', color=DURATION, fontsize=11, gid='duration')


def _draw_pair(axes, run, time, caption, overrides=None):
    inner, outer = axes
    _draw_run(inner, run, time, axes_values=True, title='Inner solar system', limits=INNER_LIMIT_AU, stamp=False, overrides=overrides)
    _draw_run(outer, run, time, axes_values=True, title='Outer solar system', limits=OUTER_LIMIT_AU, stamp=False, overrides=overrides)
    inner.set_title('Inner solar system', color=DURATION, fontsize=11)
    outer.set_title('Outer solar system', color=DURATION, fontsize=11)
    if caption:
        inner.text(0.5, 1.14, caption, transform=inner.transAxes, ha='center', va='bottom',
                   color=GOLD, fontsize=12, clip_on=False)


def _draw_run(axis, run, time, *, axes_values, title, limits=None, stamp=False, overrides=None, center=None):
    _style_dark(axis, axes_values=axes_values)
    axis.set_aspect('equal', adjustable='box' if limits is not None else 'datalim')
    from ..panel_visuals import PanelVisuals, body_color, body_dot
    visuals = PanelVisuals(axis, run)
    positions = {}
    retained = {}
    bodies = _bodies(run)
    for number, body_id in enumerate(_plot_ids(run)):
        xs, ys, _times = _series(run, time, body_id, center=center)
        body = bodies.get(body_id) or {}
        color = body.get('color') if isinstance(body.get('color'), str) and body.get('color') else _PALETTE[number % len(_PALETTE)]
        color = body_color(body_id, color, overrides, name=display_name(body_id, bodies))
        kind = body.get('kind')
        line, = axis.plot(xs, ys, color=color, linewidth=0.55 if kind == 'particle' else 1.35, solid_capstyle='round')
        dot = None
        if xs and body_id in _samples_until(run, time)[-1]['ids']:
            positions[body_id] = (xs[-1], ys[-1])
            dot = body_dot(axis, body_id, dict(body, color=color), overrides)
            dot.set_offsets([positions[body_id]])
        retained[body_id] = (line, dot)
    visuals.update(time, positions)
    axis._playback_artists = (retained, visuals, limits)
    notes = run_notes(run)
    if notes:
        import textwrap
        summary = textwrap.shorten(' '.join(notes), width=52, placeholder='…')
        axis.text(0.02, 0.84, textwrap.fill(summary, width=30), transform=axis.transAxes, color=NOTE, fontsize=8, va='top')
    if limits is None:
        axis.margins(0.12)
        if not axes_values:
            axis.set_xticks([])
            axis.set_yticks([])
    else:
        axis.set_xlim(-limits, limits)
        axis.set_ylim(-limits, limits)
    if axes_values:
        axis.set_xlabel('AU', color=MUTED)
        axis.set_ylabel('AU', color=MUTED)
    axis.set_title(title, color=GOLD, fontsize=13, pad=8)
    if stamp:
        axis.text(0.5, -0.08, _duration_text(run, time), transform=axis.transAxes, ha='center', va='top',
                  color=DURATION, fontsize=11, clip_on=False, gid='duration')


def _update_run(axis, run, time, *, center=None):
    retained, visuals, limits = axis._playback_artists
    positions = {}
    current_ids = _samples_until(run, time)[-1]['ids']
    for body_id, (line, dot) in retained.items():
        xs, ys, _ = _series(run, time, body_id, center=center)
        line.set_data(xs, ys)
        if xs and body_id in current_ids:
            positions[body_id] = (xs[-1], ys[-1])
            dot.set_offsets([positions[body_id]])
        elif dot is not None:
            dot.set_offsets(np.empty((0, 2)))
    visuals.run = run
    visuals.update(time, positions)
    if limits is None:
        axis.relim()
        axis.autoscale_view()
    for text in axis.texts:
        if text.get_gid() == 'duration':
            text.set_text(_duration_text(run, time))


def _style_dark(axis, *, axes_values):
    axis.set_facecolor(BACKGROUND)
    axis.tick_params(colors=MUTED, labelsize=8)
    for spine in axis.spines.values():
        spine.set_color(GRID if axes_values else BACKGROUND)


def _duration_text(run, time):
    shown = _shown_time(run, time)
    text = f'Duration {shown:.4g} yr'
    if run.get('status') != 'complete':
        text += ' · incomplete'
    return text


def _shown_time(run, time):
    return min(max(float(time), float(run['time_start'])), float(run['time_end']))


def _run_color(index, total):
    from matplotlib import colormaps
    return colormaps['viridis'](0.15 + 0.75 * (index / total))


def _bodies(run):
    return {body['id']: body for body in run.get('bodies') or () if isinstance(body, dict) and 'id' in body}


def _plot_ids(run):
    ordered = [body['id'] for body in run.get('bodies') or () if isinstance(body, dict) and 'id' in body]
    seen = set(ordered)
    for sample in run['samples']:
        for body_id in sample['ids']:
            if body_id not in seen:
                ordered.append(body_id)
                seen.add(body_id)
    return ordered


def _observable_ids(run):
    bodies = _bodies(run)
    variable = (run.get('variable') or {}).get('body')
    if variable in bodies and bodies[variable].get('kind') not in ('star', 'particle', None):
        return (variable,)
    chosen = []
    for body in run.get('bodies') or ():
        if not isinstance(body, dict) or 'id' not in body:
            continue
        if body.get('kind') not in ('star', 'particle'):
            chosen.append(body['id'])
    return tuple(chosen) or tuple(_plot_ids(run)[:1])


def _samples_until(run, time):
    chosen = [sample for sample in run['samples'] if float(sample['time']) <= float(time) + 1e-12]
    return chosen or run['samples'][:1]


def _series(run, time, body_id, *, center=None):
    xs, ys, times = [], [], []
    bodies = _bodies(run)
    for sample in _samples_until(run, time):
        if body_id not in sample['ids'] or (center is not None and center not in sample['ids']):
            if xs:
                break
            continue
        rows = _projected(sample, bodies, center)
        point = rows[list(sample['ids']).index(body_id)]
        xs.append(float(point[0]))
        ys.append(float(point[1]))
        times.append(float(sample['time']))
    return xs, ys, times


def _scalar(run, time, body_id, kind):
    times, values = [], []
    bodies = _bodies(run)
    for sample in _samples_until(run, time):
        if body_id not in sample['ids']:
            if times:
                break
            continue
        index = list(sample['ids']).index(body_id)
        primary = _primary_row(sample, bodies)
        if primary is None:
            # A missing reference is not zero; NaN also breaks the plotted line.
            times.append(float(sample['time']))
            values.append(math.nan)
            continue
        if kind == 'radius':
            rows = _relative_positions(sample, primary)
        else:
            rows = _relative_velocities(sample, primary)
            if rows is None or index >= len(rows):
                continue
        times.append(float(sample['time']))
        values.append(float(np.linalg.norm(rows[index])))
    return times, values


def _projected(sample, bodies, center=None):
    """Horizontal plane, optionally translated by a recorded body position."""
    if center in sample['ids']:
        return _relative_positions(sample, sample['ids'].index(center))[:, :2]
    return _relative_positions(sample, _primary_row(sample, bodies))[:, :2]


def _relative_positions(sample, primary):
    positions = np.asarray(sample['r'], dtype=float)
    if positions.ndim != 2 or positions.shape[1] not in (2, 3) or len(positions) != len(sample['ids']):
        raise ValueError('Sample positions must align with ids and have two or three components.')
    return positions if primary is None else positions - positions[primary]


def _relative_velocities(sample, primary):
    velocities = np.asarray(sample.get('v') or [], dtype=float)
    if velocities.ndim != 2 or velocities.shape[1] < 2 or (primary is not None and primary >= len(velocities)):
        return None
    return velocities if primary is None else velocities - velocities[primary]


def _reference_id(sample, primary):
    return None if primary is None else sample['ids'][primary]


def _primary_row(sample, bodies):
    stars = [index for index, body_id in enumerate(sample['ids']) if (bodies.get(body_id) or {}).get('kind') == 'star']
    if not stars:
        # Preserve the first-body reference for recordings built without a star.
        return None if any(body.get('kind') == 'star' for body in bodies.values()) else 0
    masses = sample.get('mass') or ()
    def weight(index):
        if index < len(masses):
            try:
                return float(masses[index])
            except (TypeError, ValueError):
                return 0.0
        return 0.0
    return max(stars, key=weight)
