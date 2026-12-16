"""Build reel recordings from a shared sandbox setup."""

from dataclasses import replace
from itertools import product
from math import prod

from .experiment_file import (
    EXPERIMENT_SCHEMA, _MAX_RUNS, _BuildRecordingBudget, _apply_variable, _decode, _empty_single_world,
    _finite, _initial_setup, _object, _one_run, _physics_report, _positive, _sweep_values,
    _uses_combined_path,
)
from .reel_schedule import ReelSchedule
from .reels import REEL_PLAYBACK_SCHEMA, validate_composites

SANDBOX_SCHEMA = 'sidereel-sandbox-v1'


def empty_sandbox():
    template = _empty_single_world()
    return {
        'schema': SANDBOX_SCHEMA,
        'dimensions': 2,
        'duration_years': 1,
        'setup': {
            'bodies': {'catalog': ['sun', 'earth'], 'new': None},
            'physics': template['physics'],
        },
        'reels': [{'name': 'Starting Setup', 'conditions': []}],
        'composites': [],
    }


def _sandbox_setup(document):
    _object(document, ('schema', 'dimensions', 'duration_years', 'setup', 'reels', 'composites'), 'Sandbox')
    if document['schema'] != SANDBOX_SCHEMA:
        raise ValueError(f'Expected sandbox schema {SANDBOX_SCHEMA}.')
    _object(document['setup'], ('bodies', 'physics'), 'Sandbox setup')
    years = _positive(document['duration_years'], 'Sandbox duration')
    template = _empty_single_world()
    options = dict(template['experiment'], fixed_duration={'years': years},
                   watch_for=['collision', 'capture', 'merger', 'escape'])
    initial = {
        'schema': EXPERIMENT_SCHEMA, 'dimensions': document['dimensions'],
        'bodies': document['setup']['bodies'], 'physics': document['setup']['physics'], 'experiment': options,
    }
    sandbox = _decode(initial)
    return initial, sandbox, _initial_setup(sandbox)


def build_sandbox(document):
    initial, sandbox, base = _sandbox_setup(document)
    years = sandbox.years
    reels = document['reels']
    if not isinstance(reels, list) or not reels:
        raise ValueError('A sandbox needs at least one reel.')
    if not isinstance(document['composites'], list):
        raise ValueError('Composites must be a list.')
    definitions, composites = [], list(document['composites'])
    for reel in reels:
        _object(reel, ('name', 'conditions'), 'Reel')
        name = reel['name']
        if not isinstance(name, str) or not name.strip():
            raise ValueError('A reel needs a name.')
        try:
            members, groups = _expand_reel(name, reel['conditions'], initial, base)
        except ValueError as exc:
            raise ValueError(f'Reel {name!r}: {exc}') from exc
        definitions.extend(members)
        composites.extend(groups)
    names = [name for name, _, _, _ in definitions]
    if len(set(names)) != len(names):
        raise ValueError('Recorded reel names must be unique.')
    validate_composites([{'name': name} for name in names], composites)

    combined = any(_uses_combined_path(experiment) for _, _, experiment, _ in definitions)
    adaptive = combined and len(definitions) > 1
    force_verlet = not combined and any(experiment.collision for _, _, experiment, _ in definitions)
    budget = _BuildRecordingBudget(sandbox.max_recording_mib)
    worlds = []
    for index, (name, setup, experiment, conditions) in enumerate(definitions):
        experiment = replace(experiment, combined_path=combined, adaptive=adaptive, force_verlet=force_verlet)
        worlds.append(_record_reel(name, setup, experiment, conditions, index, budget))
    return {
        'schema': REEL_PLAYBACK_SCHEMA,
        'encoding': 'json',
        'dimensions': sandbox.dimensions,
        'source_name': None,
        'sandbox': document,
        'requested_years': years,
        'composites': composites,
        'worlds': worlds,
    }


def _record_reel(name, setup, experiment, conditions, index, budget, *, outside_index=None):
    schedule = ReelSchedule(experiment.years, conditions)
    experiment = replace(experiment, reel_schedule=schedule)
    try:
        run = _one_run(experiment, setup, None, index, experiment.years, budget, outside_index=outside_index)
    except ValueError as exc:
        raise ValueError(f'Reel {name!r}: {exc}') from exc
    run['conditions'] = conditions
    return {'name': name, 'runs': [run], 'physics': _physics_report(experiment, [run])}


def _expand_reel(name, conditions, initial, base):
    if not isinstance(conditions, list):
        raise ValueError('Conditions must be a list.')
    physics = dict(initial['physics'])
    sweeps = []
    for condition in conditions:
        kind = condition.get('kind') if isinstance(condition, dict) else None
        if kind == 'physics':
            _object(condition, ('kind', 'settings'), 'Physics condition')
            if not isinstance(condition['settings'], dict) or not condition['settings']:
                raise ValueError('A physics condition needs at least one setting.')
            physics.update(condition['settings'])
        elif kind == 'mass':
            _object(condition, ('kind', 'body', 'percent'), 'Mass condition')
        elif kind == 'remove':
            _object(condition, ('kind', 'body', 'at_years'), 'Scheduled removal')
        elif kind == 'resize':
            _object(condition, ('kind', 'body', 'at_years', 'radius_au'), 'Scheduled resize')
        elif kind == 'mass_ramp':
            _object(condition, ('kind', 'body', 'start_years', 'end_years', 'percent'), 'Gradual mass change')
        elif kind == 'sweep':
            _object(condition, ('kind', 'body', 'start', 'stop', 'step', 'composite'), 'Sweep condition')
            if type(condition['composite']) is not bool:
                raise ValueError('The sweep composite setting must be true or false.')
            sweeps.append(_sweep_values(
                _finite(condition['start'], 'Sweep start'), _finite(condition['stop'], 'Sweep stop'),
                _finite(condition['step'], 'Sweep step')))
        else:
            raise ValueError(f'Unknown reel condition {kind!r}.')
    experiment = _decode(dict(initial, physics=physics))
    if prod(map(len, sweeps)) > _MAX_RUNS:
        raise ValueError(f'The combined sweeps exceed {_MAX_RUNS} reels.')
    groups, members = {}, []
    for values in product(*sweeps):
        remaining = iter(values)
        setup = base
        applied, labels, ungrouped = [], [], []
        grouped = False
        for condition in conditions:
            if condition['kind'] == 'sweep':
                value = next(remaining)
                label = f"{condition['body']} {value:+.15g}%"
                labels.append(label)
                if condition['composite']:
                    grouped = True
                else:
                    ungrouped.append(label)
                condition = {'kind': 'mass', 'body': condition['body'], 'percent': value}
            if condition['kind'] == 'mass':
                setup = _alter_mass(setup, condition)
            elif condition['kind'] in ('remove', 'resize', 'mass_ramp'):
                condition = _timed_condition(setup, condition, experiment.years)
            applied.append(condition)
        removed = [condition['body'] for condition in applied if condition['kind'] == 'remove']
        if len(removed) != len(set(removed)):
            raise ValueError('Schedule removal of a body once.')
        resize_keys = [(c['body'], c['at_years']) for c in applied if c['kind'] == 'resize']
        if len(resize_keys) != len(set(resize_keys)):
            raise ValueError('Schedule at most one resize per body at a given time.')
        removals = {c['body']: c['at_years'] for c in applied if c['kind'] == 'remove'}
        if any(key in removals and at >= removals[key] for key, at in resize_keys):
            raise ValueError('Schedule a resize before removing that body.')
        if len(removed) == len(setup.bodies):
            raise ValueError('Leave at least one body in the reel.')
        label = _sweep_label(name, labels)
        members.append((label, setup, experiment, applied))
        if grouped:
            groups.setdefault(_sweep_label(name, ungrouped), []).append(label)
    return members, [{'name': group, 'reels': reels} for group, reels in groups.items()]


def _sweep_label(name, values):
    return f"{name} ({', '.join(values)})" if values else name


def _alter_mass(setup, condition):
    body_id = condition['body']
    body = next((body for body in setup.bodies if body.id == body_id), None)
    if body is None or body.spec.mass is None or body.spec.mass <= 0:
        raise ValueError(f'Mass changes need a massive body, got {body_id!r}.')
    percent = _finite(condition['percent'], 'Mass change')
    return _apply_variable(setup, 'mass', body.id, body.spec.mass * (1 + percent / 100))


def _timed_condition(setup, condition, years):
    body = next((body for body in setup.bodies if body.id == condition['body']), None)
    if body is None:
        raise ValueError(f"Unknown scheduled body {condition['body']!r}.")
    if condition['kind'] == 'resize':
        at = _positive(condition['at_years'], 'Resize time')
        if at > years:
            raise ValueError('Resize time must be within the sandbox duration.')
        if not body.spec.radius or body.spec.radius <= 0:
            raise ValueError('Scheduled resize needs a body with an existing positive radius.')
        return dict(condition, at_years=at, radius_au=_positive(condition['radius_au'], 'New radius'))
    if condition['kind'] == 'remove':
        at = _positive(condition['at_years'], 'Removal time')
        if at > years:
            raise ValueError('Removal time must be within the sandbox duration.')
        return dict(condition, at_years=at)
    start = _finite(condition['start_years'], 'Mass change start')
    end = _positive(condition['end_years'], 'Mass change end')
    percent = _finite(condition['percent'], 'Mass change')
    if not 0 <= start < end <= years:
        raise ValueError('Mass change times must be in order and within the sandbox duration.')
    if not body.spec.mass or percent <= -100:
        raise ValueError('Gradual mass changes need a massive body that stays above zero mass.')
    return dict(condition, start_years=start, end_years=end, percent=percent)
