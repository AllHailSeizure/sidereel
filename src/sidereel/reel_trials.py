"""Extend an open recording with trials from a recorded starting state."""

from dataclasses import replace
from math import dist
from pathlib import Path

from .core import YOSHIDA_NUMERICAL
from .experiment_file import (
    EXPERIMENT_SCHEMA, PARAMETER_UNITS, _BuildRecordingBudget, _apply_variable, _atomic_text, _catalog_setup, _decode,
    _finite, _initial_setup, _is_catalog_primary, _json_chunks, _positive, _read_document, _sweep_values,
    _with_mass, _world_placements,
)
from .playback.player import load_playback, run_label
from .reels import REEL_PLAYBACK_SCHEMA, validate_composites
from .sandbox import SANDBOX_SCHEMA, _expand_reel, _record_reel, _sandbox_setup


def _worlds(playback):
    return playback.get('worlds') or [{
        'name': playback.get('source_name') or playback.get('name') or 'Recorded world',
        'runs': playback['runs'],
        'physics': playback.get('physics', {}),
    }]


def has_trial_setup(playback):
    sandbox = playback.get('sandbox')
    return (isinstance(sandbox, dict) and sandbox.get('schema') == SANDBOX_SCHEMA
            or (playback.get('experiment') or {}).get('schema') == EXPERIMENT_SCHEMA)


def trial_sources(playback):
    """List every individual recording, including members outside the viewports."""
    for world in _worlds(playback):
        for index, run in enumerate(world['runs']):
            name = (world['name'] if playback['schema'] == REEL_PLAYBACK_SCHEMA
                    else run_label(world['name'], run, playback.get('experiment')))
            yield (world['name'], index), name


def _trial_recipe(playback, world, run):
    sandbox = playback.get('sandbox')
    if isinstance(sandbox, dict) and sandbox.get('schema') == SANDBOX_SCHEMA:
        authored, _, reference = _sandbox_setup(sandbox)
        conditions = run.get('conditions', [])
        if not isinstance(conditions, list) or not all(isinstance(item, dict) for item in conditions):
            raise ValueError('This reel has invalid condition metadata.')
        authored_conditions = [item for item in conditions if item.get('kind') != 'initial_value']
        members, _ = _expand_reel(world['name'], authored_conditions, authored, reference)
        if len(members) != 1:
            raise ValueError('Choose a single recorded reel as the starting setup.')
        _, initial, experiment, _ = members[0]
    else:
        definition = playback.get('experiment') or {}
        if definition.get('schema') != EXPERIMENT_SCHEMA:
            raise ValueError('This recording has no supported starting setup for new trials.')
        experiment = _decode(definition)
        if experiment.worlds:
            world_name = world.get('trial_origin_world', world['name'])
            source = dict(experiment.worlds).get(world_name)
            if source is None:
                raise ValueError(f'The starting setup for {world_name!r} is missing.')
            placements = _world_placements(experiment)
            reference = _catalog_setup(source.catalog, source.dimensions)
            reference = replace(reference, bodies=tuple(placements[key] for key in source.catalog) + source.custom)
            watched = tuple(dict.fromkeys((*source.watch_for, 'collision', 'capture', 'merger', 'escape')))
            experiment = replace(source, watch_for=watched)
        else:
            reference = _initial_setup(experiment)
        initial = reference
        conditions = run.get('conditions', [])
        if not conditions and (variable := run.get('variable')):
            conditions = [dict(kind='initial_value', **variable)]
    sample = run['samples'][0]
    rows = {key: index for index, key in enumerate(sample['ids'])}
    if (sample['time'] != 0 or set(rows) != {body.id for body in initial.bodies}
            or not sample.get('mass') or not sample.get('v')
            or len(sample['v'][0]) != experiment.dimensions):
        raise ValueError('This reel is missing its complete recorded starting state.')

    bodies = []
    for body in initial.bodies:
        index = rows[body.id]
        mass = sample['mass'][index]
        if mass is None:
            raise ValueError(f'The starting mass of {body.spec.name} is missing.')
        spec = _with_mass(body.spec, mass) if mass != body.spec.mass else body.spec
        r, v = tuple(sample['r'][index]), tuple(sample['v'][index])
        if body.reference_id is not None:
            # Samples are in the world frame; initialization adds the host state back.
            host = rows[body.reference_id]
            r = tuple(component - origin for component, origin in zip(r, sample['r'][host], strict=True))
            v = tuple(component - origin for component, origin in zip(v, sample['v'][host], strict=True))
        bodies.append(replace(body, spec=spec, r=r, v=v))
    initial = replace(initial, bodies=tuple(bodies))
    solver = run.get('solver') or {}
    years = playback.get('requested_years') or (experiment.scan.years if experiment.scan else experiment.years)
    experiment = replace(experiment, years=_positive(years, 'Trial duration'), scan=None, variable=None,
                         combined_path=solver.get('path') == 'formation',
                         adaptive=bool(solver.get('adaptive', experiment.adaptive)),
                         force_verlet=solver.get('integrator', YOSHIDA_NUMERICAL) != YOSHIDA_NUMERICAL)
    return reference, initial, experiment, conditions


def _source(playback, source):
    world_name, index = source
    world = next((item for item in _worlds(playback) if item['name'] == world_name), None)
    if world is None or not 0 <= index < len(world['runs']):
        raise ValueError('The selected reel has changed. Reopen the recording and choose it again.')
    return world, world['runs'][index]


def _condition_parameter(condition):
    if condition.get('kind') == 'mass':
        return 'mass'
    if condition.get('kind') == 'initial_value':
        return condition.get('parameter')
    return None


def trial_parameter(playback, source):
    _, run = _source(playback, source)
    for condition in reversed(run.get('conditions') or ()):
        if isinstance(condition, dict) and (parameter := _condition_parameter(condition)) in PARAMETER_UNITS:
            return parameter
    return (run.get('variable') or {}).get('parameter') or 'mass'


def _initial_values(setup, parameter):
    if parameter == 'mass':
        return {body.id: body.spec.mass for body in setup.bodies if body.spec.mass > 0}
    star = next(body for body in setup.bodies if _is_catalog_primary(body))
    attribute = 'r' if parameter == 'distance' else 'v'
    origin = getattr(star, attribute)
    return {body.id: dist(getattr(body, attribute), origin) for body in setup.bodies
            if body.id != star.id and body.reference_id is None}


def trial_bodies(playback, source, parameter='mass'):
    """List targets and their values as percentages of the original setup."""
    world, run = _source(playback, source)
    reference, initial, _, conditions = _trial_recipe(playback, world, run)
    baseline = _initial_values(reference, parameter)
    values = _initial_values(initial, parameter)
    relevant = next((condition.get('body') for condition in reversed(conditions)
                     if _condition_parameter(condition) == parameter), None)
    bodies = [(body.id, body.spec.name, values[body.id] / baseline[body.id] * 100)
              for body in initial.bodies if values.get(body.id, 0) > 0 and baseline.get(body.id, 0) > 0]
    return sorted(bodies, key=lambda body: body[0] != relevant)


def _trial_document(raw, playback):
    if playback['schema'] == REEL_PLAYBACK_SCHEMA:
        return dict(raw, worlds=list(raw['worlds']), composites=list(raw.get('composites', []))), {}
    # Keep the recording dictionaries verbatim and map each old sequence to a composite.
    worlds, composites, names = [], [], {}
    used = {world['name'] for world in _worlds(playback)}
    for source, validated in zip(_worlds(raw), _worlds(playback)):
        members = []
        for index, (run, loaded) in enumerate(zip(source['runs'], validated['runs'])):
            name = validated['name']
            if len(source['runs']) > 1:
                name = run_label(name, loaded, playback.get('experiment'))
                if name in used:
                    name = f"{validated['name']} · Trial {index + 1}"
                    while name in used:
                        name += ' (recorded)'
                used.add(name)
            names[validated['name'], index] = name
            members.append(name)
            worlds.append(dict(source, name=name, runs=[run], trial_origin_world=validated['name']))
        if len(members) > 1:
            composites.append({'name': validated['name'], 'reels': members})
    document = dict(raw, schema=REEL_PLAYBACK_SCHEMA, worlds=worlds, composites=composites)
    document.pop('runs', None)
    return document, names


def add_trials(document, source, name, body_id, start, stop, step, *, parameter='mass', composite=False):
    """Record only new trials and return the augmented file plus comparison choices."""
    playback = load_playback(document)
    world, run = _source(playback, source)
    reference, initial, experiment, inherited = _trial_recipe(playback, world, run)
    if parameter not in PARAMETER_UNITS:
        raise ValueError(f'Unsupported trial variable {parameter!r}.')
    original = _initial_values(reference, parameter).get(body_id, 0)
    selected = _initial_values(initial, parameter).get(body_id, 0)
    if original <= 0 or selected <= 0:
        raise ValueError(f'Choose a body with a positive starting {parameter}.')
    body_name = next(body.spec.name for body in reference.bodies if body.id == body_id)
    name = name.strip()
    if not name:
        raise ValueError('Enter a name for the new trials.')
    values = _sweep_values(_positive(start, 'Starting percentage'), _positive(stop, 'Ending percentage'),
                           _finite(step, 'Percentage increment'))
    result, old_names = _trial_document(document, playback)
    result['requested_years'] = experiment.years
    subject = body_name if parameter == 'mass' else f'{body_name} {parameter}'
    names = [f'{name} ({subject} {value:.15g}%)' for value in values]
    group = {'name': name, 'reels': names} if composite else None
    existing = {item['name'] for item in (*result['worlds'], *result['composites'])}
    if existing.intersection(names) or len(set(names)) != len(names) or (group and name in existing):
        raise ValueError('Choose a name that gives each new reel and composite a unique name.')
    if group:
        result['composites'].append(group)

    parent = old_names.get(source, world['name'])
    conditions = [condition for condition in inherited
                  if condition.get('body') != body_id or _condition_parameter(condition) != parameter]
    budget = _BuildRecordingBudget(experiment.max_recording_mib)
    first_index = max((record['index'] for item in _worlds(playback)
                       for record in item['runs'] if type(record.get('index')) is int), default=-1) + 1
    outside_index = (run.get('outside_pulls') or {}).get('run_index')
    for index, (value, label) in enumerate(zip(values, names), first_index):
        target = original * value / 100
        setting = target / selected if parameter == 'speed' else target
        trial = _apply_variable(initial, parameter, body_id, setting)
        if parameter == 'mass':
            condition = dict(kind='mass', body=body_id, percent=value - 100)
        else:
            condition = dict(kind='initial_value', body=body_id, parameter=parameter, percent=value)
        applied = [*conditions, condition]
        recorded = _record_reel(label, trial, experiment, applied, index, budget, outside_index=outside_index)
        recorded['runs'][0]['trial_from'] = parent
        if old_names or 'trial_origin_world' in world:
            recorded['trial_origin_world'] = world.get('trial_origin_world', world['name'])
        result['worlds'].append(recorded)
    validate_composites(result['worlds'], result['composites'])
    return result, (parent, name if composite else names[0])


def save_trials(path, source, name, body_id, start, stop, step, *,
                parameter='mass', composite=False, expected_revision=None):
    path = Path(path)
    original = expected_revision if expected_revision is not None else recording_revision(path)

    def ensure_current():
        if recording_revision(path) != original:
            raise ValueError('The recording changed during calculation. Reopen it before adding trials.')

    ensure_current()
    document = _read_document(path)
    result, comparison = add_trials(document, source, name, body_id, start, stop, step,
                                    parameter=parameter, composite=composite)
    _atomic_text(path, _json_chunks(result), before_replace=ensure_current)
    return comparison


def recording_revision(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino
