"""Blank experiment JSON and the playback file ``sidereel --build`` writes.

``sidereel --new`` writes every section, blank, in the agreed order:
dimensions, named worlds (bodies and physics), and one shared experiment. Newtonian gravity is what
Sidereel uses. A ``gravity_model`` field is refused (see #77).
Relativistic corrections and stellar mass loss are opt-in keys in the
physics section and are off until set true.
``sidereel --build`` checks that file and integrates it with the existing
solver. The ``.sidereel`` result stores every world at every variable value.
Legacy single-world sources and recordings retain their original interpretation.

Custom bodies use authored AU and AU/year states. Collision mode ``ignore`` is refused.
Collision rules, gas-dust drag, and tides, including a 3D state, run
together on the combined formation path. Post-Newtonian terms are
``physics.relativistic_corrections``. The relativistic and mass-loss
modules run with either integrator. Outside pulls are an opt-in
galactic tide plus optional seeded stellar flybys, off unless the physics
section stores them, and they run only in three dimensions.
Body detail and lasting tides are separate opt-in keys in the same physics section.
"""
import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .collisions import CollisionEvent, integrator_for
from .core import ADAPTIVE_DT_MIN, ADAPTIVE_GROWTH, G, make_system
from .display_names import system_names
from .data import CATALOG, PLANETS, STARS
from .initialization import PRESET_INCLINATION, build_system, recommended_moon_step, with_preset_inclination
from .model import (
    MASS_LOSS_RATE_PER_YEAR, BodySpec, DragPolicy, InitialBody, InitialSetup, PropertySource,
    RelativisticPolicy, StellarMassLossPolicy, TidalPolicy,
)
from .recording import (
    DEFAULT_MAX_BYTES, MIB, RECORDING_BUDGET_REACHED, Calculation, CalculationRequest, recording_storage_bytes,
)
from .outside_pulls import attach, parse_outside_pulls, playback_report, run_document
from .tides import TideEvent

EXPERIMENT_SCHEMA = 'sidereel-experiment-v1'
PLAYBACK_SCHEMA = 'sidereel-playback-v1'
WORLD_PLAYBACK_SCHEMA = 'sidereel-playback-v2'
PLAYBACK_SUFFIX = '.sidereel'
COLLISION_MODES = ('stop_on_contact', 'perfect_merge', 'speed_angle', 'ignore')
_FORMATION_COLLISION = ('stop_on_contact', 'perfect_merge', 'speed_angle')
# Far enough that a short catalog orbit is not dropped as an ejection.
_EJECTION_AU = 10000.0
PARAMETERS = ('distance', 'mass', 'speed')
PARAMETER_UNITS = {'distance': 'AU', 'mass': 'solar_mass', 'speed': 'catalog_velocity'}
WATCH_KINDS = ('capture', 'collision', 'merger', 'escape', 'graze', 'fragment', 'tide', 'close_encounter', 'flyby')
_CONTACT_KINDS = {
    'merge': ('merger', 'collision'),
    'stellar_merger': ('merger', 'collision'),
    'fragment': ('fragment', 'collision'),
    'graze': ('graze', 'collision'),
    'absorption': ('collision',),
    'unmodeled': ('collision',),
    'stop': ('collision',),
    'close_encounter': ('close_encounter',),
}
_MAX_RUNS = 100
_DOCUMENT_KEYS = ('schema', 'dimensions', 'bodies', 'physics', 'experiment')
_BODY_KEYS = ('catalog', 'new')
_PHYSICS_KEYS = ('collision', 'tides', 'gas_dust_drag', 'relativistic_corrections', 'stellar_mass_loss', 'outside_pulls', 'body_detail', 'lasting_tides')
_EXPERIMENT_KEYS = ('independent_variable', 'fixed_duration', 'open_scan', 'watch_for')
_OUTPUT_DEFAULTS = {'sample_stride': 1, 'max_recording_mib': DEFAULT_MAX_BYTES // MIB}
_SWEEP_KEYS = ('parameter', 'body', 'start', 'stop', 'step')
_SCAN_VARIABLE_KEYS = ('parameter', 'body', 'start')
_DURATION_KEYS = ('years',)
_SCAN_KEYS = ('increment', 'until', 'years', 'max_runs')


def is_experiment_command(arguments):
    """True when the argv list is ``--new`` or ``--build``."""
    return any(argument.split('=', 1)[0] in ('--new', '--build') for argument in arguments)


def _empty_single_world():
    """Every section present and blank, in the agreed order."""
    return {
        'schema': EXPERIMENT_SCHEMA,
        'dimensions': None,
        'bodies': {'catalog': [], 'new': None},
        'physics': {
            'collision': None,
            'tides': None,
            'gas_dust_drag': None,
            'relativistic_corrections': None,
            'stellar_mass_loss': None,
            'outside_pulls': None,
            'body_detail': None, 'lasting_tides': None,
        },
        'experiment': {
            'independent_variable': None,
            'fixed_duration': None,
            'open_scan': None,
            'watch_for': [],
            **_OUTPUT_DEFAULTS,
        },
    }


def empty_experiment():
    """A blank world list and exactly one shared experiment."""
    blank = _empty_single_world()
    return dict(schema=blank['schema'], dimensions=blank['dimensions'],
                worlds=[dict(name='World 1', bodies=blank['bodies'], physics=blank['physics'])],
                experiment=blank['experiment'])


@dataclass(frozen=True)
class _Variable:
    parameter: str
    body: str
    start: float
    stop: float | None = None
    step: float | None = None

    def values(self, limit):
        if self.stop is None:
            return tuple(self.start + self.step * index for index in range(limit))
        return _sweep_values(self.start, self.stop, self.step)

    def document(self):
        value = {'parameter': self.parameter, 'body': self.body, 'start': self.start}
        if self.stop is not None:
            value['stop'] = self.stop
            value['step'] = self.step
        return value


@dataclass(frozen=True)
class _Scan:
    increment: float
    until: str
    years: float
    max_runs: int

    def document(self):
        return {'increment': self.increment, 'until': self.until, 'years': self.years, 'max_runs': self.max_runs}


@dataclass(frozen=True)
class Experiment:
    dimensions: int
    catalog: tuple[str, ...]
    collision: str | None
    tides: bool | None
    gas_dust_drag: bool | None
    relativistic_corrections: bool | None
    stellar_mass_loss: bool | None
    variable: _Variable | None
    years: float | None
    scan: _Scan | None
    watch_for: tuple[str, ...]
    body_detail: str | None
    lasting_tides: bool | None
    adaptive: bool = False
    outside: object | None = None
    worlds: tuple[tuple[str, 'Experiment'], ...] = ()
    # Runtime selection shared by worlds; not an input physics module.
    combined_path: bool = False
    custom: tuple[InitialBody, ...] = ()
    gas_disk: str = 'annular'
    # Select the comparison's numerical method independently of its collision rules.
    force_verlet: bool = False
    sample_stride: int = _OUTPUT_DEFAULTS['sample_stride']
    max_recording_mib: int = _OUTPUT_DEFAULTS['max_recording_mib']
    reel_schedule: object | None = None

    @property
    def tides_on(self):
        return self.tides is True

    @property
    def drag_on(self):
        return self.gas_dust_drag is True

    @property
    def relativistic_on(self):
        return self.relativistic_corrections is True

    @property
    def mass_loss_on(self):
        return self.stellar_mass_loss is True

    def document(self):
        if self.worlds:
            return {
                'schema': EXPERIMENT_SCHEMA,
                'dimensions': self.dimensions,
                'worlds': [dict(name=name, bodies=world.document()['bodies'],
                                physics=world.document()['physics']) for name, world in self.worlds],
                'experiment': self._experiment_section(),
            }
        return {
            'schema': EXPERIMENT_SCHEMA,
            'dimensions': self.dimensions,
            'bodies': {'catalog': list(self.catalog),
                       'new': [_explicit_body_document(body) for body in self.custom] or None},
            'physics': {
                'collision': self.collision,
                'tides': self.tides,
                'gas_dust_drag': (dict(enabled=self.gas_dust_drag, disk=self.gas_disk)
                                  if self.gas_disk != 'annular' else self.gas_dust_drag),
                'relativistic_corrections': self.relativistic_corrections,
                'stellar_mass_loss': self.stellar_mass_loss,
                'outside_pulls': None if self.outside is None else self.outside.document(),
                'body_detail': self.body_detail, 'lasting_tides': self.lasting_tides,
            },
            'experiment': self._experiment_section(),
        }

    def _experiment_section(self):
        section = {
            'independent_variable': None if self.variable is None else self.variable.document(),
            'fixed_duration': None if self.years is None else {'years': self.years},
            'open_scan': None if self.scan is None else self.scan.document(),
            'watch_for': list(self.watch_for),
            'sample_stride': self.sample_stride,
            'max_recording_mib': self.max_recording_mib,
        }
        if self.adaptive:
            section['adaptive'] = True
        return section


def write_empty(path):
    destination = Path(path)
    if destination.exists() and destination.is_dir():
        destination = destination / 'experiment.json'
    if destination.exists():
        raise ValueError(f'{destination} already exists.')
    _atomic_text(destination, _dumps(empty_experiment()))
    return destination


def load_experiment(path):
    return _decode(_read_document(path))


def _read_document(path):
    try:
        with Path(path).open(encoding='utf-8') as handle:
            document = json.load(handle, object_pairs_hook=_pairs, parse_constant=float)
        _check_finite_json(document)
        return document
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f'Invalid experiment JSON: {exc}') from exc


def playback_path(source):
    return Path(source).with_suffix(PLAYBACK_SUFFIX)


class _BuildRecordingBudget:
    """One allowance for the recorded members of an experiment."""

    def __init__(self, max_mib):
        self.remaining_bytes = max_mib * MIB

    def request(self, years, stride):
        if self.remaining_bytes <= 0:
            raise ValueError(RECORDING_BUDGET_REACHED)
        return CalculationRequest(years, stride, self.remaining_bytes)

    def retain(self, record):
        required = recording_storage_bytes(record)
        if required > self.remaining_bytes:
            raise ValueError(
                f'Recorded member needs {required/MIB:.2f} MiB, with {self.remaining_bytes/MIB:.2f} MiB '
                f'available across the experiment. {RECORDING_BUDGET_REACHED}')
        self.remaining_bytes -= required


def build_experiment(experiment):
    """Integrate a validated experiment and return the playback document."""
    budget = _BuildRecordingBudget(experiment.max_recording_mib)
    if experiment.worlds:
        return _build_worlds(experiment, budget)
    base = _initial_setup(experiment)
    if experiment.scan is not None:
        runs, stopped = _open_scan(experiment, base, budget)
        scan = {'mode': 'open', 'until': experiment.scan.until, 'stopped_because': stopped}
        years = experiment.scan.years
    elif experiment.variable is not None:
        runs = _sweep(experiment, base, budget)
        scan = {'mode': 'sweep', 'until': None, 'stopped_because': None}
        years = experiment.years
    else:
        runs = [_one_run(experiment, base, None, 0, experiment.years, budget)]
        scan = {'mode': 'fixed', 'until': None, 'stopped_because': None}
        years = experiment.years
    playback = {
        'schema': PLAYBACK_SCHEMA,
        'encoding': 'json',
        'source_name': None,
        'units': {'length': 'AU', 'mass': 'solar_mass', 'time': 'Julian_year', 'velocity': 'AU/Julian_year'},
        'dimensions': experiment.dimensions,
        'gravity_note': _gravity_note(experiment),
        'physics': _physics_report(experiment, runs),
        'experiment': experiment.document(),
        'requested_years': years,
        'scan': scan,
        'runs': runs,
    }
    if experiment.dimensions == 3:
        playback['inclination_rad'] = float(PRESET_INCLINATION)
    return playback


def _world_placements(experiment):
    # Place each catalog body once with its own star. This removes both the
    # selection-dependent orbital phase and the barycentre/momentum correction.
    placements = {}
    for _, world in experiment.worlds:
        star = next(key for key in world.catalog if CATALOG[key].kind == 'star')
        primary = _catalog_setup((star,), experiment.dimensions).bodies[0]
        placements.setdefault(star, replace(primary, r=(0.,)*experiment.dimensions, v=(0.,)*experiment.dimensions))
        for key in world.catalog:
            if key == star:
                continue
            pair = _catalog_setup((star, key), experiment.dimensions)
            primary, secondary = pair.bodies
            placements.setdefault(key, replace(secondary,
                r=tuple(np.asarray(secondary.r)-primary.r),
                v=tuple(np.asarray(secondary.v)-primary.v)))
    return placements


def _build_worlds(experiment, budget):
    placements = _world_placements(experiment)
    combined = any(_uses_combined_path(world) for _, world in experiment.worlds)
    force_verlet = not combined and any(world.collision is not None for _, world in experiment.worlds)
    shared_adaptive = experiment.adaptive or (len(experiment.worlds) > 1 and combined)
    worlds = []
    values = (None,) if experiment.variable is None else experiment.variable.values(
        experiment.scan.max_runs if experiment.scan else _MAX_RUNS)
    for name, world in experiment.worlds:
        watched = tuple(dict.fromkeys((*world.watch_for, 'collision', 'capture', 'merger', 'escape')))
        world = replace(world, combined_path=combined, adaptive=shared_adaptive, force_verlet=force_verlet,
                        watch_for=watched, sample_stride=experiment.sample_stride)
        base = _catalog_setup(world.catalog, world.dimensions)
        base = replace(base, bodies=tuple(placements[key] for key in world.catalog) + world.custom)
        worlds.append((name, world, base, []))
    stopped = None
    for index, value in enumerate(values):
        for name, world, base, runs in worlds:
            try:
                years = world.scan.years if world.scan else world.years
                runs.append(_one_run(world, base, value, index, years, budget))
            except ValueError as exc:
                raise ValueError(f'World {name!r}: {exc}') from exc
        if experiment.scan and any(any(e['kind'] == experiment.scan.until for e in runs[-1]['events'])
                                   for _, _, _, runs in worlds):
            stopped = 'condition'
            break
    reports = [dict(name=name, physics=_physics_report(world, runs), runs=runs)
               for name, world, _, runs in worlds]
    first = reports[0]
    return dict(schema=WORLD_PLAYBACK_SCHEMA, encoding='json', source_name=None,
                units={'length': 'AU', 'mass': 'solar_mass', 'time': 'Julian_year', 'velocity': 'AU/Julian_year'},
                dimensions=experiment.dimensions, gravity_note=_gravity_note(experiment),
                physics=first['physics'], experiment=experiment.document(),
                requested_years=experiment.scan.years if experiment.scan else experiment.years,
                scan={'mode': 'open' if experiment.scan else ('sweep' if experiment.variable else 'fixed'),
                      'until': experiment.scan.until if experiment.scan else None,
                      'stopped_because': (stopped or 'max_runs') if experiment.scan else None},
                worlds=reports, runs=first['runs'])


def _gravity_note(experiment):
    correction = ' physics.relativistic_corrections adds pairwise 1PN and 2.5PN terms when it is on.'
    if experiment.dimensions == 3:
        return (
            'Newtonian inverse-square gravity.'
            + correction
            + f' Dimension 3 stores three components, inclined by {PRESET_INCLINATION:g} rad about the x axis. '
            'A two-component recording is not given a zero z component.'
        )
    return (
        'Newtonian inverse-square gravity.'
        + correction
        + ' Dimension 2 stores that motion in a plane.'
    )


def collect_watch_events(frames, watch, *, primary_id, trajectory_events=None):
    """Watch-for rows from one finished run, in time order.

    Engine collision and tide events keep their own times. Escape is the first
    sample on which a previously bound body becomes unbound from the primary.
    Capture selects one host per body. A non-primary host requires both
    Hill-sphere membership and negative specific energy, with the primary as
    the fallback for bodies bound to it. Each newly bound pair is recorded once.
    """
    wanted = set(watch)
    found = []
    if frames:
        for event in frames[-1].events:
            found.extend(_engine_watch(event, wanted))
        found.extend(_trajectory_watch(frames, wanted, primary_id) if trajectory_events is None else trajectory_events)
    found.sort(key=lambda item: (item['time'], item['kind'], tuple(item['bodies']), item['message']))
    unique = []
    seen = set()
    for item in found:
        key = (item['time'], item['kind'], tuple(item['bodies']), item['message'])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog='sidereel', description='Write a blank experiment, or build it into a .sidereel playback file.',
        allow_abbrev=False)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--new', nargs='?', const='experiment.json', default=None,
                       help='Write a blank experiment JSON (default: experiment.json)')
    group.add_argument('--build', type=Path, help='Validate an experiment JSON and write a .sidereel file beside it')
    args = parser.parse_args(arguments)
    try:
        if args.new is not None:
            destination = write_empty(args.new)
            print(destination)
            return 0
        source = args.build
        document = _read_document(source)
        if isinstance(document, dict) and document.get('schema') == 'sidereel-preset-sweep-v1':
            from .preset_sweeps import build_preset_playback
            playback = build_preset_playback(document)
        elif isinstance(document, dict) and document.get('schema') == 'sidereel-sandbox-v1':
            from .sandbox import build_sandbox
            playback = build_sandbox(document)
        else:
            playback = build_experiment(_decode(document))
        playback['source_name'] = source.name
        destination = playback_path(source)
        _atomic_text(destination, _json_chunks(playback))
        print(destination)
        return 0
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _decode(document):
    if type(document) is dict and 'worlds' in document and 'gravity_model' not in document:
        _object(document, ('schema', 'dimensions', 'worlds', 'experiment'), 'Experiment')
        worlds = document['worlds']
        if type(worlds) is not list or not worlds:
            raise ValueError('worlds must be a nonempty list.')
        decoded = []
        for index, world in enumerate(worlds):
            _object(world, ('name', 'bodies', 'physics'), f'World {index + 1}')
            name = world['name']
            if type(name) is not str or not name.strip():
                raise ValueError('Each world needs a nonempty name.')
            if any(name == previous for previous, _ in decoded):
                raise ValueError(f'Duplicate world name {name!r}.')
            try:
                member = _decode(dict(schema=document['schema'], dimensions=document['dimensions'],
                                      bodies=world['bodies'], physics=world['physics'], experiment=document['experiment']))
            except ValueError as exc:
                raise ValueError(f'World {name!r}: {exc}') from exc
            decoded.append((name, member))
        shared = {}
        for name, member in decoded:
            for body in member.custom:
                if body.id in shared and shared[body.id] != body:
                    raise ValueError(f"World {name!r}: custom body {body.id!r} must have an identical definition in every world.")
                shared[body.id] = body
        return replace(decoded[0][1], worlds=tuple(decoded))
    if type(document) is dict and 'gravity_model' in document:
        raise ValueError(
            'gravity_model is not an experiment field (see #77). '
            'Newtonian gravity is what Sidereel uses. Remove gravity_model. '
            'Turn on physics.relativistic_corrections for post-Newtonian precession and gravitational-wave inspiral.')
    _object(document, _DOCUMENT_KEYS, 'Experiment')
    if document['schema'] != EXPERIMENT_SCHEMA:
        raise ValueError(f'Unsupported experiment schema. Expected {EXPERIMENT_SCHEMA}.')
    dimensions = _dimensions(document['dimensions'])
    catalog, custom = _bodies(document['bodies'], dimensions)
    physics = dict(document['physics']) if type(document['physics']) is dict else document['physics']
    gas_disk = 'annular'
    if type(physics) is dict and type(physics.get('gas_dust_drag')) is dict:
        gas = physics['gas_dust_drag']
        _object(gas, ('enabled', 'disk'), 'physics.gas_dust_drag')
        gas_disk = gas['disk']
        if type(gas_disk) is not str or gas_disk not in ('annular', 'giant'):
            raise ValueError('physics.gas_dust_drag.disk must be annular or giant.')
        physics['gas_dust_drag'] = _optional_bool(gas['enabled'], 'physics.gas_dust_drag.enabled')
    collision, tides, drag, relativistic, mass_loss, outside, body_detail, lasting = _physics(physics)
    if outside is not None and dimensions != 3:
        raise ValueError(
            'Outside pulls are a three-dimensional galactic field for very wide orbits. Choose dimensions 3.')
    from .body_detail import require_experiment_selection
    require_experiment_selection(body_detail, lasting is True, dimensions, collision)
    variable, years, scan, watch, adaptive, output = _details(document['experiment'])
    if variable is not None and variable.body not in (*catalog, *(body.id for body in custom)):
        raise ValueError(f'independent_variable.body {variable.body!r} is not in bodies.')
    return Experiment(
        dimensions, catalog, collision, tides, drag, relativistic, mass_loss,
        variable, years, scan, watch, body_detail, lasting, adaptive, outside, custom=custom, gas_disk=gas_disk, **output)


def _dimensions(value):
    if value is None:
        raise ValueError('Choose dimensions 2 or 3.')
    if type(value) is not int or value not in (2, 3):
        raise ValueError('Dimensions must be 2 or 3.')
    return value


def _explicit_body_document(body):
    state = dict(id=body.id, r=list(body.r), v=list(body.v))
    spec = body.spec
    if spec.catalog_key is not None:
        if body.reference_id is not None:
            state['reference_id'] = body.reference_id
        return dict(state, catalog=spec.catalog_key)
    return dict(state, name=spec.name, kind=spec.kind, mass=spec.mass,
                radius=spec.radius, color=spec.color)


def _explicit_id(value, label):
    if type(value) is not str or not value.strip():
        raise ValueError(f'{label}.id must be a nonempty string.')
    if value in CATALOG:
        raise ValueError(f"{label}.id {value!r} clashes with a catalog name.")
    return value


def _explicit_vector(vector, dimensions, label):
    if type(vector) is not list or len(vector) != dimensions:
        raise ValueError(f'{label} must have {dimensions} components.')
    return tuple(_finite(x, f'{label}[{i}]') for i, x in enumerate(vector))


def _placed_catalog_body(value, dimensions, label):
    key = value.get('catalog')
    if type(key) is not str or key not in CATALOG:
        raise ValueError(f'{label}.catalog: unknown catalog body {key!r}.')
    spec = CATALOG[key]
    fields = ('id', 'catalog', 'r', 'v')
    reference = None
    if spec.kind == 'moon':
        fields += ('reference_id',)
    _object(value, fields, label)
    if spec.kind == 'moon':
        reference = value['reference_id']
        if type(reference) is not str or not reference.strip():
            raise ValueError(f'{label}.reference_id must name an existing planet.')
    body_id = _explicit_id(value['id'], label)
    if spec.mass is None:
        raise ValueError(f'{label}.catalog: {key!r} has no catalog mass.')
    return InitialBody(body_id, spec,
                       _explicit_vector(value['r'], dimensions, f'{label}.r'),
                       _explicit_vector(value['v'], dimensions, f'{label}.v'),
                       reference_id=reference)


def _custom_body(value, dimensions, label):
    required = ('id', 'name', 'mass', 'radius', 'r', 'v')
    if type(value) is not dict:
        raise ValueError(f'{label}: expected a custom body object.')
    missing = set(required) - value.keys()
    unknown = value.keys() - {*required, 'kind', 'color'}
    if missing:
        raise ValueError(f'{label}: missing fields {", ".join(sorted(missing))}.')
    if unknown:
        raise ValueError(f'{label}: unknown fields {", ".join(sorted(unknown))}.')
    filled = dict(kind='planet', color=None)
    filled.update(value)
    _explicit_id(filled['id'], label)
    if type(filled['name']) is not str or not filled['name'].strip():
        raise ValueError(f'{label}.name must be a nonempty string.')
    kind = filled['kind']
    if kind not in ('star', 'planet', 'moon', 'asteroid', 'particle'):
        raise ValueError(f'{label}.kind must be star, planet, moon, asteroid, or particle.')
    if kind == 'particle':
        filled['mass'] = _finite(filled['mass'], f'{label}.mass')
        if filled['mass'] != 0:
            raise ValueError(f'{label}.mass must be zero for a test particle.')
    else:
        filled['mass'] = _positive(filled['mass'], f'{label}.mass')
    if kind != 'particle' or filled['radius'] is not None:
        filled['radius'] = _positive(filled['radius'], f'{label}.radius')
    for key in ('r', 'v'):
        filled[key] = _explicit_vector(filled[key], dimensions, f'{label}.{key}')
    from matplotlib.colors import is_color_like
    if filled['color'] is not None and (type(filled['color']) is not str or not is_color_like(filled['color'])):
        raise ValueError(f'{label}.color must be a matplotlib color string or null.')
    spec = BodySpec(filled['name'], filled['kind'], filled['mass'], filled['radius'], color=filled['color'])
    return InitialBody(filled['id'], spec, filled['r'], filled['v'])


def _bodies(value, dimensions):
    if type(value) is list:
        entries = value
    else:
        _object(value, _BODY_KEYS, 'Bodies')
        if value['new'] is not None and type(value['new']) is not list:
            raise ValueError('bodies.new must be a list of custom body objects or null.')
        if type(value['catalog']) is not list:
            raise ValueError('bodies.catalog must be a list of catalog names.')
        entries = value['catalog'] + (value['new'] or [])
    custom = tuple(
        (_placed_catalog_body if 'catalog' in item else _custom_body)(
            item, dimensions, f'bodies explicit[{i}]')
        for i, item in enumerate(entries) if type(item) is dict
    )
    ids = [body.id for body in custom]
    if len(ids) != len(set(ids)):
        raise ValueError(f'Duplicate custom body id {next(key for key in ids if ids.count(key) > 1)!r}.')
    catalog = [item for item in entries if type(item) is not dict]
    names = []
    for item in catalog:
        if type(item) is not str or not item.strip():
            raise ValueError(
                'Each bodies entry must be a catalog name or a custom body object.')
        names.append(item)
    if len(names) != len(set(names)):
        duplicate = next(name for name in names if names.count(name) > 1)
        raise ValueError(f'Duplicate catalog body {duplicate}.')
    for name in names:
        if name not in CATALOG:
            raise ValueError(f'Unknown catalog body {name!r}. Use a catalog key such as sun, earth, or jupiter.')
    stars = [name for name in names if CATALOG[name].kind == 'star']
    if len(stars) != 1:
        if len(stars) > 1:
            raise ValueError(
                f'Choose one catalog star. {stars[1]} needs explicit placement with a distinct id.')
        raise ValueError('Choose one star from the catalog.')
    star = CATALOG[stars[0]]
    if star.mass is None or star.radius is None:
        raise ValueError('The catalog primary needs a known mass and radius.')
    planets = [name for name in names if name != stars[0]]
    if planets and stars[0] not in STARS:
        raise ValueError(f'{stars[0]} has no automatic circular placements. '
                         'Place its companions explicitly with position and velocity.')
    if not planets and not custom:
        raise ValueError('Choose at least one planet from the catalog.')
    for name in planets:
        if name not in PLANETS:
            raise ValueError(
                f'{name} is in the catalog and has no circular orbit in the existing placement. '
                'Place it explicitly with a catalog reference and a distinct id.')
    return tuple(names), custom


def _physics(value):
    if type(value) is not dict:
        raise ValueError('Physics: expected an object.')
    # Older files omit the later modules. A missing key is off. --new still writes every key.
    filled = dict(value)
    for key in ('relativistic_corrections', 'stellar_mass_loss', 'outside_pulls', 'body_detail', 'lasting_tides'):
        filled.setdefault(key, None)
    _object(filled, _PHYSICS_KEYS, 'Physics')
    value = filled
    collision = value['collision']
    if collision is not None:
        if type(collision) is not str or collision not in COLLISION_MODES:
            choices = ', '.join(COLLISION_MODES)
            raise ValueError(f'Collision mode must be one of: {choices}.')
        if collision == 'ignore':
            raise ValueError(
                "Collision mode 'ignore' is not implemented yet. The engine halts on an unresolved close encounter "
                'or applies perfect merge or speed-angle; it does not let bodies pass through.')
    tides = _optional_bool(value['tides'], 'physics.tides')
    drag = _optional_bool(value['gas_dust_drag'], 'physics.gas_dust_drag')
    relativistic = _optional_bool(value['relativistic_corrections'], 'physics.relativistic_corrections')
    mass_loss = _optional_bool(value['stellar_mass_loss'], 'physics.stellar_mass_loss')
    outside = parse_outside_pulls(value['outside_pulls'])
    body_detail = _body_detail(value['body_detail'])
    lasting = _optional_bool(value['lasting_tides'], 'physics.lasting_tides')
    return collision, tides, drag, relativistic, mass_loss, outside, body_detail, lasting


def _body_detail(value):
    if value is None:
        return None
    if type(value) is str and value in ('point_mass', 'fixed_oblateness', 'spin'):
        return value
    raise ValueError("physics.body_detail must be null, 'point_mass', 'fixed_oblateness', or 'spin'.")


def _details(value):
    keys = _EXPERIMENT_KEYS
    if type(value) is dict:
        keys += tuple(key for key in ('adaptive', *_OUTPUT_DEFAULTS) if key in value)
    _object(value, keys, 'Experiment')
    adaptive = value.get('adaptive', False)
    if type(adaptive) is not bool:
        raise ValueError('experiment.adaptive must be true or false.')
    output = {key: value.get(key, default) for key, default in _OUTPUT_DEFAULTS.items()}
    for key, setting in output.items():
        if type(setting) is not int or setting < 1:
            raise ValueError(f'experiment.{key} must be a positive integer.')
    watch = _watch(value['watch_for'])
    duration = value['fixed_duration']
    scan = value['open_scan']
    if duration is None and scan is None:
        raise ValueError('Choose a fixed duration or an open scan.')
    if duration is not None and scan is not None:
        raise ValueError('Choose a fixed duration or an open scan, not both.')
    variable = value['independent_variable']
    if scan is not None:
        parsed_scan = _open(scan, watch)
        if variable is None:
            raise ValueError('An open scan needs an independent variable.')
        return _variable(variable, _SCAN_VARIABLE_KEYS, parsed_scan.increment), None, parsed_scan, watch, adaptive, output
    years = _duration(duration)
    if variable is None:
        return None, years, None, watch, adaptive, output
    return _variable(variable, _SWEEP_KEYS, None), years, None, watch, adaptive, output


def _watch(value):
    if type(value) is not list or any(type(item) is not str for item in value):
        raise ValueError('watch_for must be a list of outcome names.')
    if len(value) != len(set(value)):
        raise ValueError('watch_for names an outcome more than once.')
    unknown = [item for item in value if item not in WATCH_KINDS]
    if unknown:
        choices = ', '.join(WATCH_KINDS)
        raise ValueError(f'Unknown watch_for outcome {unknown[0]!r}. Choose from: {choices}.')
    return tuple(value)


def _duration(value):
    _object(value, _DURATION_KEYS, 'Fixed duration')
    return _positive(value['years'], 'fixed_duration.years')


def _open(value, watch):
    _object(value, _SCAN_KEYS, 'Open scan')
    increment = _finite(value['increment'], 'open_scan.increment')
    if increment == 0:
        raise ValueError('open_scan.increment must be a nonzero finite number.')
    until = value['until']
    if type(until) is not str or until not in WATCH_KINDS:
        raise ValueError(f'open_scan.until must name a watched outcome. Choose from: {", ".join(WATCH_KINDS)}.')
    if until not in watch:
        raise ValueError('open_scan.until must be listed in watch_for.')
    years = _positive(value['years'], 'open_scan.years')
    limit = value['max_runs']
    if type(limit) is not int or isinstance(limit, bool) or not 1 <= limit <= _MAX_RUNS:
        raise ValueError(f'open_scan.max_runs must be an integer from 1 to {_MAX_RUNS}.')
    return _Scan(increment, until, years, limit)


def _variable(value, keys, increment):
    _object(value, keys, 'Independent variable')
    parameter = value['parameter']
    body = value['body']
    if type(parameter) is not str or parameter not in PARAMETERS:
        raise ValueError(f'Independent variable must be one of: {", ".join(PARAMETERS)}.')
    if type(body) is not str or not body.strip():
        raise ValueError('independent_variable.body must be a catalog name from bodies.catalog.')
    start = _finite(value['start'], 'independent_variable.start')
    stop = step = None
    if 'stop' in keys:
        stop = _finite(value['stop'], 'independent_variable.stop')
        step = _finite(value['step'], 'independent_variable.step')
        _sweep_values(start, stop, step)
    else:
        step = increment
    return _Variable(parameter, body, start, stop, step)


def _uses_combined_path(experiment):
    """Use formation when selected for the file or required by this world."""
    if experiment.combined_path or experiment.drag_on:
        return True
    if experiment.lasting_tides is True or (experiment.body_detail not in (None, 'point_mass') and experiment.dimensions == 3):
        return True
    if not experiment.tides_on:
        return False
    return experiment.dimensions == 3 or experiment.collision in ('perfect_merge', 'speed_angle')


def _engine_mode(experiment):
    """Collision mode the integrator actually stores for this experiment."""
    if _uses_combined_path(experiment):
        if experiment.collision in _FORMATION_COLLISION:
            return experiment.collision
        # A blank collision module does not merge and does not let bodies pass through.
        return 'stop_on_contact'
    return experiment.collision or 'none'


def _is_catalog_primary(body):
    # Explicit companions have distinct instance IDs that cannot be catalog keys.
    return body.id in CATALOG and body.spec.kind == 'star'


def _initial_setup(experiment):
    base = _catalog_setup(experiment.catalog, experiment.dimensions)
    if not experiment.custom:
        return base
    star = next(body for body in base.bodies if _is_catalog_primary(body))
    # Custom states are in the catalog star frame, already in the chosen axes.
    bodies = tuple(replace(body, r=tuple(np.asarray(body.r)-star.r),
                           v=tuple(np.asarray(body.v)-star.v)) for body in base.bodies)
    return replace(base, bodies=bodies + experiment.custom)


def _catalog_setup(names, dimensions):
    star = next(name for name in names if CATALOG[name].kind == 'star')
    planets = tuple(name for name in names if name != star)
    if not planets:
        body = InitialBody(star, CATALOG[star], (0.,)*dimensions, (0.,)*dimensions)
        return InitialSetup(body.spec.name, (body,), 0.01, provenance={'origin': EXPERIMENT_SCHEMA})
    system = make_system(star, planets)
    bodies = []
    for key, position, velocity in zip((star, *planets), system.r, system.v):
        r = tuple(float(component) for component in position)
        v = tuple(float(component) for component in velocity)
        bodies.append(InitialBody(key, CATALOG[key], r, v))
    name = ' / '.join(body.spec.name for body in bodies)
    setup = InitialSetup(name, tuple(bodies), float(system.dt), provenance={'origin': EXPERIMENT_SCHEMA})
    if dimensions == 2:
        return setup
    inclined = with_preset_inclination(setup)
    return replace(inclined, provenance={
        **dict(inclined.provenance),
        'dimensions': 3,
        'inclination_rad': float(PRESET_INCLINATION),
        'adaptive': False,
    })


def _setup_for_value(experiment, base, value):
    setup = base
    if experiment.variable is not None:
        setup = _apply_variable(setup, experiment.variable.parameter, experiment.variable.body, value)
    from .body_detail import resolved_level
    from .model import BodyDetailPolicy, LastingTidePolicy
    mode = _engine_mode(experiment)
    tides = TidalPolicy(enabled=True) if experiment.tides_on else TidalPolicy()
    drag = DragPolicy(enabled=True, disk=experiment.gas_disk) if experiment.drag_on else DragPolicy()
    detail = BodyDetailPolicy(resolved_level(experiment.body_detail))
    lasting = LastingTidePolicy(enabled=experiment.lasting_tides is True)
    relativistic = RelativisticPolicy(enabled=True) if experiment.relativistic_on else RelativisticPolicy()
    mass_loss = StellarMassLossPolicy(enabled=True) if experiment.mass_loss_on else StellarMassLossPolicy()
    probed = build_system(replace(setup, dt=1e-12, collision_mode='none', tides=TidalPolicy()))
    limit = probed.system.resolution_limit()
    # Keep the catalog step when it still resolves the initial state. Shrink it
    # only after a variation makes that step too coarse for the Yoshida check.
    if math.isfinite(limit) and setup.dt > limit:
        dt = float(limit) * 0.5
    else:
        dt = setup.dt
    masses = {body.id: body.spec.mass for body in setup.bodies}
    for body in setup.bodies:
        if body.spec.kind == 'moon' and body.reference_id is not None:
            dt = min(dt, recommended_moon_step(body.r, masses[body.reference_id], body.spec.mass))
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('The varied initial state has no usable fixed step.')
    prepared = replace(
        setup, dt=dt, collision_mode=mode, tides=tides, drag=drag,
        relativistic=relativistic, stellar_mass_loss=mass_loss, adaptive=experiment.adaptive, body_detail=detail, lasting_tides=lasting)
    build_system(prepared)
    return prepared


def _apply_variable(setup, parameter, body_id, value):
    if body_id not in {body.id for body in setup.bodies}:
        raise ValueError(f'independent_variable.body {body_id!r} is not in bodies.')
    star = next(body for body in setup.bodies if _is_catalog_primary(body))
    original = next(body for body in setup.bodies if body.id == body_id)
    if original.reference_id is not None and parameter != 'mass':
        raise ValueError('Distance and speed sweeps require a star-relative body. '
                         'Use a mass sweep or compare separate planet-relative moon setups.')
    if parameter == 'distance':
        if body_id == star.id:
            raise ValueError('distance varies a planet. The star stays where the catalog placement put it.')
        if not math.isfinite(value) or value <= 0:
            raise ValueError('distance must be a finite orbital radius in AU, greater than 0.')
        surface = star.spec.radius
        if value <= surface:
            raise ValueError('distance must sit outside the stellar surface.')
        offset = np.asarray(original.r, dtype=float) - np.asarray(star.r, dtype=float)
        norm = float(np.linalg.norm(offset))
        if norm == 0:
            raise ValueError(f'{body_id} has no direction from the star to move along.')
        updated = replace(original, r=tuple(float(component) for component in (np.asarray(star.r) + offset / norm * value)))
    elif parameter == 'mass':
        if original.spec.kind == 'particle':
            raise ValueError('A mass sweep cannot target a test particle. Its mass must be zero.')
        if not math.isfinite(value) or value <= 0:
            raise ValueError('mass must be a finite solar mass greater than 0.')
        updated = replace(original, spec=_with_mass(original.spec, value))
    else:
        if body_id == star.id:
            raise ValueError('speed varies a planet relative to the star.')
        relative = np.asarray(original.v, dtype=float) - np.asarray(star.v, dtype=float)
        updated = replace(original, v=tuple(float(component) for component in (np.asarray(star.v) + value * relative)))
    bodies = tuple(updated if body.id == body_id else body for body in setup.bodies)
    label = f'{setup.name} / {original.spec.name} {parameter} {value:.8g}'
    return replace(setup, name=label, bodies=bodies)


def _with_mass(spec, mass):
    sources = dict(spec.sources)
    sources['mass'] = PropertySource(
        'user://experiment', 'sidereel --build', '', float(mass), 'solar masses', 'identity',
        status='user-authored override')
    return replace(spec, mass=float(mass), sources=sources, provenance='User-edited ' + (spec.catalog_key or spec.name))


def _integrate(setup, request, outside, run_index, *, force_verlet=False, observe_frame=None, reel_schedule=None):
    calculation = Calculation(setup, request, force_verlet=force_verlet, observe_frame=observe_frame,
                              reel_schedule=reel_schedule)
    flybys = ()
    if outside is not None:
        flybys = attach(calculation.prepared.system, outside, run_index, request.duration_years)
    while not calculation.done:
        calculation.advance(250)
    if calculation.budget_exhausted:
        raise ValueError(calculation.reason)
    return calculation.result, flybys


def _integrate_formation(setup, request, outside, run_index, *, observe_frame=None, reel_schedule=None):
    from .formation import FormationExperiment
    experiment = FormationExperiment(
        setup, ejection_radius=_EJECTION_AU, sample_stride=request.sample_stride, adaptive=setup.adaptive,
        max_recording_bytes=request.max_bytes, observe_frame=observe_frame, retain_accepted_steps=False,
        reel_schedule=reel_schedule)
    flybys = ()
    if outside is not None:
        flybys = attach(experiment.prepared.system, outside, run_index, request.duration_years)
    experiment.integrate(request.duration_years, finish=True)
    return experiment, flybys


def _one_run(experiment, base, value, index, years, budget, *, outside_index=None):
    try:
        request = budget.request(years, experiment.sample_stride)
        record = _record_run(experiment, base, value, index, request, outside_index=outside_index)
        budget.retain(record)
    except ValueError as exc:
        if value is None:
            raise
        raise ValueError(f'{experiment.variable.parameter}={value}: {exc}') from exc
    return record


def _record_run(experiment, base, value, index, request, *, outside_index=None):
    combined = _uses_combined_path(experiment)
    setup = _setup_for_value(experiment, base, value)
    primary = next(body.id for body in setup.bodies if _is_catalog_primary(body))
    watch = _TrajectoryWatch(set(experiment.watch_for), primary)
    outside_index = index if outside_index is None else outside_index
    if combined:
        record, flybys = _formation_record(experiment, setup, request, outside_index, watch)
    else:
        record, flybys = _calculation_record(experiment, setup, request, outside_index, watch)
    if experiment.outside is not None:
        record['outside_pulls'] = run_document(experiment.outside, outside_index, flybys)
        if 'flyby' in experiment.watch_for and experiment.outside.seed is not None:
            time_start, time_end = record['time_start'], record['time_end']
            record['events'].extend(
                flyby.watch_event() for flyby in flybys if time_start <= flyby.time_years <= time_end)
            record['events'].sort(key=lambda item: (item['time'], item['kind'], tuple(item['bodies']), item['message']))
    if experiment.reel_schedule is not None:
        record['events'].extend(experiment.reel_schedule.events)
        record['events'].sort(key=lambda event: (event['time'], event['kind'], tuple(event['bodies'])))
    variable = None
    if experiment.variable is not None:
        variable = {
            'parameter': experiment.variable.parameter,
            'body': experiment.variable.body,
            'value': value,
            'unit': PARAMETER_UNITS[experiment.variable.parameter],
        }
    record['solver'] = {
        # Retain the historical path label for the calculation recorder.
        'path': 'formation' if combined else 'yoshida',
        'integrator': integrator_for(setup, force_verlet=experiment.force_verlet),
        'adaptive': setup.adaptive,
        'collision_mode': setup.collision_mode,
    }
    record['index'] = index
    record['variable'] = variable
    return record


def _calculation_record(experiment, setup, request, index, watch):
    result, flybys = _integrate(
        setup, request, experiment.outside, index, force_verlet=experiment.force_verlet, observe_frame=watch.observer,
        reel_schedule=experiment.reel_schedule)
    record = {
        'status': result.status,
        'reason': result.reason,
        'requested_years': result.requested_end_time,
        'duration_years': float(result.actual_end_time - result.frames[0].time),
        'time_start': float(result.frames[0].time),
        'time_end': float(result.actual_end_time),
        'completed_steps': result.completed_steps,
        'sample_stride': result.sample_stride,
        'setup_digest': result.setup_digest,
        'solver_build': result.solver_build,
        'provenance': result.provenance,
        'dissipated_kinetic': 0.0,
        'bodies': _body_definitions(result.frames),
        'samples': [_sample(frame) for frame in result.frames],
        'events': collect_watch_events(
            result.frames, experiment.watch_for, primary_id=watch.primary_id, trajectory_events=watch.finish()),
    }
    collision_events = [asdict(event) for event in result.frames[-1].events if isinstance(event, CollisionEvent)]
    if collision_events:
        record['collision_events'] = collision_events
    return record, flybys


def _formation_record(experiment, setup, request, index, watch):
    from .observatory import formation_metadata
    result, flybys = _integrate_formation(
        setup, request, experiment.outside, index, observe_frame=watch.observer, reel_schedule=experiment.reel_schedule)
    samples = result.samples
    wanted = set(experiment.watch_for)
    events = _formation_watch(result.events, wanted)
    events.extend(watch.finish())
    events.sort(key=lambda event: (event['time'], event['kind'], event['bodies']))
    time_start, time_end = float(samples[0].time), result.time
    return {
        'status': result.status,
        'reason': result.reason,
        'requested_years': float(request.duration_years),
        'duration_years': time_end - time_start,
        'time_start': time_start,
        'time_end': time_end,
        'completed_steps': result.completed_steps,
        'sample_stride': result.sample_stride,
        'setup_digest': result.provenance['setup_digest'],
        'solver_build': result.provenance['solver_build'],
        **formation_metadata(result),
        'dissipated_kinetic': float(result.dissipated_kinetic),
        'bodies': _formation_bodies(samples, {body.id: body.spec for body in setup.bodies}),
        'samples': [_formation_sample(sample, result.dt_max) for sample in samples],
        'events': events,
    }, flybys


def _sweep(experiment, base, budget):
    values = experiment.variable.values(_MAX_RUNS)
    return [_one_run(experiment, base, value, index, experiment.years, budget) for index, value in enumerate(values)]


def _open_scan(experiment, base, budget):
    runs = []
    stopped = 'max_runs'
    for index in range(experiment.scan.max_runs):
        value = experiment.variable.start + experiment.scan.increment * index
        run = _one_run(experiment, base, value, index, experiment.scan.years, budget)
        runs.append(run)
        if any(event['kind'] == experiment.scan.until for event in run['events']):
            stopped = 'condition'
            break
    return runs, stopped


def _step_text(experiment):
    if experiment.adaptive:
        return (
            f'adaptive step (floor {ADAPTIVE_DT_MIN:g} yr, growth at most {ADAPTIVE_GROWTH:g})'
        )
    return 'fixed step'


def _physics_report(experiment, runs):
    mode = experiment.collision
    engine = _engine_mode(experiment)
    combined = _uses_combined_path(experiment)
    step = _step_text(experiment)
    if combined:
        disk = runs[0].get('gas_disk')
        drag = f"{disk['model']} ({disk['inner_au']:g}–{disk['outer_au']:g} AU)" if disk else 'off'
        tides = 'close-pass-energy-dissipation-v1' if experiment.tides_on else 'off'
        note = (
            f'Combined formation path: collision {engine}, gas drag {drag}, tides {tides}, '
            f'{experiment.dimensions}D, {step}.')
        if disk:
            masses = [run['gas_disk']['star_mass'] for run in runs]
            low, high = min(masses), max(masses)
            mass = f'{low:.8g} solar masses' if low == high else f'{low:.8g}–{high:.8g} solar masses across the sweep'
            note += f' Each disk uses a fixed point-mass potential set to its initial primary ({mass}).'
        if mode is None:
            note += ' No collision module was selected, so contact ends the run and does not merge.'
    elif mode == 'stop_on_contact':
        note = 'stop_on_contact uses the swept contact solver and ends the run at the first surface contact.'
    elif mode in ('perfect_merge', 'speed_angle'):
        note = f'{mode} uses the existing contact solver. Contact does not end the run by itself.'
    elif experiment.force_verlet:
        note = ('The run uses the shared positive-time velocity-Verlet integrator with contact handling disabled. '
                'An unresolved close encounter halts the run.')
    else:
        note = (
            'No collision module was selected. The run uses the existing Yoshida integrator '
            'and halts if a close encounter is unresolved.')
    if experiment.adaptive and not combined:
        note += f' The close-pass schedule is an {step}.'
    elif not experiment.adaptive and not combined:
        note += ' The run uses a fixed step.'
    if experiment.tides_on and not combined:
        if engine == 'stop_on_contact':
            path = 'swept contact path'
        elif experiment.force_verlet:
            path = 'positive-time velocity-Verlet path'
        else:
            path = 'Yoshida path' if experiment.adaptive else 'fixed-step planar path'
        note += f' Tides use close-pass-energy-dissipation-v1 on the {path}.'
    if experiment.relativistic_on:
        note += (
            ' Relativistic corrections are on: pairwise 1PN and 2.5PN terms are added to Newtonian gravity '
            'with an implicit velocity kick at each Verlet endpoint. '
            'Perihelion precession and gravitational-wave inspiral are claimed only while this module is on.')
    else:
        note += ' Relativistic corrections are off, so this run does not claim precession or inspiral.'
    if experiment.mass_loss_on:
        note += (
            ' Stellar mass loss is on: each star loses mass at a constant fractional rate of '
            f'{MASS_LOSS_RATE_PER_YEAR:.0e} per year. The isotropic wind leaves the system and the star '
            'velocity is unchanged. An orbit widens because of mass loss only while this module is on.')
    else:
        note += ' Stellar mass loss is off, so stellar masses, including a merger remnant, stay constant.'
    if experiment.outside is not None:
        note += ' Outside pulls are on along the 3D path.'
    from .body_detail import resolved_level
    level = resolved_level(experiment.body_detail)
    lasting_on = experiment.lasting_tides is True
    note += f' Body detail is {level}.'
    if lasting_on:
        note += ' Lasting tides are on (constant-time-lag-v1).'
    if experiment.tides_on and lasting_on:
        note += ' Close-pass tides and lasting tides are both on. Their energy losses add.'
    solver = runs[0]['solver']
    return {
        'collision': mode,
        'engine_collision_mode': engine,
        'tides': experiment.tides_on,
        'gas_dust_drag': experiment.drag_on if combined else False,
        'body_detail': level,
        'lasting_tides': lasting_on,
        'adaptive': experiment.adaptive,
        'relativistic_corrections': experiment.relativistic_on,
        'stellar_mass_loss': experiment.mass_loss_on,
        'outside_pulls': playback_report(experiment.outside, runs),
        'path': solver['path'],
        'integrator': solver['integrator'],
        'note': note,
    }


def _body_definitions(frames):
    definitions = []
    seen = set()
    for frame in frames:
        for body_id, spec in zip(frame.body_ids, frame.body_specs):
            if body_id in seen:
                continue
            seen.add(body_id)
            definitions.append({
                'id': body_id,
                'name': spec.name,
                'kind': spec.kind,
                'catalog_key': spec.catalog_key,
                'color': spec.color,
                'radius': None if spec.radius is None else float(spec.radius),
                'mass': None if spec.mass is None else float(spec.mass),
            })
    return definitions


def _formation_sample(sample, dt_max):
    return {
        'time': float(sample.time),
        'dt': float(dt_max if sample.dt is None else sample.dt),
        'phase': sample.phase,
        'contributions': {body.id: [{'parcel_id': item.parcel_id, 'mass': float(item.mass)}
                                    for item in body.contributions] for body in sample.bodies},
        'ids': [body.id for body in sample.bodies],
        'mass': [float(body.mass) for body in sample.bodies],
        'r': [list(body.r) for body in sample.bodies],
        'v': [list(body.v) for body in sample.bodies],
    }


def _formation_bodies(samples, initial_specs=None):
    definitions = []
    seen = set()
    for sample in samples:
        for body in sample.bodies:
            if body.id in seen:
                continue
            seen.add(body.id)
            initial_spec = (CATALOG if initial_specs is None else initial_specs).get(body.id)
            definitions.append({
                'id': body.id,
                'name': body.name,
                'kind': body.kind,
                'catalog_key': getattr(initial_spec, 'catalog_key', None),
                'color': body.color if body.color is not None else getattr(initial_spec, 'color', None),
                'radius': None if body.radius is None else float(body.radius),
                'mass': None if body.mass is None else float(body.mass),
            })
    return definitions


_FORMATION_KINDS = {
    'merge': ('merger', 'collision'),
    'fragment': ('fragment', 'collision'),
    'graze': ('graze', 'collision'),
    'unmodeled': ('collision',),
    'stop': ('collision',),
    'tide': ('tide',),
    'close_encounter': ('close_encounter',),
}


def _formation_watch(events, wanted):
    recorded = []
    for event in events:
        for kind in _FORMATION_KINDS.get(event.kind, ()):
            if kind not in wanted:
                continue
            recorded.append({
                'time': float(event.time),
                'kind': kind,
                'bodies': list(event.parent_ids),
                'message': event.message,
            })
    return recorded


def _sample(frame):
    return {
        'time': float(frame.time),
        'dt': float(frame.dt),
        'phase': frame.event_phase,
        'ids': list(frame.body_ids),
        'mass': [float(mass) for mass in frame.masses],
        'r': [[float(component) for component in row] for row in frame.r],
        'v': [[float(component) for component in row] for row in frame.v],
    }


def _engine_watch(event, wanted):
    if isinstance(event, CollisionEvent):
        kinds = _CONTACT_KINDS.get(event.kind, ())
        bodies = [body_id for body_id in event.parent_ids if isinstance(body_id, str)]
        if len(set(bodies)) < 2:
            return []
        message = event.message
        when = float(event.time)
    elif isinstance(event, TideEvent):
        kinds = ('tide',)
        bodies = [body_id for body_id in event.body_ids if isinstance(body_id, str)]
        message = event.message
        when = float(event.time)
    else:
        return []
    return [{'time': when, 'kind': kind, 'bodies': bodies, 'message': message} for kind in kinds if kind in wanted]


def _trajectory_watch(frames, wanted, primary_id):
    """Record escape transitions and changes in sampled capture hosts."""
    watch = _TrajectoryWatch(wanted, primary_id)
    observer = watch.observer
    if observer is not None:
        for frame in frames:
            observer(frame)
    return watch.finish()


class _TrajectoryWatch:
    """Track binding transitions over accepted states with one pending frame."""

    def __init__(self, wanted, primary_id):
        self.primary_id = primary_id
        self._watch_escape = 'escape' in wanted
        self._watch_capture = 'capture' in wanted
        self._pending_capture_frame = None
        self._escaped = set()
        self._previous_bound = {}
        self._seen_bodies = set()
        self._bound_pairs = set()
        self._events = []

    @property
    def observer(self):
        if self._watch_escape or self._watch_capture:
            return self.observe
        return None

    def observe(self, frame):
        if self._watch_capture:
            pending = self._pending_capture_frame
            if pending is not None and pending.time != frame.time:
                self._observe_capture(pending)
            # Use the final phase at a shared timestamp to assign one host.
            self._pending_capture_frame = frame
        if self._watch_escape:
            self._observe_escape(frame)

    def finish(self):
        if self._pending_capture_frame is not None:
            self._observe_capture(self._pending_capture_frame)
            self._pending_capture_frame = None
        return self._events

    def _observe_escape(self, frame):
        if self.primary_id not in frame.body_ids:
            return
        primary = frame.body_ids.index(self.primary_id)
        if not 0 < frame.masses[primary]:
            return
        for index, body_id in enumerate(frame.body_ids):
            if index == primary or frame.masses[index] < 0 or body_id in self._escaped:
                continue
            energy = _specific_energy(frame, primary, index)
            if energy is None:
                continue
            # An incoming unbound visitor has no prior bound state.
            was_bound = self._previous_bound.get(body_id, False)
            self._previous_bound[body_id] = energy < 0
            if was_bound and energy >= 0:
                self._escaped.add(body_id)
                names = system_names(frame)
                self._events.append({
                    'time': float(frame.time),
                    'kind': 'escape',
                    'bodies': [body_id],
                    'message': f'{names[body_id]} is unbound from {names[self.primary_id]}.',
                })

    def _observe_capture(self, frame):
        if self.primary_id not in frame.body_ids:
            return
        primary = frame.body_ids.index(self.primary_id)
        for captured_id, host_id in _capture_hosts(frame, primary):
            pair = frozenset((captured_id, host_id))
            if pair in self._bound_pairs:
                continue
            self._bound_pairs.add(pair)
            if captured_id not in self._seen_bodies:
                continue
            names = system_names(frame)
            self._events.append({
                'time': float(frame.time),
                'kind': 'capture',
                'bodies': [captured_id, host_id],
                'message': f'{names[captured_id]} captured by {names[host_id]}',
            })
        self._seen_bodies.update(frame.body_ids)


def _capture_hosts(frame, primary):
    """Yield the light-to-heavy binding with the lowest energy inside a Hill sphere."""
    primary_mass = frame.masses[primary]
    if not 0 < primary_mass:
        return
    ranked = sorted(
        (index for index, mass in enumerate(frame.masses) if mass >= 0),
        key=lambda index: (frame.masses[index], frame.body_ids[index]),
    )
    host_ranks = {host: rank for rank, host in enumerate(ranked) if frame.masses[host] > 0}
    # Use the host's instantaneous distance from the primary for its Hill radius.
    hill_radii = {
        host: np.linalg.norm(frame.r[host] - frame.r[primary])
        * (frame.masses[host] / (3 * primary_mass)) ** (1 / 3)
        for host in host_ranks if host != primary
    }
    for rank, body in enumerate(ranked):
        candidates = []
        for host, hill_radius in hill_radii.items():
            if host_ranks[host] <= rank:
                continue
            energy = _specific_energy(frame, host, body, max_distance=hill_radius)
            if energy is not None and energy < 0:
                candidates.append((energy, frame.body_ids[host]))
        if candidates:
            yield frame.body_ids[body], min(candidates)[1]
        elif host_ranks[primary] > rank:
            energy = _specific_energy(frame, primary, body)
            if energy is not None and energy < 0:
                yield frame.body_ids[body], frame.body_ids[primary]


def _specific_energy(frame, primary, secondary, *, max_distance=math.inf):
    separation = frame.r[secondary] - frame.r[primary]
    distance = float(np.linalg.norm(separation))
    if not 0 < distance < max_distance:
        return None
    velocity = frame.v[secondary] - frame.v[primary]
    mu = G * (float(frame.masses[primary]) + float(frame.masses[secondary]))
    energy = float(0.5 * np.dot(velocity, velocity) - mu / distance)
    if not math.isfinite(energy):
        return None
    return energy


def _sweep_values(start, stop, step):
    if step == 0 or not math.isfinite(step):
        raise ValueError('independent_variable.step must be a nonzero finite number.')
    if start == stop:
        return (start,)
    span = stop - start
    if (span > 0) != (step > 0):
        raise ValueError('independent_variable.step must move from start toward stop.')
    count = span / step
    nearest = round(count)
    if abs(count - nearest) > 1e-8 * max(1.0, abs(count)):
        raise ValueError('independent_variable.step must land on stop.')
    runs = nearest + 1
    if runs > _MAX_RUNS:
        raise ValueError(f'This sweep is more than {_MAX_RUNS} runs. Use a wider step.')
    return tuple([start + step * index for index in range(nearest)] + [stop])


def _optional_bool(value, label):
    if value is None or type(value) is bool:
        return value
    raise ValueError(f'{label} must be true, false, or null.')


def _positive(value, label):
    number = _finite(value, label)
    if number <= 0:
        raise ValueError(f'{label} must be a finite number greater than 0.')
    return number


def _finite(value, label):
    if isinstance(value, bool) or type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number.')
    return float(value)


def _object(value, keys, label):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f'{label}: expected exactly fields {", ".join(keys)}.')
    return value


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON field: {key}.')
        result[key] = value
    return result


def _check_finite_json(value, path='Experiment'):
    if type(value) is float and not math.isfinite(value):
        raise ValueError(f'{path} must be a finite number.')
    if type(value) is dict:
        for key, item in value.items():
            _check_finite_json(item, f'{path}.{key}')
    elif type(value) is list:
        for index, item in enumerate(value):
            _check_finite_json(item, f'{path}[{index}]')


def _dumps(document):
    return json.dumps(document, indent=2, allow_nan=False, ensure_ascii=True) + '\n'


def _json_chunks(document):
    yield from json.JSONEncoder(indent=2, allow_nan=False, ensure_ascii=True).iterencode(document)
    yield '\n'


def _atomic_text(path, text, *, before_replace=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, prefix='.' + path.name + '.',
                                         suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            if isinstance(text, str):
                handle.write(text)
            else:
                handle.writelines(text)
            handle.flush()
            os.fsync(handle.fileno())
        if before_replace is not None:
            before_replace()
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
