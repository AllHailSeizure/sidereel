"""Strict, versioned initial-epoch JSON. No mutable trajectories or recordings."""
from dataclasses import fields
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from collections.abc import Mapping

import numpy as np

from .core import YOSHIDA_NUMERICAL
from .model import (
    CONTACT_SOLVER_MODES, BodyDetailPolicy, LastingTidePolicy, BodySpec, CollisionPolicy, DragPolicy, InitialBody, InitialSetup,
    PopulationSpec, PropertySource, RelativisticPolicy, StellarMassLossPolicy, TidalPolicy,
)
from .populations import Population
from .initialization import build_system

SCHEMA_VERSION = 1
SOURCE_VERSION = 'star-system-setup-v1'
MODEL_VERSION = 'planar-newtonian-point-mass-v1'
SPATIAL_MODEL_VERSION = 'newtonian-point-mass-v1'
NUMERICAL_VERSION = YOSHIDA_NUMERICAL
GENERATOR_VERSION = 'planar-circular-population-v1'
SPATIAL_GENERATOR_VERSION = 'spatial-circular-population-v1'
# Integrator implementation that produces a trajectory. Not written into setup
# JSON and not part of setup_digest. Bump when solver arithmetic changes even
# if NUMERICAL_VERSION stays the same.
SOLVER_BUILD = 'star-system-solver-build-4'
UNITS = {'length': 'AU', 'mass': 'solar_mass', 'time': 'Julian_year',
         'velocity': 'AU/Julian_year', 'temperature': 'K'}


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _record(value):
    return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}


def _population(pop, dimension=2):
    if pop is None:
        return None
    version = SPATIAL_GENERATOR_VERSION if dimension == 3 else GENERATOR_VERSION
    return {'id': pop.id, 'reference_id': pop.reference_id, 'generator': 'PCG64',
            'version': version, 'settings': _record(pop.settings)}


def _numerical_version(setup):
    # Physical contact modes share the positive-time Verlet solver. Mode none stays on Yoshida.
    if setup.collision_mode in CONTACT_SOLVER_MODES:
        return setup.collision_policy.numerical
    return NUMERICAL_VERSION


def _current_environment():
    """NumPy identity of this interpreter. This is not a setup digest."""
    return {'numpy': np.__version__}


def _recorded_environment(setup):
    # A loaded document keeps the NumPy that produced it. A setup that has
    # never been loaded records the interpreter that is saving it now.
    recorded = setup.source_environment
    if recorded is None:
        return _current_environment()
    return {'numpy': recorded['numpy']}


def _setup_dimension(setup):
    lengths = {len(body.r) for body in setup.bodies} | {len(body.v) for body in setup.bodies}
    if lengths == {2}:
        return 2
    if lengths == {3}:
        return 3
    raise ValueError('Every position and velocity must share two components, or every one must share three.')


def _document(setup):
    dimension = _setup_dimension(setup)
    bodies = []
    for body in setup.bodies:
        spec = {field.name: getattr(body.spec, field.name) for field in fields(BodySpec) if field.name != 'sources'}
        spec['sources'] = {key: _record(source) for key, source in body.spec.sources.items()}
        bodies.append({'id': body.id, 'spec': spec, 'r': list(body.r), 'v': list(body.v),
                       'reference_id': body.reference_id})
    document = {'schema_version': SCHEMA_VERSION, 'units': UNITS, 'source_version': SOURCE_VERSION,
            'model_version': SPATIAL_MODEL_VERSION if dimension == 3 else MODEL_VERSION,
            'numerical_version': _numerical_version(setup),
            'environment': _recorded_environment(setup),
            'setup': {'name': setup.name, 'preset_id': setup.preset_id, 'dt': setup.dt,
                      'collision_mode': setup.collision_mode, 'bodies': bodies,
                      'population': _population(setup.population, dimension), 'provenance': _plain(setup.provenance)}}
    # Preserve byte-for-byte canonical legacy mode-none documents/digests.
    if setup.collision_mode != 'none' or setup.collision_policy != CollisionPolicy():
        document['setup']['collision_policy'] = _record(setup.collision_policy)
    # Absent when off, so a tide-free document and its digest stay as they were.
    if setup.tides.enabled:
        document['setup']['tides'] = _record(setup.tides)
    # Absent when off, so a drag-free document and its digest stay as they were.
    if setup.drag.enabled:
        document['setup']['drag'] = _record(setup.drag)
    # Absent at point mass, so a point-mass document and its digest stay as they were.
    if setup.body_detail.level != 'point_mass':
        document['setup']['body_detail'] = _record(setup.body_detail)
    if setup.lasting_tides.enabled:
        document['setup']['lasting_tides'] = _record(setup.lasting_tides)
    # Absent when off, so a fixed-step document and its digest stay as they were.
    if setup.adaptive:
        document['setup']['adaptive'] = True
    # Absent when off, so a Newtonian document and its digest stay as they were.
    if setup.relativistic.enabled:
        document['setup']['relativistic'] = _record(setup.relativistic)
    if setup.stellar_mass_loss.enabled:
        document['setup']['stellar_mass_loss'] = _record(setup.stellar_mass_loss)
    return document


def _object(value, keys, label):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f'{label}: expected exactly fields {", ".join(sorted(keys))}.')
    return value


def _string(value, label, *, nullable=False, empty=False):
    if value is None and nullable:
        return value
    if type(value) is not str or (not empty and not value.strip()):
        raise ValueError(f'{label} must be a {"nonempty " if not empty else ""}string.')
    return value


def _number(value, label, *, nullable=False, minimum=None, positive=False):
    if value is None and nullable:
        return value
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number.')
    if (minimum is not None and value < minimum) or (positive and value <= 0):
        raise ValueError(f'{label} is outside its supported range.')
    return value


def _vector(value, label):
    if type(value) is not list or len(value) not in (2, 3):
        raise ValueError(f'{label} must contain two or three numbers.')
    return tuple(_number(item, label) for item in value)


def _source(value):
    _object(value, {field.name for field in fields(PropertySource)}, 'Property source')
    for key in ('url', 'version', 'retrieved', 'original_units', 'conversion', 'status', 'note'):
        _string(value[key], 'Source '+key, empty=True)
    _number(value['original_value'], 'Source original_value', nullable=True)
    uncertainty = value['uncertainty']
    if type(uncertainty) is list:
        for item in uncertainty:
            _number(item, 'Source uncertainty', minimum=0)
    elif uncertainty is not None and type(uncertainty) is not str:
        _number(uncertainty, 'Source uncertainty', minimum=0)
    return PropertySource(**value)


def _spec(value):
    _object(value, {field.name for field in fields(BodySpec)}, 'Body definition')
    for key in ('name', 'kind', 'provenance'):
        _string(value[key], 'Body '+key)
    for key in ('color', 'catalog_key'):
        _string(value[key], 'Body '+key, nullable=True)
    if value['color'] is not None:
        from matplotlib.colors import is_color_like
        if not is_color_like(value['color']):
            raise ValueError('Body color must be a supported Matplotlib color.')
    for key in ('mass', 'radius', 'temperature'):
        _number(value[key], 'Body '+key, nullable=True)
    if type(value['sources']) is not dict or any(key not in ('mass', 'radius', 'temperature') for key in value['sources']):
        raise ValueError('Unknown physical source property.')
    if value['kind'] == 'particle' and value['mass'] != 0:
        raise ValueError('Test particles must have mass zero.')
    if value['kind'] != 'particle' and value['mass'] == 0:
        raise ValueError('Only test particles may have mass zero.')
    return BodySpec(**{**value, 'sources': {key: _source(source) for key, source in value['sources'].items()}})


def _decode_population(value, dimension=2):
    if value is None:
        return None
    _object(value, ('id', 'reference_id', 'generator', 'version', 'settings'), 'Population')
    expected = SPATIAL_GENERATOR_VERSION if dimension == 3 else GENERATOR_VERSION
    if value['generator'] != 'PCG64' or value['version'] != expected:
        raise ValueError('Unsupported population generator/version.')
    _string(value['id'], 'Population ID')
    _string(value['reference_id'], 'Population reference')
    settings = _object(value['settings'], {field.name for field in fields(Population)}, 'Population settings')
    for key in ('count', 'seed', 'reference'):
        if type(settings[key]) is not int:
            raise ValueError(f'Population {key} must be an integer.')
    if settings['reference'] != 0:
        raise ValueError('Authored population numeric reference must be canonical zero; use reference_id.')
    for key in ('inner', 'outer'):
        _number(settings[key], 'Population '+key, positive=True)
    for key in ('kind', 'angles'):
        _string(settings[key], 'Population '+key)
    return PopulationSpec(value['id'], value['reference_id'], Population(**settings))


def _decode(document):
    _object(document, ('schema_version', 'units', 'source_version', 'model_version', 'numerical_version', 'environment', 'setup'), 'Document')
    if type(document['schema_version']) is not int or document['schema_version'] != SCHEMA_VERSION:
        raise ValueError('Unsupported setup schema version; expected 1.')
    for key, expected in (('units', UNITS), ('source_version', SOURCE_VERSION)):
        if document[key] != expected:
            raise ValueError(f'Unsupported {key}.')
    if document['model_version'] not in (MODEL_VERSION, SPATIAL_MODEL_VERSION):
        raise ValueError('Unsupported model_version.')
    _object(document['environment'], ('numpy',), 'Environment')
    _string(document['environment']['numpy'], 'NumPy version')
    keys = {'name', 'preset_id', 'dt', 'collision_mode', 'bodies', 'population', 'provenance'}
    if type(document['setup']) is dict and 'collision_policy' in document['setup']:
        keys.add('collision_policy')
    if type(document['setup']) is dict and 'tides' in document['setup']:
        keys.add('tides')
    if type(document['setup']) is dict and 'drag' in document['setup']:
        keys.add('drag')
    if type(document['setup']) is dict and 'body_detail' in document['setup']:
        keys.add('body_detail')
    if type(document['setup']) is dict and 'lasting_tides' in document['setup']:
        keys.add('lasting_tides')
    if type(document['setup']) is dict and 'adaptive' in document['setup']:
        keys.add('adaptive')
    if type(document['setup']) is dict and 'relativistic' in document['setup']:
        keys.add('relativistic')
    if type(document['setup']) is dict and 'stellar_mass_loss' in document['setup']:
        keys.add('stellar_mass_loss')
    value = _object(document['setup'], keys, 'Setup')
    _string(value['name'], 'Setup name')
    _string(value['preset_id'], 'Preset ID', nullable=True)
    _string(value['collision_mode'], 'Collision mode')
    if value['collision_mode'] in CONTACT_SOLVER_MODES and 'collision_policy' not in value:
        raise ValueError('Physical collision mode requires an explicit versioned collision policy.')
    policy = CollisionPolicy(**_object(value['collision_policy'], {field.name for field in fields(CollisionPolicy)}, 'Collision policy')) if 'collision_policy' in value else CollisionPolicy()
    if 'tides' in value:
        raw = _object(value['tides'], {field.name for field in fields(TidalPolicy)}, 'Tidal policy')
        if raw['enabled'] is not True:
            raise ValueError('A stored tidal policy is the enabled model. Omit tides to leave dissipation off.')
        tides = TidalPolicy(**raw)
    else:
        tides = TidalPolicy()
    if 'drag' in value:
        raw = _object(value['drag'], {field.name for field in fields(DragPolicy)}, 'Drag policy')
        if raw['enabled'] is not True:
            raise ValueError('A stored drag policy is the enabled model. Omit drag to leave drag off.')
        drag = DragPolicy(**raw)
    else:
        drag = DragPolicy()
    if 'body_detail' in value:
        raw = _object(value['body_detail'], {field.name for field in fields(BodyDetailPolicy)}, 'Body detail policy')
        if raw['level'] == 'point_mass':
            raise ValueError('Omit body_detail to leave the point-mass level.')
        body_detail = BodyDetailPolicy(**raw)
    else:
        body_detail = BodyDetailPolicy()
    if 'lasting_tides' in value:
        raw = _object(value['lasting_tides'], {field.name for field in fields(LastingTidePolicy)}, 'Lasting tide policy')
        if raw['enabled'] is not True:
            raise ValueError('A stored lasting-tide policy is the enabled model. Omit lasting_tides to leave it off.')
        lasting_tides = LastingTidePolicy(**raw)
    else:
        lasting_tides = LastingTidePolicy()
    if 'adaptive' in value:
        if value['adaptive'] is not True:
            raise ValueError('A stored adaptive step is on. Omit adaptive to leave the fixed step.')
        adaptive = True
    else:
        adaptive = False
    if 'relativistic' in value:
        raw = _object(value['relativistic'], {field.name for field in fields(RelativisticPolicy)}, 'Relativistic policy')
        if raw['enabled'] is not True:
            raise ValueError(
                'A stored relativistic policy is the enabled model. Omit relativistic to leave post-Newtonian terms off.')
        relativistic = RelativisticPolicy(**raw)
    else:
        relativistic = RelativisticPolicy()
    if 'stellar_mass_loss' in value:
        raw = _object(value['stellar_mass_loss'], {field.name for field in fields(StellarMassLossPolicy)}, 'Stellar mass-loss policy')
        if raw['enabled'] is not True:
            raise ValueError(
                'A stored stellar mass-loss policy is the enabled model. Omit stellar_mass_loss to leave stellar masses constant.')
        stellar_mass_loss = StellarMassLossPolicy(**raw)
    else:
        stellar_mass_loss = StellarMassLossPolicy()
    contact = value['collision_mode'] in CONTACT_SOLVER_MODES
    if document['numerical_version'] != (policy.numerical if contact else NUMERICAL_VERSION):
        raise ValueError('Unsupported numerical_version for selected collision mode.')
    _number(value['dt'], 'Fixed dt', positive=True)
    if type(value['bodies']) is not list or not value['bodies']:
        raise ValueError('Setup bodies must be a nonempty list.')
    if type(value['provenance']) is not dict:
        raise ValueError('Setup provenance must be an object.')
    bodies = []
    dimension = 3 if document['model_version'] == SPATIAL_MODEL_VERSION else 2
    population = _decode_population(value['population'], dimension)
    for body in value['bodies']:
        _object(body, ('id', 'spec', 'r', 'v', 'reference_id'), 'Initial body')
        position, velocity = _vector(body['r'], 'Position'), _vector(body['v'], 'Velocity')
        if len(position) != dimension or len(velocity) != dimension:
            raise ValueError('Three-dimensional setups store three components; planar setups store two.')
        bodies.append(InitialBody(_string(body['id'], 'Body ID'), _spec(body['spec']),
                                  position, velocity,
                                  _string(body['reference_id'], 'Body reference', nullable=True)))
    setup = InitialSetup(value['name'], tuple(bodies), value['dt'], value['preset_id'],
                         population, value['collision_mode'], value['provenance'], policy,
                         source_environment={'numpy': document['environment']['numpy']}, tides=tides, drag=drag,
                         relativistic=relativistic, stellar_mass_loss=stellar_mass_loss, adaptive=adaptive, body_detail=body_detail, lasting_tides=lasting_tides)
    # Validate references, overlap, known masses and numerical resolution before install.
    build_system(setup)
    return setup


def _canonical(setup):
    # Apply the identical strict codec to programmatic saves as to external loads.
    document = _document(setup)
    encoded = json.dumps(document, sort_keys=True, separators=(',', ':'), allow_nan=False, ensure_ascii=True)
    _decode(json.loads(encoded))
    return encoded


def setup_digest(setup):
    """SHA-256 of the canonical starting conditions and their source environment.

    This identifies the physical setup document. It does not include the
    interpreter that merely loaded the file, or the solver build that later
    integrates a trajectory.
    """
    return hashlib.sha256(_canonical(setup).encode('utf-8')).hexdigest()


def save_setup(setup, path):
    """Validate first, then atomically replace through one owned sibling tempfile."""
    encoded = _canonical(setup)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.'+path.name+'.', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(encoded+'\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON field: {key}.')
        result[key] = value
    return result


def load_setup(path):
    """Return a fully validated setup, without touching an active experiment."""
    try:
        with Path(path).open(encoding='utf-8') as handle:
            document = json.load(handle, object_pairs_hook=_pairs,
                                 parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON number: '+value)))
        return _decode(document)
    except (TypeError, OverflowError, RecursionError, UnicodeError) as exc:
        raise ValueError(f'Invalid setup JSON: {exc}') from exc
