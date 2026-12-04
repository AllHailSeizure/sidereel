"""Authored bodies in experiment JSON retain their explicit star-frame state."""
import copy
import json
from pathlib import Path

import pytest

from sidereel.experiment_file import (
    _decode, build_experiment, empty_experiment, main,
)
from sidereel.playback.player import load_playback


ROOT = Path(__file__).resolve().parents[1]


def custom(dimensions=2):
    return dict(id='visitor', name='Visitor', mass=1e-6, radius=0.0001,
                r=[8., 1., .2][:dimensions], v=[-.1, .2, .03][:dimensions])


def document(dimensions=2, count=2):
    value = empty_experiment()
    value['dimensions'] = dimensions
    world = value['worlds'][0]
    world['bodies'] = ['sun', 'jupiter', custom(dimensions)]
    value['worlds'] = [dict(copy.deepcopy(world), name=f'World {i}') for i in range(count)]
    value['experiment']['fixed_duration'] = dict(years=.001)
    value['experiment']['independent_variable'] = dict(
        parameter='mass', body='visitor', start=.5e-6, stop=1.5e-6, step=.5e-6)
    return value


@pytest.mark.parametrize('dimensions', [2, 3])
@pytest.mark.parametrize('formation', [False, True])
def test_shared_custom_body_roundtrip_and_both_solvers(dimensions, formation):
    value = document(dimensions)
    if formation:
        value['worlds'][1]['physics']['gas_dust_drag'] = True
    value['worlds'][1]['bodies'].insert(2, 'saturn')
    experiment = _decode(value)
    assert _decode(experiment.document()) == experiment
    playback = build_experiment(experiment)
    for world in playback['worlds']:
        for run in world['runs']:
            assert run['solver']['path'] == ('formation' if formation else 'yoshida')
            sample = run['samples'][0]
            i = sample['ids'].index('visitor')
            assert sample['r'][i] == custom(dimensions)['r']
            assert sample['v'][i] == custom(dimensions)['v']
    for left, right in zip(*(w['runs'] for w in playback['worlds'])):
        a, b = left['samples'][0], right['samples'][0]
        for body in ('sun', 'jupiter', 'visitor'):
            for key in ('r', 'v'):
                assert a[key][a['ids'].index(body)] == b[key][b['ids'].index(body)]


@pytest.mark.parametrize(('field', 'bad', 'error'), [
    ('id', '', 'id'), ('name', '', 'name'), ('id', 'earth', 'catalog name'),
    ('mass', 0, 'mass'), ('mass', -1, 'mass'), ('mass', True, 'mass'),
    ('mass', float('inf'), 'mass'), ('radius', 0, 'radius'),
    ('radius', -1, 'radius'), ('radius', float('nan'), 'radius'),
    ('r', [1], 'r'), ('v', [1, 2, 3], 'v'), ('r', '1,2', 'r'),
    ('r', [1, float('inf')], r'r\[1\]'), ('v', [False, 1], r'v\[0\]'),
    ('kind', 'rock', 'kind'), ('kind', [], 'kind'), ('color', 'invalid', 'color'),
    ('color', [], 'color'), ('unexpected', 1, 'unknown fields unexpected'),
])
def test_field_validation(field, bad, error):
    value = document()
    value['worlds'][0]['bodies'][-1][field] = bad
    with pytest.raises(ValueError, match=error):
        _decode(value)


@pytest.mark.parametrize('field', ['id', 'name', 'mass', 'radius', 'r', 'v'])
def test_missing_fields(field):
    value = document()
    del value['worlds'][0]['bodies'][-1][field]
    with pytest.raises(ValueError, match=f'missing fields {field}'):
        _decode(value)


def test_duplicate_and_missing_star():
    value = document()
    value['worlds'][0]['bodies'].append(custom())
    with pytest.raises(ValueError, match='Duplicate custom body id.*visitor'):
        _decode(value)
    value = document()
    value['worlds'][0]['bodies'].remove('sun')
    with pytest.raises(ValueError, match='Choose one star'):
        _decode(value)


@pytest.mark.parametrize('field', ['name', 'mass', 'radius', 'r', 'v', 'kind', 'color'])
def test_shared_definition_must_match(field):
    value = document()
    other = value['worlds'][1]['bodies'][-1]
    other[field] = dict(name='Other', mass=2e-6, radius=.002, r=[9., 1.],
                        v=[.2, .3], kind='moon', color='red')[field]
    with pytest.raises(ValueError, match="World 'World 1'.*visitor.*identical definition"):
        _decode(value)


def test_variable_requires_custom_body_in_every_world(tmp_path, capsys):
    value = document()
    value['worlds'][1]['bodies'].pop()
    source = tmp_path / 'missing.json'
    source.write_text(json.dumps(value))
    assert main(['--build', str(source)]) == 2
    assert "World 'World 1'" in capsys.readouterr().err
    assert not source.with_suffix('.sidereel').exists()
    with pytest.raises(ValueError, match='visitor'):
        _decode(value)


@pytest.mark.parametrize('legacy', [False, True])
def test_star_with_only_custom_companion_and_single_world(legacy):
    value = document(count=1)
    world = value['worlds'][0]
    world['bodies'] = dict(catalog=['sun'], new=[custom()])
    if legacy:
        value.pop('worlds')
        value.update(bodies=world['bodies'], physics=world['physics'])
    experiment = _decode(value)
    assert _decode(experiment.document()) == experiment
    run = build_experiment(experiment)['runs'][0]
    sample = run['samples'][0]
    assert sample['r'][sample['ids'].index('visitor')] == custom()['r']
    assert sample['r'][sample['ids'].index('sun')] == [0., 0.]


def test_flyby_example_builds_through_cli(tmp_path):
    value = json.loads((ROOT / 'experiments/flyby-worlds.json').read_text())
    value['experiment']['fixed_duration']['years'] = .001
    source = tmp_path / 'flyby.json'
    source.write_text(json.dumps(value))
    assert main(['--build', str(source)]) == 0
    playback = load_playback(source.with_suffix('.sidereel'))
    assert [w['name'] for w in playback['worlds']] == ['Base flyby', '+ Tides', '+ Gas drag', '+ Saturn']
    for world in playback['worlds']:
        assert len(world['runs']) == 11
        assert all(r['solver']['path'] == 'formation' and r['solver']['adaptive'] for r in world['runs'])
    assert _decode(value).worlds[2][1].gas_disk == 'giant'


@pytest.mark.parametrize('number', [float('nan'), float('inf'), -float('inf')])
def test_cli_nonfinite_error_names_world_body_and_field(tmp_path, capsys, number):
    value = document()
    value['worlds'][0]['bodies'][-1]['mass'] = number
    source = tmp_path / 'nonfinite.json'
    source.write_text(json.dumps(value))
    assert main(['--build', str(source)]) == 2
    assert 'worlds[0].bodies[2].mass must be a finite number' in capsys.readouterr().err


def test_custom_body_can_be_absent_when_variable_does_not_target_it():
    value = document()
    value['experiment']['independent_variable']['body'] = 'jupiter'
    value['worlds'][1]['bodies'].pop()
    assert len(_decode(value).worlds[0][1].custom) == 1
    assert not _decode(value).worlds[1][1].custom


@pytest.mark.parametrize('gas', [dict(enabled=True, disk='missing'), dict(enabled='yes', disk='giant'),
                                dict(enabled=True), dict(enabled=True, disk='giant', other=1)])
def test_drag_disk_validation(gas):
    value = document()
    value['worlds'][0]['physics']['gas_dust_drag'] = gas
    with pytest.raises(ValueError, match='gas_dust_drag'):
        _decode(value)


@pytest.mark.parametrize('formation', [False, True])
def test_explicit_catalog_body_roundtrips_through_cli_and_playback(formation, tmp_path):
    from sidereel.data import CATALOG

    value = document(dimensions=2, count=2)
    placed = dict(id='icy_moon', catalog='enceladus', reference_id='jupiter',
                  r=[0.002, 0.], v=[0., 4.3])
    for world in value['worlds']:
        world['bodies'] = ['sun', 'jupiter', custom(), placed.copy()]
    if formation:
        value['worlds'][1]['physics']['gas_dust_drag'] = True
    experiment = _decode(value)
    assert experiment.worlds[0][1].custom[-1].spec is CATALOG['enceladus']
    assert _decode(experiment.document()) == experiment
    source = tmp_path / 'with-moon.json'
    source.write_text(json.dumps(experiment.document()), encoding='utf-8')
    assert main(['--build', str(source)]) == 0
    recording = source.with_suffix('.sidereel')
    load_playback(recording)
    for world in json.loads(recording.read_text(encoding='utf-8'))['worlds']:
        for run in world['runs']:
            body = next(body for body in run['bodies'] if body['id'] == 'icy_moon')
            assert body['name'] == 'Enceladus'
            assert body['catalog_key'] == 'enceladus'
            assert body['mass'] == CATALOG['enceladus'].mass
            assert body['radius'] == CATALOG['enceladus'].radius
            frame = run['samples'][0]
            index = frame['ids'].index('icy_moon')
            host = frame['ids'].index('jupiter')
            for field in ('r', 'v'):
                offset = [a - b for a, b in zip(frame[field][index], frame[field][host])]
                assert offset == pytest.approx(placed[field])


@pytest.mark.parametrize(('changes', 'error'), [
    ({'catalog': 'not_a_body'}, 'unknown catalog body'),
    ({'id': 'enceladus'}, 'clashes with a catalog name'),
    ({'r': [1.]}, 'must have 2 components'),
    ({'mass': 2.}, 'expected exactly fields'),
    ({'reference_id': ''}, 'must name an existing planet'),
])
def test_explicit_catalog_body_validation(changes, error):
    value = document()
    placed = dict(id='icy_moon', catalog='enceladus', reference_id='jupiter',
                  r=[0.002, 0.], v=[0., 4.3])
    value['worlds'][0]['bodies'].append(dict(placed, **changes))
    with pytest.raises(ValueError, match=error):
        _decode(value)


def test_trappist_example_uses_catalog_host_and_all_seven_planets(tmp_path):
    source = tmp_path / 'trappist-1.json'
    source.write_bytes((ROOT / 'experiments' / source.name).read_bytes())
    assert main(['--build', str(source)]) == 0
    path = source.with_suffix('.sidereel')
    load_playback(path)
    run = json.loads(path.read_text(encoding='utf-8'))['runs'][0]
    assert run['status'] == 'complete'
    assert {body['catalog_key'] for body in run['bodies']} == {
        'trappist_1', *(f'trappist_1_{letter}' for letter in 'bcdefgh')
    }
    first = run['samples'][0]
    assert first['r'][first['ids'].index('trappist_1')] == [0., 0.]


def test_new_catalog_host_requires_explicit_placements():
    value = json.loads((ROOT / 'experiments' / 'trappist-1.json').read_text(encoding='utf-8'))
    value['bodies'].append('earth')
    with pytest.raises(ValueError, match='Place its companions explicitly'):
        _decode(value)
