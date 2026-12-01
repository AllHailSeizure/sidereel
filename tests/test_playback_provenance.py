"""Producer identity and resolved outside forces in saved experiment runs."""
import json

import numpy as np
import pytest

from simulations.star_system import outside_pulls
from simulations.star_system.core import YOSHIDA_NUMERICAL
from simulations.star_system.experiment_file import main
from simulations.star_system.inspector import sections
from simulations.star_system.model import CollisionPolicy
from simulations.star_system.observatory import recorded
from simulations.star_system.persistence import SOLVER_BUILD
from simulations.star_system.player import load_playback


@pytest.mark.parametrize('tides, path, integrator', [
    (False, 'yoshida', YOSHIDA_NUMERICAL),
    (True, 'formation', CollisionPolicy().numerical),
])
def test_experiment_build_records_producer_and_effective_outside_pulls(tmp_path, monkeypatch, tides, path, integrator):
    def draw(seed, index, years):
        assert index == 0
        distance = float(1000 + seed)
        return (outside_pulls.Flyby(years / 2, distance, 10., .5, (distance, 0., 0.), (0., 10., 0.)),)

    monkeypatch.setattr(outside_pulls, 'draw_encounters', draw)
    runs = []
    for seed in (None, 7, 11):
        policy = None if seed is None else {'flybys': {'seed': seed}}
        source = tmp_path / f'experiment-{seed}.json'
        source.write_text(json.dumps({
            'schema': 'sidereel-experiment-v1',
            'dimensions': 3,
            'bodies': ['sun', 'earth', 'jupiter'],
            'physics': {'collision': None, 'tides': tides, 'gas_dust_drag': False, 'outside_pulls': policy},
            'experiment': {'independent_variable': None, 'fixed_duration': {'years': .01},
                           'open_scan': None, 'watch_for': []},
        }), encoding='utf-8')
        assert main(['--build', str(source)]) == 0
        run, = load_playback(source.with_suffix('.sidereel'))['runs']
        assert run['status'] == 'complete'
        assert run['solver']['path'] == path
        assert run['solver']['integrator'] == integrator
        provenance = run['provenance']
        assert provenance['setup_digest'] == run['setup_digest']
        assert provenance['solver_build'] == run['solver_build'] == SOLVER_BUILD == 'star-system-solver-build-4'
        assert provenance['execution_environment'] == {'numpy': np.__version__}
        assert run['physics']['outside_pulls']['enabled'] is (seed is not None)
        if seed is None:
            assert 'outside_pulls' not in run
        else:
            assert run['outside_pulls'] == {
                'galactic_tide': outside_pulls.TIDE_MODEL,
                'flyby_model': outside_pulls.FLYBY_MODEL,
                'seed': seed,
                'run_index': 0,
                'flybys': [flyby.document() for flyby in draw(seed, 0, .01)],
            }
        runs.append(run)
    assert len({run['setup_digest'] for run in runs}) == 1

    producer_numpy = np.__version__
    monkeypatch.setattr(np, '__version__', 'reader-version')
    result = recorded(runs[-1])
    assert result.solver_build == SOLVER_BUILD
    assert result.execution_environment == {'numpy': producer_numpy}
    assert f'Execution environment / Numpy: {producer_numpy}' in {row.text for row in sections(runs[-1], 'World')[4].rows}


@pytest.mark.parametrize('legacy_provenance', [
    {'setup_digest': 'a' * 64, 'solver_build': 'star-system-solver-build-2'},
    {'provenance': {'setup_digest': 'a' * 64, 'solver_build': 'star-system-solver-build-2',
                    'execution_environment': {'numpy': '1.26.4'}}},
])
def test_loading_legacy_playback_keeps_its_recorded_producer(legacy_provenance):
    original = dict(legacy_provenance, status='complete', time_end=0.,
                    samples=[dict(time=0., ids=['sun'], r=[[0., 0.]], mass=[1.])])
    run, = load_playback({'schema': 'sidereel-playback-v1', 'runs': [original]})['runs']
    result = recorded(run)
    assert result.setup_digest == 'a' * 64
    assert result.solver_build == 'star-system-solver-build-2'
    assert result.execution_environment == legacy_provenance.get('provenance', {}).get('execution_environment')
    assert {key: value for key, value in run.items() if key != 'physics'} == dict(original, time_start=0.)
