"""The documented authoring example uses the regular CLI and playback reader."""
import json
from pathlib import Path
import shutil

from sidereel.__main__ import main
from sidereel.playback.player import load_playback


EXAMPLE = Path(__file__).resolve().parents[1] / 'experiments' / 'tidal-flyby-mass-sweep.json'


def test_flyby_sweep_changes_only_visitor_mass_and_close_pass_tides(tmp_path):
    source = tmp_path / EXAMPLE.name
    shutil.copyfile(EXAMPLE, source)
    assert main(['--build', str(source)]) == 0
    recording = load_playback(source.with_suffix('.sidereel'))
    off, on = recording['worlds']
    assert off['physics']['tides'] is False
    assert on['physics']['tides'] is True
    assert off['physics']['lasting_tides'] is on['physics']['lasting_tides'] is False

    reference = None
    for mass, control, treatment in zip((5e-7, 1e-6, 1.5e-6), off['runs'], on['runs'], strict=True):
        for run in (control, treatment):
            assert run['variable'] == dict(parameter='mass', body='visitor', unit='solar_mass', value=mass)
        assert control['solver'] == treatment['solver']
        assert control['solver']['path'] == 'formation'
        assert control['solver']['adaptive'] is True

        initial = control['samples'][0]
        assert initial == treatment['samples'][0]
        index = initial['ids'].index('visitor')
        assert initial['mass'][index] == mass
        unchanged = {key: initial[key] for key in ('ids', 'r', 'v')}
        unchanged['other_masses'] = initial['mass'][:index] + initial['mass'][index + 1:]
        if reference is None:
            reference = unchanged
        assert unchanged == reference

        assert control['status'] == 'complete'
        assert not any(event['kind'] in ('tide', 'collision') for event in control['events'])
        kick = next(event for event in treatment['events'] if event['kind'] == 'tide')
        contact = next(event for event in treatment['events'] if event['kind'] == 'collision')
        assert set(kick['bodies']) == set(contact['bodies']) == {'jupiter', 'visitor'}
        assert kick['time'] < contact['time']
        assert treatment['status'] == 'stopped'


def test_invalid_draft_does_not_produce_a_recording(tmp_path, capsys):
    draft = json.loads(EXAMPLE.read_text(encoding='utf-8'))
    draft['experiment']['independent_variable']['body'] = 'asteroid'
    source = tmp_path / 'invalid.json'
    source.write_text(json.dumps(draft), encoding='utf-8')
    assert main(['--build', str(source)]) == 2
    assert "independent_variable.body 'asteroid' is not in bodies" in capsys.readouterr().err
    assert not source.with_suffix('.sidereel').exists()
