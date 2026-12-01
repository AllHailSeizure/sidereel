"""Formation observatory exercises only stored samples after fixture creation."""
import copy
import hashlib
import json
import os

import pytest
from matplotlib.figure import Figure

from simulations.star_system.observatory import (
    RecordedComparison, carriers, contributions, formation_metadata, history_indices,
)
from simulations.star_system.player import Player, render


def formation_run():
    def sample(time, ids, amounts, phase=None):
        return dict(time=time, ids=ids, mass=[1.] * len(ids),
                    r=[[i, time, 9.] for i in range(len(ids))],
                    v=[[0., 0., 0.] for _ in ids], phase=phase,
                    contributions={key: [dict(parcel_id=p, mass=m) for p, m in values]
                                   for key, values in amounts.items()})
    return dict(status='complete', time_start=0., time_end=2.,
                bodies=[dict(id=key, name=key, kind='star' if key == 'star' else 'planet')
                        for key in ('star', 'a', 'b', 'c')],
                samples=[sample(0., ['star', 'a', 'b'], {'a': [('p', 1.)], 'b': [('q', 2.)]}),
                         sample(1., ['star', 'a', 'b'], {'a': [('p', 1.)], 'b': [('q', 2.)]}, 'pre'),
                         sample(1., ['star', 'c'], {'c': [('p', 1.), ('q', 2.)]}, 'post'),
                         sample(2., ['star', 'c'], {'c': [('p', 1.), ('q', 2.)]})],
                formation_events=[dict(time=1., kind='merge', parent_ids=['a', 'b'],
                                       descendant_ids=['c'], message='a and b merged')],
                removed_bodies=[dict(id='a', status='merged'), dict(id='b', status='merged')],
                assumptions=['inflated radii; perfect merge'],
                provenance=dict(parent_checkpoint_id='checkpoint-1', setup_digest='setup',
                                run_id='left', change=None))


def test_recorded_ancestry_and_exact_pre_post_samples():
    run = formation_run()
    player = Player(dict(schema='sidereel-playback-v1', runs=[run]))
    original = copy.deepcopy(run)
    assert contributions(run, 'c') == [dict(parcel_id='p', mass=1.), dict(parcel_id='q', mass=2.)]
    assert carriers(run, run['samples'][0], 'c') == ['a', 'b']
    assert history_indices(run, 'a') == [0, 1, 2]
    player.selected_body = 'c'
    player.seek_sample(0)
    figure = Figure()
    render(player, figure)
    rings = [artist for artist in figure.axes[0].collections if artist.get_gid() == 'ancestry']
    assert len(rings[0].get_offsets()) == 2
    player.selected_body = 'a'
    player.seek_sample(1)
    render(player, figure)
    assert len([artist for artist in figure.axes[0].collections
                if artist.get_gid() != 'sun-glow']) == 4  # three bodies plus ancestry ring
    player.seek_sample(2)
    render(player, figure)
    assert len([artist for artist in figure.axes[0].collections
                if artist.get_gid() != 'sun-glow']) == 2  # removed parents have trails, no live dots
    assert run == original


def test_comparison_uses_shared_interval_and_stops_without_switching_runs():
    left, right = formation_run(), formation_run()
    right['samples'] = right['samples'][2:]
    right['time_start'] = 1.
    right['provenance']['change'] = dict(body_id='c', delta_v=[.1, 0.], note='disclosed kick')
    comparison = RecordedComparison(left, right)
    assert comparison.common_start == 1.
    with pytest.raises(ValueError, match='common simulated interval'):
        comparison.seek(0.)
    player = Player(dict(schema='sidereel-playback-v1', runs=[left, right]))
    player.comparing = True
    player.seek(-1.)
    assert player.time == 1.
    player.play()
    player.advance(10.)
    assert player.time == 2.
    assert player.paused and player.run_index == 0
    assert player.comparison().view().left.time == player.comparison().view().right.time == 2.


def test_offscreen_observatory_scrubs_events_removed_history_and_branches(tmp_path, monkeypatch):
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    from PyQt6.QtWidgets import QApplication
    from simulations.star_system.player_window import PlayerShell
    from simulations.star_system import core
    monkeypatch.setattr(core.System, 'step', lambda *a, **kw: pytest.fail('player called solver'))
    application = QApplication.instance() or QApplication([])
    left, right = formation_run(), formation_run()
    right['provenance']['run_id'] = 'right'
    right['provenance']['change'] = dict(body_id='a', delta_v=[.1, 0.], note='kick')
    path = tmp_path / 'formation.sidereel'
    path.write_text(json.dumps(dict(schema='sidereel-playback-v1', runs=[left, right])))
    window = PlayerShell(path)
    window.timer.stop()
    window._full_slot(0)
    window.body_combo.setCurrentIndex(window.body_combo.findData('c'))
    assert 'p: 1' in window.inspection.toPlainText()
    assert 'inflated radii' in window.inspection.toPlainText()
    window.state_slider.setValue(0)
    window._scrub_event(1)
    assert window.player.time == 1. and window.player.paused
    window.body_combo.setCurrentIndex(window.body_combo.findData('a'))
    assert 'merged' in window.inspection.toPlainText()
    window._scrub_history(window.history_combo.count() - 1)
    assert window.player.sample_index == 2
    assert 'absent' in window.history_combo.itemText(window.history_combo.count() - 1)
    window._world_view('panels')
    window._swap_world(1, len(window.worlds) - 1)
    application.processEvents()
    assert 'checkpoint-1' in window.inspection.toPlainText()
    assert 'kick' in window.inspection.toPlainText()
    assert all(not any(artist.get_gid() == 'ancestry' for artist in canvas.figure.axes[0].collections)
               for panel, _, canvas in window.world_canvases if not panel.isHidden())
    window.close()


def test_headless_writer_preserves_prototype_metadata():
    from simulations.star_system.formation import FormationExperiment, make_demonstration_setup
    from simulations.star_system.experiment_file import _formation_sample
    experiment = FormationExperiment(make_demonstration_setup(), ejection_radius=6.)
    metadata = formation_metadata(experiment)
    assert metadata['assumptions']
    assert metadata['provenance']['setup_digest']
    sample = _formation_sample(experiment.samples[0], experiment.dt_max)
    assert sample['contributions']['alpha'][0]['mass'] > 0
    json.dumps(metadata)


def test_formation_player_preserves_accepted_adaptive_steps(tmp_path):
    from simulations.star_system.formation import FormationExperiment, load_checkpoint, make_close_pass_setup, save_checkpoint
    from simulations.star_system.observatory import formation_playback, recorded
    from simulations.star_system.player import load_playback

    setup = make_close_pass_setup(dt=.02)
    experiment = FormationExperiment(setup, ejection_radius=80., adaptive=True).integrate(.4, finish=True)
    checkpoint = tmp_path / 'adaptive.json'
    save_checkpoint(experiment, checkpoint)
    restored = load_checkpoint(checkpoint)
    path = tmp_path / 'adaptive.sidereel'
    path.write_text(json.dumps(formation_playback(restored)))
    run, = load_playback(path)['runs']

    assert run['dt_max'] == setup.dt
    assert run['time_end'] == experiment.time
    assert len(run['samples']) == experiment.completed_steps + 1
    assert [sample['dt'] for sample in run['samples']] == [0., *experiment.accepted_steps]
    assert min(experiment.accepted_steps) < setup.dt / 5
    assert experiment.accepted_steps[-1] == setup.dt
    assert [frame.dt for frame in recorded(run).frames] == [0., *experiment.accepted_steps]


def test_formation_player_retains_both_sides_of_off_stride_stop_on_contact():
    from simulations.star_system.formation import FormationExperiment, make_demonstration_setup
    from simulations.star_system.model import with_collision_rule
    from simulations.star_system.observatory import formation_run as export_formation_run, recorded

    setup = with_collision_rule(make_demonstration_setup(), 'stop_on_contact')
    experiment = FormationExperiment(setup, ejection_radius=100., sample_stride=10).integrate(.2, finish=True)
    run = export_formation_run(experiment)

    assert run['status'] == 'stopped'
    assert 0 < experiment.completed_steps < experiment.sample_stride
    _, pre, post = run['samples']
    assert [pre['phase'], post['phase']] == ['pre', 'post']
    assert pre['time'] == post['time'] == run['time_end'] == experiment.time
    elapsed = experiment.time - (experiment.completed_steps - 1)*setup.dt
    assert pre['dt'] == post['dt'] == pytest.approx(elapsed)
    assert 0. < elapsed < run['dt_max']
    assert [frame.event_phase for frame in recorded(run).frames] == [None, 'pre', 'post']


def test_formation_player_exports_legacy_checkpoint_with_sparse_samples(tmp_path):
    from simulations.star_system.formation import FormationExperiment, load_checkpoint, make_inclined_circular_setup, save_checkpoint
    from simulations.star_system.observatory import formation_run as export_formation_run

    setup = make_inclined_circular_setup(dt=.01)
    experiment = FormationExperiment(setup, ejection_radius=8., sample_stride=5).integrate(.03, finish=True)
    path = tmp_path / 'legacy.json'
    save_checkpoint(experiment, path)
    document = json.loads(path.read_text())
    del document['id']
    document['samples'] = document['samples'][:1]
    del document['samples'][0]['dt']
    canonical = json.dumps(document, sort_keys=True, separators=(',', ':'))
    document['id'] = hashlib.sha256(canonical.encode()).hexdigest()
    path.write_text(json.dumps(document))

    restored = load_checkpoint(path)
    assert restored.checkpoint_id == document['id']
    run = export_formation_run(restored)
    assert [sample['time'] for sample in run['samples']] == pytest.approx([0., .03])
    assert run['samples'][0]['dt'] == setup.dt
    assert run['time_end'] == restored.time


@pytest.mark.parametrize('status,kind', [('merged', 'merge'), ('fragmented', 'fragment'), ('ejected', 'ejection')])
def test_removed_body_history_includes_following_empty_region(status, kind):
    run = formation_run()
    run['removed_bodies'][0]['status'] = status
    run['formation_events'][0]['kind'] = kind
    indices = history_indices(run, 'a')
    assert 'a' in run['samples'][indices[-2]]['ids']
    assert 'a' not in run['samples'][indices[-1]]['ids']
    assert carriers(run, run['samples'][indices[-1]], 'a') == []


def test_calculated_branches_export_without_further_integration(monkeypatch, tmp_path):
    from simulations.star_system.formation import FormationExperiment, VelocityChange, make_demonstration_setup
    from simulations.star_system.observatory import formation_playback
    from simulations.star_system.player import load_playback
    parent = FormationExperiment(make_demonstration_setup(), ejection_radius=6., sample_stride=5)
    parent.integrate(.02)
    left = parent.branch(VelocityChange('alpha', (.01, 0.), 'left kick'))
    right = parent.branch(VelocityChange('beta', (-.01, 0.), 'right kick'))
    left.integrate(.2, finish=True)
    right.integrate(.3, finish=True)
    monkeypatch.setattr(FormationExperiment, 'integrate', lambda *a, **kw: pytest.fail('recalculated'))
    document = formation_playback(left, right)
    path = tmp_path / 'branches.sidereel'
    path.write_text(json.dumps(document))
    player = Player(load_playback(path))
    player.comparing = True
    player.seek(.1)
    figure = Figure()
    render(player, figure)
    assert len(figure.axes) == 2
    assert document['runs'][0]['provenance']['parent_checkpoint_id'] == parent.checkpoint_id
    assert document['runs'][1]['provenance']['change']['note'] == 'right kick'
    assert document['runs'][0]['formation_events']
    point = document['runs'][0]['branch_point']
    assert point['time'] == pytest.approx(.02)
    assert point['common_state']['time'] == point['changed_state']['time'] == point['time']
    common = next(body for body in point['common_state']['bodies'] if body['id'] == 'alpha')
    changed = next(body for body in point['changed_state']['bodies'] if body['id'] == 'alpha')
    assert changed['v'][0] - common['v'][0] == pytest.approx(.01)


def test_panel_branch_with_later_start_keeps_shared_clock(tmp_path):
    from PyQt6.QtWidgets import QApplication
    from simulations.star_system.player_window import PlayerShell
    app = QApplication.instance() or QApplication([])
    left, right = formation_run(), formation_run()
    right['time_start'] += 1
    right['time_end'] += 1
    for sample in right['samples']:
        sample['time'] += 1
    for event in right['formation_events']:
        event['time'] += 1
    path = tmp_path / 'later-branch.sidereel'
    path.write_text(json.dumps(dict(schema='sidereel-playback-v1', runs=[left, right])))
    window = PlayerShell(path)
    window.timer.stop()
    try:
        window._focus_slot(1)
        assert window.player.time == 0
        assert window.state_slider.value() == 0
        assert window.shared_time.text() == '0.00 / 3.00 yr'
        assert window.player.current['time_start'] == 1
        window.player.seek(3)
        assert window.player.time == 3
        window._focus_slot(0)
        assert window.player.time == 3
        assert window.state_slider.value() == window.state_slider.maximum()
        assert window.shared_time.text() == '3.00 / 3.00 yr'
    finally:
        window.close()
        app.processEvents()
