"""Player and movie panels share the reference palette and physics decorations."""
import copy

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from simulations.star_system.export import MovieScene
from simulations.star_system.panel_visuals import BACKGROUND, ORBIT, PANEL, binding_state, gas_disk_bounds
from simulations.star_system.player import Player, _draw_run, load_playback, render
from simulations.star_system.run_events import recorded_events
from test_experiment_file import _approaching_planets, _build


def run(drag=False, color='red'):
    return dict(status='complete', time_start=0, time_end=1, physics={'gas_dust_drag': drag},
                bodies=[dict(id=key, kind=kind, color=color) for key, kind in
                        [('SUN', 'star'), ('Jupiter', 'planet'), ('Visitor', 'planet')]],
                samples=[dict(time=t, ids=['SUN', 'Jupiter', 'Visitor'],
                              r=[[0, 0], [5.204, 0], [2, 0]],
                              v=[[0, 0], [0, 2], [0, speed]], mass=[1, .001, .00001])
                         for t, speed in [(0, 1), (1, 20)]])


@pytest.mark.parametrize('movie', [False, True])
def test_shared_panel_visuals(movie):
    runs = [run(False, 'red'), run(True, 'tan')]
    if movie:
        scene = MovieScene([('Gas in name only', runs[0]), ('Other', runs[1])])
        scene.draw(0)
        axes = scene.figure.axes
        assert scene.legend.get_gid() == 'panel-legend'
        assert scene.legend in scene.figure.artists
        assert scene.figure.get_facecolor() == to_rgba(BACKGROUND)
    else:
        figure = Figure()
        axes = figure.subplots(1, 2)
        for ax, member in zip(axes, runs):
            _draw_run(ax, member, 0, axes_values=False, title='World')
    for ax, drag in zip(axes, [False, True]):
        assert PANEL == '#0b1422'
        assert BACKGROUND == '#070d18'
        assert ax.get_facecolor() == to_rgba(PANEL)
        collections = {a.get_gid(): a for a in ax.collections}
        np.testing.assert_allclose(collections['body:Visitor'].get_facecolors()[0], to_rgba('#7ed0ff'))
        np.testing.assert_allclose(collections['body:SUN'].get_facecolors()[0], to_rgba('#ffd56a'))
        np.testing.assert_allclose(collections['body:Jupiter'].get_facecolors()[0], to_rgba('#d5aa85'))
        glow = collections['sun-glow']
        assert glow.get_alpha() == .18
        assert glow.get_sizes()[0] > collections['body:SUN'].get_sizes()[0]
        np.testing.assert_allclose(glow.get_offsets(), [[0, 0]])
        assert ('gas-disk' in [p.get_gid() for p in ax.patches]) == drag
        orbit = next(p for p in ax.patches if p.get_gid() == 'jupiter-orbit')
        assert orbit.get_edgecolor() == to_rgba('#1e3048')
        orbit = next(patch for patch in ax.patches if patch.get_gid() == 'jupiter-orbit')
        np.testing.assert_allclose(orbit.get_edgecolor(), to_rgba(ORBIT))
        badge = next(t for t in ax.texts if t.get_gid() == 'binding-state')
        assert badge.get_text() == 'Bound'
        assert badge.get_bbox_patch() is not None
    if movie:
        scene.draw(1)
        assert all(next(t for t in ax.texts if t.get_gid() == 'binding-state').get_text() == 'Unbound'
                   for ax in axes)


def test_binding_current_energy_and_merge():
    member = run()
    assert binding_state(member, 0) == 'Bound'
    assert binding_state(member, .9) == 'Unbound'
    member['samples'][1]['ids'] = ['SUN', 'Jupiter']
    member['events'] = [dict(time=1, kind='merge', parent_ids=['Visitor', 'Jupiter'])]
    assert binding_state(member, 1) == 'Merged'


@pytest.mark.parametrize('tides', [False, True])
def test_built_visitor_merger_updates_player_and_movie(tmp_path, tides):
    playback, path = _build(tmp_path, bodies=('sun',), collision='perfect_merge', tides=tides, years=.32,
                            custom=_approaching_planets(.1, 0.), watch=('collision', 'merger'))
    member, = playback['runs']
    field = 'formation_events' if tides else 'collision_events'
    contact, = [event for event in member[field] if event['kind'] == 'merge']
    time = contact['time']
    assert time == pytest.approx(.30133028, abs=1e-8)
    assert 'visitor' not in member['samples'][-1]['ids']
    assert [(event['kind'], event['bodies']) for event in member['events']] == [
        ('collision', ['target', 'visitor']), ('merger', ['target', 'visitor'])]
    assert recorded_events(member) == [contact]
    assert binding_state(dict(member, events=[]), time) == 'Merged'
    assert binding_state(dict(member, **{field: []}), time) == 'Merged'
    assert binding_state(dict(member, events=member['events'][:1], **{field: []}), time) == 'Merged'

    player = Player(load_playback(path))
    figure = Figure()
    movie = MovieScene([('World', player.current)])
    for when, expected in [(0, 'Bound'), (time, 'Merged')]:
        player.seek(when)
        render(player, figure)
        movie.draw(when)
        for axis in (figure.axes[0], movie.figure.axes[0]):
            badge, = [text for text in axis.texts if text.get_gid() == 'binding-state']
            assert badge.get_visible() and badge.get_text() == expected

    player.seek_sample(next(i for i, sample in enumerate(member['samples'])
                            if sample['time'] == time and sample['phase'] == 'pre'))
    render(player, figure)
    badge, = [text for text in figure.axes[0].texts if text.get_gid() == 'binding-state']
    assert badge.get_text() == 'Bound'


def test_built_system_without_visitor_hides_both_badges(tmp_path):
    _, path = _build(tmp_path, bodies=('sun', 'earth'))
    player = Player(load_playback(path))
    figure = Figure()
    render(player, figure)
    movie = MovieScene([('World', player.current)])
    movie.draw(0)
    for axis in (figure.axes[0], movie.figure.axes[0]):
        badge, = [text for text in axis.texts if text.get_gid() == 'binding-state']
        assert not badge.get_visible()


def test_missing_kinematics_and_nonmerging_contact_have_no_binding_state():
    member = run()
    member['samples'][0].pop('v')
    assert binding_state(member, 0) is None
    member['samples'][1]['ids'] = ['SUN', 'Jupiter']
    member['events'] = [dict(time=1, kind='collision', bodies=['Visitor', 'Jupiter'])]
    assert binding_state(member, 1) is None


def test_world_physics_reaches_rendering_without_name_inference():
    member = run()
    doc = dict(schema='sidereel-playback-v2', worlds=[
        dict(name='Arbitrary', physics={'gas_dust_drag': True}, runs=[member]),
        dict(name='Gas drag', physics={'gas_dust_drag': False}, runs=[copy.deepcopy(member)])])
    playback = load_playback(doc)
    assert playback['worlds'][0]['runs'][0]['physics']['gas_dust_drag']
    assert not playback['worlds'][1]['runs'][0]['physics']['gas_dust_drag']


@pytest.mark.parametrize('movie', [False, True])
def test_disk_uses_recorded_bounds_and_follows_non_solar_primary(movie):
    member = run()
    member['gas_disk'] = dict(model='annular', inner_au=.9, outer_au=2.5, primary_id='proxima')
    member['bodies'][0]['id'] = 'proxima'
    for sample in member['samples']:
        sample['ids'][0] = 'proxima'
        sample['r'][0] = [.2 + sample['time'], -.3]
    if movie:
        scene = MovieScene([('World', member)])
        scene.draw(1)
        axis = scene.figure.axes[0]
    else:
        axis = Figure().subplots()
        _draw_run(axis, member, 1, axes_values=False, title='World')
    disk = next(patch for patch in axis.patches if patch.get_gid() == 'gas-disk')
    assert disk.r == 2.5
    assert disk.width == pytest.approx(1.6)
    assert disk.center == pytest.approx((1.2, -.3) if movie else (0., 0.))


def test_legacy_world_disk_bounds_come_from_the_embedded_experiment():
    doc = dict(schema='sidereel-playback-v2', experiment={'worlds': [
        dict(name='Inner', physics={'gas_dust_drag': True}),
        dict(name='Outer', physics={'gas_dust_drag': {'enabled': True, 'disk': 'giant'}}),
    ]}, worlds=[dict(name=name, physics={'gas_dust_drag': True}, runs=[run()]) for name in ('Inner', 'Outer')])
    playback = load_playback(doc)
    assert [gas_disk_bounds(world['runs'][0]) for world in playback['worlds']] == [(.8, 2.4), (4.2, 6.4)]
