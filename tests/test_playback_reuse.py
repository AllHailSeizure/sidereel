"""Sweep frames retain artists while matching a fresh recorded rendering."""
import copy

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from sidereel.playback.player import Player, load_playback, render
from test_panel_visuals import run


def player():
    member = run()
    member['samples'][1]['r'][1] = [3, 2]
    return Player(load_playback(dict(schema='sidereel-playback-v1', runs=[member])))


@pytest.mark.parametrize('limits', [None, 10])
def test_sweep_reuses_artists_and_matches_fresh_frame(limits):
    state = player()
    state.axis_limit = limits
    figure = Figure()
    canvas = FigureCanvasAgg(figure)
    render(state, figure)
    axis = figure.axes[0]
    lines = tuple(axis.lines)
    dots = tuple(axis.collections)
    for when in (1, 0, 1):
        state.seek(when)
        render(state, figure)
        assert figure.axes[0] is axis
        assert tuple(axis.lines) == lines
        assert tuple(axis.collections) == dots
        canvas.draw()
        fresh = Figure()
        fresh_canvas = FigureCanvasAgg(fresh)
        render(state, fresh)
        fresh_canvas.draw()
        np.testing.assert_array_equal(canvas.buffer_rgba(), fresh_canvas.buffer_rgba())


@pytest.mark.parametrize('change', ['scale', 'colors', 'distance', 'run', 'selection', 'view'])
def test_structural_change_rebuilds(change):
    state = player()
    figure = Figure()
    render(state, figure)
    axis = figure.axes[0]
    if change == 'scale':
        state.axis_limit = 20
    elif change == 'colors':
        state.body_color_overrides['Jupiter'] = '#abcdef'
    elif change == 'distance':
        state.distance_mode = 'graph'
    elif change == 'run':
        state.runs[0] = copy.deepcopy(state.current)
    elif change == 'selection':
        state.selected_body = 'Jupiter'
    else:
        state.view = 'inner-outer'
    render(state, figure)
    assert figure.axes[0] is not axis


def test_duplicate_epoch_sample_jump_keeps_exact_recorded_side():
    state = player()
    samples = state.current['samples']
    before = copy.deepcopy(samples[0])
    before.update(time=1, phase='pre')
    samples.insert(1, before)
    samples[2]['phase'] = 'post'
    samples[2]['ids'] = samples[2]['ids'][:2]
    samples[2]['r'] = samples[2]['r'][:2]
    figure = Figure()
    for ordinal in (1, 2, 1):
        state.seek_sample(ordinal)
        render(state, figure)
        axis = figure.axes[0]
        dots = {dot.get_gid(): dot for dot in axis.collections}
        assert ('body:Visitor' in dots) == (ordinal == 1)
        fresh = Figure()
        render(state, fresh)
        for reused, rebuilt in zip(axis.lines, fresh.axes[0].lines):
            np.testing.assert_array_equal(reused.get_xydata(), rebuilt.get_xydata())


def test_unlisted_body_appearing_after_sample_jump_rebuilds():
    state = player()
    sample = state.current['samples'][1]
    sample['ids'].append('new')
    sample['r'].append([1, 3])
    state.seek_sample(0)
    figure = Figure()
    render(state, figure)
    axis = figure.axes[0]
    state.seek_sample(1)
    render(state, figure)
    assert figure.axes[0] is not axis
    assert any(dot.get_gid() == 'body:new' for dot in figure.axes[0].collections)


def test_planet_closeup_reuses_artists_in_the_planets_frame():
    state = player()
    original = copy.deepcopy(state.current['samples'])
    state.seek(1)
    figure = Figure()
    render(state, figure)
    original_axis = figure.axes[0]
    state.center_body = 'Jupiter'
    state.axis_limit = 0.05
    render(state, figure)
    centered = figure.axes[0]
    assert centered is not original_axis
    assert centered.get_xlim() == (-0.05, 0.05)
    retained, _, _ = centered._playback_artists
    planet_trail = retained['Jupiter'][0]
    np.testing.assert_array_equal(planet_trail.get_xydata(), [[0, 0], [0, 0]])
    assert any(np.any(line.get_xydata()) for key, (line, _) in retained.items() if key != 'Jupiter')
    state.seek(0)
    render(state, figure)
    assert figure.axes[0] is centered
    np.testing.assert_array_equal(planet_trail.get_xydata(), [[0, 0]])
    assert state.current['samples'] == original
