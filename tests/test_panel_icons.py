"""Shipped panel-header icons resolve as package data and land on the buttons."""
import json
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from simulations.star_system.icons import ICON_NAMES, ICON_SIZE, SCALE_ICONS, icon_svg, panel_icon


def _playback():
    samples = []
    for step in range(5):
        time = step / 4
        samples.append({
            'time': time,
            'ids': ['sun', 'earth'],
            'mass': [1.0, 3e-6],
            'r': [[0.0, 0.0], [1.0, time]],
            'v': [[0.0, 0.0], [0.0, 1.0]],
        })
    run = {
        'index': 0,
        'status': 'complete',
        'reason': '',
        'requested_years': 1.0,
        'duration_years': 1.0,
        'time_start': 0.0,
        'time_end': 1.0,
        'variable': None,
        'bodies': [
            {'id': 'sun', 'name': 'sun', 'kind': 'star', 'color': '#fff0d9'},
            {'id': 'earth', 'name': 'earth', 'kind': 'planet', 'color': '#51a9ef'},
        ],
        'samples': samples,
        'events': [],
    }
    return {'schema': 'sidereel-playback-v1', 'runs': [run]}


def test_panel_icon_svgs_resolve_as_package_data_outside_the_repository(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ICON_NAMES:
        data = icon_svg(name)
        assert b'<svg' in data
        assert b'D:\\' not in data
        assert b'export-batch-path' not in data
        icon = panel_icon(name)
        assert not icon.isNull()


def test_panel_header_buttons_use_shipped_icons(tmp_path):
    from PyQt6.QtWidgets import QApplication
    from simulations.star_system.player_window import PlayerShell

    path = tmp_path / 'icons.sidereel'
    path.write_text(json.dumps(_playback()), encoding='utf-8')
    app = QApplication.instance() or QApplication([])
    window = PlayerShell(path)
    window.timer.stop()
    window.show()
    app.processEvents()
    try:
        scale, swap = window.scale_buttons[0], window.swap_buttons[0]
        full = window.world_canvases[0][1]
        assert scale.toolTip() == (
            'Cycle this panel: Fit (auto-fit trajectories), Inner (±2 AU), Outer (±35 AU)')
        assert swap.toolTip() == 'Swap world in this panel'
        assert full.toolTip() == 'Full screen / return to panels (Esc)'
        for button, name in ((scale, 'scale-fit'), (swap, 'swap'), (full, 'full-screen')):
            assert button.text() == ''
            assert not button.icon().isNull()
            assert button.iconSize().width() == ICON_SIZE
            assert button.icon().pixmap(ICON_SIZE, ICON_SIZE).toImage() == (
                panel_icon(name).pixmap(ICON_SIZE, ICON_SIZE).toImage())
        window._scale_slot(0)
        app.processEvents()
        assert window.panel_scales[0] == 'inner'
        assert scale.text() == ''
        assert scale.icon().pixmap(ICON_SIZE, ICON_SIZE).toImage() == (
            panel_icon(SCALE_ICONS['inner']).pixmap(ICON_SIZE, ICON_SIZE).toImage())
        window._scale_slot(0)
        app.processEvents()
        assert window.panel_scales[0] == 'outer'
        assert scale.icon().pixmap(ICON_SIZE, ICON_SIZE).toImage() == (
            panel_icon(SCALE_ICONS['outer']).pixmap(ICON_SIZE, ICON_SIZE).toImage())
    finally:
        window.close()
        app.processEvents()
