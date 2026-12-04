"""Brand assets work independently of the checkout and installed system fonts."""
from fnmatch import fnmatch
from importlib.resources import files
from pathlib import Path

import pytest
from PyQt6.QtCore import QSize
from PyQt6.QtGui import QFontDatabase
from PyQt6.QtWidgets import QApplication

from sidereel import branding, desktop
from sidereel.playback import player_window


@pytest.fixture(scope='module')
def application():
    return QApplication.instance() or QApplication([])


def test_shared_palette():
    assert player_window.STYLE == desktop.STYLE == branding.STYLE
    for color in ('#1E1A17', '#2E2722', '#F2E6CF', '#B08D57',
                  '#D9822B', '#8C3B2E', '#5E7C74'):
        assert color in branding.STYLE
    for selector in ('QSlider::sub-page:horizontal', 'QProgressBar::chunk'):
        rule = branding.STYLE.split(selector)[1].split('}')[0]
        assert '#D9822B' in rule


def test_packaged_icon_and_splash(application, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    branding.apply_branding(application)
    assert not application.windowIcon().isNull()
    window = player_window.PlayerShell()
    assert not window.windowIcon().isNull()
    splash = branding.create_splash()
    assert not splash.pixmap().isNull()
    assert splash.pixmap().width() == 640
    assert not splash.pixmap().toImage().isNull()
    assert b'<text' not in branding.asset_bytes('sidereel-logo-splash.svg')
    splash.close()
    window.close()


@pytest.mark.parametrize('side', (16, 20, 24, 32))
def test_app_icon_centers_the_wide_camera_on_a_square(application, side):
    size = QSize(side, side)
    pixmap = branding.app_icon().pixmap(size)
    assert pixmap.size() == size

    image = pixmap.toImage()
    camera_rows = [y for y in range(side) if any(image.pixelColor(x, y).alpha() for x in range(side))]
    assert len(camera_rows) == pytest.approx(side / 2, abs=2)
    assert camera_rows[0] == pytest.approx(side - 1 - camera_rows[-1], abs=1)


def test_fonts_registered_and_failure_falls_back(application, monkeypatch):
    assert branding.register_fonts()
    assert 'Josefin Sans' in QFontDatabase.families()
    monkeypatch.setattr(QFontDatabase, 'addApplicationFont', lambda path: -1)
    assert not branding.register_fonts()
    assert "'Josefin Sans', 'DejaVu Sans', sans-serif" in branding.STYLE


def test_branding_package_data_and_readme():
    root = Path(__file__).resolve().parents[1]
    config = (root / 'pyproject.toml').read_text()
    patterns = ('assets/*.svg', 'assets/*.ttf', 'assets/OFL-*.txt')
    for pattern in patterns:
        assert f'"{pattern}"' in config
    names = ('sidereel-icon.svg', 'sidereel-logo-splash.svg',
             'JosefinSans-Regular.ttf', 'JosefinSans-Bold.ttf', 'OFL-JosefinSans.txt')
    for name in names:
        assert any(fnmatch(f'assets/{name}', pattern) for pattern in patterns)
        assert branding.asset_bytes(name)
    for name in names[:2]:
        assert (root / 'docs/branding' / name).read_bytes() == branding.asset_bytes(name)
    assert 'docs/branding/sidereel-logo-splash.svg' in (root / 'README.md').read_text()
    assert files('sidereel').joinpath('assets/OFL-JosefinSans.txt').is_file()


def test_launch_shows_splash_without_blocking(application, monkeypatch):
    splash = branding.create_splash()
    callbacks = []
    monkeypatch.setattr(player_window, 'create_splash', lambda: splash)
    monkeypatch.setattr(QApplication, 'exec', lambda self: 0)
    monkeypatch.setattr(player_window.QTimer, 'singleShot',
                        lambda milliseconds, callback: callbacks.append((milliseconds, callback)))
    try:
        assert player_window.launch([]) == 0
        assert splash.isVisible()
        assert len(callbacks) == 1
        milliseconds, finish = callbacks[0]
        assert 0 <= milliseconds <= 1200
        finish()
        assert not splash.isVisible()
    finally:
        splash.close()
        for widget in application.topLevelWidgets():
            if isinstance(widget, player_window.PlayerShell):
                widget.close()
