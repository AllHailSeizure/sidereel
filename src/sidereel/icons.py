"""Panel-header button icons shipped as package data."""
from functools import lru_cache
from importlib.resources import files

from PyQt6.QtCore import QByteArray, QSize, Qt
from PyQt6.QtGui import QIcon, QImage, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer

ICON_SIZE = 24
ICON_NAMES = ('scale-fit', 'scale-inner', 'scale-outer', 'swap', 'full-screen', 'reel-menu')
SCALE_ICONS = {'fit': 'scale-fit', 'inner': 'scale-inner', 'outer': 'scale-outer'}


def icon_svg(name):
    """Return the raw SVG bytes for a shipped panel icon."""
    if name not in ICON_NAMES:
        raise KeyError(name)
    return files(__package__).joinpath('assets', 'icons', f'{name}.svg').read_bytes()


_APPLICATION = None


def _ensure_application():
    # QPainter / QPixmap abort without a living QApplication, including offscreen.
    global _APPLICATION
    from PyQt6.QtWidgets import QApplication
    existing = QApplication.instance()
    if existing is not None:
        return existing
    _APPLICATION = QApplication(['sidereel'])
    return _APPLICATION


@lru_cache(maxsize=None)
def panel_icon(name, size=ICON_SIZE):
    """A QIcon rasterized from a shipped SVG at ``size`` and 2x for HiDPI."""
    _ensure_application()
    data = QByteArray(icon_svg(name))
    renderer = QSvgRenderer(data)
    if not renderer.isValid():
        raise ValueError(f'invalid panel icon: {name}')
    icon = QIcon()
    for scale in (1, 2):
        edge = size * scale
        image = QImage(edge, edge, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        renderer.render(painter)
        painter.end()
        icon.addPixmap(QPixmap.fromImage(image), QIcon.Mode.Normal, QIcon.State.Off)
    return icon


def icon_button_size():
    return QSize(ICON_SIZE, ICON_SIZE)
