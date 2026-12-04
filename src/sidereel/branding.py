"""Shared Qt branding, loaded from installable package resources."""
from importlib.resources import as_file, files

from PyQt6.QtCore import QByteArray, QRectF, QSize, QSizeF, Qt
from PyQt6.QtGui import QFontDatabase, QIcon, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QSplashScreen


def asset_bytes(name):
    return files(__package__).joinpath('assets', name).read_bytes()


def svg_pixmap(name, width, *, square=False):
    renderer = QSvgRenderer(QByteArray(asset_bytes(name)))
    if square:
        size = QSize(width, width)
        content = renderer.viewBoxF().size()
        content.scale(QSizeF(size), Qt.AspectRatioMode.KeepAspectRatio)
    else:
        size = renderer.defaultSize()
        size.scale(width, width, Qt.AspectRatioMode.KeepAspectRatio)
        content = QSizeF(size)
    bounds = QRectF((size.width() - content.width()) / 2, (size.height() - content.height()) / 2,
                    content.width(), content.height())
    pixmap = QPixmap(size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter, bounds)
    painter.end()
    return pixmap


def app_icon():
    icon = QIcon()
    for size in (16, 20, 24, 32, 40, 48, 64, 128, 256):
        icon.addPixmap(svg_pixmap('sidereel-icon.svg', size, square=True))
    return icon


def register_fonts():
    """Qt falls back to DejaVu Sans/system sans if registration fails."""
    registered = []
    for name in ('JosefinSans-Regular.ttf', 'JosefinSans-Bold.ttf'):
        with as_file(files(__package__).joinpath('assets', name)) as path:
            registered.append(QFontDatabase.addApplicationFont(str(path)) >= 0)
    return all(registered)


def apply_branding(application):
    if not application.property('sidereelFontsRegistered'):
        register_fonts()
        application.setProperty('sidereelFontsRegistered', True)
    application.setWindowIcon(app_icon())


def create_splash():
    return QSplashScreen(svg_pixmap('sidereel-logo-splash.svg', 640))


STYLE = """
QWidget { background: #1E1A17; color: #F2E6CF; font-family: 'Josefin Sans', 'DejaVu Sans', sans-serif; font-size: 13px; }
QLabel[role='title'] { font-size: 42px; font-weight: 600; }
QLabel[role='heading'] { font-size: 24px; font-weight: 600; }
QLabel[role='subheading'] { font-size: 17px; font-weight: 600; }
QLabel[role='muted'] { color: #5E7C74; }
QLabel[role='notice'] { color: #B08D57; padding: 8px; }
QPushButton { background: #2E2722; border: 1px solid #B08D57; border-radius: 6px; padding: 7px 14px; }
QPushButton:hover { background: #5E7C74; border-color: #B08D57; }
QPushButton[primary='true'] { background: #B08D57; color: #1E1A17; border-color: #B08D57; font-weight: 600; }
QPushButton:disabled { color: #5E7C74; background: #2E2722; border-color: #5E7C74; }
QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox { background: #2E2722; border: 1px solid #B08D57; border-radius: 4px; padding: 7px; }
QComboBox::drop-down { width: 24px; border: none; }
QComboBox QAbstractItemView { background: #2E2722; selection-background-color: #D9822B; }
QListWidget { background: #2E2722; border: 1px solid #B08D57; border-radius: 6px; padding: 4px; }
QListWidget::item { padding: 8px; border-radius: 4px; }
QListWidget::item:selected { background: #D9822B; color: #F2E6CF; }
QTabWidget::pane { border: 0; }
QTabBar::tab { background: #2E2722; padding: 9px 12px; margin-right: 2px; }
QTabBar::tab:selected { background: #D9822B; color: #F2E6CF; }
QGroupBox { border: 1px solid #B08D57; border-radius: 6px; margin-top: 14px; padding-top: 12px; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; color: #F2E6CF; }
QScrollArea { border: none; }
QScrollBar:vertical { width: 10px; background: #1E1A17; }
QScrollBar::handle:vertical { background: #5E7C74; min-height: 30px; border-radius: 4px; }
QWidget#overlaySidebar { background: #2E2722; border-right: 1px solid #B08D57; }
QProgressBar { border: 1px solid #B08D57; border-radius: 4px; text-align: center; }
QProgressBar::chunk { background: #D9822B; }
QLabel[role='warning'] { color: #8C3B2E; }
QSlider::groove:horizontal { height: 6px; background: #B08D57; border-radius: 3px; }
QSlider::sub-page:horizontal { background: #D9822B; border-radius: 3px; }
QSlider::handle:horizontal { background: #F2E6CF; width: 12px; margin: -4px 0; border-radius: 6px; }
"""
