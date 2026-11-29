"""Experiment-first desktop application using native Qt controls and the shared solver."""
from collections import deque
from dataclasses import replace
from pathlib import Path
from uuid import uuid4
import sys
import time

import numpy as np
from matplotlib import get_data_path
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFontDatabase, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QStackedWidget, QVBoxLayout, QHBoxLayout,
    QScrollArea, QListWidget, QListWidgetItem, QTabWidget, QLineEdit,
    QFileDialog, QInputDialog, QMessageBox, QFormLayout, QGroupBox, QSpinBox, QDoubleSpinBox,
    QComboBox, QProgressBar, QCheckBox,
)

from .display_names import display_name
from .collisions import advance_prepared, mapped_selection
from .context import selection_context
from .core import System
from .data import AU_KM
from .desktop_panels import AUYR_TO_KMS, BodyCatalog, BodyInformation, BodyProperties, Dropdown, action, label, spin
from .experiments import ExperimentSession, capture_current_setup, custom_copy
from .history import MAX_HISTORY, StateFrame, relative_state
from .initialization import PreparedSystem, circular_relative_velocity, insert_body
from .jupiter_experiment import assumptions_text, comparison_readout, is_jupiter_experiment, matched_control, rock_report
from .model import InitialBody, TidalPolicy
from .persistence import load_setup, save_setup, setup_digest
from .playback import Playback
from .recording import Calculation, CalculationRequest
from .rendering import BACKGROUND, ACCENT, draw_system
from .scenarios import DESCRIPTIONS, JUPITER_RING, get_scenario
from .stellar_merger import outcome_text
from .templates import EXPERIMENTS, get_experiment, place_body, remove_body, update_body


def _overhead_vector(vector, dimension, height=0.):
    """Match a scene click to the system dimension.

    An overhead click names x and y. On a three-dimensional system the stored
    height is the value passed in, which is the reference height for a new
    position and zero for a manual velocity. This is scene authoring. Loading
    a planar recording does not come through here and is not padded.
    """
    array = np.asarray(vector, dtype=float).reshape(-1)
    if array.shape == (dimension,):
        return array
    if array.shape == (2,) and dimension == 3:
        return np.array([float(array[0]), float(array[1]), float(height)])
    raise ValueError('Placement needs a position with the same number of components as the system.')


def live_draft_body(prepared, spec, world, reference_id, *, circular, velocity, body_id):
    """World position in AU. Stored velocity stays relative until insertion adds the reference once."""
    if reference_id is not None and reference_id not in prepared.body_ids:
        raise ValueError('Choose an existing body to place this relative to.')
    dimension = int(prepared.system.r.shape[1])
    parent = prepared.body_ids.index(reference_id) if reference_id is not None else None
    parent_r = prepared.system.r[parent] if parent is not None else np.zeros(dimension)
    try:
        world = _overhead_vector(world, dimension, parent_r[2] if dimension == 3 else 0.)
    except ValueError:
        raise ValueError('Placement needs a finite position in the scene.') from None
    relative = world - parent_r
    if relative.shape != (dimension,) or not np.isfinite(relative).all():
        raise ValueError('Placement needs a finite position in the scene.')
    if circular:
        if parent is None:
            raise ValueError('Choose a body for the initial circular orbit.')
        velocity = circular_relative_velocity(relative, prepared.system.masses[parent], spec.mass)
    else:
        try:
            velocity = _overhead_vector(velocity, dimension, 0.)
        except ValueError:
            raise ValueError(f'Velocity must be {dimension} finite numbers (AU/year).') from None
    velocity = np.asarray(velocity, dtype=float)
    if velocity.shape != (dimension,) or not np.isfinite(velocity).all():
        raise ValueError(f'Velocity must be {dimension} finite numbers (AU/year).')
    return InitialBody(body_id, spec, tuple(float(component) for component in relative),
                       tuple(float(component) for component in velocity), reference_id)

STYLE = """
QWidget { background: #0d1725; color: #e7eff7; font-family: 'DejaVu Sans'; font-size: 13px; }
QLabel[role='title'] { font-size: 42px; font-weight: 600; }
QLabel[role='heading'] { font-size: 24px; font-weight: 600; }
QLabel[role='subheading'] { font-size: 17px; font-weight: 600; }
QLabel[role='muted'] { color: #a9bdd0; }
QLabel[role='notice'] { color: #dfbd80; padding: 8px; }
QPushButton { background: #1a2c40; border: 1px solid #31485f; border-radius: 6px; padding: 7px 14px; }
QPushButton:hover { background: #28445c; border-color: #80cfcb; }
QPushButton[primary='true'] { background: #83d6cc; color: #10212c; border-color: #83d6cc; font-weight: 600; }
QPushButton:disabled { color: #6f8192; background: #152131; border-color: #223246; }
QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox { background: #142437; border: 1px solid #344b62; border-radius: 4px; padding: 7px; }
QComboBox::drop-down { width: 24px; border: none; }
QComboBox QAbstractItemView { background: #1a2c40; selection-background-color: #315b69; }
QListWidget { background: #111e2e; border: 1px solid #263d52; border-radius: 6px; padding: 4px; }
QListWidget::item { padding: 8px; border-radius: 4px; }
QListWidget::item:selected { background: #294e5e; color: #dbfffa; }
QTabWidget::pane { border: 0; }
QTabBar::tab { background: #142437; padding: 9px 12px; margin-right: 2px; }
QTabBar::tab:selected { background: #294e5e; color: #b0f1e7; }
QGroupBox { border: 1px solid #2a4055; border-radius: 6px; margin-top: 14px; padding-top: 12px; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; color: #b4c8d9; }
QScrollArea { border: none; }
QScrollBar:vertical { width: 10px; background: #101c2b; }
QScrollBar::handle:vertical { background: #355269; min-height: 30px; border-radius: 4px; }
QWidget#overlaySidebar { background: #101c2c; border-right: 1px solid #31485f; }
QProgressBar { border: 1px solid #31485f; border-radius: 4px; text-align: center; }
QProgressBar::chunk { background: #416f75; }
"""


def scrollable(widget):
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(widget)
    return scroll


class FullWindowWorkspace(QWidget):
    """Scene canvas fills the page. The sidebar and menu sit over that canvas."""

    def __init__(self):
        super().__init__()
        self.canvas = None
        self.sidebar = None
        self.menu_button = None
        self.sidebar_width = 392

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.place_overlay()

    def place_overlay(self):
        if self.canvas is None:
            return
        # Same rectangle when the sidebar opens or closes, so the view is not resized.
        if self.canvas.geometry() != self.rect():
            self.canvas.setGeometry(self.rect())
        self.canvas.lower()
        if self.sidebar is not None:
            self.sidebar.setGeometry(0, 0, self.sidebar_width, max(self.height(), 1))
            self.sidebar.raise_()
        if self.menu_button is not None:
            shown = self.sidebar is not None and self.sidebar.isVisible()
            self.menu_button.setGeometry(self.sidebar_width + 10 if shown else 12, 12, 108, 36)
            self.menu_button.raise_()


class Observatory(QMainWindow):
    def __init__(self):
        super().__init__()
        application = QApplication.instance()
        if application is not None:
            application.setApplicationName('Sidereel')
            application.setOrganizationName('Sidereel')
        # Matplotlib already ships this font, including in the frozen bundle.
        # Loading it explicitly also supports machines without system fonts.
        if 'DejaVu Sans' not in QFontDatabase.families():
            QFontDatabase.addApplicationFont(str(Path(get_data_path())/'fonts/ttf/DejaVuSans.ttf'))
        self.setWindowTitle('Sidereel')
        self.resize(1440, 940)
        self.setMinimumSize(960, 680)
        self.setStyleSheet(STYLE)
        self.session = None
        self.original_setup = None
        self.selected_id = None
        self.running = False
        self.editing = True
        self.dirty = False
        self.saved_digest = None
        self.initial_path = None
        self.pending_body = None
        self.live_draft = None
        self.live_tip = None
        self._live_anchor = None
        self._live_preview_v = None
        self._resume_on_cancel = False
        self._refreshing_motion = False
        self.calculation = None
        self.playback = None
        self.undo_stack = []
        self.history = deque(maxlen=MAX_HISTORY)
        self._drag = None
        self.following = False
        self.planetary_id = None
        self.pending_time = 0.
        self.last_tick = time.monotonic()
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.menu_page = self.make_menu()
        self.library_page = self.make_library()
        self.workspace = self.make_workspace()
        for page in (self.menu_page, self.library_page, self.workspace):
            self.stack.addWidget(page)
        self.stack.setCurrentWidget(self.menu_page)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        QShortcut(QKeySequence('Escape'), self, activated=self.cancel_interaction)
        QShortcut(QKeySequence.StandardKey.Save, self, activated=self.save_dialog)
        self.menu_shortcut = QShortcut(QKeySequence('M'), self)
        self.menu_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.menu_shortcut.activated.connect(self.toggle_sidebar)
        QApplication.instance().focusChanged.connect(self._sync_menu_shortcut)

    def make_menu(self):
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.addStretch()
        card = QWidget()
        card.setMinimumWidth(560)
        card.setMaximumWidth(590)
        layout = QVBoxLayout(card)
        layout.setSpacing(20)
        layout.addWidget(label('PHYSICS EXPERIMENTS', 'muted'))
        layout.addWidget(label('Sidereel', 'title'))
        layout.addWidget(label('Choose a prepared experiment. Run it, change it, and see what happens.', 'subheading'))
        layout.addSpacing(12)
        self.choose_button = action('Choose experiment', self.show_library, primary=True)
        self.choose_button.setMinimumHeight(54)
        self.load_button = action('Load saved experiment', self.load_dialog)
        self.load_button.setMinimumHeight(54)
        layout.addWidget(self.choose_button)
        layout.addWidget(self.load_button)
        layout.addWidget(label('The Solar System is the usual starting point. Binary-star merger is a separate two-star experiment.', 'muted'))
        self.menu_error = label('', 'notice')
        layout.addWidget(self.menu_error)
        outer.addWidget(card, alignment=Qt.AlignmentFlag.AlignHCenter)
        outer.addStretch()
        return page

    def make_library(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(55, 40, 55, 40)
        layout.setSpacing(22)
        layout.addWidget(action('‹ Starting menu', lambda: self.stack.setCurrentWidget(self.menu_page)))
        layout.addWidget(label('Choose an experiment', 'title'))
        layout.addWidget(label('Prepared starting points you can run unchanged or make your own.', 'subheading'))
        row = QHBoxLayout()
        self.experiment_list = QListWidget()
        self.experiment_list.setMinimumWidth(280)
        for kind, key, title, description, observe in self._library_entries():
            item = QListWidgetItem(title)
            item.setData(Qt.ItemDataRole.UserRole, (kind, key, description, observe))
            self.experiment_list.addItem(item)
        row.addWidget(self.experiment_list, 1)
        details = QWidget()
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(30, 20, 30, 20)
        self.experiment_title = label('', 'heading')
        self.experiment_description = label('', 'subheading')
        self.experiment_observe = label('', 'muted')
        for widget in (self.experiment_title, self.experiment_description, self.experiment_observe):
            details_layout.addWidget(widget)
        details_layout.addStretch()
        self.open_button = action('Open frozen starting setup', self.open_selected, primary=True)
        details_layout.addWidget(self.open_button)
        row.addWidget(details, 2)
        layout.addLayout(row, 1)
        self.experiment_list.currentRowChanged.connect(self.describe_experiment)
        self.experiment_list.itemDoubleClicked.connect(lambda item: self.open_selected())
        self.experiment_list.setCurrentRow(0)
        return page

    def _library_entries(self):
        entries = [('template', item.key, item.title, item.description, item.observe) for item in EXPERIMENTS]
        scenario = get_scenario(JUPITER_RING)
        entries.append(('scenario', JUPITER_RING, scenario.name, DESCRIPTIONS[JUPITER_RING],
            'Inspect the Sun, Jupiter, and the seeded ring, then calculate or run. '
            'Gravity produces the motion. The ring is not steered toward a target.'))
        return entries

    def describe_experiment(self, index):
        item = self.experiment_list.item(index)
        if item is None:
            return
        _kind, _key, description, observe = item.data(Qt.ItemDataRole.UserRole)
        self.experiment_title.setText(item.text())
        self.experiment_description.setText(description)
        self.experiment_observe.setText(observe)

    def make_workspace(self):
        page = FullWindowWorkspace()
        self.figure = Figure(figsize=(10, 8), facecolor=BACKGROUND)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setParent(page)
        self.canvas.setMinimumSize(0, 0)
        self.ax = self.figure.add_axes((0, 0, 1, 1))
        for event, callback in [('button_press_event', self.on_press), ('motion_notify_event', self.on_motion),
                                ('button_release_event', self.on_release), ('scroll_event', self.on_scroll)]:
            self.canvas.mpl_connect(event, callback)
        self.canvas.mpl_connect('resize_event', lambda event: self.refresh_scene())

        self.sidebar = QWidget(page)
        self.sidebar.setObjectName('overlaySidebar')
        self.sidebar.setAccessibleName('Observatory controls')
        self.sidebar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        side = QVBoxLayout(self.sidebar)
        side.setContentsMargins(0, 0, 0, 0)
        content = QWidget()
        form = QVBoxLayout(content)
        form.setContentsMargins(12, 12, 12, 16)
        form.setSpacing(8)
        navigation = QHBoxLayout()
        navigation.addWidget(action('Starting menu', self.show_menu))
        form.addLayout(navigation)
        self.save_initial_button = action('Save initial setup', self.save_dialog)
        self.save_current_button = action('Save current state as new setup', self.save_current_dialog)
        form.addWidget(self.save_initial_button)
        form.addWidget(self.save_current_button)
        self.heading_label = label('', 'heading')
        self.heading_label.setAccessibleName('Scenario name')
        form.addWidget(self.heading_label)
        self.name_field = QLineEdit()
        self.name_field.setPlaceholderText('Experiment name')
        self.name_field.editingFinished.connect(self.rename_experiment)
        form.addWidget(self.name_field)
        self.time_readout = label('', 'muted')
        self.time_readout.setAccessibleName('Simulated time')
        form.addWidget(self.time_readout)
        self.mode_label = label('Starting setup', 'subheading')
        form.addWidget(self.mode_label)
        self.notice = label('Choose an experiment to begin.', 'notice')
        form.addWidget(self.notice)
        self.confirm_insertion_button = action('Confirm insertion', self.confirm_live_insertion, primary=True)
        self.confirm_insertion_button.setVisible(False)
        form.addWidget(self.confirm_insertion_button)
        controls = QHBoxLayout()
        self.run_button = action('Run', self.toggle_run, primary=True)
        self.step_button = action('Step', self.step_once)
        self.reset_button = action('Reset', self.reset_run)
        controls.addWidget(self.run_button)
        controls.addWidget(self.step_button)
        controls.addWidget(self.reset_button)
        form.addLayout(controls)
        speed_row = QHBoxLayout()
        speed_row.addWidget(label('Simulated years per second', 'muted'))
        self.speed = spin(.5, .0001, 1000, 4)
        self.speed.valueChanged.connect(self.sync_time_readout)
        speed_row.addWidget(self.speed)
        form.addLayout(speed_row)
        view_row = QHBoxLayout()
        self.fit_button = action('Fit view', self.fit_view)
        self.follow_button = action('Follow selected', self.toggle_follow)
        view_row.addWidget(self.fit_button)
        view_row.addWidget(self.follow_button)
        form.addLayout(view_row)
        self.rotating_button = action('Rotating view', self.toggle_rotating_view)
        self.control_button = action('Matched no-Jupiter run', self.prepare_matched_control)
        form.addWidget(self.rotating_button)
        form.addWidget(self.control_button)
        self.assumptions = label('', 'muted')
        self.assumptions.setVisible(False)
        self.rotating_button.setVisible(False)
        self.control_button.setVisible(False)
        form.addWidget(self.assumptions)
        self.system_view_button = action('Return to system view', self.open_system_view)
        form.addWidget(self.system_view_button)
        self.arrows_checkbox = QCheckBox('Starting velocities')
        self.arrows_checkbox.setChecked(True)
        self.arrows_checkbox.toggled.connect(lambda: self.refresh_scene())
        form.addWidget(self.arrows_checkbox)
        form.addWidget(label('Bodies', 'muted'))
        self.body_list = QListWidget()
        self.body_list.setMinimumHeight(120)
        self.body_list.setMaximumHeight(200)
        self.body_list.currentItemChanged.connect(self.select_list_body)
        form.addWidget(self.body_list)
        self.tabs = QTabWidget()
        self.inspection = QWidget()
        inspection_layout = QVBoxLayout(self.inspection)
        self.body_information = BodyInformation()
        inspection_layout.addWidget(self.body_information)
        self.context_label = label('Select a body in the scene or the list to inspect it.', 'muted')
        inspection_layout.addWidget(self.context_label)
        self.focus_button = action('Focus selected and its orbiting bodies', self.focus_selected)
        inspection_layout.addWidget(self.focus_button)
        self.planetary_button = action('Open planetary view', self.open_planetary_view)
        inspection_layout.addWidget(self.planetary_button)
        self.remove_button = action('Remove selected body', self.remove_selected)
        inspection_layout.addWidget(self.remove_button)
        inspection_layout.addStretch()
        self.catalog = BodyCatalog()
        self.catalog.add_requested.connect(self.begin_placement)
        self.catalog.type_combo.currentTextChanged.connect(self.sync_catalog_references)
        self.catalog.motion_combo.currentIndexChanged.connect(self.refresh_live_motion)
        self.catalog.reference_combo.currentIndexChanged.connect(self.refresh_live_motion)
        self.catalog.speed.valueChanged.connect(self.refresh_live_motion)
        self.catalog.direction.valueChanged.connect(self.refresh_live_motion)
        self.catalog.custom_check.toggled.connect(self.refresh_live_motion)
        self.catalog.custom_kind.currentIndexChanged.connect(self.refresh_live_motion)
        for field in (self.catalog.custom_name, self.catalog.custom_mass, self.catalog.custom_radius, self.catalog.custom_temperature):
            field.editingFinished.connect(self.refresh_live_motion)
        self.properties = BodyProperties()
        self.properties.apply_requested.connect(self.apply_properties)
        self.tabs.addTab(scrollable(self.inspection), 'Inspect')
        for panel, button, title in [(self.catalog, self.catalog.add_button, 'Add body'),
                                      (self.properties, self.properties.apply_button, 'Edit body')]:
            tab = QWidget()
            content_layout = QVBoxLayout(tab)
            content_layout.setContentsMargins(0, 0, 0, 0)
            content_layout.addWidget(scrollable(panel), 1)
            content_layout.addWidget(button)
            self.tabs.addTab(tab, title)
        form.addWidget(self.tabs)
        self.edit_button = action('Edit starting setup', self.edit_starting_setup)
        form.addWidget(self.edit_button)
        edits = QHBoxLayout()
        self.undo_button = action('Undo edit', self.undo_edit)
        self.original_button = action('Restore original', self.restore_original)
        edits.addWidget(self.undo_button)
        edits.addWidget(self.original_button)
        form.addLayout(edits)
        collision = QHBoxLayout()
        collision.addWidget(label('Collisions', 'muted'))
        self.collision_mode = Dropdown()
        self.collision_mode.addItem('None', 'none')
        self.collision_mode.addItem('Perfect merge', 'perfect_merge')
        self.collision_mode.addItem('Speed and angle', 'speed_angle')
        self.collision_mode.addItem('Ignore contact', 'ignore')
        self.collision_mode.addItem('Stop on contact', 'stop_on_contact')
        collision.addWidget(self.collision_mode, 1)
        self.collision_button = action('Apply collisions + reset', self.apply_collision_mode)
        collision.addWidget(self.collision_button)
        form.addLayout(collision)
        self.tides_check = QCheckBox('Tidal dissipation on close passes')
        form.addWidget(self.tides_check)
        self.collision_note = label(
            'Choose none, perfect merge, or speed and angle, and whether close passes lose tidal energy, then apply. '
            'Applying resets to the starting setup and keeps earlier recordings. '
            'Tidal dissipation is off unless checked. It is not part of a collision rule. '
            'Perfect merge keeps one remnant and is not a general collision law. '
            'Speed and angle merges, grazes, or fragments from impact speed and angle. '
            'Contact with a star is logged as unmodeled and the run continues. Marker overlap is not a physical collision.',
            'muted')
        form.addWidget(self.collision_note)
        form.addWidget(self.make_calculation_controls())
        recordings = QHBoxLayout()
        recordings.addWidget(label('Recorded results', 'muted'))
        self.result_combo = Dropdown()
        self.result_combo.setMinimumContentsLength(16)
        self.result_combo.currentIndexChanged.connect(self.select_recording)
        self.result_combo.activated.connect(self.select_recording)
        recordings.addWidget(self.result_combo, 1)
        form.addLayout(recordings)
        self.comparison_label = label('', 'muted')
        self.comparison_label.setAccessibleName('Matched comparison')
        form.addWidget(self.comparison_label)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        form.addWidget(self.progress)
        self.sidebar_scroll = scrollable(content)
        self.sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side.addWidget(self.sidebar_scroll)

        self.menu_button = action('Menu', self.toggle_sidebar)
        self.menu_button.setParent(page)
        self.menu_button.setAccessibleName('Menu')
        self.menu_button.setAccessibleDescription('Hide the control sidebar')
        page.canvas = self.canvas
        page.sidebar = self.sidebar
        page.menu_button = self.menu_button
        page.place_overlay()
        return page

    def make_calculation_controls(self):
        group = QGroupBox('Calculate a recording')
        group.setCheckable(True)
        group.setChecked(False)
        outer = QVBoxLayout(group)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.addWidget(label('Calculate from the starting setup, then play the saved samples. Recordings stay in this session.', 'muted'))
        row = QHBoxLayout()
        self.duration = spin(1, .000001, 1e6, 6)
        self.stride = QSpinBox()
        self.stride.setRange(1, 1000000)
        self.stride.setValue(10)
        self.memory_budget = QSpinBox()
        self.memory_budget.setRange(1, 16384)
        self.memory_budget.setValue(256)
        for text, widget in [('Years', self.duration), ('Sample every N steps', self.stride), ('Budget (MiB)', self.memory_budget)]:
            form = QFormLayout()
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
            form.addRow(text, widget)
            row.addLayout(form)
        self.calculate_button = action('Calculate', self.start_calculation)
        row.addWidget(self.calculate_button)
        content_layout.addLayout(row)
        outer.addWidget(content)
        content.setVisible(False)
        group.toggled.connect(content.setVisible)
        return group

    @property
    def setup(self):
        return self.session.initial_setup if self.session else None

    @property
    def prepared(self):
        return self.session.prepared

    def tell(self, text):
        self.notice.setText(str(text))
        self.menu_error.setText(str(text))

    def confirm_leave(self):
        if not self.dirty:
            return True
        answer = QMessageBox.question(self, 'Unsaved experiment', 'Save your edited starting setup before leaving?',
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Save:
            return self.save_dialog()
        return answer == QMessageBox.StandardButton.Discard

    def show_menu(self):
        if not self.confirm_leave():
            return
        self.stop_activity()
        self.cancel_interaction()
        self.stack.setCurrentWidget(self.menu_page)
        self.setWindowTitle('Observatory')
        self.menu_error.setText('')
        self._sync_menu_shortcut(None, QApplication.focusWidget())

    def show_library(self):
        self.stack.setCurrentWidget(self.library_page)

    def open_selected(self):
        item = self.experiment_list.currentItem()
        if item is None:
            return
        kind, key, *_rest = item.data(Qt.ItemDataRole.UserRole)
        if kind == 'scenario':
            self.install_experiment(get_scenario(key))
        else:
            self.open_experiment(key)

    def open_experiment(self, key):
        self.install_experiment(get_experiment(key))

    def install_experiment(self, setup):
        # Construct and validate before replacing any active work.
        session = ExperimentSession(setup)
        self.stop_activity()
        self.session, self.original_setup = session, setup
        self.saved_digest = setup_digest(setup)
        self.initial_path = None
        self.selected_id = None
        self.editing, self.dirty = True, False
        self.pending_body = None
        self.live_draft = None
        self.live_tip = None
        self._live_anchor = None
        self._live_preview_v = None
        self._resume_on_cancel = False
        self._refreshing_motion = False
        self.canvas.unsetCursor()
        self.following = False
        self.planetary_id = None
        self.undo_stack.clear()
        self.playback = self.calculation = None
        self.result_combo.blockSignals(True)
        self.result_combo.clear()
        self.result_combo.blockSignals(False)
        self.name_field.setText(setup.name)
        self.stack.setCurrentWidget(self.workspace)
        self.history = deque([StateFrame.capture(self.prepared)], maxlen=MAX_HISTORY)
        self.create_scene()
        self.refresh_bodies()
        self._show_collision_mode()
        self.sync_controls()
        self.tell(setup.provenance.get('observe') or setup.provenance.get('description')
                  or 'Frozen starting setup. Run it, or select a body to edit.')

    def create_scene(self):
        self.scene = draw_system(self.ax, self.prepared, self.history)
        self.scene.heading.set_position((.025, .97))
        self.scene.guide_note.set_visible(False)
        self.scene.trail_info.set_position((.025, .10))
        self.context_orbits = LineCollection([], colors='#537f91', linewidths=.85, alpha=.7, zorder=1.8)
        self.ax.add_collection(self.context_orbits)
        self.context_points = self.ax.scatter([], [], marker='D', s=65, facecolors='none', edgecolors='#c6a9ed', zorder=4)
        self.context_names = [self.ax.annotate(text, (0, 0), xytext=(8, 7), textcoords='offset points',
            color='#c6a9ed', fontsize=9, zorder=8) for text in ('L4', 'L5')]
        self.context_note = self.ax.text(.025, .06, '', transform=self.ax.transAxes, fontsize=8, color='#b0bbd2', zorder=10)
        self.preview_marker, = self.ax.plot([], [], 'o', markerfacecolor='none', markeredgecolor=ACCENT, markersize=20, zorder=20)
        self.velocity_artists = []
        self.refresh_scene()

    def refresh_bodies(self):
        self.body_list.blockSignals(True)
        self.body_list.clear()
        for key, spec in zip(self.prepared.body_ids, self.prepared.body_specs):
            if key not in self.visible_body_ids():
                continue
            name = spec.name if spec.kind != 'particle' else 'Test particle '+key.rsplit(':', 1)[-1]
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.body_list.addItem(item)
            if key == self.selected_id:
                self.body_list.setCurrentItem(item)
        self.body_list.blockSignals(False)
        self.sync_catalog_references()
        self.refresh_inspection()

    def sync_catalog_references(self):
        if self.session:
            self.catalog.set_references(self.prepared, self.selected_id)

    def select_list_body(self, item, previous):
        self.select_body(item.data(Qt.ItemDataRole.UserRole) if item else None)

    def select_body(self, body_id):
        self.selected_id = body_id if body_id in self.visible_body_ids() else None
        self.refresh_inspection()
        self.sync_catalog_references()
        self.sync_controls()
        self.refresh_scene()

    def refresh_inspection(self, update_editor=True):
        present = self.selected_id in self.prepared.body_ids
        self.body_information.setVisible(present)
        self.focus_button.setEnabled(present)
        self.planetary_button.setEnabled(present and self.planetary_id is None and
            self.prepared.body_specs[self.prepared.body_ids.index(self.selected_id)].kind == 'planet')
        self.follow_button.setEnabled(present)
        if not present:
            self.context_label.setText('The selected body is absent from this state.' if self.selected_id else
                                       'Select a body in the scene or the list to inspect it.')
            return
        i = self.prepared.body_ids.index(self.selected_id)
        spec = self.prepared.body_specs[i]
        self.body_information.set_spec(spec)
        reference = self.prepared.reference_ids[i]
        if spec.kind == 'moon':
            text = self._moon_inspection(self.selected_id)
        else:
            text = 'No parent is assigned.'
            if reference in self.prepared.body_ids:
                j = self.prepared.body_ids.index(reference)
                distance = np.linalg.norm(self.prepared.system.r[i]-self.prepared.system.r[j])
                speed = np.linalg.norm(self.prepared.system.v[i]-self.prepared.system.v[j])*AUYR_TO_KMS
                text = f'Relative to {self.prepared.body_specs[j].name}\nSeparation: {distance:,.6g} AU\nSpeed: {speed:,.6g} km/s'
        children = sum(ref == self.selected_id for ref in self.prepared.reference_ids)
        text += f'\nOrbiting bodies in this setup: {children}'
        text += '\nOrbit curves are instantaneous two-body estimates.'
        if self.editing:
            text += '\nDrag the selected arrowhead to edit its starting motion.'
        self.context_label.setText(text)
        body = next((b for b in self.setup.bodies if b.id == self.selected_id), None)
        if body and update_editor:
            self.properties.set_body(body)

    def sync_controls(self):
        if not self.session:
            return
        calculating = self.calculation is not None and not self.calculation.done
        placing = self.pending_body is not None
        can_edit = self.editing and not calculating and not placing
        authored = any(b.id == self.selected_id for b in self.setup.bodies)
        # Add stays available during a live run. Property edits stay on the frozen starting setup.
        self.tabs.setTabEnabled(1, self.playback is None and not calculating and not (placing and self.editing))
        self.tabs.setTabEnabled(2, can_edit and authored)
        self.confirm_insertion_button.setVisible(self.live_draft is not None)
        self.remove_button.setEnabled(can_edit and authored and len(self.setup.bodies) > 1)
        self.edit_button.setEnabled(not calculating and not placing)
        self.edit_button.setText('Editing starting setup' if self.editing else 'Edit starting setup')
        self.undo_button.setEnabled(can_edit and bool(self.undo_stack))
        self.original_button.setEnabled(not calculating and not placing)
        self.name_field.setEnabled(can_edit)
        self.run_button.setEnabled(not calculating and not placing)
        self.step_button.setEnabled(not calculating and not placing)
        self.reset_button.setEnabled(not calculating and not placing)
        self.save_initial_button.setEnabled(not calculating and not placing)
        self.save_current_button.setEnabled(not calculating and not placing)
        self.collision_mode.setEnabled(not calculating and not placing)
        self.collision_button.setEnabled(not calculating and not placing)
        self.tides_check.setEnabled(not calculating and not placing)
        if self.setup.tides.enabled and self.setup.collision_mode == 'none':
            tide_line = f'Tidal dissipation is on ({self.setup.tides.version}). '
        elif self.setup.tides.enabled:
            tide_line = 'Tidal dissipation is on for a close pass that does not become a contact. '
        else:
            tide_line = 'Tidal dissipation is off. '
        self.collision_note.setText(
            f'Active collision mode: {self.setup.collision_mode}. {tide_line}'
            'Apply collisions + reset rebuilds the starting setup, stores the tide checkbox, and keeps earlier recordings. '
            'Perfect merge keeps one remnant and is not a general collision law. '
            'Speed and angle merges below mutual escape, grazes a fast wide impact, and fragments a fast closer impact. '
            'Contact with a star is logged as unmodeled and the run continues. Marker overlap is not a physical collision.')
        self.calculate_button.setEnabled(not placing)
        self.calculate_button.setText('Cancel calculation' if calculating else 'Calculate')
        if self.running:
            run_text = 'Pause'
        elif self.playback:
            run_text = 'Play recording'
        elif self.editing:
            run_text = 'Run'
        else:
            run_text = 'Resume'
        self.run_button.setText(run_text)
        self.step_button.setText('Next sample' if self.playback else 'Step')
        self.follow_button.setText('Stop following' if self.following else 'Follow selected')
        self.sync_time_readout()
        self.mode_label.setText('Calculating…' if calculating else 'Recorded result' if self.playback else
            'Starting setup · frozen' if self.editing else 'Running' if self.running else 'Paused')
        self.arrows_checkbox.setEnabled(self.editing)
        self.progress.setVisible(calculating)
        self.result_combo.setEnabled(not calculating and not placing and bool(self.session.recordings))
        self.system_view_button.setVisible(self.planetary_id is not None)
        ring = is_jupiter_experiment(self.setup)
        self.rotating_button.setVisible(ring)
        self.control_button.setVisible(ring)
        self.assumptions.setVisible(ring)
        self.comparison_label.setText(self._matched_summary())
        if ring:
            self.assumptions.setText(assumptions_text(self.setup))
            reason = self.scene.rotating_reason
            self.rotating_button.setEnabled(not calculating and not placing and not reason)
            self.rotating_button.setText('Rotating unavailable' if reason else
                'Ordinary view' if self.scene.frame_mode == 'rotating' else 'Rotating view')
            self.control_button.setEnabled(not calculating and not placing and not reason)

    def sync_time_readout(self, *_args):
        if not self.session:
            return
        self.heading_label.setText(self.setup.name)
        if self.stack.currentWidget() is self.workspace:
            self.setWindowTitle(self.setup.name)
        outcome = outcome_text(self.prepared)
        self.time_readout.setText(
            f'{self.prepared.system.time:,.3f} elapsed simulated years\n'
            f'{self.speed.value():.4g} simulated years per second'
            + (f'\n{outcome}' if outcome else ''))

    def _sync_menu_shortcut(self, _old, new):
        if not hasattr(self, 'menu_shortcut'):
            return
        typing = isinstance(new, (QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox))
        self.menu_shortcut.setEnabled(self.stack.currentWidget() is self.workspace and not typing)

    def toggle_sidebar(self):
        """Cover or reveal the existing scene. The canvas rectangle and camera stay put."""
        if self.stack.currentWidget() is not self.workspace:
            return
        self.sidebar.setVisible(not self.sidebar.isVisible())
        self.menu_button.setAccessibleDescription(
            'Hide the control sidebar' if self.sidebar.isVisible() else 'Show the control sidebar')
        self.workspace.place_overlay()

    def visible_body_ids(self):
        if self.planetary_id is None:
            return set(self.prepared.body_ids)
        return {self.planetary_id, *(key for key, spec, ref in zip(
            self.prepared.body_ids, self.prepared.body_specs, self.prepared.reference_ids)
            if ref == self.planetary_id and spec.kind == 'moon')}

    def open_planetary_view(self):
        if self.selected_id not in self.prepared.body_ids:
            return
        index = self.prepared.body_ids.index(self.selected_id)
        if self.prepared.body_specs[index].kind != 'planet':
            return
        self.planetary_id = self.selected_id
        self.scene.origin_id = self.planetary_id
        self.scene.set_frame_mode('sun-relative')
        self.following = False
        self.refresh_bodies()
        self.fit_view()
        self.sync_controls()

    def open_system_view(self):
        self.planetary_id = None
        self.scene.origin_id = next((key for key, spec in zip(self.prepared.body_ids, self.prepared.body_specs)
                                     if spec.kind == 'star'), self.prepared.body_ids[0])
        self.scene.set_frame_mode('sun-relative')
        self.following = False
        self.refresh_bodies()
        self.fit_view()
        self.sync_controls()

    def refresh_scene(self):
        if not self.session or not hasattr(self, 'scene'):
            return
        if self.planetary_id is not None and self.planetary_id not in self.prepared.body_ids:
            self.planetary_id = None
            self.scene.origin_id = next((key for key, spec in zip(self.prepared.body_ids, self.prepared.body_specs)
                                         if spec.kind == 'star'), self.prepared.body_ids[0])
            self.refresh_bodies()
            self.sync_controls()
        self.scene.update(self.prepared, self.history)
        self.scene.select(self.selected_id)
        visible = self.visible_body_ids()
        for key, artist in self.scene.artists_by_id.items():
            artist.set_visible(artist.get_visible() and key in visible)
            self.scene.labels_by_id[key].set_visible(self.scene.labels_by_id[key].get_visible() and key in visible)
        for key, trail in self.scene.trails_by_id.items():
            trail.set_visible(trail.get_visible() and key in visible)
        self.scene.highlight.set_visible(self.selected_id in self.prepared.body_ids)
        particle_rows = [i for i, (key, spec) in enumerate(zip(self.prepared.body_ids, self.prepared.body_specs))
                         if spec.kind == 'particle' and key in visible]
        self.scene.particles.set_offsets(self.scene.positions[particle_rows] if particle_rows else np.empty((0, 2)))
        self.scene.particles.set_visible(bool(particle_rows))
        # Other experiments keep selection-scoped guides. The Sun–Jupiter ring
        # also draws hollow equilateral guides so rocks can be seen against them.
        show_ring = is_jupiter_experiment(self.setup) and self.planetary_id is None
        if not show_ring:
            self.scene.reference_guides.set_visible(False)
            self.scene.guide_note.set_visible(False)
            for item in self.scene.guide_labels:
                item.set_visible(False)
        frame = StateFrame.capture(self.prepared)
        context = selection_context(frame, self.planetary_id or self.selected_id)
        self.context_orbits.set_segments([self.scene.world_to_display(curve) for curve in context.orbits.values()])
        ring_guides = show_ring and self.scene.reference_guides.get_visible()
        points = (self.scene.world_to_display(context.guides)
                  if self.planetary_id is None and len(context.guides) and not ring_guides else np.empty((0, 2)))
        self.context_points.set_offsets(points)
        self.context_points.set_visible(bool(len(points)))
        for index, item in enumerate(self.context_names):
            item.set_visible(bool(len(points)))
            if len(points):
                item.xy = points[index]
                item.set_text(context.guide_labels[index])
        text = ''
        if context.pair and self.planetary_id is None:
            names = [frame.body_specs[frame.body_ids.index(key)].name for key in context.pair]
            if context.guide_labels == ('L4', 'L5'):
                text = ' – '.join(names)+': L4/L5 geometric guides (ideal circular model).'
            else:
                text = ' – '.join(names)+': geometric guides; no direction of revolution.'
        if context.orbits:
            text += '\nOrbit curves: instantaneous two-body estimates, not predicted trajectories.'
        self.context_note.set_text(text.strip())
        if self.planetary_id is not None:
            self.scene.heading.set_text(self.prepared.body_specs[self.prepared.body_ids.index(self.planetary_id)].name+
                ' planetary view · planet-relative / inertial axes')
        self.draw_starting_velocities()
        if not self.editing:
            self.refresh_inspection(update_editor=False)
        follow_id = self.planetary_id or self.selected_id
        self.sync_time_readout()
        if self.following and follow_id in self.prepared.body_ids:
            point = self.scene.positions[self.prepared.body_ids.index(follow_id)]
            width, height = np.ptp(self.ax.get_xlim()), np.ptp(self.ax.get_ylim())
            self.ax.set_xlim(point[0]-width/2, point[0]+width/2)
            self.ax.set_ylim(point[1]-height/2, point[1]+height/2)
        report = rock_report(self.setup, self.prepared, self.selected_id, self.scene)
        if report and report not in self.context_label.text():
            self.context_label.setText(self.context_label.text()+'\n'+report)
        summary = self._matched_summary()
        self.comparison_label.setText(summary)
        if summary and self.playback is not None and summary not in self.scene.result_info.get_text():
            self.scene.result_info.set_text(self.scene.result_info.get_text()+'\n'+summary)
        self.canvas.draw_idle()

    def draw_starting_velocities(self):
        for artist in self.velocity_artists:
            artist.remove()
        self.velocity_artists.clear()
        self.velocity_tips = {}
        if self.editing and self.arrows_checkbox.isChecked():
            self._draw_setup_velocities()
        self._draw_live_arrow()

    def _draw_setup_velocities(self):
        for i, (key, spec, reference) in enumerate(zip(self.prepared.body_ids, self.prepared.body_specs, self.prepared.reference_ids)):
            if key not in self.visible_body_ids():
                continue
            if spec.kind == 'particle' and key != self.selected_id:
                continue
            parent = self.prepared.body_ids.index(reference) if reference in self.prepared.body_ids else None
            velocity = self.prepared.system.v[i]-(self.prepared.system.v[parent] if parent is not None else 0)
            displayed = np.asarray(self.scene.transform.vectors(velocity), dtype=float)
            anchor = self.scene.positions[i]
            tip = self.ax.transData.inverted().transform(self.ax.transData.transform(anchor)+displayed*12)
            arrow = FancyArrowPatch(anchor, tip, arrowstyle='->', mutation_scale=11,
                color=ACCENT if key == self.selected_id else '#6593a5', linewidth=1.1, zorder=9)
            self.ax.add_patch(arrow)
            self.velocity_artists.append(arrow)
            self.velocity_tips[key] = tip

    def _draw_live_arrow(self):
        self.live_tip = None
        self._live_anchor = None
        if self.live_draft is None:
            self.catalog.draft_readout.setText('')
            return
        draft = self.live_draft
        parent = self.prepared.body_ids.index(draft.reference_id) if draft.reference_id in self.prepared.body_ids else None
        world = np.asarray(draft.r, dtype=float)+(self.prepared.system.r[parent] if parent is not None else 0.)
        anchor = np.asarray(self.scene.world_to_display(world), dtype=float)
        velocity = np.asarray(self._live_preview_v if self._live_preview_v is not None else draft.v, dtype=float)
        shown = velocity[:2] if velocity.shape[-1] == 3 else velocity
        tip = anchor if np.linalg.norm(shown) == 0 else self.ax.transData.inverted().transform(
            self.ax.transData.transform(anchor)+shown*12.)
        if np.linalg.norm(shown) > 0:
            arrow = FancyArrowPatch(anchor, tip, arrowstyle='->', mutation_scale=14, color=ACCENT, linewidth=1.6, zorder=21)
            self.ax.add_patch(arrow)
            self.velocity_artists.append(arrow)
        self.preview_marker.set_data([anchor[0]], [anchor[1]])
        self._live_anchor, self.live_tip = anchor, np.asarray(tip, dtype=float)
        self._describe_live_draft(velocity)

    def _describe_live_draft(self, velocity):
        draft = self.live_draft
        if draft.reference_id in self.prepared.body_ids:
            index = self.prepared.body_ids.index(draft.reference_id)
            frame = (f'Relative to {self.prepared.body_specs[index].name} [{draft.reference_id}]. '
                     'That position and velocity are added once, at insertion.')
        else:
            frame = 'World frame. Position and velocity are inertial AU and AU/year.'
        aid = ('Two-body circular aid around the reference. It does not guarantee a stable orbit.'
               if self.pending_body and self.pending_body.get('circular') and self._live_preview_v is None
               else 'The arrow is the velocity that will be inserted. Gravity is not held to it afterward.')
        speed = float(np.linalg.norm(velocity))*AUYR_TO_KMS
        vertical = f', vz {velocity[2]:.6g} AU/yr' if velocity.shape[-1] == 3 else ''
        self.catalog.draft_readout.setText(
            f'{frame}\n'
            f'vx {velocity[0]:.6g} AU/yr, vy {velocity[1]:.6g} AU/yr{vertical}\n'
            f'Speed {speed:.6g} km/s. A longer arrow is a higher speed.\n{aid}')

    def apply_setup(self, setup, *, preserve_definition=False):
        self.undo_stack.append(self.setup)
        if preserve_definition:
            self.session.select(setup)
        else:
            self.session.replace_initial(setup)
        self.running, self.editing, self.playback = False, True, None
        self.scene.result_info.set_text('')
        self.dirty = setup_digest(self.setup) != self.saved_digest
        self.pending_time = 0.
        self.history = deque([StateFrame.capture(self.prepared)], maxlen=MAX_HISTORY)
        self.name_field.setText(self.setup.name)
        self._show_collision_mode()
        self.refresh_bodies()
        self.refresh_scene()
        self.sync_controls()

    def _moon_parent_index(self, payload):
        reference = payload.get('reference_id')
        if reference not in self.prepared.body_ids:
            return None
        index = self.prepared.body_ids.index(reference)
        spec = self.prepared.body_specs[index]
        if spec.kind != 'planet' or not spec.mass or spec.mass <= 0:
            return None
        return index

    def _moon_inspection(self, body_id):
        relative = relative_state(StateFrame.capture(self.prepared), body_id)
        if relative is None:
            return 'Parent: none. This moon is not assigned to a planet and is not held in place.'
        if relative.missing:
            names = {body.id: body.spec for body in self.setup.bodies} if self.setup else {}
            return (f'Parent {display_name(relative.reference_id, names)}: missing or removed. '
                    'No other body is substituted, and the moon is not held in place.')
        parent = self.prepared.body_ids.index(relative.reference_id)
        position = self.prepared.system.r[parent]
        components = ', '.join(f'{component:.4g}' for component in position)
        return (f'Parent: {relative.reference_name} [{relative.reference_id}]\n'
                f'Current separation: {relative.separation*AU_KM:,.6g} km ({relative.separation:.6g} AU)\n'
                f'Parent system position: ({components}) AU\n'
                'Separation is the current center-to-center distance. The parent does not pin the moon.')

    def begin_placement(self, payload):
        calculating = self.calculation is not None and not self.calculation.done
        if self.playback is not None or calculating:
            self.tell('Leave the recording or the calculation before adding a body.')
            return
        if payload['spec'].kind == 'moon':
            if self._moon_parent_index(payload) is None:
                self.tell('Choose a planet as the moon parent. Stars, particles, and world coordinates are not moon parents.')
                return
            distance = payload.get('distance_km') or 0
            if not np.isfinite(distance) or distance <= 0:
                self.tell('Enter the moon\'s distance from its parent planet in kilometers. '
                          'That distance is center-to-center, not the planet\'s position from its star.')
                return
            index = self._moon_parent_index(payload)
            parent = self.prepared.body_specs[index]
            position = self.prepared.system.r[index]
            components = ', '.join(f'{component:.4g}' for component in position)
            prompt = (f'Click to choose the direction of {payload["spec"].name} from {parent.name}. '
                      f'Distance stays {distance:,.6g} km from {parent.name}\'s center, '
                      f'not {parent.name}\'s system position ({components}) AU. '
                      'Escape cancels.')
        elif payload['circular'] and payload['reference_id'] is None:
            self.tell('Choose a body for the initial orbit, or choose manual starting motion.')
            return
        else:
            prompt = None
        had_arrow = self.live_draft is not None
        self.live_draft = None
        self._live_preview_v = None
        self.pending_body = payload
        if self.editing:
            self._resume_on_cancel = False
            self.tabs.setCurrentIndex(0)
            self.tell(prompt or f'Click in the scene to place {payload["spec"].name}. Escape cancels without changing the setup.')
        else:
            self._resume_on_cancel = self.running
            self.running = False
            self.pending_time = 0.
            paused = f'Evolution paused at {self.prepared.system.time:.6g} yr. '
            self.tell(paused+prompt if prompt else paused+f'Click the scene to place {payload["spec"].name}. Escape cancels.')
        self.canvas.setCursor(Qt.CursorShape.CrossCursor)
        self.sync_controls()
        if had_arrow:
            self.refresh_scene()

    def refresh_live_motion(self, *_args):
        if self.live_draft is None or self._drag or self._refreshing_motion or self.catalog.reference_combo.currentIndex() < 0:
            return
        self._refreshing_motion = True
        try:
            try:
                payload = self.catalog.placement_payload()
            except ValueError as exc:
                self.tell(exc)
                return
            self.pending_body = payload
            parent = self.prepared.body_ids.index(self.live_draft.reference_id) if self.live_draft.reference_id in self.prepared.body_ids else None
            world = np.asarray(self.live_draft.r, dtype=float)+(self.prepared.system.r[parent] if parent is not None else 0.)
            self.place_at(world)
        finally:
            self._refreshing_motion = False

    def place_at(self, world):
        if not self.pending_body:
            return
        payload = self.pending_body
        dimension = int(self.prepared.system.r.shape[1])
        reference = payload.get('reference_id')
        height = 0.
        if dimension == 3 and reference in self.prepared.body_ids:
            height = float(self.prepared.system.r[self.prepared.body_ids.index(reference), 2])
        try:
            world = _overhead_vector(world, dimension, height)
        except ValueError as exc:
            self.tell(str(exc)+' Choose another position, or Escape to cancel.')
            return
        if payload['spec'].kind == 'moon':
            index = self._moon_parent_index(payload)
            if index is None:
                self.tell('Choose a planet as the moon parent. Stars, particles, and world coordinates are not moon parents.')
                return
            parent_r = self.prepared.system.r[index]
            direction = world-parent_r
            norm = np.linalg.norm(direction)
            fallback = np.zeros(dimension)
            fallback[0] = 1.
            direction = direction/norm if norm > 0 else fallback
            world = parent_r+direction*(payload['distance_km']/AU_KM)
        if not self.editing:
            self._place_live(world, payload)
            return
        try:
            old_dt = self.setup.dt
            velocity = payload['velocity']
            if not payload['circular']:
                velocity = _overhead_vector(velocity, dimension, 0.)
            candidate = place_body(self.setup, payload['spec'], world, payload['reference_id'],
                circular=payload['circular'], velocity=velocity)
            self.selected_id = candidate.bodies[-1].id
            self.pending_body = None
            self.preview_marker.set_data([], [])
            self.canvas.unsetCursor()
            self.apply_setup(candidate)
            if payload['spec'].kind == 'moon':
                text = (f'{payload["spec"].name} added {payload["distance_km"]:,.6g} km from its parent. '
                        'Gravity will move it; the parent does not hold it in place.')
                if candidate.dt < old_dt:
                    text += f' Fixed timestep is {candidate.dt:.6g} yr so the shorter orbit can be resolved.'
                self.tell(text)
            else:
                self.tell('Body added to the starting setup. Select it to edit, or press Run.')
        except (ValueError, OverflowError) as exc:
            self.tell(str(exc)+' Choose another position, or Escape to cancel.')

    def _place_live(self, world, payload):
        previous = self.live_draft
        spec, reference = payload['spec'], payload['reference_id']
        body_id = previous.id if previous and previous.spec == spec and previous.reference_id == reference else (
            (spec.catalog_key or 'custom')+'-'+uuid4().hex[:10])
        try:
            self.live_draft = live_draft_body(self.prepared, spec, world, reference, circular=payload['circular'],
                                              velocity=payload['velocity'], body_id=body_id)
            self._live_preview_v = None
        except (ValueError, OverflowError) as exc:
            self.tell(str(exc)+' Choose another position, or Escape to cancel.')
        else:
            self.tell(f'{spec.name} is not in the system yet. Drag the arrow, then Confirm insertion. Escape cancels.')
        self.sync_controls()
        self.refresh_scene()

    def confirm_live_insertion(self):
        if self.live_draft is None or self.editing:
            return
        try:
            after = insert_body(self.prepared, self.live_draft)
        except (ValueError, OverflowError) as exc:
            self.tell(str(exc)+' Adjust the position or the arrow, or Escape to cancel.')
            return
        new_id = self.live_draft.id
        self.session.prepared = after
        self.selected_id = new_id
        self.live_draft = None
        self.pending_body = None
        self._resume_on_cancel = False
        self._live_preview_v = None
        self.preview_marker.set_data([], [])
        self.canvas.unsetCursor()
        self.history.append(StateFrame.capture(after))
        self.refresh_bodies()
        self.refresh_scene()
        self.sync_controls()
        self.tell(after.events[-1].message+' Resume continues this trajectory. '
                  'Reset returns to the starting setup and drops this insertion. '
                  'Save still writes that starting setup.')

    def apply_properties(self, payload):
        if not self.editing:
            return
        try:
            body = next(b for b in self.setup.bodies if b.id == payload['body_id'])
            updated = replace(body, spec=payload['spec'], r=payload['r'], v=payload['v'])
            from .templates import _validated_edit
            candidate = _validated_edit(replace(self.setup,
                bodies=tuple(updated if b.id == body.id else b for b in self.setup.bodies)), self.setup)
            old_dt = self.setup.dt
            self.apply_setup(candidate)
            text = 'Starting setup updated. The original experiment is preserved.'
            if candidate.dt < old_dt:
                text += f' Fixed timestep reduced to {candidate.dt:.6g} yr for this starting setup.'
            self.tell(text)
        except (ValueError, OverflowError) as exc:
            self.tell(exc)

    def remove_selected(self):
        if not self.editing or self.selected_id is None:
            return
        try:
            candidate = remove_body(self.setup, self.selected_id)
            self.selected_id = None
            self.apply_setup(candidate)
            self.tell('Body removed. Undo edit restores it.')
        except ValueError as exc:
            self.tell(exc)

    def undo_edit(self):
        if not self.editing or not self.undo_stack:
            return
        previous = self.undo_stack.pop()
        self.session.select(previous)
        self.dirty = setup_digest(self.setup) != self.saved_digest
        self.history = deque([StateFrame.capture(self.prepared)], maxlen=MAX_HISTORY)
        self.name_field.setText(previous.name)
        self._show_collision_mode()
        self.refresh_bodies()
        self.refresh_scene()
        self.sync_controls()
        self.tell('Restored the previous starting setup.')

    def restore_original(self):
        if self.original_setup is None:
            return
        self.stop_activity()
        self.cancel_interaction()
        self.editing = True
        self.apply_setup(self.original_setup, preserve_definition=True)
        self.tell('Original frozen experiment restored. Previous edits remain available through Undo edit.')

    def rename_experiment(self):
        if not self.session or not self.editing or self.name_field.text() == self.setup.name:
            return
        name = self.name_field.text().strip()
        if not name:
            self.name_field.setText(self.setup.name)
            return
        self.apply_setup(replace(self.setup, name=name))

    def save_to(self, path):
        path = Path(path)
        save_setup(self.setup, path)
        self.initial_path = path
        self.saved_digest = setup_digest(self.setup)
        self.dirty = False
        self.tell(f'Saved initial setup: {path}. Recorded results remain in memory for this session.')

    def save_dialog(self):
        if not self.session:
            return False
        self.rename_experiment()
        filename, _ = QFileDialog.getSaveFileName(self, 'Save initial setup', self.setup.name+'.json', 'Experiment (*.json)')
        if not filename:
            return False
        try:
            self.save_to(filename)
        except (ValueError, OSError) as exc:
            self.tell(exc)
            return False
        return True

    def _reject_same_initial_path(self, path):
        if self.initial_path is None:
            return
        path, initial = Path(path), Path(self.initial_path)
        try:
            same = path.resolve() == initial.resolve() or (path.exists() and initial.exists() and path.samefile(initial))
        except OSError:
            same = False
        if same:
            raise ValueError('Choose a capture path different from the initial setup path.')

    def save_current_to(self, path, name):
        """Write evolved state as a new epoch. Leave the open experiment selected."""
        if not self.session:
            raise ValueError('Open an experiment before saving its current state.')
        path = Path(path)
        self._reject_same_initial_path(path)
        if self.playback is None:
            captured = self.session.save_current(path, name)
        else:
            source = self.playback.recording.source_setup
            if source is None:
                raise ValueError('This recording has no source setup definition for capture provenance.')
            captured = capture_current_setup(self.prepared, source, name)
            save_setup(captured, path)
        source_time = captured.provenance.get('source_time')
        self.tell(
            f'Saved current state as a new setup: {captured.name}. {captured.provenance.get("capture_note", "")} '
            f'Source "{captured.provenance.get("source_name")}" at {source_time:.6g} yr. '
            f'Fixed dt {captured.dt:.6g} yr. The open experiment is unchanged. Load the file to use the new epoch.')
        return captured

    def save_current_dialog(self):
        if not self.session or self.pending_body is not None:
            return False
        if self.calculation is not None and not self.calculation.done:
            self.tell('Cancel or finish the calculation before saving the current state.')
            return False
        name, accepted = QInputDialog.getText(
            self, 'Save current state as new setup',
            'Name for the new starting setup. The open experiment stays as it is.',
            text=self.setup.name+' / captured')
        if not accepted:
            return False
        filename, _ = QFileDialog.getSaveFileName(
            self, 'Save current state as new setup', 'captured.json', 'Experiment (*.json)')
        if not filename:
            return False
        try:
            self.save_current_to(filename, name)
        except (ValueError, OSError) as exc:
            self.tell(exc)
            return False
        return True

    def load_from(self, path):
        path = Path(path)
        setup = load_setup(path)
        self.install_experiment(setup)
        self.initial_path = path

    def load_dialog(self):
        filename, _ = QFileDialog.getOpenFileName(self, 'Load saved experiment', '', 'Experiment (*.json)')
        if not filename or not self.confirm_leave():
            return
        try:
            self.load_from(filename)
        except (ValueError, OSError) as exc:
            self.tell(f'Could not load the experiment: {exc}')

    def stop_activity(self):
        self.running = False
        self.pending_time = 0.
        if self.playback:
            self.playback.pause()
        if self.calculation is not None and not self.calculation.done:
            self.calculation.cancel()

    def _show_collision_mode(self):
        if not self.session:
            return
        index = self.collision_mode.findData(self.setup.collision_mode)
        if index >= 0:
            self.collision_mode.setCurrentIndex(index)
        self.tides_check.setChecked(self.setup.tides.enabled)

    def apply_collision_mode(self):
        """Rebuild the starting setup in preparation. Recordings keep their own mode."""
        if not self.session or self.pending_body is not None:
            return
        if self.calculation is not None and not self.calculation.done:
            self.tell('Cancel or finish the calculation before changing collision handling.')
            return
        mode = self.collision_mode.currentData()
        from .model import with_collision_rule
        if self.tides_check.isChecked():
            tides = self.setup.tides if self.setup.tides.enabled else TidalPolicy(enabled=True)
        else:
            tides = TidalPolicy()
        candidate = custom_copy(with_collision_rule(replace(self.setup, tides=tides), mode), self.setup)
        previous = self.setup
        try:
            prepared = self.session.select(candidate)
        except ValueError as exc:
            self._show_collision_mode()
            self.tell(f'{exc} Current experiment unchanged.')
            return
        self.undo_stack.append(previous)
        self.running = False
        self.pending_time = 0.
        self.playback = None
        self.editing = True
        self.selected_id = self.selected_id if self.selected_id in prepared.body_ids else None
        self.history = deque([StateFrame.capture(prepared)], maxlen=MAX_HISTORY)
        self.scene.result_info.set_text('')
        self.result_combo.blockSignals(True)
        self.result_combo.setCurrentIndex(-1)
        self.result_combo.blockSignals(False)
        self.dirty = setup_digest(self.setup) != self.saved_digest
        self.name_field.setText(self.setup.name)
        self._show_collision_mode()
        self.refresh_bodies()
        self.refresh_scene()
        self.sync_controls()
        if mode == 'none':
            detail = 'Point masses. A close encounter halts and keeps the last valid state. Marker overlap is not a physical collision.'
        elif mode == 'perfect_merge':
            detail = 'Perfect merge: one remnant keeps the mass. This is not a general collision law. '
        else:
            detail = ('Speed and angle: merge at or below mutual escape, graze above escape when the impact parameter is at least 0.5, '
                      'otherwise fragment into tracked bodies and record the lost mass. ')
        if mode != 'none':
            detail += ('Point tracers are absorbed by a nonstellar body with no mass feedback. Particle/particle contact is ignored. '
                       'Contact with a star is logged as unmodeled and the run continues. Stellar mergers are not this rule.')
        self.tell(f'Collision mode {mode}. Reset to the starting setup. {detail} Earlier recordings keep their own mode.')

    def edit_starting_setup(self):
        if self.session:
            self.reset_run()
            self.tell('Frozen starting setup. Select a body to edit it, or use Add body.')

    def reset_run(self):
        if not self.session:
            return
        self._resume_on_cancel = False
        self.stop_activity()
        self.cancel_interaction()
        self.playback = None
        self.result_combo.blockSignals(True)
        self.result_combo.setCurrentIndex(-1)
        self.result_combo.blockSignals(False)
        self.session.restart()
        self.editing = True
        self.history = deque([StateFrame.capture(self.prepared)], maxlen=MAX_HISTORY)
        self.scene.result_info.set_text('')
        self.refresh_bodies()
        self.refresh_scene()
        self.sync_controls()
        self.tell('Returned to the edited starting setup at time zero.')

    def toggle_run(self):
        if not self.session or self.pending_body is not None:
            return
        if self.playback:
            if self.running:
                self.playback.pause()
            else:
                if self.playback.index == len(self.playback.recording.frames)-1:
                    self.playback = Playback(self.playback.recording)
                self.playback.play()
            self.running = self.playback.playing
        else:
            self.running = not self.running
            self.editing = False
        self.last_tick = time.monotonic()
        self.sync_controls()
        self.refresh_scene()
        self.tell('Running. Pause to inspect; Edit starting setup returns to the frozen beginning.' if self.running else 'Paused.')

    def step_once(self):
        if not self.session or self.pending_body:
            return
        self.running, self.editing = False, False
        if self.playback:
            self.playback.next_sample()
            self.display_recorded_frame()
        else:
            self.advance_live(1)
        self.sync_controls()

    def advance_live(self, count, budget_seconds=None):
        started = time.monotonic()
        old_ids = self.prepared.body_ids
        completed = 0
        for _ in range(count):
            if completed and budget_seconds is not None and time.monotonic()-started >= budget_seconds:
                break
            try:
                before = len(self.prepared.events)
                result = advance_prepared(self.prepared)
                self.session.prepared = result.prepared
                self.history.extend(result.event_frames)
                completed += 1
                fresh = self.prepared.events[before:]
                contact = [event for event in fresh if event.kind in
                           ('merge', 'fragment', 'graze', 'unmodeled', 'absorption', 'stellar_merger')]
                if contact:
                    self.tell(contact[-1].message)
                elif fresh:
                    self.tell(fresh[-1].message)
            except ValueError as exc:
                self.running = False
                self.tell(f'Simulation halted at the last valid state: {exc}')
                break
        self.history.append(StateFrame.capture(self.prepared))
        if self.selected_id not in self.prepared.body_ids:
            mapped = mapped_selection(self.selected_id, self.prepared.events)
            if mapped != self.selected_id:
                self.tell(f'The selected body merged; selection transferred to {mapped}.')
            self.selected_id = mapped
        if old_ids != self.prepared.body_ids:
            self.refresh_bodies()
        self.refresh_scene()
        return completed

    def tick(self):
        now = time.monotonic()
        wall = min(max(0., now-self.last_tick), .25)
        self.last_tick = now
        if self.session is None or self.stack.currentWidget() is not self.workspace:
            return
        if self.calculation is not None and not self.calculation.done:
            self.calculation.advance(150, budget_seconds=.006)
            self.progress.setValue(round(self.calculation.progress*100))
            self.tell(f'Calculating {self.calculation.completed_steps:,} / {self.calculation.total_steps:,} steps '
                      f'({self.calculation.prepared.system.time:.6g} of {self.calculation.resolved_end_time:.6g} years).')
            if self.calculation.done:
                self.finish_calculation()
        elif self.running:
            if self.playback:
                old_index = self.playback.index
                self.playback.advance(wall, self.speed.value())
                self.running = self.playback.playing
                if old_index != self.playback.index:
                    self.display_recorded_frame()
            else:
                self.pending_time += wall*self.speed.value()
                count = min(150, int(self.pending_time/self.prepared.system.dt))
                if count:
                    completed = self.advance_live(count, budget_seconds=.006)
                    self.pending_time = max(0., self.pending_time-completed*self.prepared.system.dt)
                    if self.running and self.pending_time > max(.25, self.speed.value()):
                        self.tell('Calculation is slower than the requested playback speed; physical steps are preserved.')
            self.sync_controls()

    def start_calculation(self):
        if not self.session or self.pending_body:
            return
        if self.calculation is not None and not self.calculation.done:
            self.calculation.cancel()
            self.finish_calculation()
            return
        try:
            request = CalculationRequest(self.duration.value(), self.stride.value(), self.memory_budget.value()*1048576)
            calculation = Calculation(self.setup, request)
        except ValueError as exc:
            self.tell(exc)
            return
        self.stop_activity()
        self.calculation = calculation
        self.playback = None
        self.editing = False
        self.progress.setValue(0)
        self.sync_controls()
        self.tell(f'Calculating from the frozen starting setup: {calculation.total_steps:,} steps, '
                  f'fixed dt {self.setup.dt:.6g} yr; resolved end {calculation.resolved_end_time:.6g} yr.')

    def finish_calculation(self):
        result = self.calculation.result
        self.session.retain_recording(result)
        self.result_combo.blockSignals(True)
        suffix = 'original' if result.setup_digest == setup_digest(self.original_setup) else 'edited'
        self.result_combo.addItem(f'{len(self.session.recordings)}. {result.source_name} · {suffix} · {result.status}')
        self.result_combo.setCurrentIndex(len(self.session.recordings)-1)
        self.result_combo.blockSignals(False)
        self.show_recording(result)
        self.tell(f'{result.status.title()}: {result.reason or "Calculation finished."} '
                  f'Requested {result.requested_end_time:.6g} yr; recorded through {result.actual_end_time:.6g} yr.')

    def select_recording(self, index):
        if self.session and 0 <= index < len(self.session.recordings):
            self.show_recording(self.session.recordings[index])

    def show_recording(self, result):
        self.stop_activity()
        self.playback = Playback(result)
        self.editing = False
        self.display_recorded_frame()
        self.sync_controls()

    def display_recorded_frame(self):
        frame = self.playback.current_frame
        old_ids = self.prepared.body_ids
        self.session.prepared = PreparedSystem(System(frame.masses, frame.r, frame.v, frame.dt, frame.time),
            frame.body_ids, frame.body_specs, self.playback.recording.source_setup,
            frame.events, reference_ids=frame.reference_ids)
        self.history = deque(self.playback.recording.frames[max(0, self.playback.index-MAX_HISTORY+1):self.playback.index+1],
                             maxlen=MAX_HISTORY)
        if self.selected_id not in frame.body_ids:
            self.selected_id = mapped_selection(self.selected_id, frame.events)
        if old_ids != frame.body_ids:
            self.refresh_bodies()
        run = self.playback.recording
        self.scene.result_info.set_text(f'{run.source_name} · {run.status.upper()}\n'
            f'Sample {self.playback.index+1:,} / {len(run.frames):,}\n'
            f'Recorded through {run.actual_end_time:.6g} yr\nSource {run.setup_digest[:12]}')
        self.refresh_scene()

    def _matched_summary(self):
        recordings = self.session.recordings if self.session else ()
        if getattr(self, '_comparison_key', None) is not recordings:
            self._comparison_key = recordings
            self._comparison_text = comparison_readout(recordings)
        return self._comparison_text

    def toggle_rotating_view(self):
        if not self.session or self.pending_body or self.scene.rotating_reason:
            if self.session and self.scene.rotating_reason:
                self.tell(self.scene.rotating_reason)
            return
        mode = 'sun-relative' if self.scene.frame_mode == 'rotating' else 'rotating'
        self.scene.set_frame_mode(mode)
        if self.following:
            self.refresh_scene()
        else:
            self.fit_view()
        self.sync_controls()
        self.tell(self.scene.heading.get_text().replace('\n', ' '))

    def prepare_matched_control(self):
        if not self.session or self.pending_body:
            return
        try:
            control = matched_control(self.setup)
        except ValueError as exc:
            self.tell(exc)
            return
        self.stop_activity()
        self.apply_setup(control)
        self.tell('Matched no-Jupiter control. Rock vectors and the fixed step match the Sun–Jupiter setup; '
                  'Jupiter is removed and its gravity is absent. Rotating view is unavailable. '
                  'Calculate the same duration to compare the shared recorded time. '
                  'A halt or a shorter run is not an equal-time result.')

    def fit_view(self):
        if self.session:
            self.following = False
            if self.planetary_id is None:
                self.scene.fit_view()
            else:
                ids = self.visible_body_ids()
                points = np.array([self.scene.positions[i] for i, key in enumerate(self.prepared.body_ids) if key in ids])
                center = self.scene.positions[self.prepared.body_ids.index(self.planetary_id)]
                extent = max(.05, float(np.max(np.abs(points-center)))*1.3)
                ratio = self.ax.bbox.height/max(self.ax.bbox.width, 1)
                width = extent/min(1., ratio)
                self.ax.set_xlim(center[0]-width, center[0]+width)
                self.ax.set_ylim(center[1]-width*ratio, center[1]+width*ratio)
                self.following = True
            self.refresh_scene()

    def toggle_follow(self):
        if self.selected_id:
            self.following = not self.following
            self.sync_controls()
            self.refresh_scene()

    def focus_selected(self):
        if self.selected_id not in self.prepared.body_ids:
            return
        i = self.prepared.body_ids.index(self.selected_id)
        frame = StateFrame.capture(self.prepared)
        context = selection_context(frame, self.selected_id)
        center = self.scene.positions[i]
        curves = list(context.orbits.values())
        if curves:
            points = self.scene.world_to_display(np.vstack(curves))
            extent = max(1e-5, float(np.max(np.abs(points-center))))*1.25
        else:
            extent = .5
        ratio = self.ax.bbox.height/max(self.ax.bbox.width, 1)
        width = extent/min(1., ratio)
        self.ax.set_xlim(center[0]-width, center[0]+width)
        self.ax.set_ylim(center[1]-width*ratio, center[1]+width*ratio)
        self.following = True
        self.follow_button.setText('Stop following')
        self.refresh_scene()

    def _near_live_handle(self, point):
        if self.live_tip is None or self._live_anchor is None:
            return False
        tip = self.ax.transData.transform(self.live_tip)
        anchor = self.ax.transData.transform(self._live_anchor)
        if np.linalg.norm(tip-point) < 14:
            return True
        return np.linalg.norm(tip-anchor) <= 12 and np.linalg.norm(anchor-point) < 14

    def _apply_live_pixel(self, pixel, *, commit):
        if self.live_draft is None or self._live_anchor is None:
            return
        relative = (np.asarray(pixel, dtype=float)-self.ax.transData.transform(self._live_anchor))/12.
        if relative.shape != (2,) or not np.isfinite(relative).all():
            return
        if commit:
            self._live_preview_v = None
            if len(self.live_draft.v) == 3:
                stored = (float(relative[0]), float(relative[1]), float(self.live_draft.v[2]))
            else:
                stored = (float(relative[0]), float(relative[1]))
            self.live_draft = replace(self.live_draft, v=stored)
            if self.pending_body is not None:
                self.pending_body = {**self.pending_body, 'circular': False, 'velocity': np.asarray(stored, dtype=float)}
        else:
            self._live_preview_v = relative

    def on_press(self, event):
        if not self.session or event.inaxes is not self.ax or event.button != 1 or event.xdata is None:
            return
        point = np.array([event.x, event.y])
        if self.live_draft is not None and self._near_live_handle(point):
            self._drag = ('live-velocity', None)
            self.tell('Drag the arrow tip. Its direction is the velocity direction and its length is the speed.')
            return
        if self.pending_body:
            self.place_at(self.scene.display_to_world((event.xdata, event.ydata)))
            return
        if (self.editing and self.arrows_checkbox.isChecked()
                and self.selected_id in getattr(self, 'velocity_tips', {})):
            tip = self.ax.transData.transform(self.velocity_tips[self.selected_id])
            index = self.prepared.body_ids.index(self.selected_id)
            anchor = self.ax.transData.transform(self.scene.positions[index])
            if np.linalg.norm(tip-point) < 14 and np.linalg.norm(tip-anchor) > 12:
                self._drag = ('velocity', self.selected_id, None)
                self.tell('Drag to set the starting velocity. Release applies; Escape cancels.')
                return
        distances = np.linalg.norm(self.ax.transData.transform(self.scene.positions)-point, axis=1)
        distances[[i for i, key in enumerate(self.prepared.body_ids) if key not in self.visible_body_ids()]] = np.inf
        index = int(np.argmin(distances))
        if distances[index] < 20:
            self.select_body(self.prepared.body_ids[index])
            for row in range(self.body_list.count()):
                item = self.body_list.item(row)
                if item.data(Qt.ItemDataRole.UserRole) == self.selected_id:
                    self.body_list.blockSignals(True)
                    self.body_list.setCurrentItem(item)
                    self.body_list.scrollToItem(item)
                    self.body_list.blockSignals(False)
                    break
        else:
            self.select_body(None)
            self.following = False
            self._drag = ('pan', point, (self.ax.get_xlim(), self.ax.get_ylim()))

    def on_motion(self, event):
        if not self.session or event.inaxes is not self.ax or event.xdata is None:
            return
        if self._drag and self._drag[0] == 'live-velocity':
            self._drag = ('live-velocity', np.array([event.x, event.y]))
            self._apply_live_pixel(self._drag[1], commit=False)
            self.refresh_scene()
            return
        if self.pending_body and self.live_draft is None:
            self.preview_marker.set_data([event.xdata], [event.ydata])
            self.canvas.draw_idle()
        elif self._drag:
            if self._drag[0] == 'pan':
                _, point, limits = self._drag
                delta = np.array([event.x, event.y])-point
                for values, pixels, shift, setter in [(limits[0], self.ax.bbox.width, delta[0], self.ax.set_xlim),
                                                       (limits[1], self.ax.bbox.height, delta[1], self.ax.set_ylim)]:
                    setter(np.array(values)-shift*(values[1]-values[0])/pixels)
                self.canvas.draw_idle()
            elif self._drag[0] == 'velocity':
                self._drag = ('velocity', self._drag[1], np.array([event.x, event.y]))
                self.tell('Release to apply the new starting velocity, or Escape to cancel.')

    def on_release(self, event):
        drag, self._drag = self._drag, None
        if drag and drag[0] == 'live-velocity':
            if drag[1] is not None and event.inaxes is self.ax:
                self._apply_live_pixel(drag[1], commit=True)
                self.tell('Velocity updated. Confirm insertion adds the body. Escape cancels.')
            else:
                self._live_preview_v = None
                self.tell('Arrow drag cancelled. The previous velocity remains.')
            self.refresh_scene()
            return
        if not drag or drag[0] != 'velocity' or drag[2] is None:
            return
        key, tip = drag[1], drag[2]
        if event.inaxes is not self.ax:
            self.tell('Velocity edit cancelled outside the scene.')
            return
        i = self.prepared.body_ids.index(key)
        reference = self.prepared.reference_ids[i]
        parent = self.prepared.body_ids.index(reference) if reference in self.prepared.body_ids else None
        displayed = (tip-self.ax.transData.transform(self.scene.positions[i]))/12
        velocity = np.asarray(self.scene.transform.inverse_vectors(displayed), dtype=float)
        parent_v = self.prepared.system.v[parent] if parent is not None else np.zeros(self.prepared.system.v.shape[1])
        current = self.prepared.system.v[i]-parent_v
        if current.shape[0] == 3:
            relative_velocity = np.array([float(velocity[0]), float(velocity[1]), float(current[2])])
        else:
            relative_velocity = velocity
        world_velocity = relative_velocity+parent_v
        try:
            self.apply_setup(update_body(self.setup, key, velocity=world_velocity))
            self.tell('Starting velocity updated. Undo edit restores the previous value.')
        except ValueError as exc:
            self.tell(exc)

    def on_scroll(self, event):
        if not self.session or event.inaxes is not self.ax or event.xdata is None:
            return
        scale = .8 if event.step > 0 else 1.25
        for center, limits, setter in [(event.xdata, self.ax.get_xlim(), self.ax.set_xlim),
                                       (event.ydata, self.ax.get_ylim(), self.ax.set_ylim)]:
            setter(center+(np.array(limits)-center)*scale)
        self.refresh_scene()

    def cancel_interaction(self):
        self._drag = None
        self._live_preview_v = None
        had_draft = self.pending_body is not None or self.live_draft is not None
        resume = self._resume_on_cancel and had_draft
        self._resume_on_cancel = False
        self.live_draft = None
        self.live_tip = None
        self._live_anchor = None
        if had_draft:
            self.pending_body = None
            if hasattr(self, 'preview_marker'):
                self.preview_marker.set_data([], [])
            self.canvas.unsetCursor()
            if resume:
                self.running = True
                self.last_tick = time.monotonic()
                self.tell('Placement cancelled. The system is unchanged, and evolution resumes.')
            else:
                self.tell('Placement cancelled. Nothing was added.')
        if self.session:
            self.sync_controls()
            self.refresh_scene()

    def closeEvent(self, event):
        if not self.confirm_leave():
            event.ignore()
            return
        self.stop_activity()
        self.timer.stop()
        app = QApplication.instance()
        if app is not None:
            try:
                app.focusChanged.disconnect(self._sync_menu_shortcut)
            except TypeError:
                pass
        super().closeEvent(event)


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    from .experiment_file import is_experiment_command, main as experiment_main
    if is_experiment_command(arguments):
        return experiment_main(arguments)
    from .player_window import launch
    return launch(arguments)
