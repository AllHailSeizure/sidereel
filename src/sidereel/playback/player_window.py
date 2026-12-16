"""Qt shell that plays a finished ``.sidereel`` file.

``sidereel`` with no arguments opens this window so a playback file can be
chosen. ``sidereel <file.sidereel>`` plays that file. Nothing here builds or
integrates an experiment.
"""
import sys
from time import monotonic
from html import escape
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtGui import QActionGroup, QShortcut, QKeySequence, QColor
from PyQt6.QtWidgets import (
    QApplication, QGridLayout, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton,
    QSlider, QStackedWidget, QTextBrowser, QVBoxLayout, QWidget, QMenuBar,
    QColorDialog, QScrollArea, QDialog, QFormLayout, QTabWidget, QMenu, QDialogButtonBox, QSizePolicy,
    QInputDialog,
)
from ..branding import STYLE, app_icon, apply_branding, create_splash
from ..display_names import display_name
from ..icons import ICON_SIZE, SCALE_ICONS, icon_button_size, panel_icon
from .player import (
    INNER_LIMIT_AU, OUTER_LIMIT_AU, OBSERVABLE_LABELS, OBSERVABLES, VIEW_CHOICES, VIEW_OVERLAY, VIEW_SWEEP, Player, _samples_until,
    export_overlay_csv, export_overlay_png, export_overlay_svg, export_split_gif, export_split_png,
    load_playback, render, run_caption, run_label, run_notes,
)
from ..preset_sweeps import PRESETS
from ..reels import DAYS_PER_YEAR, default_sequences, validate_composites
from ..reel_trials import has_trial_setup
from ..inspector import sections, flatten, event_line
from ..run_events import CONTACT_OUTCOMES, event_bodies, recorded_events, run_status

USAGE = """\
sidereel [file.sidereel]
sidereel --new [experiment.json]
sidereel --build experiment.json

With a .sidereel file, the player opens and plays that finished recording.
With no file, the player opens so you can choose one. It does not calculate.

Default view: Sweep. Recorded top-down orbits with trails.
View offers Sweep, Overlay, World list, Full screen and View settings.
Panels share a recorded clock and a run slider; no integration occurs.
"""


SECONDS_PER_YEAR = DAYS_PER_YEAR * 86400


HEADER_ICON_STYLE = (
    'QPushButton { background: transparent; border: none; padding: 0px; }'
    'QPushButton:hover { background: transparent; border: none; }'
    'QPushButton:pressed { background: transparent; border: none; }'
)


def event_category(kind):
    if kind == 'collision' or kind in CONTACT_OUTCOMES:
        return 'Collisions'
    return {'capture': 'Captures', 'close_encounter': 'Close encounters',
            'escape': 'Escapes', 'ejection': 'Escapes',
            'unresolved': 'Run errors', 'error': 'Run errors'}.get(
                kind, kind.replace('_', ' ').capitalize())


def _header_icon_button(name, tooltip):
    """A 24 px panel-header button that shows a shipped SVG instead of text."""
    button = QPushButton()
    button.setIcon(panel_icon(name))
    button.setIconSize(icon_button_size())
    button.setFixedSize(QSize(ICON_SIZE, ICON_SIZE))
    button.setFlat(True)
    button.setStyleSheet(HEADER_ICON_STYLE)
    button.setToolTip(tooltip)
    button.setText('')
    return button


def launch(arguments):
    if any(argument in ('-h', '--help') for argument in arguments):
        print(USAGE)
        return 0
    flags = [argument for argument in arguments if argument.startswith('-')]
    files = [argument for argument in arguments if not argument.startswith('-')]
    if flags or len(files) > 1:
        print(USAGE, file=sys.stderr)
        return 2
    path = None if not files else Path(files[0])
    if path is not None:
        if path.suffix != '.sidereel':
            print(
                f'{path} is not a .sidereel playback file. '
                'Build an experiment with sidereel --build, then open the .sidereel file.',
                file=sys.stderr)
            return 2
        try:
            load_playback(path)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    application = QApplication.instance() or QApplication([sys.argv[0]])
    application.setApplicationName('Sidereel')
    application.setOrganizationName('Sidereel')
    apply_branding(application)
    splash = create_splash()
    splash.show()
    application.processEvents()
    started = monotonic()
    window = PlayerShell(path)
    window.show()
    QTimer.singleShot(max(0, int(1200 - (monotonic() - started) * 1000)),
                      lambda: splash.finish(window))
    return application.exec()


def _sole_planet(run):
    initial = run['samples'][0]['ids']
    planets = [body['id'] for body in run.get('bodies', ())
               if body.get('kind') == 'planet' and body['id'] in initial]
    return planets[0] if len(planets) == 1 else None


class PlayerShell(QMainWindow):
    """Playback chooser or the player for one recording."""

    def __init__(self, path=None):
        super().__init__()
        self.setWindowIcon(app_icon())
        self.setStyleSheet(STYLE)
        self.setWindowTitle('Sidereel')
        self.resize(1280, 860)
        self.setMinimumSize(960, 680)
        self.player = None
        self.playback_path = None
        self._build_menu_bar()
        self._syncing = False
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.home = self._home()
        self.board = self._board()
        self.stack.addWidget(self.home)
        self.stack.addWidget(self.board)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        if path is not None:
            self.open_playback(path)

    def _build_menu_bar(self):
        menu_bar = QMenuBar(self)
        self.setMenuBar(menu_bar)
        self.menus = {name: menu_bar.addMenu(name) for name in ('File', 'View', 'Help')}
        file = self.menus['File']
        file.addAction('Open...', QKeySequence('Ctrl+O'), self._choose_file)
        self.export_action = file.addAction('Export...', self._export_movie)
        self.export_action.setEnabled(False)
        analysis = file.addMenu('Export analysis')
        for title, kind in (('Overlay PNG...', 'overlay-png'), ('Overlay SVG...', 'overlay-svg'),
                            ('Overlay CSV...', 'overlay-csv'), ('Inner/outer PNG...', 'split-png'),
                            ('Inner/outer GIF...', 'split-gif')):
            analysis.addAction(title, lambda checked=False, value=kind: self._export(value))
        file.addAction('New Sandbox…', QKeySequence('Ctrl+N'), self._new_sandbox)
        file.addAction('Quit', QKeySequence('Ctrl+Q'), self.close)
        view = self.menus['View']
        self.view_group = QActionGroup(self)
        self.view_group.setExclusive(True)
        self.view_actions = {}
        for key, title in VIEW_CHOICES:
            action = view.addAction(title)
            action.setCheckable(True)
            action.setChecked(key == 'sweep')
            self.view_group.addAction(action)
            action.triggered.connect(lambda checked, value=key: self._set_view(value))
            self.view_actions[key] = action
        view.addSeparator()
        self.list_action = view.addAction('World list')
        self.list_action.setCheckable(True)
        self.list_action.setShortcut('Ctrl+L')
        self.list_action.toggled.connect(lambda on: self._world_view('list' if on else 'panels'))
        view.addAction('Full screen', QKeySequence('F11'), self._toggle_full)
        self.event_menu = view.addMenu('Jump to event')
        self.event_menu.setEnabled(False)
        self.event_menu.setToolTipsVisible(True)
        distance = view.addMenu('Distance')
        self.distance_group = QActionGroup(self)
        self.distance_group.setExclusive(True)
        self.distance_actions = {}
        for mode in ('graph', 'labels', 'off'):
            action = distance.addAction(mode.capitalize())
            action.setCheckable(True)
            action.setChecked(mode == 'labels')
            self.distance_group.addAction(action)
            action.triggered.connect(lambda checked, value=mode: self._distance_changed(value))
            self.distance_actions[mode] = action
        self.planet_closeup = view.addAction('Planet close-up (±0.05 AU)')
        self.planet_closeup.setCheckable(True)
        self.planet_closeup.setEnabled(False)
        self.planet_closeup.toggled.connect(lambda _checked: self._redraw())
        view.addAction('View settings...', self._show_settings)
        self.menus['Help'].addAction('About Sidereel', lambda: QMessageBox.about(
            self, 'About Sidereel', 'Sidereel replays recorded orbital experiments without calculating them.'))
        self.escape = QShortcut(QKeySequence('Esc'), self)
        self.escape.activated.connect(lambda: self._world_view('panels'))

    def _set_view(self, value):
        if self.player is not None:
            self.player.set_view(value)
            self._redraw()

    def _show_settings(self):
        self.settings.show()
        self.settings.raise_()

    def _toggle_full(self):
        self._world_view('panels' if self.world_mode == 'full' else 'full')

    def _export_movie(self):
        if self.player is None:
            return
        from ..export_dialog import ExportDialog
        ExportDialog(self.playback_path, load_playback(self.playback_path), self,
                     run_index=0 if self.player.sandbox else self.player.run_index,
                     body_color_overrides=self.player.body_color_overrides).exec()

    def _home(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(36, 28, 36, 28)
        title = QLabel('Sidereel')
        title.setProperty('role', 'title')
        layout.addWidget(title)
        new_sandbox = QPushButton('New Sandbox…')
        new_sandbox.clicked.connect(self._new_sandbox)
        layout.addWidget(new_sandbox)
        note = QLabel('Open a finished .sidereel playback file.')
        note.setWordWrap(True)
        note.setProperty('role', 'muted')
        layout.addWidget(note)
        self.open_button = QPushButton('Open playback file')
        self.open_button.clicked.connect(self._choose_file)
        layout.addWidget(self.open_button)
        build_note = QLabel(
            'To build a recording, run this command with the path to your experiment JSON. '
            'Open the .sidereel file created beside it.')
        build_note.setWordWrap(True)
        layout.addWidget(build_note)
        build_command = QLabel('sidereel --build "path/to/experiment.json"')
        build_command.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(build_command)
        layout.addWidget(QLabel('Example experiment files from the source checkout'))
        self.preset_summary = QLabel('')
        self.preset_summary.setWordWrap(True)
        self.preset_list = QListWidget()
        self.preset_list.currentRowChanged.connect(self._describe_preset)
        for item in PRESETS:
            entry = QListWidgetItem(f'{item.title}  —  experiments/{item.key}.json')
            entry.setData(Qt.ItemDataRole.UserRole, item.key)
            entry.setToolTip(item.summary)
            self.preset_list.addItem(entry)
        layout.addWidget(self.preset_list, 1)
        layout.addWidget(self.preset_summary)
        if self.preset_list.currentRow() < 0:
            self.preset_list.setCurrentRow(0)
        else:
            self._describe_preset(self.preset_list.currentRow())
        return page

    def _describe_preset(self, row):
        if row < 0:
            return
        item = PRESETS[row]
        self.preset_summary.setText(item.summary)

    def _board(self):
        page = QWidget()
        outer = QHBoxLayout(page)
        panels = QWidget()
        layout = QVBoxLayout(panels)
        outer.addWidget(panels, 3)
        layout.setContentsMargins(8, 8, 8, 8)
        self.figure = Figure(figsize=(9.6, 5.4), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.worlds = []
        self.world_mode = 'panels'
        self.full_world = 0
        self.panel_worlds = [0, 1, 2, 3]
        self.panel_scales = ['fit'] * 4
        self.focused_slot = 0
        self.distance_mode = 'labels'
        self.settings = QDialog(self)
        self.settings.setWindowTitle('View settings')
        self.settings.setMinimumWidth(760)
        settings = QFormLayout(self.settings)
        self.world_stack = QStackedWidget()
        self.world_stack.addWidget(self.canvas)
        self.world_panels = QWidget()
        self.world_grid = QGridLayout(self.world_panels)
        self.world_canvases = []
        self.panel_headers = []
        self.scale_buttons = []
        self.swap_buttons = []
        self.world_labels = []
        for index in range(4):
            panel = QWidget()
            box = QVBoxLayout(panel)
            box.setContentsMargins(0, 0, 0, 0)
            header = QWidget()
            header.setObjectName(f'panel_header_{index}')
            header.mousePressEvent = lambda event, slot=index: self._focus_slot(slot)
            row = QGridLayout(header)
            row.setContentsMargins(0, 0, 0, 0)
            row.setColumnStretch(1, 1)
            name = QLabel('')
            name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            name.setTextFormat(Qt.TextFormat.PlainText)
            name.setMinimumWidth(0)
            name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            name.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            row.addWidget(name, 0, 1)
            scale = _header_icon_button(
                'scale-fit',
                'Cycle this panel: Fit (auto-fit trajectories), Inner (±2 AU), Outer (±35 AU)')
            scale.clicked.connect(lambda checked=False, slot=index: self._scale_slot(slot))
            swap = _header_icon_button('swap', 'Swap world in this panel')
            swap.clicked.connect(lambda checked=False, slot=index: self._swap_menu(slot))
            button = _header_icon_button('full-screen', 'Full screen / return to panels (Esc)')
            button.clicked.connect(lambda checked=False, slot=index: self._full_slot(slot))
            controls = QWidget()
            controls_row = QHBoxLayout(controls)
            controls_row.setContentsMargins(0, 0, 0, 0)
            for control in (scale, swap, button):
                controls_row.addWidget(control)
            row.addWidget(controls, 0, 2)
            balance = QWidget()
            balance.setFixedWidth(controls.sizeHint().width())
            row.addWidget(balance, 0, 0)
            box.addWidget(header)
            canvas = FigureCanvasQTAgg(Figure(figsize=(5, 3), dpi=100))
            canvas.mpl_connect('draw_event', lambda event, slot=index: self._align_header(slot))
            canvas.mpl_connect('button_press_event', lambda event, slot=index: self._focus_slot(slot))
            box.addWidget(canvas, 1)
            self.world_grid.addWidget(panel, index // 2, index % 2)
            self.world_canvases.append((panel, button, canvas))
            self.panel_headers.append(header)
            self.world_labels.append(name)
            self.scale_buttons.append(scale)
            self.swap_buttons.append(swap)
        self.world_stack.addWidget(self.world_panels)
        self.world_list = QListWidget()
        self.world_list.setObjectName('world_list')
        self.world_list.currentRowChanged.connect(self._pick_world)
        self.world_list.itemDoubleClicked.connect(lambda _item: self._list_double_click())
        self.list_page = QWidget()
        list_layout = QVBoxLayout(self.list_page)
        list_layout.addWidget(self.world_list)
        self.list_controls = QWidget()
        list_controls = QHBoxLayout(self.list_controls)
        list_controls.setContentsMargins(0, 0, 0, 0)
        self.list_members = QComboBox()
        self.list_members.setAccessibleName('Composite playback selection')
        self.list_members.activated.connect(self._select_list_member)
        list_controls.addWidget(self.list_members, 1)
        play = QPushButton('Show in Panel')
        play.clicked.connect(self._show_list_reel)
        list_controls.addWidget(play)
        self.add_composite = QPushButton('New Composite…')
        self.add_composite.clicked.connect(self._create_composite)
        list_controls.addWidget(self.add_composite)
        list_layout.addWidget(self.list_controls)
        self.world_stack.addWidget(self.list_page)
        layout.addWidget(self.world_stack, 1)
        self.observable_combo = QComboBox()
        self.observable_combo.setObjectName('observable_combo')
        for key in OBSERVABLES:
            self.observable_combo.addItem(OBSERVABLE_LABELS[key], key)
        self.observable_combo.setCurrentIndex(OBSERVABLES.index('radius'))
        self.observable_combo.currentIndexChanged.connect(self._change_observable)
        settings.addRow('Overlay observable', self.observable_combo)
        self.pause_button = QPushButton('Pause')
        self.pause_button.setObjectName('pause_button')
        self.pause_button.setMaximumWidth(90)
        self.pause_button.clicked.connect(self._toggle_pause)

        self._within_scale = 1.0
        self.within_speed = self._speed_box(1.0, ' yr/s')
        self.within_speed.setObjectName('within_speed')
        self.within_speed.valueChanged.connect(self._change_within)
        settings.addRow('Within the run', self.within_speed)

        self.between_speed = self._speed_box(1.0, ' runs/s')
        self.between_speed.setObjectName('between_speed')
        self.between_speed.valueChanged.connect(self._change_between)
        settings.addRow('Between runs', self.between_speed)
        self.reset_each = QCheckBox('Reset each run')
        self.reset_each.setObjectName('reset_each')
        self.reset_each.setChecked(True)
        self.reset_each.toggled.connect(self._change_reset)
        settings.addRow(self.reset_each)
        slider_row = QHBoxLayout()
        self.run_caption = QLabel('Run')
        self.shared_time = QLabel('')
        self.shared_time.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self.run_caption.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        slider_row.addWidget(self.run_caption)
        self.run_slider = QSlider(Qt.Orientation.Horizontal)
        self.run_slider.setObjectName('run_slider')
        self.run_slider.valueChanged.connect(self._slide_run)
        slider_row.addWidget(self.run_slider, 1)
        layout.addLayout(slider_row)
        transport = QHBoxLayout()
        transport.addWidget(self.pause_button)
        self.add_trials = QPushButton('Add Trials…')
        self.add_trials.clicked.connect(self._add_trials)
        transport.addWidget(self.add_trials)
        self.state_slider = QSlider(Qt.Orientation.Horizontal)
        self.state_slider.setObjectName('state_slider')
        self.state_slider.setAccessibleName('Playback progress')
        self.state_slider.setToolTip('Scrub through recorded samples')
        self.state_slider.setMinimumWidth(160)
        self.state_slider.valueChanged.connect(self._scrub_state)
        transport.addWidget(self.state_slider, 1)
        transport.addWidget(self.shared_time)
        layout.insertLayout(layout.count() - 1, transport)
        ancestry = QHBoxLayout()
        ancestry.addWidget(QLabel('Body / ancestry'))
        self.body_combo = QComboBox()
        self.body_combo.currentIndexChanged.connect(self._select_body)
        ancestry.addWidget(self.body_combo)
        self.history_combo = QComboBox()
        self.history_combo.setMinimumContentsLength(24)
        self.history_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.history_combo.activated.connect(self._scrub_history)
        ancestry.addWidget(self.history_combo, 1)
        self.ancestry_controls = QWidget()
        self.ancestry_controls.setLayout(ancestry)
        settings.addRow(self.ancestry_controls)
        self.inspector_tabs = QTabWidget()
        self.inspector_tabs.setObjectName('inspector')
        self.inspector_tabs.setTabPosition(QTabWidget.TabPosition.East)
        self.inspector_tabs.setMinimumWidth(280)
        self.inspector_tabs.setMaximumWidth(360)
        self.inspector_tabs.setStyleSheet(
            'QTabWidget#inspector, QTabWidget#inspector::pane, '
            'QTabWidget#inspector QTextBrowser, QWidget#body_colors_page, '
            'QWidget#body_colors_content { background: #2E2722; }')
        self.inspection_pages = {}
        for title in ('Status', 'Captures', 'Collisions', 'Close encounters', 'Escapes', 'Run errors'):
            self._inspection_page(title)
        self.inspection = self.inspection_pages['Status']
        outer.addWidget(self.inspector_tabs, 1)
        self._inspection_run = None
        self.body_colors_page = QScrollArea()
        self.body_colors_page.setObjectName('body_colors_page')
        self.body_colors_page.setWidgetResizable(True)
        self.body_colors_form = QFormLayout()
        content = QWidget()
        content.setObjectName('body_colors_content')
        content.setLayout(self.body_colors_form)
        self.body_colors_page.setWidget(content)
        self.inspector_tabs.addTab(self.body_colors_page, 'Color')
        self.body_color_buttons = {}
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.settings.hide)
        settings.addRow(close)
        return page

    def _rebuild_body_colors(self):
        from ..panel_visuals import body_colors
        while self.body_colors_form.rowCount():
            self.body_colors_form.removeRow(0)
        self.body_color_buttons = {}
        self.body_color_defaults = body_colors(self.player.playback)
        for name, color in self.body_color_defaults.items():
            button = QPushButton(color)
            button.setObjectName('body_color:' + name)
            button.clicked.connect(lambda checked=False, name=name: self._pick_body_color(name))
            self.body_colors_form.addRow(name, button)
            self.body_color_buttons[name] = button
            self._style_body_color(name, color)

    def _style_body_color(self, name, color):
        button = self.body_color_buttons[name]
        button.setText(color)
        button.setStyleSheet(f'QPushButton {{ border-left: 18px solid {color}; }}')

    def _pick_body_color(self, name):
        current = self.player.body_color_overrides.get(name, self.body_color_defaults[name])
        color = QColorDialog.getColor(QColor(current), self.settings, name)
        if color.isValid():
            self.set_body_color(name, color.name())

    def set_body_color(self, name, color):
        """Change only session rendering; the recorded experiment stays untouched."""
        if name not in self.body_color_buttons or not QColor(color).isValid():
            raise ValueError('Choose a valid colour for a displayed body.')
        color = QColor(color).name()
        self.player.body_color_overrides[name] = color
        self._style_body_color(name, color)
        self._redraw()

    def _align_header(self, slot):
        _, _, canvas = self.world_canvases[slot]
        if canvas.figure.axes:
            bounds = canvas.figure.axes[0].get_position()
            self.panel_headers[slot].setContentsMargins(
                round(canvas.width() * bounds.x0), 0,
                round(canvas.width() * (1 - bounds.x1)), 0)
            if self.player is not None and self.player.sandbox:
                self._elide_reel_title(self.world_labels[slot])

    @staticmethod
    def _elide_reel_title(label):
        title = label.property('reel_title')
        if title is not None:
            label.setText(label.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, label.width()))

    def _inspection_page(self, title):
        if title not in self.inspection_pages:
            browser = QTextBrowser()
            browser.setOpenLinks(False)
            browser.anchorClicked.connect(lambda url: self._scrub_event(url.path()))
            self.inspection_pages[title] = browser
            self.inspector_tabs.addTab(browser, title)
        return self.inspection_pages[title]

    def _speed_box(self, value, suffix):
        box = QDoubleSpinBox()
        box.setRange(0.05, 100.0)
        box.setDecimals(2)
        box.setSingleStep(0.25)
        box.setValue(value)
        box.setSuffix(suffix)
        return box

    def _new_sandbox(self):
        from ..sandbox_window import SandboxDialog
        dialog = SandboxDialog(self)
        if dialog.exec():
            self.open_playback(dialog.recording_path)

    def _choose_file(self):
        path, _filter = QFileDialog.getOpenFileName(self, 'Open playback', '', 'Playback (*.sidereel)')
        if path:
            self.open_playback(path)

    def open_playback(self, path):
        try:
            player = Player(path)
        except ValueError as exc:
            QMessageBox.warning(self, 'Sidereel', str(exc))
            return False
        worlds = [dict(world, physics=world.get('physics') or {}) for world in player.recorded_worlds]
        entries = []
        branch_recording = (all(not run.get('variable') for world in worlds for run in world['runs'])
                            and any(run.get('branch_point') or run.get('provenance', {}).get('parent_checkpoint_id')
                                    for world in worlds for run in world['runs']))
        for world in worlds:
            branches = [run for run in world['runs'] if run.get('branch_point')
                        or run.get('provenance', {}).get('parent_checkpoint_id')]
            branch_only = branch_recording
            if not branch_only:
                entries.append(world)
            for ordinal, run in enumerate(world['runs']):
                if branch_only or run in branches:
                    entries.append(dict(name=f"{world['name']} · branch {ordinal + 1}",
                                        runs=[run] * (1 if branch_only else len(world['runs'])),
                                        physics=world['physics']))
        self.player = player
        self.playback_path = Path(path)
        authorable = has_trial_setup(player.playback)
        self.add_trials.setEnabled(authorable)
        self.add_trials.setToolTip('Add trials from a recorded starting state' if authorable
                                  else 'This recording has no supported starting setup')
        self.export_action.setEnabled(True)
        self._rebuild_body_colors()
        self.worlds = player.sequences if player.sandbox else entries
        self.player.runs = self.worlds[0]['runs']
        self.planet_closeup.blockSignals(True)
        self.planet_closeup.setChecked(False)
        self.planet_closeup.blockSignals(False)
        self.planet_closeup.setEnabled(any(_sole_planet(run) for world in self.worlds for run in world['runs']))
        if not player.sandbox:
            self.player.playback['worlds'] = self.worlds
        self.list_action.setText('Reel List' if player.sandbox else 'World list')
        for button in self.swap_buttons:
            button.setIcon(panel_icon('reel-menu' if player.sandbox else 'swap'))
            button.setToolTip('Choose a reel or composite' if player.sandbox else 'Swap world in this panel')
            button.setAccessibleName(button.toolTip())
        self.list_controls.setVisible(player.sandbox)
        self.world_list.clear()
        if player.sandbox:
            for index in default_sequences(self.worlds, limit=None):
                self.world_list.addItem(self.worlds[index]['name'])
                self.world_list.item(self.world_list.count() - 1).setData(Qt.ItemDataRole.UserRole, index)
            self.world_list.setCurrentRow(0)
        self.world_mode = 'panels'
        self.focused_slot = 0
        self.list_action.setChecked(False)
        self.full_world = 0
        selected = default_sequences(self.worlds) if player.sandbox else list(range(min(4, len(self.worlds))))
        self.panel_worlds = selected + [-1] * (4 - len(selected))
        self.panel_scales = ['fit'] * 4
        self.world_stack.setCurrentWidget(self.world_panels)
        self._inspection_run = None
        self.setWindowTitle(f'Sidereel — {Path(path).name}')
        if player.sandbox:
            duration = float(player.playback['requested_years'])
        else:
            runs = [run for world in player.recorded_worlds for run in world['runs']]
            duration = max(run['time_end'] for run in runs) - min(run['time_start'] for run in runs)
        short_clock = 0 < duration * SECONDS_PER_YEAR < 3600
        if short_clock or player.sandbox:
            self._within_scale = SECONDS_PER_YEAR if short_clock else DAYS_PER_YEAR
            unit = 's' if self._within_scale == SECONDS_PER_YEAR else 'days'
            self.within_speed.setDecimals(6)
            self.within_speed.setRange(0.000001, 1e9)
            self.within_speed.setSuffix(f' {unit}/s')
            self.within_speed.setValue(duration * self._within_scale / 5)
        elif self._within_scale != 1:
            self._within_scale = 1.0
            self.within_speed.setDecimals(2)
            self.within_speed.setRange(0.05, 100.0)
            self.within_speed.setSuffix(' yr/s')
            self.within_speed.setValue(1)
        self._change_within(self.within_speed.value())
        self.player.set_runs_per_second(float(self.between_speed.value()))
        self.player.reset_each_run = self.reset_each.isChecked()
        self._fill_runs()
        self.stack.setCurrentWidget(self.board)
        self._redraw()
        self.timer.start()
        return True

    def _fill_runs(self):
        self._syncing = True
        try:
            count = 1 if self.player.sandbox else len(self.player.runs)
            self.run_slider.setMaximum(max(count - 1, 0))
            self.run_slider.setValue(0)
            several = count > 1
            self.run_slider.setVisible(several)
            self.run_caption.setVisible(True)
            self.view_actions['sweep'].setChecked(True)
            self.pause_button.setText('Pause')
            self.player.reset_each_run = True
            self.reset_each.setChecked(True)
            self.settings.layout().setRowVisible(self.between_speed, not self.player.sandbox)
            self.settings.layout().setRowVisible(self.reset_each, not self.player.sandbox)
            self.player.comparing = False
        finally:
            self._syncing = False

    def _tick(self):
        if self.player is None or self.player.paused:
            return
        self.player.advance(self.timer.interval() / 1000.0)
        self._sync_transport()
        self._redraw()

    def _sync_transport(self):
        self._syncing = True
        try:
            if not self.player.sandbox:
                self.run_slider.setValue(self.player.run_index)
            self.pause_button.setText('Play' if self.player.paused else 'Pause')
        finally:
            self._syncing = False

    def _redraw(self):
        if self.player is None:
            return
        try:
            if self.worlds:
                self._render_worlds()
            else:
                render(self.player, self.figure)
        except ValueError as exc:
            self.player.comparing = False
            self.inspection.setPlainText(str(exc))
            return
        self._refresh_inspection()
        self.canvas.draw_idle()
        self.ancestry_controls.setVisible(self.world_mode == 'full')
        if self._within_scale != 1:
            time, end = (value * self._within_scale for value in (self.player.time, self.player.interval()[1]))
            unit = 's' if self._within_scale == SECONDS_PER_YEAR else 'days'
            self.shared_time.setText(f'{time:.4g} / {end:.4g} {unit}')
        else:
            self.shared_time.setText(f'{self.player.time:.2f} / {self.player.interval()[1]:.2f} yr')
        variable = self.player.current.get('variable') or {}
        self.run_caption.setText(run_caption(self.player.current, self.player.playback.get('experiment')))
        self.run_caption.setToolTip(
            f'Composite step {self.player.run_index + 1}' if self.player.sandbox
            else f"Swept variable: {variable.get('parameter', 'Run')}")


    def _distance_changed(self, mode):
        self.distance_mode = mode
        self._redraw()

    def _scale_slot(self, slot):
        slot = self.focused_slot if self.world_mode == 'full' else slot
        scales = ('fit', 'inner', 'outer')
        self.panel_scales[slot] = scales[(scales.index(self.panel_scales[slot]) + 1) % len(scales)]
        self._redraw()

    def _swap_menu(self, slot):
        menu = QMenu(self)
        if self.player.sandbox:
            menu.setToolTipsVisible(True)
        for index, world in enumerate(self.worlds):
            if 'members' in world:
                choices = menu.addMenu(world['name'])
                choices.addAction('Play Full Composite', lambda i=index: self._swap_world(slot, i))
                choices.addSeparator()
                for member in world['members']:
                    member_index = self.worlds.index(member)
                    choices.addAction(member['name'], lambda i=member_index: self._swap_world(slot, i))
            else:
                menu.addAction(world['name'], lambda i=index: self._swap_world(slot, i))
        menu.popup(self.swap_buttons[slot].mapToGlobal(self.swap_buttons[slot].rect().bottomLeft()))
        self.swap_menu = menu

    def _swap_world(self, slot, index):
        slot = self.focused_slot if self.world_mode == 'full' else slot
        self.panel_worlds[slot] = index
        if self.player.sandbox:
            self.player.set_sequences(self.worlds[i] for i in self.panel_worlds if i >= 0)
        self.full_world = index
        self._focus_slot(slot)
        self._redraw()

    def _focus_slot(self, slot):
        slot = self.focused_slot if self.world_mode == 'full' else slot
        index = self.full_world if self.world_mode == 'full' else self.panel_worlds[slot]
        if index < 0 or index >= len(self.worlds):
            return
        self.focused_slot = slot
        self.full_world = index
        world = self.worlds[index]
        self.player.runs = world['runs']
        if not self.player.sandbox:
            self.player.playback = dict(self.player.playback, runs=world['runs'], physics=world['physics'])
        self.player.sample_index = None
        self.player.selected_body = None
        self._inspection_run = None
        self._redraw()

    def _pick_world(self, index):
        if index < 0:
            return
        if self.player is not None and self.player.sandbox:
            sequence_index = self.world_list.item(index).data(Qt.ItemDataRole.UserRole)
            if sequence_index is None:
                return
            self.list_members.clear()
            sequence = self.worlds[sequence_index]
            if 'members' in sequence:
                self.list_members.addItem('Play Full Composite', sequence_index)
                for member in sequence['members']:
                    self.list_members.addItem(member['name'], self.worlds.index(member))
            else:
                self.list_members.addItem(sequence['name'], sequence_index)
            self.list_members.setEnabled('members' in sequence)
            return
        self.full_world = index

    def _select_list_member(self, _index):
        self._show_list_reel()

    def _show_list_reel(self):
        index = self.list_members.currentData()
        if index is not None:
            self._world_view('panels')
            self._swap_world(self.focused_slot, index)

    def _list_double_click(self):
        if self.player.sandbox:
            self._show_list_reel()
        else:
            self._world_view('full')

    def _add_trials(self):
        from ..trial_window import TrialDialog
        current = self.player.current
        selected = next(((world['name'], index)
                         for world in self.player.recorded_worlds
                         for index, run in enumerate(world['runs']) if run is current), None)
        # Read the original document layout before the player adds legacy branch aliases.
        try:
            dialog = TrialDialog(self.playback_path, selected, self)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, 'Sidereel', str(exc))
            return
        running = self.timer.isActive()
        self.timer.stop()
        if not dialog.exec():
            if running:
                self.timer.start()
            return
        if not self.open_playback(self.playback_path):
            if running:
                self.timer.start()
            return
        by_name = {world['name']: index for index, world in enumerate(self.worlds)}
        indices = [by_name[name] for name in dialog.comparison]
        indices.extend(i for i in self.panel_worlds if i >= 0 and i not in indices)
        indices = indices[:4]
        self.panel_worlds = indices + [-1] * (4 - len(indices))
        self.player.set_sequences(self.worlds[index] for index in indices)
        self._focus_slot(1)

    def _create_composite(self):
        from ..experiment_file import _atomic_text, _json_chunks, _read_document
        name, accepted = QInputDialog.getText(self, 'New Composite', 'Name')
        if not accepted:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('Choose Reel Order')
        layout = QFormLayout(dialog)
        available = QComboBox(dialog)
        available.addItems([world['name'] for world in self.player.recorded_worlds])
        members = QListWidget(dialog)
        members.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        add = QPushButton('Add Reel', dialog)
        add.clicked.connect(lambda: members.addItem(available.currentText()))
        remove = QPushButton('Remove Selected Reel', dialog)
        remove.clicked.connect(lambda: members.takeItem(members.currentRow()) if members.currentRow() >= 0 else None)
        layout.addRow(available, add)
        layout.addRow(members)
        layout.addRow(remove)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        if not dialog.exec():
            return
        composite = {'name': name.strip(), 'reels': [members.item(i).text() for i in range(members.count())]}
        try:
            document = _read_document(self.playback_path)
            composites = [*document.get('composites', []), composite]
            validate_composites(document['worlds'], composites)
            document['composites'] = composites
            _atomic_text(self.playback_path, _json_chunks(document))
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, 'Sidereel', str(exc))
            return
        self.open_playback(self.playback_path)
        self._world_view('list')

    def _full_slot(self, slot):
        if self.world_mode == 'full':
            self._world_view('panels')
        else:
            self._focus_slot(slot)
            self._world_view('full')

    def _world_view(self, mode):
        if not self.worlds:
            return
        previous = self.world_mode
        self.world_mode = mode
        self.list_action.blockSignals(True)
        self.list_action.setChecked(mode == 'list')
        self.list_action.blockSignals(False)
        self.player.selected_body = None
        self.ancestry_controls.setVisible(mode == 'full')
        self.world_stack.setCurrentWidget(self.list_page if mode == 'list' else self.world_panels)
        if not self.player.sandbox and previous == 'list' and mode == 'full':
            world = self.worlds[self.full_world]
            self.player.runs = world['runs']
            self.player.playback = dict(self.player.playback, runs=world['runs'], physics=world['physics'])
            self.player.sample_index = None
            self._inspection_run = None
        else:
            self._focus_slot(self.focused_slot)
        self._redraw()

    def _render_worlds(self):
        from copy import copy
        if self.world_mode == 'list':
            if self.player.sandbox:
                return
            self.world_list.blockSignals(True)
            selected = self.world_list.currentRow()
            self.world_list.clear()
            for world in self.worlds:
                run = world['runs'][self.player.run_index]
                events = run.get('events') or ()
                counts = ', '.join(f"{kind}: {sum(e['kind'] == kind for e in events)}"
                                   for kind in ('collision', 'capture', 'merger', 'escape'))
                self.world_list.addItem(f"{run_label(world['name'], run, self.player.playback.get('experiment'))} · {run['status']} · {counts}")
            self.world_list.setCurrentRow(selected)
            self.world_list.blockSignals(False)
            return
        indices = [self.full_world] if self.world_mode == 'full' else self.panel_worlds
        for slot, (panel, _button, canvas) in enumerate(self.world_canvases):
            index = indices[slot] if slot < len(indices) else -1
            visible = index is not None and 0 <= index < len(self.worlds)
            panel.setVisible(visible)
            if not visible:
                continue
            world = self.worlds[index]
            preview = copy(self.player)
            preview.runs = world['runs']
            preview.playback = dict(self.player.playback, physics=world['physics'], runs=preview.runs)
            preview._comparison_key = None
            preview._comparison = None
            if preview.view != VIEW_OVERLAY:
                preview.time = min(max(self.player.time, preview.current['time_start']), preview.current['time_end'])
            # A sample ordinal belongs only to its world's recording.
            preview.sample_index = self.player.sample_index if preview.current is self.player.current else None
            scale_slot = self.focused_slot if self.world_mode == 'full' else slot
            preview.axis_limit = {'fit': None, 'inner': INNER_LIMIT_AU, 'outer': OUTER_LIMIT_AU}[self.panel_scales[scale_slot]]
            if self.planet_closeup.isChecked() and preview.view == VIEW_SWEEP:
                host = _sole_planet(preview.current)
                if host in _samples_until(preview.current, preview.time)[-1]['ids']:
                    preview.center_body = host
                    preview.axis_limit = 0.05
            preview.distance_mode = self.distance_mode
            preview.panel_render = True
            if self.world_mode != 'full' or index != self.full_world:
                preview.selected_body = None
            render(preview, canvas.figure)
            self.world_labels[slot].setStyleSheet('color: #B08D57;' if scale_slot == self.focused_slot else '')
            title = (world['name'] if self.player.sandbox
                     else run_label(world['name'], preview.current, self.player.playback.get('experiment')))
            if 'members' in world:
                member = world['members'][preview.current_index]['name']
                suffix = f"{world['name']} ("
                if member.startswith(suffix) and member.endswith(')'):
                    member = member[len(suffix):-1]
                title = f"{world['name']} · {member}"
            label = self.world_labels[slot]
            label.setToolTip(title)
            if self.player.sandbox:
                label.setProperty('reel_title', title)
                self._elide_reel_title(label)
            else:
                label.setText(title)
            self.scale_buttons[slot].setIcon(panel_icon(SCALE_ICONS[self.panel_scales[scale_slot]]))
            self.scale_buttons[slot].setText('')
            panel.setToolTip('\n'.join(run_notes(preview.current)))
            canvas.draw_idle()

    def _events(self):
        return recorded_events(self.player.current)

    def _refresh_inspection(self):
        from ..observatory import contributions, history_indices
        run = self.player.current
        self._syncing = True
        try:
            run_changed = self._inspection_run is not run
            if run_changed:
                self._inspection_run = run
                self.body_combo.clear()
                self.body_combo.addItem('Choose a body', None)
                bodies = {body['id']: body for body in run.get('bodies', [])}
                names = {key: display_name(key, bodies) for key in bodies}
                for sample in run['samples']:
                    for key in sample['ids']:
                        names.setdefault(key, display_name(key, bodies))
                for key, name in names.items():
                    self.body_combo.addItem(name, key)
                self.event_menu.clear()
                events = self._events()
                self.event_menu.setEnabled(bool(events))
                for index, event in enumerate(events):
                    world = self.worlds[self.full_world]
                    if 'members' in world:
                        world = world['members'][self.player.current_index]
                    text = event_line(event, world['name'], self.player.current,
                                      self.player.playback.get('experiment'), reel=self.player.sandbox)
                    label = self.event_menu.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, 720)
                    action = self.event_menu.addAction(label)
                    action.setToolTip(text)
                    action.triggered.connect(lambda checked=False, i=index + 1: self._scrub_event(i))
            times = self.player.transport_times()
            self.state_slider.setMaximum(len(times) - 1)
            index = max((i for i, time in enumerate(times) if time <= self.player.time), default=0)
            self.state_slider.setValue(index)
            key = self.player.selected_body
            self.history_combo.clear()
            self.history_combo.addItem('Body history: existence → removal → following state', None)
            if key:
                for i in history_indices(run, key):
                    state = run['samples'][i]
                    self.history_combo.addItem(f"{state['time']:.6g} yr · {state.get('phase') or 'sample'} · "
                                               + ('present' if key in state['ids'] else 'absent after removal'), i)
            details = []
            if key:
                amounts = contributions(run, key)
                details.append('Parcel contributions (solar masses): ' + (', '.join(
                    f"{item['parcel_id']}: {item['mass']:.8g}" for item in amounts) or 'not recorded'))
                removed = next((body for body in run.get('removed_bodies', []) if body['id'] == key), None)
                details.append('Body status: ' + (removed['status'] if removed else
                               ('surviving' if key in run['samples'][-1]['ids'] else 'removed')))
                for event in self._events():
                    if key in event_bodies(event):
                        details.extend(row.text for row in flatten(event, 'Body event'))
            if self.player.comparing:
                start, end = self.player.interval()
                left, right = self.player.runs[self.player.left_index], self.player.runs[self.player.right_index]
                parent = left.get('provenance', {}).get('parent_checkpoint_id')
                common = parent and parent == right.get('provenance', {}).get('parent_checkpoint_id')
                details.append(f'Shared interval: {start:.6g}–{end:.6g} yr. Common checkpoint: '
                               + (str(parent) if common else 'not recorded / different checkpoints'))
                details.extend(row.text for row in flatten([member['samples'][0] for member in (left, right)], 'Starting states'))
            content = []
            event_content = {title: [] for title in self.inspection_pages if title != 'Status'}
            recorded = self.player.recorded_worlds if self.player.sandbox else self.worlds
            for world_index, world in enumerate(recorded):
                for run_index, member in enumerate(world['runs']):
                    # Branch aliases can repeat a run to match the sweep length.
                    if any(member is previous for previous in world['runs'][:run_index]):
                        continue
                    name = (world['name'] if self.player.sandbox
                            else run_label(world['name'], member, self.player.playback.get('experiment')))
                    if self.player.sandbox and member.get('conditions'):
                        content.append(f'<h3 style="margin: 6px 0">{escape(name)} · Conditions</h3><ul>')
                        content.extend(f'<li>{escape(row.text)}</li>' for row in flatten(member['conditions'], 'Condition'))
                        content.append('</ul>')
                    events = recorded_events(member)
                    for section in sections(member, world['name'], experiment=self.player.playback.get('experiment'),
                                            scan=self.player.playback.get('scan'), reel=self.player.sandbox):
                        if section.title == 'Events':
                            for row in section.rows:
                                if row.event_index is None:
                                    continue
                                event = events[row.event_index - 1]
                                category = event_category(event.get('kind', 'event'))
                                self._inspection_page(category)
                                href = f'event/{world_index}/{run_index}/{row.event_index}'
                                event_content.setdefault(category, []).append(
                                    f'<li><a href="{href}">{escape(row.text)}</a></li>')
                            continue
                        content.append(f'<h3 style="margin: 6px 0">{escape(name)} · '
                                       f'{escape(section.title)}</h3><ul>')
                        for row in section.rows:
                            content.append(f'<li title="{escape(row.tooltip, quote=True)}">{escape(row.text)}</li>')
                        content.append('</ul>')
                        if section.title == 'Status' and run_status(member, events) not in ('complete', 'running', 'stopped'):
                            event_content['Run errors'].extend(
                                f'<li>{escape(name)} · {escape(row.text)}</li>' for row in section.rows)
            if details:
                content.append('<h3>Body / comparison</h3><ul>')
                content.extend(f'<li>{escape(text)}</li>' for text in details)
                content.append('</ul>')
            for title, rows in event_content.items():
                self._set_inspection_html(self.inspection_pages[title],
                                          '<ul>' + ''.join(rows) + '</ul>' if rows else 'None recorded')
            self._set_inspection_html(self.inspection, ''.join(content))

        finally:
            self._syncing = False

    def _scrub_state(self, index):
        if self._syncing or self.player is None:
            return
        time = self.player.transport_times()[index]
        self.player.seek(time)
        self.player.sample_index = next((i for i, sample in enumerate(self.player.current['samples'])
                                         if sample['time'] == time), None)
        self._sync_transport()
        self._redraw()

    @staticmethod
    def _set_inspection_html(browser, html):
        # Focus and clock changes must not replace the document or reset scrolling.
        if browser.property('recorded_html') == html:
            return
        position = browser.verticalScrollBar().value()
        browser.document().setDefaultStyleSheet("a { color: #e6c36a; text-decoration: none; }")
        browser.setHtml(html)
        browser.setProperty('recorded_html', html)
        browser.verticalScrollBar().setValue(position)

    def _scrub_event(self, index):
        if isinstance(index, str) and index.startswith('event/'):
            _, world_index, run_index, event_index = index.split('/')
            world_index, run_index, event_index = int(world_index), int(run_index), int(event_index)
            if self.player.sandbox:
                world_index = self.worlds.index(self.player.recorded_worlds[world_index])
            slot = next((slot for slot, world in enumerate(self.panel_worlds) if world == world_index),
                        self.focused_slot)
            self.full_world = world_index
            self.panel_worlds[slot] = world_index
            if self.player.sandbox:
                self.player.set_sequences(self.worlds[i] for i in self.panel_worlds if i >= 0)
            self._focus_slot(slot)
            self.player.comparing = False
            if not self.player.sandbox:
                self.player.set_run(run_index)
            event = recorded_events(self.player.current)[event_index - 1]
        else:
            index = int(index)
            if index <= 0:
                return
            event = self._events()[index - 1]
        self.player.seek(float(event['time']))
        self._sync_transport()
        self._redraw()

    def _select_body(self):
        if self._syncing or self.player is None:
            return
        if self.world_mode != 'full':
            return
        self.player.selected_body = self.body_combo.currentData()
        self._redraw()

    def _scrub_history(self, index):
        sample = self.history_combo.itemData(index)
        if sample is not None:
            self.player.seek_sample(sample)
            self._sync_transport()
            self._redraw()

    def _change_observable(self):
        if self._syncing or self.player is None:
            return
        self.player.set_observable(self.observable_combo.currentData())
        self._redraw()

    def _toggle_pause(self):
        if self.player is None:
            return
        if self.player.paused:
            self.player.play()
        else:
            self.player.pause()
        self.pause_button.setText('Play' if self.player.paused else 'Pause')

    def _change_within(self, value):
        if self.player is not None:
            self.player.set_years_per_second(float(value) / self._within_scale)

    def _change_between(self, value):
        if self.player is not None:
            self.player.set_runs_per_second(float(value))

    def _change_reset(self, checked):
        if self._syncing or self.player is None or self.player.sandbox:
            return
        self.player.reset_each_run = bool(checked)

    def _slide_run(self, value):
        if self._syncing or self.player is None:
            return
        self.player.set_run(int(value))
        self._redraw()

    def _export(self, kind):
        if self.player is None:
            return
        filters = {
            'overlay-png': ('Export overlay PNG', 'PNG (*.png)', '.png', export_overlay_png),
            'overlay-svg': ('Export overlay SVG', 'SVG (*.svg)', '.svg', export_overlay_svg),
            'overlay-csv': ('Export overlay CSV', 'CSV (*.csv)', '.csv', export_overlay_csv),
            'split-png': ('Export split PNG', 'PNG (*.png)', '.png', export_split_png),
            'split-gif': ('Export split GIF', 'GIF (*.gif)', '.gif', export_split_gif),
        }
        title, pattern, suffix, writer = filters[kind]
        path, _filter = QFileDialog.getSaveFileName(self, title, '', pattern)
        if not path:
            return
        destination = Path(path)
        if destination.suffix.lower() != suffix:
            destination = destination.with_suffix(suffix)
        try:
            writer(self.player, destination)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, 'Sidereel', str(exc))
