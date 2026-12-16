"""Qt authoring for a shared sandbox setup and its reels."""

from functools import partial
import json
from pathlib import Path

from PyQt6.QtCore import QBuffer, QIODevice, QSize, QThread, Qt, pyqtSignal
from PyQt6.QtGui import QMovie
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton,
    QStackedWidget, QTabWidget, QVBoxLayout, QWidget,
)

from .branding import STYLE, asset_bytes
from .data import CATALOG, PLANETS, STARS
from .experiment_file import COLLISION_MODES, _atomic_text, _json_chunks
from .reels import DAYS_PER_YEAR
from .sandbox import _sandbox_setup, build_sandbox, empty_sandbox
PHYSICS_LABELS = {
    'collision': 'Collisions',
    'tides': 'Tides',
    'gas_dust_drag': 'Gas and Dust Drag',
    'relativistic_corrections': 'Relativistic Corrections',
    'stellar_mass_loss': 'Stellar Mass Loss',
    'body_detail': 'Body Detail',
    'lasting_tides': 'Lasting Tides',
}
STARTER_CATALOGS = (
    ('Sun and Earth', ('sun', 'earth')),
    ('Inner Planets', ('sun', 'mercury', 'venus', 'earth', 'mars')),
    ('Gas Giants', ('sun', 'jupiter', 'saturn')),
)
CONDITION_LABELS = {
    'mass': 'Adjust Mass',
    'sweep': 'Sweep Mass',
    'remove': 'Scheduled Removal',
    'mass_ramp': 'Gradual Mass Change',
    'physics': 'Physics',
}


class _RecordingJob(QThread):
    built = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, task, parent):
        super().__init__(parent)
        self.task = task

    def run(self):
        try:
            result = self.task()
        except (ValueError, OSError, OverflowError) as exc:
            self.failed.emit(str(exc))
        else:
            self.built.emit(result)


def _save_sandbox(document, path):
    playback = build_sandbox(document)
    playback['source_name'] = path.stem
    _atomic_text(path, _json_chunks(playback))
    return str(path)


class SandboxDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('New Sandbox')
        self.setStyleSheet(STYLE)
        self.resize(650, 485)
        self.document = empty_sandbox()
        self.recording_path = None
        self._builder = None

        layout = QVBoxLayout(self)
        self._pages = QStackedWidget()
        layout.addWidget(self._pages, 1)
        self.tabs = QTabWidget()
        self._pages.addWidget(self.tabs)
        self._setup_tab()
        self._reels_tab()
        self._build_page = QWidget()
        building = QVBoxLayout(self._build_page)
        building.setAlignment(Qt.AlignmentFlag.AlignCenter)
        camera = QLabel()
        self._build_movie = _build_camera_movie(camera)
        camera.setFixedSize(self._build_movie.scaledSize())
        camera.setMovie(self._build_movie)
        building.addWidget(camera, alignment=Qt.AlignmentFlag.AlignHCenter)
        title = QLabel('Building the Reels…')
        title.setProperty('role', 'subheading')
        building.addWidget(title, alignment=Qt.AlignmentFlag.AlignHCenter)
        self._pages.addWidget(self._build_page)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        build = self.buttons.addButton('Build and Open…', QDialogButtonBox.ButtonRole.AcceptRole)
        build.setProperty('primary', True)
        self.buttons.accepted.connect(self._build)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def _setup_tab(self):
        page = QWidget()
        form = QFormLayout(page)
        self.starter = QComboBox()
        self.starter.setAccessibleName('Starter Setup')
        for name, keys in STARTER_CATALOGS:
            names = ', '.join(CATALOG[key].name for key in keys)
            self.starter.addItem(f'{name} ({names})', keys)
        apply = QPushButton('Replace Catalog Bodies')
        apply.setToolTip('Use this starter’s catalog bodies; keep custom bodies and other settings.')
        apply.clicked.connect(self._apply_starter)
        starters = QHBoxLayout()
        starters.addWidget(self.starter, 1)
        starters.addWidget(apply)
        form.addRow('Starter Setup', starters)
        self.duration = _number(0.000001, 1e9, 365.25, suffix=' days')
        form.addRow('Sandbox Duration', self.duration)
        self.dimensions = QComboBox()
        self.dimensions.addItem('Planar (2D)', 2)
        self.dimensions.addItem('Spatial (3D)', 3)
        form.addRow('Dimensions', self.dimensions)
        self.catalog = QComboBox()
        self.catalog.setAccessibleName('Catalog Body')
        for key in sorted((*STARS, *PLANETS), key=lambda key: (CATALOG[key].name.casefold(), key)):
            self.catalog.addItem(f'{CATALOG[key].name} ({key})', key)
        self.catalog.setCurrentIndex(self.catalog.findData('jupiter'))
        add = QPushButton('Add Body')
        add.clicked.connect(self._add_body)
        choices = QHBoxLayout()
        choices.addWidget(self.catalog, 1)
        choices.addWidget(add)
        form.addRow('Catalog', choices)
        self.bodies = QListWidget()
        for key in self.document['setup']['bodies']['catalog']:
            self._append_body(key)
        form.addRow('Starting Bodies', self.bodies)
        buttons = QHBoxLayout()
        remove = QPushButton('Remove Selected Body')
        remove.clicked.connect(lambda: _remove_selected(self.bodies))
        physics = QPushButton('Starting Physics…')
        physics.clicked.connect(self._edit_physics)
        for button in (remove, physics):
            buttons.addWidget(button)
        form.addRow(buttons)
        custom_controls = QHBoxLayout()
        add_custom = QPushButton('Add Custom Body…')
        add_custom.clicked.connect(self._add_custom)
        edit_custom = QPushButton('Edit Custom Bodies (JSON)…')
        edit_custom.clicked.connect(self._edit_custom)
        custom_controls.addWidget(add_custom)
        custom_controls.addWidget(edit_custom)
        form.addRow(custom_controls)
        self.custom_summary = QLabel()
        self.custom_summary.setWordWrap(True)
        self.custom_summary.setTextFormat(Qt.TextFormat.PlainText)
        form.addRow('Custom Bodies', self.custom_summary)
        self._refresh_custom()
        self.tabs.addTab(page, 'Starting Setup')

    def _reels_tab(self):
        page = QWidget()
        form = QFormLayout(page)
        self.reels = QComboBox()
        self.reels.addItems([reel['name'] for reel in self.document['reels']])
        self.reels.currentIndexChanged.connect(self._fill_conditions)
        add = QPushButton('Add Reel…')
        add.clicked.connect(self._add_reel)
        remove = QPushButton('Remove Reel')
        remove.clicked.connect(self._remove_reel)
        reels = QHBoxLayout()
        reels.addWidget(self.reels, 1)
        reels.addWidget(add)
        reels.addWidget(remove)
        form.addRow('Reel', reels)
        self.conditions = QListWidget()
        self.conditions.itemDoubleClicked.connect(lambda _item: self._change_condition(edit=True))
        form.addRow('Conditions', self.conditions)
        controls = QHBoxLayout()
        for text, callback in (
            ('Add Condition…', self._change_condition),
            ('Edit…', lambda: self._change_condition(edit=True)),
            ('Remove', self._remove_condition),
        ):
            button = QPushButton(text)
            button.clicked.connect(callback)
            controls.addWidget(button)
        form.addRow(controls)
        self.tabs.addTab(page, 'Reels')

    def _apply_starter(self):
        catalog = self.starter.currentData()
        custom = self.document['setup']['bodies']['new'] or []
        retained = {*catalog, *(body['id'] for body in custom)}
        targets = {
            condition['body'] for reel in self.document['reels'] for condition in reel['conditions']
            if 'body' in condition
        }
        targets.update(body['reference_id'] for body in custom if body.get('reference_id'))
        missing = sorted(targets - retained)
        if missing:
            names = ', '.join(CATALOG[key].name if key in CATALOG else key for key in missing)
            self.status.setText(f'This starter would remove bodies still in use: {names}. '
                                'Change those reel conditions or custom body references first.')
            return
        self.bodies.clear()
        for key in catalog:
            self._append_body(key)
        self.status.clear()

    def _add_body(self):
        key = self.catalog.currentData()
        ids = self._body_ids()
        if key in ids:
            return
        if key in STARS:
            existing = next((index for index, body in enumerate(ids) if body in STARS), None)
            if existing is not None:
                self.bodies.takeItem(existing)
        self._append_body(key)

    def _append_body(self, key):
        item = QListWidgetItem(CATALOG[key].name, self.bodies)
        item.setData(Qt.ItemDataRole.UserRole, key)

    def _body_ids(self):
        return [self.bodies.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.bodies.count())]

    def _validate_custom(self, definitions):
        setup = dict(self.document['setup'], bodies={'catalog': self._body_ids(), 'new': definitions or None})
        _sandbox_setup(dict(self.document, setup=setup, dimensions=self.dimensions.currentData(),
                            duration_years=self.duration.value() / DAYS_PER_YEAR))

    def _refresh_custom(self):
        entries = self.document['setup']['bodies']['new'] or []
        self.custom_summary.setText(', '.join(item['id'] for item in entries) or 'None')

    def _add_custom(self):
        bodies = self.document['setup']['bodies']
        existing = bodies['new'] or []
        dialog = _CustomBodyDialog(self, self.dimensions.currentData(),
                                   lambda candidate: self._validate_custom([*existing, candidate]))
        if dialog.exec():
            bodies['new'] = [*existing, dialog.definition]
            self._refresh_custom()
            self.status.clear()

    def _edit_custom(self):
        bodies = self.document['setup']['bodies']
        source = json.dumps(bodies['new'] or [], indent=2)
        value, accepted = QInputDialog.getMultiLineText(self, 'Custom Bodies', 'Custom body definitions (JSON)', source)
        if not accepted:
            return
        try:
            definitions = json.loads(value)
            if not isinstance(definitions, list) or any(
                    not isinstance(item, dict) or not isinstance(item.get('id'), str) for item in definitions):
                raise ValueError('Enter a list of custom body objects with an id.')
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        bodies['new'] = definitions or None
        self._refresh_custom()
        self.status.clear()

    def _edit_physics(self):
        physics = self.document['setup']['physics']
        dialog = _ConditionDialog(self, [], self.duration.value(), physics_only=True,
                                  condition={'kind': 'physics', 'settings': physics})
        if dialog.exec():
            physics.update(dialog.condition()['settings'])

    def _add_reel(self):
        name, accepted = QInputDialog.getText(self, 'Add Reel', 'Reel Name')
        if not accepted:
            return
        name = name.strip()
        if not name or self.reels.findText(name) >= 0:
            self.status.setText('Enter a unique reel name.')
            return
        self.status.clear()
        self.document['reels'].append({'name': name, 'conditions': []})
        self.reels.addItem(name)
        self.reels.setCurrentIndex(self.reels.count() - 1)

    def _remove_reel(self):
        index = self.reels.currentIndex()
        if self.reels.count() > 1:
            self.document['reels'].pop(index)
            self.reels.removeItem(index)
            self._fill_conditions()

    def _current_conditions(self):
        return self.document['reels'][self.reels.currentIndex()]['conditions']

    def _fill_conditions(self):
        self.conditions.clear()
        self.conditions.addItems([_condition_text(condition) for condition in self._current_conditions()])

    def _change_condition(self, *, edit=False):
        conditions = self._current_conditions()
        row = self.conditions.currentRow() if edit else len(conditions)
        if row < 0:
            return
        custom = self.document['setup']['bodies']['new'] or []
        ids = self._body_ids() + [item['id'] for item in custom]
        dialog = _ConditionDialog(self, ids, self.duration.value(), condition=conditions[row] if edit else None)
        if not dialog.exec():
            return
        conditions[row:row + int(edit)] = [dialog.condition()]
        self._fill_conditions()
        self.conditions.setCurrentRow(row)

    def _remove_condition(self):
        row = self.conditions.currentRow()
        if row >= 0:
            self._current_conditions().pop(row)
            self._fill_conditions()

    def _build(self):
        source, _ = QFileDialog.getSaveFileName(self, 'Save Sandbox Recording', 'sandbox.sidereel', 'Sidereel (*.sidereel)')
        if not source:
            return
        path = Path(source)
        if path.suffix.lower() != '.sidereel':
            path = path.with_suffix('.sidereel')
            if path.exists() and QMessageBox.question(self, 'Replace Recording', f'Replace {path.name}?') != QMessageBox.StandardButton.Yes:
                return
        self.document['setup']['bodies']['catalog'] = self._body_ids()
        self.document['duration_years'] = self.duration.value() / DAYS_PER_YEAR
        self.document['dimensions'] = self.dimensions.currentData()
        self._builder = _RecordingJob(partial(_save_sandbox, self.document, path), self)
        self._builder.built.connect(self._built)
        self._builder.failed.connect(self._build_failed)
        self._builder.finished.connect(self._build_finished)
        self._builder.finished.connect(self._builder.deleteLater)
        self.tabs.setEnabled(False)
        self.buttons.setEnabled(False)
        self.status.clear()
        self._pages.setCurrentWidget(self._build_page)
        self._build_movie.start()
        self._builder.start()

    def _built(self, path):
        self.recording_path = path

    def _build_finished(self):
        self._builder = None
        self._build_movie.stop()
        if self.recording_path is not None:
            self.accept()
        else:
            self._pages.setCurrentWidget(self.tabs)
            self.tabs.setEnabled(True)
            self.buttons.setEnabled(True)

    def _build_failed(self, message):
        self.status.setText(message)

    def reject(self):
        if self.buttons.isEnabled():
            super().reject()


class _CustomBodyDialog(QDialog):
    def __init__(self, parent, dimensions, validate):
        super().__init__(parent)
        self.setWindowTitle('Add Custom Body')
        self._validate = validate
        form = QFormLayout(self)
        self.name = QLineEdit()
        self.body_id = QLineEdit()
        self.kind = QComboBox()
        for kind in ('planet', 'asteroid', 'moon', 'star', 'particle'):
            self.kind.addItem('Test particle' if kind == 'particle' else kind.title(), kind)
        self.mass = QLineEdit()
        self.radius = QLineEdit()
        self.kind.currentIndexChanged.connect(self._update_kind)
        form.addRow('Display Name', self.name)
        form.addRow('Unique ID', self.body_id)
        form.addRow('Kind', self.kind)
        form.addRow('Mass (solar masses)', self.mass)
        form.addRow('Radius (AU)', self.radius)
        form.addRow(QLabel('Starting position and velocity are relative to the catalog star.'))
        self.vectors = {}
        for key, label in (('r', 'Position (AU)'), ('v', 'Velocity (AU/Julian year)')):
            fields = QHBoxLayout()
            self.vectors[key] = []
            for axis in 'XYZ'[:dimensions]:
                field = QLineEdit('0')
                field.setAccessibleName(f'{label} {axis}')
                fields.addWidget(QLabel(axis))
                fields.addWidget(field)
                self.vectors[key].append(field)
            form.addRow(label, fields)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        form.addRow(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _update_kind(self):
        particle = self.kind.currentData() == 'particle'
        self.mass.setEnabled(not particle)
        self.radius.setPlaceholderText('Optional' if particle else '')

    def accept(self):
        def number(field, label):
            try:
                return float(field.text())
            except ValueError:
                raise ValueError(f'Enter a number for {label}. Scientific notation is allowed.') from None

        try:
            kind = self.kind.currentData()
            definition = {
                'id': self.body_id.text().strip(), 'name': self.name.text().strip(), 'kind': kind,
                'mass': 0 if kind == 'particle' else number(self.mass, 'mass'),
                'radius': (None if kind == 'particle' and not self.radius.text().strip()
                           else number(self.radius, 'radius')),
                **{key: [number(field, f'{label} {axis}') for axis, field in zip('XYZ', self.vectors[key])]
                   for key, label in (('r', 'position'), ('v', 'velocity'))},
            }
            self._validate(definition)
        except (ValueError, OverflowError) as exc:
            self.status.setText(str(exc))
            return
        self.definition = definition
        super().accept()


class _ConditionDialog(QDialog):
    def __init__(self, parent, bodies, days, condition=None, *, physics_only=False):
        super().__init__(parent)
        self.setWindowTitle('Reel Condition' if not physics_only else 'Starting Physics')
        self._existing_physics = (condition or {}).get('settings') or {}
        self._physics_only = physics_only
        self.form = QFormLayout(self)
        self.kind = QComboBox()
        for key, label in CONDITION_LABELS.items():
            if not physics_only or key == 'physics':
                self.kind.addItem(label, key)
        self.form.addRow('Condition', self.kind)
        self.body = QComboBox()
        self.body.addItems(bodies)
        self.form.addRow('Body', self.body)
        self.percent = _number(-99.999999, 1e9, 50, suffix='%')
        self.form.addRow('Mass Change', self.percent)
        self.start_percent = _number(-99.999999, 1e9, 10, suffix='%')
        self.stop_percent = _number(-99.999999, 1e9, 100, suffix='%')
        self.step_percent = _number(-1e9, 1e9, 10, suffix='%')
        for label, field in (('From', self.start_percent), ('Through', self.stop_percent), ('Increment', self.step_percent)):
            self.form.addRow(label, field)
        self.composite = QCheckBox('Composite')
        self.composite.setToolTip('Group the resulting reels in sweep order.')
        self.form.addRow(self.composite)
        self.at = _number(0.000001, 1e9, days / 2, suffix=' days')
        self.form.addRow('Remove At', self.at)
        self.start = _number(0, 1e9, 0, suffix=' days')
        self.end = _number(0.000001, 1e9, days, suffix=' days')
        self.form.addRow('Start Change At', self.start)
        self.form.addRow('Finish Change At', self.end)
        self.physics = QWidget()
        physics_form = QFormLayout(self.physics)
        physics_form.setContentsMargins(0, 0, 0, 0)
        self.settings = {}
        for key, label in PHYSICS_LABELS.items():
            choice = QComboBox()
            choice.addItem('Use Starting Setting' if not physics_only else 'Default', None)
            values = (tuple(mode for mode in COLLISION_MODES if mode != 'ignore') if key == 'collision' else
                      ('point_mass', 'fixed_oblateness', 'spin') if key == 'body_detail' else (True, False))
            for value in values:
                text = ('On' if value else 'Off') if isinstance(value, bool) else value.replace('_', ' ').title()
                choice.addItem(text, value)
            choice.setCurrentIndex(max(0, choice.findData(self._existing_physics.get(key))))
            self.settings[key] = choice
            physics_form.addRow(label, choice)
        self.form.addRow(self.physics)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.form.addRow(self.buttons)
        self.kind.currentIndexChanged.connect(self._show_fields)
        if condition:
            self.kind.setCurrentIndex(self.kind.findData(condition['kind']))
            self.body.setCurrentText(condition.get('body', ''))
            for key, field, scale in (
                ('percent', self.percent, 1), ('start', self.start_percent, 1), ('stop', self.stop_percent, 1),
                ('step', self.step_percent, 1), ('at_years', self.at, DAYS_PER_YEAR),
                ('start_years', self.start, DAYS_PER_YEAR), ('end_years', self.end, DAYS_PER_YEAR),
            ):
                if key in condition:
                    field.setValue(condition[key] * scale)
            self.composite.setChecked(condition.get('composite', False))
        self._show_fields()

    def _show_fields(self):
        kind = self.kind.currentData()
        fields = {
            self.body: kind != 'physics', self.percent: kind in ('mass', 'mass_ramp'),
            self.start_percent: kind == 'sweep', self.stop_percent: kind == 'sweep',
            self.step_percent: kind == 'sweep', self.composite: kind == 'sweep',
            self.at: kind == 'remove', self.start: kind == 'mass_ramp', self.end: kind == 'mass_ramp',
            self.physics: kind == 'physics',
        }
        for field, visible in fields.items():
            self.form.setRowVisible(field, visible)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(kind == 'physics' or bool(self.body.count()))

    def accept(self):
        if not self._physics_only and self.kind.currentData() == 'physics' and not self.condition()['settings']:
            QMessageBox.information(self, 'Reel Condition', 'Choose at least one physics setting to change.')
            return
        super().accept()

    def condition(self):
        kind = self.kind.currentData()
        if kind == 'physics':
            settings = dict(self._existing_physics)
            for key, field in self.settings.items():
                value = field.currentData()
                if value is None and not self._physics_only:
                    settings.pop(key, None)
                else:
                    settings[key] = value
            return {'kind': kind, 'settings': settings}
        values = {'kind': kind, 'body': self.body.currentText()}
        if kind == 'sweep':
            return dict(values, start=self.start_percent.value(), stop=self.stop_percent.value(),
                        step=self.step_percent.value(), composite=self.composite.isChecked())
        if kind == 'remove':
            return dict(values, at_years=self.at.value() / DAYS_PER_YEAR)
        values['percent'] = self.percent.value()
        if kind == 'mass_ramp':
            return dict(values, start_years=self.start.value() / DAYS_PER_YEAR, end_years=self.end.value() / DAYS_PER_YEAR)
        return values


def _build_camera_movie(parent):
    movie = QMovie(parent=parent)
    data = QBuffer(movie)
    data.setData(asset_bytes('sidereel-camera-three-reels.gif'))
    data.open(QIODevice.OpenModeFlag.ReadOnly)
    movie.setDevice(data)
    movie.setFormat(b'gif')
    movie.setScaledSize(QSize(340, 292))
    return movie


def _remove_selected(widget):
    if widget.currentRow() >= 0:
        widget.takeItem(widget.currentRow())


def _number(minimum, maximum, value, *, suffix):
    field = QDoubleSpinBox()
    field.setDecimals(6)
    field.setRange(minimum, maximum)
    field.setValue(value)
    field.setSuffix(suffix)
    return field


def _condition_text(condition):
    kind = condition['kind']
    title = CONDITION_LABELS[kind]
    if kind == 'physics':
        settings = ', '.join(PHYSICS_LABELS[key] for key in condition['settings'])
        return f'{title} · {settings}' if settings else title
    body = condition['body']
    if kind == 'remove':
        return f'{title} · {body} at day {condition["at_years"] * DAYS_PER_YEAR:g}'
    if kind == 'sweep':
        group = ' · Composite' if condition['composite'] else ''
        return f'{title} · {body} {condition["start"]:+g}% to {condition["stop"]:+g}%{group}'
    return f'{title} · {body} {condition["percent"]:+g}%'
