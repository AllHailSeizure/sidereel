"""Add trials to a saved recording while the player remains open."""

from functools import partial

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit,
)

from .reel_trials import recording_revision, save_trials, trial_bodies, trial_parameter, trial_sources
from .sandbox_window import _RecordingJob, _number


class TrialDialog(QDialog):
    def __init__(self, path, selected, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Add Reel Trials')
        self.setMinimumWidth(480)
        self.path = path
        from .playback.player import load_playback
        self.revision = recording_revision(path)
        self.playback = load_playback(path)
        self.comparison = None
        self._job = None

        self.form = QFormLayout(self)
        self.source = QComboBox()
        self._names = set()
        selected_index = 0
        for index, (key, label) in enumerate(trial_sources(self.playback)):
            self.source.addItem(label, key)
            self._names.add(label)
            if key == selected:
                selected_index = index
        self._names.update(group['name'] for group in self.playback.get('composites', ()))
        self.form.addRow('Starting Reel', self.source)

        self.name = QLineEdit()
        self.form.addRow('Trial Name', self.name)
        self.parameter = QComboBox()
        for key, label in (('mass', 'Mass'), ('distance', 'Distance from Star'), ('speed', 'Speed Relative to Star')):
            self.parameter.addItem(label, key)
        self.form.addRow('Variable', self.parameter)
        self.body = QComboBox()
        self.form.addRow('Body', self.body)
        self.starting_value = QLabel()
        self.form.addRow('Selected Value', self.starting_value)
        self.start = _number(0.000001, 1e9, 100, suffix='%')
        self.stop = _number(0.000001, 1e9, 104, suffix='%')
        self.step = _number(-1e9, 1e9, 1, suffix='%')
        self.form.addRow('From', self.start)
        self.form.addRow('Through', self.stop)
        self.form.addRow('Increment', self.step)
        for field in (self.start, self.stop):
            field.setToolTip('100% is the value in the original setup.')
        self.composite = QCheckBox('Composite')
        self.composite.setToolTip('Play the new trials back to back in sweep order.')
        self.form.addRow(self.composite)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.form.addRow(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.calculate = self.buttons.addButton('Calculate and Save', QDialogButtonBox.ButtonRole.AcceptRole)
        self.calculate.setProperty('primary', True)
        self.buttons.accepted.connect(self._build)
        self.buttons.rejected.connect(self.reject)
        self.form.addRow(self.buttons)

        self.source.currentIndexChanged.connect(self._select_source)
        self.parameter.currentIndexChanged.connect(self._select_parameter)
        self.body.currentIndexChanged.connect(self._select_body)
        self.source.setCurrentIndex(selected_index)
        self._select_source()

    def _select_source(self):
        self.name.setText(self._suggested_name())
        preferred = trial_parameter(self.playback, self.source.currentData())
        self.parameter.blockSignals(True)
        self.parameter.setCurrentIndex(max(0, self.parameter.findData(preferred)))
        self.parameter.blockSignals(False)
        self._select_parameter()

    def _select_parameter(self):
        self.body.blockSignals(True)
        self.body.clear()
        self.status.clear()
        try:
            for body_id, name, percent in trial_bodies(
                    self.playback, self.source.currentData(), self.parameter.currentData()):
                self.body.addItem(name, (body_id, percent))
        except ValueError as exc:
            self.status.setText(str(exc))
        self.body.blockSignals(False)
        self._select_body()

    def _suggested_name(self):
        base = self.source.currentText() + ' Trials'
        name, count = base, 1
        while any(label == name or label.startswith(name + ' (') for label in self._names):
            count += 1
            name = f'{base} {count}'
        return name

    def _select_body(self):
        body = self.body.currentData()
        self.calculate.setEnabled(body is not None)
        if body is None:
            self.starting_value.clear()
            return
        percent = body[1]
        self.starting_value.setText(f'{percent:.8g}% of the original value')
        self.start.setValue(percent + 1)
        self.stop.setValue(percent + 4)
        self.step.setValue(1)

    def _build(self):
        body = self.body.currentData()
        if body is None:
            return
        source = self.source.currentData()
        task = partial(save_trials, self.path, source, self.name.text(), body[0],
                       self.start.value(), self.stop.value(), self.step.value(), parameter=self.parameter.currentData(),
                       composite=self.composite.isChecked(),
                       expected_revision=self.revision)
        self._job = _RecordingJob(task, self)
        self._job.built.connect(self._saved)
        self._job.failed.connect(self.status.setText)
        self._job.finished.connect(self._finished)
        self._job.finished.connect(self._job.deleteLater)
        self._set_editable(False)
        self.status.setText('Calculating new trials…')
        self._job.start()

    def _set_editable(self, editable):
        for widget in (self.source, self.name, self.parameter, self.body, self.start, self.stop, self.step, self.composite, self.buttons):
            widget.setEnabled(editable)

    def _saved(self, comparison):
        self.comparison = comparison

    def _finished(self):
        self._job = None
        if self.comparison is not None:
            self.accept()
        else:
            self._set_editable(True)

    def reject(self):
        if self._job is None:
            super().reject()
