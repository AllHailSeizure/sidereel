"""Movie export options shared by the player and offline renderer."""
from pathlib import Path

from PyQt6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSpinBox,
)
from PyQt6.QtCore import Qt

from .export import export_movie
from .playback.player import run_caption


class ExportDialog(QDialog):
    def __init__(self, source, playback, parent=None, run_index=0, body_color_overrides=None):
        super().__init__(parent)
        self.source = source
        self.body_color_overrides = body_color_overrides
        self.setWindowTitle('Export movie')
        form = QFormLayout(self)
        self.format = QComboBox()
        self.format.addItems(['gif', 'mp4'])
        form.addRow('Format', self.format)
        self.layout_choice = QComboBox()
        self.layout_choice.setEditable(True)
        self.layout_choice.addItems(['auto', 'single', '2x2'])
        form.addRow('Layout (or ROWSxCOLUMNS)', self.layout_choice)
        self.worlds = QListWidget()
        for world in playback.get('worlds') or [{'name': playback.get('name', 'World')}]:
            item = QListWidgetItem(world['name'], self.worlds)
            item.setCheckState(Qt.CheckState.Checked)
        form.addRow('Worlds', self.worlds)
        self.variable = QComboBox()
        for index, run in enumerate(playback['runs']):
            self.variable.addItem(run_caption(run, playback.get('experiment')), index)
        self.variable.setCurrentIndex(run_index)
        form.addRow('Variable value / run', self.variable)
        self.fps = QDoubleSpinBox()
        self.fps.setRange(.1, 240)
        self.fps.setValue(24)
        form.addRow('Frames per second', self.fps)
        self.step = QDoubleSpinBox()
        self.step.setDecimals(6)
        self.step.setRange(.000001, 1e9)
        self.step.setValue(.01)
        form.addRow('Years per frame', self.step)
        self.width_box = QSpinBox()
        self.height_box = QSpinBox()
        for label, box in [('Width (pixels)', self.width_box), ('Height (pixels)', self.height_box)]:
            box.setRange(100, 7680)
            box.setSingleStep(2)
            box.setValue(960)
            form.addRow(label, box)
        self.output = QLineEdit()
        form.addRow('Output path', self.output)
        browse = QPushButton('Choose output…')
        browse.clicked.connect(self._choose_output)
        form.addRow(browse)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._export)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _choose_output(self):
        extension = self.format.currentText()
        path, _ = QFileDialog.getSaveFileName(self, 'Export movie', '', f'{extension.upper()} (*.{extension})')
        if path:
            self.output.setText(str(Path(path).with_suffix('.' + extension)))

    def _export(self):
        if not self.output.text().strip():
            QMessageBox.warning(self, 'Export movie', 'Choose an output path.')
            return
        worlds = [self.worlds.item(i).text() for i in range(self.worlds.count())
                  if self.worlds.item(i).checkState() == Qt.CheckState.Checked]
        try:
            export_movie(self.source, self.output.text(), format=self.format.currentText(),
                         layout=self.layout_choice.currentText(), worlds=worlds,
                         run_index=self.variable.currentData(), fps=self.fps.value(),
                         body_color_overrides=self.body_color_overrides,
                         years_per_frame=self.step.value(), size=(self.width_box.value(), self.height_box.value()))
        except (ValueError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, 'Export movie', str(exc))
            return
        self.accept()
