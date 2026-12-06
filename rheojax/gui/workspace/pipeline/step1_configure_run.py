"""Pipeline mode's single step body: assemble a step sequence, select datasets, Run All.

No per-step "Run Step" button by design (design spec §3) -- running a single step interactively
is already what Fit/Transform modes are for. This widget only supports batch orchestration.

Each step type has real configuration controls (model/NUTS for "fit", path/format for
"export", transform key for "transform") -- an earlier version of this widget only collected
config for "transform" steps, so a user-added "fit" or "export" step had an empty {} config and
failed with KeyError at execute() time. is_ready() now also validates that every configured
step has the fields execute() actually requires, not just that the steps list is non-empty.
"""

from __future__ import annotations

import uuid

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from rheojax.core.registry import ModelRegistry, TransformRegistry
from rheojax.gui.foundation.state import PipelineStepConfig
from rheojax.gui.widgets import RheoComboBox
from rheojax.gui.workspace.transform.slots_spec import _MULTI, _TYPED_PAIRS

_EXCLUDED_TRANSFORM_KEYS = set(_MULTI) | set(_TYPED_PAIRS)
_DATASET_ID_ROLE = Qt.ItemDataRole.UserRole


def _step_config_is_complete(step: PipelineStepConfig) -> bool:
    """A step's config must actually satisfy what execute() requires for that step_type
    (§3.2/§3.4) -- an empty {} is never valid for "fit" or "export"."""
    if step.step_type == "transform":
        return bool(step.config.get("name"))
    if step.step_type == "fit":
        return bool(step.config.get("model_name"))
    if step.step_type == "export":
        return bool(step.config.get("path"))
    return False


class PipelineConfigureRunStep(QWidget):
    edited = Signal()
    run_requested = Signal()

    def __init__(self, state, library, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self._library = library

        self._step_type_combo = RheoComboBox(self)
        self._step_type_combo.addItems(["transform", "fit", "export"])

        self._transform_key_combo = RheoComboBox(self)
        self._transform_key_combo.addItems(self.available_transform_keys())

        self._fit_model_combo = RheoComboBox(self)
        self._fit_model_combo.addItems(ModelRegistry.list_models())
        self._fit_run_nuts_checkbox = QCheckBox("Run NUTS after NLSQ", self)

        self._export_path_edit = QLineEdit(self)
        self._export_path_edit.setPlaceholderText(
            "/path/to/output_{id}.csv  ({id} = dataset id)"
        )
        self._export_path_edit.setAccessibleName("Export output path")
        # Every other file-touching action in the app (Open, Save As, Import)
        # goes through QFileDialog -- this was the one exception, a bare text
        # field with no browse affordance and no native overwrite check.
        self._export_browse_btn = QPushButton("Browse…", self)
        self._export_browse_btn.setAccessibleName("Browse for export output path")
        self._export_browse_btn.clicked.connect(self._on_browse_export_path_clicked)
        self._export_format_combo = RheoComboBox(self)
        self._export_format_combo.addItems(["csv", "json", "xlsx", "hdf5"])

        self._add_step_btn = QPushButton("+ Add Step", self)
        self._add_step_btn.clicked.connect(self._on_add_step_clicked)
        self._step_list = QListWidget(self)
        # Reopening a saved project starts with state.steps already populated
        # -- without seeding here, _step_list stays empty while state.steps
        # isn't, so _on_remove_step_clicked's row-index lookup desyncs from
        # the real list and deletes the wrong step.
        for step in self._state.steps:
            self._step_list.addItem(QListWidgetItem(f"{step.step_type}: {step.config}"))
        self._remove_step_btn = QPushButton("Remove Selected Step", self)
        self._remove_step_btn.clicked.connect(self._on_remove_step_clicked)
        self._move_up_btn = QPushButton("Move Up", self)
        self._move_up_btn.clicked.connect(self._on_move_step_up_clicked)
        self._move_down_btn = QPushButton("Move Down", self)
        self._move_down_btn.clicked.connect(self._on_move_step_down_clicked)
        step_actions_layout = QHBoxLayout()
        step_actions_layout.addWidget(self._move_up_btn)
        step_actions_layout.addWidget(self._move_down_btn)

        self._dataset_list = QListWidget(self)
        self._dataset_list.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self._refresh_dataset_list()
        self._dataset_list.itemSelectionChanged.connect(
            self._on_dataset_selection_changed
        )

        self._run_all_btn = QPushButton("▶ Run All", self)
        self._run_all_btn.setAccessibleName("Run All")
        self._run_all_btn.clicked.connect(self.run_requested.emit)

        export_path_row = QHBoxLayout()
        export_path_row.addWidget(self._export_path_edit)
        export_path_row.addWidget(self._export_browse_btn)

        layout = QVBoxLayout(self)
        layout.addWidget(self._step_type_combo)
        layout.addWidget(self._transform_key_combo)
        layout.addWidget(self._fit_model_combo)
        layout.addWidget(self._fit_run_nuts_checkbox)
        layout.addLayout(export_path_row)
        layout.addWidget(self._export_format_combo)
        layout.addWidget(self._add_step_btn)
        layout.addWidget(self._step_list)
        layout.addWidget(self._remove_step_btn)
        layout.addLayout(step_actions_layout)
        layout.addWidget(self._dataset_list)
        layout.addWidget(self._run_all_btn)

    def available_transform_keys(self) -> list[str]:
        return [
            k
            for k in TransformRegistry.list_transforms()
            if k not in _EXCLUDED_TRANSFORM_KEYS
        ]

    def add_step(self, step_type: str, config: dict) -> None:
        step = PipelineStepConfig(
            id=uuid.uuid4().hex, step_type=step_type, config=dict(config)
        )
        self._state.steps.append(step)
        self._step_list.addItem(QListWidgetItem(f"{step.step_type}: {step.config}"))
        self.edited.emit()

    def _on_browse_export_path_clicked(self) -> None:
        # getSaveFileName rather than getOpenFileName -- this picks a
        # destination path (with the OS's native overwrite confirmation),
        # not an existing file to read. "{id}" in the returned path is a
        # per-dataset placeholder BatchRunner._substitute_dataset_id()
        # replaces before execute() runs, not a literal file the dialog
        # needs to resolve.
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Choose export output path",
            self._export_path_edit.text() or "output_{id}.csv",
        )
        if path:
            self._export_path_edit.setText(path)

    def _on_add_step_clicked(self) -> None:
        step_type = self._step_type_combo.currentText()
        if step_type == "transform":
            config = {"name": self._transform_key_combo.currentText()}
        elif step_type == "fit":
            config = {
                "model_name": self._fit_model_combo.currentText(),
                "run_nuts": self._fit_run_nuts_checkbox.isChecked(),
            }
        else:  # "export"
            config = {
                "path": self._export_path_edit.text(),
                "format": self._export_format_combo.currentText(),
            }
        self.add_step(step_type, config)

    def _on_remove_step_clicked(self) -> None:
        row = self._step_list.currentRow()
        if row < 0:
            return
        choice = QMessageBox.question(
            self,
            "Remove Step",
            "Remove this step? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if choice != QMessageBox.StandardButton.Yes:
            return
        self._step_list.takeItem(row)
        del self._state.steps[row]
        self.edited.emit()

    def _swap_steps(self, row: int, other_row: int) -> None:
        steps = self._state.steps
        steps[row], steps[other_row] = steps[other_row], steps[row]
        for r in (row, other_row):
            self._step_list.item(r).setText(f"{steps[r].step_type}: {steps[r].config}")
        self._step_list.setCurrentRow(other_row)
        self.edited.emit()

    def _on_move_step_up_clicked(self) -> None:
        row = self._step_list.currentRow()
        if row <= 0:
            return
        self._swap_steps(row, row - 1)

    def _on_move_step_down_clicked(self) -> None:
        row = self._step_list.currentRow()
        if row < 0 or row >= self._step_list.count() - 1:
            return
        self._swap_steps(row, row + 1)

    def refresh(self) -> None:
        """Rebuild the dataset list from the library (call on library changes)."""
        self._refresh_dataset_list()

    def _refresh_dataset_list(self) -> None:
        # clear() deselects all items and fires itemSelectionChanged, which would
        # otherwise overwrite state.selected_dataset_ids with []; block signals
        # while rebuilding, then restore the persisted selection explicitly.
        self._dataset_list.blockSignals(True)
        try:
            self._dataset_list.clear()
            refs = self._library.all()
            # Datasets deleted from the library must not stay selected (a
            # batch run would otherwise try to load missing payloads).
            live_ids = {r.id for r in refs}
            self._state.selected_dataset_ids = [
                i for i in self._state.selected_dataset_ids if i in live_ids
            ]
            for ref in refs:
                item = QListWidgetItem(ref.name)
                item.setData(_DATASET_ID_ROLE, ref.id)
                item.setSelected(ref.id in self._state.selected_dataset_ids)
                self._dataset_list.addItem(item)
        finally:
            self._dataset_list.blockSignals(False)

    def set_selected_dataset_ids(self, ids: list[str]) -> None:
        self._state.selected_dataset_ids = list(ids)
        self.edited.emit()

    def _on_dataset_selection_changed(self) -> None:
        selected = [
            item.data(_DATASET_ID_ROLE) for item in self._dataset_list.selectedItems()
        ]
        self.set_selected_dataset_ids(selected)

    def is_ready(self) -> bool:
        return (
            bool(self._state.steps)
            and all(_step_config_is_complete(s) for s in self._state.steps)
            and bool(self._state.selected_dataset_ids)
        )
