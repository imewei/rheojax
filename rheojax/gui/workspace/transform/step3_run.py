from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from rheojax.gui.foundation.state import TransformState
from rheojax.gui.utils.layout_helpers import set_panel_margins


def _default_run_fn(transform_key, slots, config):
    # NOTE: TransformService has no .run() method. The real implementation must:
    # 1. Load RheoData payloads from the library for each slot id
    # 2. Use TransformService().apply_transform(transform_key, data_or_list, params=config)
    # 3. For non-blocking: use TransformWorker instead of calling synchronously
    # Tests inject a fake run_fn; wire the real default in build_transform_controller.
    raise NotImplementedError(
        "Wire _default_run_fn via build_transform_controller; inject fake for tests"
    )


class RunStep(QWidget):
    edited = Signal()
    finished = Signal()

    def __init__(
        self,
        state: TransformState,
        run_fn: Callable | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._run_fn = run_fn or _default_run_fn
        self._btn = QPushButton("▶ Run transform", self)
        self._btn.setAccessibleName("Run transform")
        self._status = QLabel("", self)
        lay = QVBoxLayout(self)
        set_panel_margins(lay)
        lay.addWidget(self._btn)
        lay.addWidget(self._status)
        self._btn.clicked.connect(self.run)

    def run(self) -> None:
        # _run_fn's real implementation (transform_controller.py's
        # _make_run_fn) pumps a nested QEventLoop to stay non-blocking, which
        # leaves this same button clickable for the run's whole duration --
        # disable it so a second click can't start an overlapping run.
        self._btn.setEnabled(False)
        # Same stale-result guard as NlsqStep/NutsStep: the nested event loop
        # inside run_fn lets the user invalidate this run (bumps revision).
        revision_at_start = self._state.revision
        try:
            result = self._run_fn(
                self._state.transform_key, self._state.slots, self._state.config
            )
        except NotImplementedError:
            # ponytail: stale-by-construction guard -- transform_controller._make_run_fn
            # is real and build_transform_controller() always injects it, so this only
            # fires if RunStep is ever constructed without a run_fn (skipping
            # build_transform_controller). Delete this branch if that direct-construction
            # path is ever made structurally impossible (e.g. run_fn required).
            self._status.setText("Transform worker is not wired up yet.")
            return
        except Exception as exc:
            self._status.setText(f"Transform failed: {exc}")
            return
        else:
            if self._state.revision != revision_at_start:
                return
            self._state.result = result
            self._status.setText("✓ done")
            self.edited.emit()
            self.finished.emit()
        finally:
            self._btn.setEnabled(True)

    def is_ready(self) -> bool:
        return self._state.result is not None
