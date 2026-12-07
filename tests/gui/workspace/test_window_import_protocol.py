"""Import protocol resolution: loader/core detection beats the GUI heuristic (E2E-7)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from rheojax.core.data import RheoData
from rheojax.core.test_modes import TestModeEnum
from rheojax.gui.foundation.state import AppState
from rheojax.gui.services.data_service import DataService
from rheojax.gui.workspace.window import WorkspaceWindow

T = np.logspace(-2, 2, 40)
G = 1000.0 * np.exp(-T / 0.5)


def _import(qtbot, data):
    state = AppState()
    win = WorkspaceWindow(state)
    qtbot.addWidget(win)
    win._on_import_completed([data])
    return next(iter(state.library.all())), data


def test_loader_detected_protocol_is_used_for_descending_relaxation(qtbot):
    data = RheoData(
        x=T[::-1],
        y=G[::-1],
        x_units="s",
        metadata={"detected_test_mode": TestModeEnum.RELAXATION},
    )
    ref, data = _import(qtbot, data)
    assert ref.protocol_type == "relaxation"
    assert data.metadata["test_mode"] == "relaxation"


def test_explicit_test_mode_overrides_loader_detection(qtbot):
    data = RheoData(
        x=T,
        y=G,
        x_units="s",
        metadata={"test_mode": "creep", "detected_test_mode": TestModeEnum.RELAXATION},
    )
    ref, _ = _import(qtbot, data)
    assert ref.protocol_type == "creep"


@pytest.mark.parametrize("descending", [False, True])
def test_gui_heuristic_is_order_invariant(descending):
    x, y = (T[::-1], G[::-1]) if descending else (T, G)
    data = RheoData(x=x, y=y, x_units="s")
    assert DataService().detect_test_mode(data) == "relaxation"


def test_descending_relaxation_dataset_is_offered_in_fit_step(qtbot):
    state = AppState()
    win = WorkspaceWindow(state)
    qtbot.addWidget(win)
    data = RheoData(
        x=T[::-1],
        y=G[::-1],
        x_units="s",
        metadata={"detected_test_mode": TestModeEnum.RELAXATION},
    )
    win._on_import_completed([data])
    ref = next(iter(state.library.all()))
    bodies = win.fit_bodies()
    bodies[0].set_protocol("relaxation")
    bodies[0].set_model("maxwell")
    bodies[1].select_dataset(ref.id)
    assert state.fit.data_ref == ref.id
