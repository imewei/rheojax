"""WorkspaceWindow rebuild/open is atomic and survives complex transform results (E2E-1)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from rheojax.core.data import RheoData
from rheojax.gui.foundation.project_codec import load_project_v2, save_project_v2
from rheojax.gui.foundation.state import AppState
from rheojax.gui.workspace import window as window_mod
from rheojax.gui.workspace.window import WorkspaceWindow

W = np.geomspace(0.1, 100, 12)
G = 1000j * W / (1 + 1j * W)


def _complex_transform_state():
    st = AppState()
    st.transform.transform_key = "mastercurve"
    st.transform.result = {
        "input": RheoData(x=W, y=G, x_units="rad/s"),
        "output": RheoData(x=W, y=G, x_units="rad/s"),
        "result": {"n": 1},
    }
    st.ui.mode = "transform"
    return st


def test_window_builds_with_complex_transform_result(qtbot):
    win = WorkspaceWindow(_complex_transform_state())
    qtbot.addWidget(win)
    assert win.startup_error is None
    assert len(win.transform_bodies()) > 0
    win.set_mode("transform")  # no KeyError


def test_failed_rebuild_restores_previous_workspace(qtbot, monkeypatch):
    old = AppState()
    win = WorkspaceWindow(old)
    qtbot.addWidget(win)
    n_fit = len(win.fit_bodies())
    real = window_mod.build_transform_controller
    calls = {"n": 0}

    def flaky(state):
        calls["n"] += 1
        if state is not old:
            raise RuntimeError("cannot render restored state")
        return real(state)

    monkeypatch.setattr(window_mod, "build_transform_controller", flaky)
    with pytest.raises(RuntimeError, match="cannot render"):
        win._rebuild(AppState())

    assert win._state is old
    assert len(win.fit_bodies()) == n_fit
    assert len(win.transform_bodies()) > 0
    win.set_mode("transform")


def test_open_failure_keeps_window_usable_and_project_path(
    qtbot, monkeypatch, tmp_path
):
    from rheojax.gui import compat

    win = WorkspaceWindow(AppState())
    qtbot.addWidget(win)
    win._state.project.path = "keep.rheojax"
    saved = tmp_path / "p.rheojax"
    save_project_v2(AppState(), saved)

    monkeypatch.setattr(
        compat.QFileDialog, "getOpenFileName", lambda *a, **k: (str(saved), "")
    )
    shown = []
    monkeypatch.setattr(
        compat.QMessageBox, "critical", lambda *a, **k: shown.append(a[1:])
    )
    monkeypatch.setattr(win, "_maybe_confirm_active_jobs", lambda fn: fn())
    monkeypatch.setattr(win, "_maybe_confirm_unsaved_changes", lambda fn: fn())

    # The rollback rebuild must succeed, so only fail for the *new* state.
    real = window_mod.build_transform_controller
    old_state = win._state

    def flaky(state):
        if state is not old_state:
            raise RuntimeError("boom")
        return real(state)

    monkeypatch.setattr(window_mod, "build_transform_controller", flaky)
    win._on_open()

    assert shown and shown[0][0] == "Open Failed"
    assert win._state is old_state
    assert win._state.project.path == "keep.rheojax"
    assert len(win.transform_bodies()) > 0


def test_open_saved_project_with_complex_transform_result(qtbot, monkeypatch, tmp_path):
    from rheojax.gui import compat

    path = tmp_path / "t.rheojax"
    save_project_v2(_complex_transform_state(), path)
    reopened = load_project_v2(path)
    win = WorkspaceWindow(AppState())
    qtbot.addWidget(win)
    monkeypatch.setattr(
        compat.QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), "")
    )
    monkeypatch.setattr(win, "_maybe_confirm_active_jobs", lambda fn: fn())
    monkeypatch.setattr(win, "_maybe_confirm_unsaved_changes", lambda fn: fn())
    win._on_open()
    assert win._state.project.path == str(path)
    assert len(win.transform_bodies()) > 0
    assert reopened is not None
