"""Regression tests for the GUI audit batch (workspace layer)."""

from __future__ import annotations

import dataclasses
import math
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from rheojax.core.data import RheoData
from rheojax.gui.foundation.library import DatasetLibrary, DatasetRef
from rheojax.gui.foundation.state import (
    AppState,
    FitState,
    TransformState,
    UiState,
)
from rheojax.gui.workspace.fit import fit_controller
from rheojax.gui.workspace.fit.step6_export import ExportStep
from rheojax.gui.workspace.library_rail import LibraryRail
from rheojax.gui.workspace.pipeline.step1_configure_run import (
    PipelineConfigureRunStep,
)
from rheojax.gui.workspace.transform.step3_run import RunStep
from rheojax.gui.workspace.transform.transform_controller import (
    _input_job_keys,
    infer_output_protocol,
)
from rheojax.gui.workspace.window import WorkspaceWindow


def _ref(id_: str = "d1", ptype: str = "oscillation") -> DatasetRef:
    return DatasetRef(
        id=id_,
        name=id_,
        protocol_type=ptype,
        origin="imported",
        units={},
        row_count=3,
        hash="h",
        provenance={},
        lineage=[],
    )


# ---- fit controller: NUTS inputs (findings 1, 4), multi-start (3, 15) -------


def _lib_with(ptype="relaxation"):
    lib = DatasetLibrary()
    lib.add(_ref("d1", ptype))
    lib.store_payload(
        "d1",
        SimpleNamespace(
            x=np.array([1.0, 2.0, 3.0]), y=np.array([3.0, 2.0, 1.0]), metadata={}
        ),
    )
    return lib


@pytest.mark.usefixtures("qapp")
def test_sample_fn_forwards_fitted_state_and_user_bounds(monkeypatch):
    captured: dict = {}

    def _fake(*a, **kw):
        captured.update(kw)
        return {"posterior_samples": {}}

    monkeypatch.setattr(fit_controller, "run_bayesian_isolated", _fake)
    st = FitState(
        protocol="relaxation",
        model_key="maxwell",
        data_ref="d1",
        nlsq_result={
            "params": {"G0": 1.0},
            "fitted_model_state": {"_gamma_0": 0.05},
            "param_bounds": {"G0": (1.0, 1e10), "eta": (2.0, 2.0)},
        },
    )
    fit_controller._make_sample_fn(_lib_with(), st)({}, {}, {})
    assert captured["fitted_model_state"] == {"_gamma_0": 0.05}
    assert captured["param_bounds"] == {"G0": (1.0, 1e10), "eta": (2.0, 2.0)}


@pytest.mark.usefixtures("qapp")
def test_fit_fn_body_records_bounds_fixed_as_degenerate_and_clamps_jitter(
    monkeypatch,
):
    values: list[float] = []

    def _fake(*_a, **kw):
        values.append(kw["initial_params"]["G0"]["value"])
        return {"success": True, "r_squared": 0.9, "parameters": {"G0": 1.0}}

    monkeypatch.setattr(fit_controller, "run_fit_isolated", _fake)
    init = {
        "G0": {"value": 10.0, "bounds": (9.9, 10.0), "fixed": False},
        "eta": {"value": 3.0, "bounds": (1.0, 5.0), "fixed": True},
    }
    best = fit_controller._fit_fn_body(
        _lib_with(),
        SimpleNamespace(protocol="relaxation"),
        "maxwell",
        {},
        "d1",
        init,
        {"enabled": True, "count": 6},
        {},
        None,
    )
    assert best["param_bounds"] == {"G0": (9.9, 10.0), "eta": (3.0, 3.0)}
    assert len(values) == 6 and all(9.9 <= v <= 10.0 for v in values)


def test_restart_ranking_failed_and_nan_rank_below_real_r2():
    key = fit_controller._r2_sort_key
    failed = {"success": False}
    nan = {"success": True, "r_squared": math.nan}
    bad = {"success": True, "r_squared": -3.0}  # real but poor
    good = {"success": True, "r_squared": 0.9}
    assert key(failed) < key(nan) < key(bad) < key(good)
    assert key(None) == key(failed)


# ---- transform (6, 14) --------------------------------------------------------


def test_run_step_discards_result_if_state_invalidated_mid_run(qtbot):
    st = TransformState(transform_key="smooth_derivative", slots={"x": "d"})

    def _run(*_a, **_k):
        st.revision += 1  # user edit while the nested event loop was running
        return {"output": "stale"}

    step = RunStep(st, run_fn=_run)
    qtbot.addWidget(step)
    step.run()
    assert st.result is None


def test_transform_job_keys_match_delete_guard_and_missing_input_is_tolerated():
    keys = _input_job_keys({"a": "d1", "b": ["d2", "d3"], "c": None})
    assert keys == ["d1:transform", "d2:transform", "d3:transform"]
    lib = DatasetLibrary()  # input deleted mid-run -> KeyError before the fix
    assert infer_output_protocol(lib, "smooth_derivative", {"x": "gone"}) in ("", None)


# ---- export snapshot (7) ------------------------------------------------------


def test_export_bundle_uses_snapshot_not_live_state(qtbot, tmp_path):
    st = FitState(
        protocol="oscillation",
        model_key="maxwell",
        data_ref="d",
        nlsq_result={"params": {"G0": 1.0}},
    )
    step = ExportStep(st, DatasetLibrary())
    qtbot.addWidget(step)
    snap = step._snapshot()
    st.nlsq_result = None  # invalidated while the worker thread is writing
    st.model_key = "other"
    written = step.export_bundle(tmp_path, snap)
    assert "G0" in written["parameters"].read_text()
    assert '"maxwell"' in written["provenance"].read_text()


# ---- pipeline selection prune (13) -------------------------------------------


def test_pipeline_step_prunes_selected_ids_of_deleted_datasets(qtbot):
    state = AppState()
    state.library.add(_ref("a"))
    state.library.add(_ref("b"))
    state.pipeline.selected_dataset_ids = ["a", "b"]
    step = PipelineConfigureRunStep(state.pipeline, state.library)
    qtbot.addWidget(step)
    state.library.remove("a")
    step.refresh()
    assert state.pipeline.selected_dataset_ids == ["b"]


# ---- library rail / window (2, 8, 10, 12) ------------------------------------


def test_rail_context_menu_set_protocol_emits_signal(qtbot, monkeypatch):
    lib = DatasetLibrary()
    lib.add(_ref("d1"))
    rail = LibraryRail(lib)
    qtbot.addWidget(rail)
    monkeypatch.setattr(
        LibraryRail, "_exec_context_menu", lambda self, menu, pos: menu.actions()[2]
    )
    rail.show()
    pos = rail._list.visualItemRect(rail._list.item(0)).center()
    with qtbot.waitSignal(rail.dataset_protocol_change_requested) as sig:
        rail._on_context_menu_requested(pos)
    assert sig.args == ["d1"]


def test_set_protocol_retags_dataset_and_payload(qtbot, monkeypatch):
    state = AppState()
    state.library.add(_ref("d1", "relaxation"))
    payload = RheoData(
        x=np.array([1.0, 2.0]),
        y=np.array([1.0, 2.0]),
        initial_test_mode="relaxation",
        metadata={"test_mode": "relaxation"},
    )
    state.library.store_payload("d1", payload)
    win = WorkspaceWindow(state)
    qtbot.addWidget(win)
    monkeypatch.setattr(win, "_ask_protocol", lambda *_a, **_k: "startup")

    win._on_dataset_protocol_change_requested("d1")

    from rheojax.gui.jobs.process_adapter import _extract_data

    assert state.library.get("d1").protocol_type == "startup"
    stored = state.library.load_payload("d1")
    assert stored.metadata["test_mode"] == "startup"
    assert _extract_data(stored)[3] == "startup"  # pipeline worker follows
    assert [r.id for r in state.library.datasets_of_type("startup")] == ["d1"]
    # a hand-set protocol survives reopening the project
    assert state.library.get("d1").provenance["fit_eligible"] is True


def test_import_survives_source_file_vanishing_before_hashing(qtbot, tmp_path):
    state = AppState()
    win = WorkspaceWindow(state)
    qtbot.addWidget(win)
    gone = tmp_path / "moved.csv"  # never created
    good = tmp_path / "ok.csv"
    good.write_text("a,b\n1,2\n")
    mk = lambda f: RheoData(  # noqa: E731
        x=np.array([1.0, 2.0]),
        y=np.array([1.0, 2.0]),
        domain="frequency",
        metadata={"_source_file": str(f)},
    )
    win._on_import_completed([mk(gone), mk(good)])
    refs = {r.name: r for r in state.library.all()}
    assert set(refs) == {"moved", "ok"}
    assert refs["moved"].hash == "" and refs["ok"].hash != ""


def test_apply_theme_does_not_append_font_size_rule(qtbot):
    state = AppState()
    win = WorkspaceWindow(state)
    qtbot.addWidget(win)
    for theme in ("dark", "light", "dark"):
        win._apply_theme(theme)
        assert "* { font-size" not in QApplication.instance().styleSheet()


def test_open_project_with_unknown_keys_loads_and_bad_archive_reports(
    qtbot, tmp_path, monkeypatch
):
    from rheojax.gui.compat import QFileDialog, QMessageBox
    from rheojax.gui.foundation import project_codec

    @dataclasses.dataclass
    class _FutureUi(UiState):
        sidebar_width: int = 7

    @dataclasses.dataclass
    class _FutureTransform(TransformState):
        brand_new: int = 1

    state = AppState()
    state.ui = _FutureUi()  # serialises an unknown "sidebar_width" key
    state.transform = _FutureTransform()
    path = tmp_path / "p.rheojax"
    project_codec.save_project_v2(state, path)
    with zipfile.ZipFile(path) as z:
        assert b"sidebar_width" in z.read("ui.json")

    loaded = project_codec.load_project_v2(path)  # TypeError before the fix
    assert isinstance(loaded.ui, UiState) and loaded.ui.mode == "fit"

    # A TypeError out of the codec must surface as the "Open Failed" dialog.
    win = WorkspaceWindow(AppState())
    qtbot.addWidget(win)
    shown: list[str] = []
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(path), "")
    )
    monkeypatch.setattr(
        project_codec,
        "load_project_v2",
        lambda *_a, **_k: (_ for _ in ()).throw(TypeError("bad field")),
    )
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **_k: shown.append(a[2]))
    monkeypatch.setattr(win, "_maybe_confirm_active_jobs", lambda f: f())
    monkeypatch.setattr(win, "_maybe_confirm_unsaved_changes", lambda f: f())
    win._on_open()
    assert shown == ["bad field"]
