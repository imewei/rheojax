"""Regression: the NLSQ parameter table must persist into
FitState.nlsq_config.parameters on every edit, and be refilled from it when a
workspace is (re)built after project Open (it used to come back empty)."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QCheckBox

import rheojax.models  # noqa: F401
from rheojax.gui.foundation.project_codec import load_project_v2, save_project_v2
from rheojax.gui.foundation.state import (
    AppState,
    FitState,
    NlsqConfig,
    ParameterConfig,
)
from rheojax.gui.workspace.fit.step3_nlsq import NlsqStep


def _table_values(step):
    return {
        n: (p.value, p.min_bound, p.max_bound, p.fixed)
        for n, p in step.parameter_table().get_parameters().items()
    }


def _edit(table, name, *, value=None, lo=None, hi=None, fixed=None):
    row = next(r for r in range(table.rowCount()) if table.item(r, 0).text() == name)
    if lo is not None:
        table.item(row, 2).setText(f"{lo:.6g}")
    if hi is not None:
        table.item(row, 3).setText(f"{hi:.6g}")
    if value is not None:
        table.item(row, 1).setText(f"{value:.6g}")
    if fixed is not None:
        table.cellWidget(row, 4).findChild(QCheckBox).setChecked(fixed)


def _step(qtbot, state):
    step = NlsqStep(state)
    qtbot.addWidget(step)
    return step


def test_table_edits_sync_into_nlsq_config(qtbot):
    st = FitState(protocol="oscillation", model_key="maxwell")
    step = _step(qtbot, st)
    step.load_parameters_from_model()
    dirty = []
    step.config_edited.connect(lambda: dirty.append(1))
    table = step.parameter_table()

    _edit(table, "G0", lo=2.0, hi=9e8, value=1234.0)
    _edit(table, "eta", fixed=True)

    saved = {c.name: c for c in st.nlsq_config.parameters}
    assert saved["G0"].value == 1234.0
    assert (saved["G0"].lower, saved["G0"].upper) == (2.0, 9e8)
    assert saved["eta"].fixed is True
    assert saved["G0"].fixed is False
    assert dirty  # project marked dirty without invalidating the NLSQ result


def test_construction_restores_table_from_state(qtbot):
    st = FitState(
        protocol="oscillation",
        model_key="maxwell",
        nlsq_config=NlsqConfig(
            parameters=[
                ParameterConfig("G0", 777.0, 5.0, 1e6, False),
                ParameterConfig("eta", 11.0, 0.5, 100.0, True),
            ]
        ),
    )
    step = _step(qtbot, st)
    assert _table_values(step) == {
        "G0": (777.0, 5.0, 1e6, False),
        "eta": (11.0, 0.5, 100.0, True),
    }


def test_restore_falls_back_to_model_defaults(qtbot):
    # Empty config -> defaults.
    defaults = _table_values(
        _step(qtbot, FitState(protocol="oscillation", model_key="maxwell"))
    )
    assert set(defaults) == {"G0", "eta"}
    # Partial / foreign-name / non-finite entries -> default for that parameter.
    st = FitState(
        protocol="oscillation",
        model_key="maxwell",
        nlsq_config=NlsqConfig(
            parameters=[
                ParameterConfig("G0", 777.0, 5.0, 1e6, True),
                ParameterConfig("not_a_param", 1.0, 0.0, 2.0, False),
                ParameterConfig("eta", 11.0, float("-inf"), float("inf"), True),
            ]
        ),
    )
    vals = _table_values(_step(qtbot, st))
    assert vals["G0"] == (777.0, 5.0, 1e6, True)
    assert vals["eta"] == defaults["eta"]
    assert "not_a_param" not in vals


def test_step1_model_change_resets_to_defaults_and_state(qtbot):
    st = FitState(
        protocol="oscillation",
        model_key="maxwell",
        nlsq_config=NlsqConfig(
            parameters=[ParameterConfig("G0", 777.0, 5.0, 1e6, True)]
        ),
    )
    step = _step(qtbot, st)
    st.model_key = "zener"
    step.load_parameters_from_model()
    vals = _table_values(step)
    assert 777.0 not in [v[0] for v in vals.values()]  # stale edit dropped
    assert all(not v[3] for v in vals.values())
    assert {c.name for c in st.nlsq_config.parameters} == set(vals)


def test_project_save_open_roundtrip_refills_table(qtbot, tmp_path):
    app = AppState()
    app.fit = FitState(protocol="oscillation", model_key="maxwell")
    step = _step(qtbot, app.fit)
    step.load_parameters_from_model()
    table = step.parameter_table()
    _edit(table, "G0", lo=2.0, hi=9e8, value=1234.0)
    _edit(table, "eta", fixed=True)
    before = _table_values(step)

    path = tmp_path / "t.rheojax"
    save_project_v2(app, path)
    loaded = load_project_v2(path)

    step2 = _step(qtbot, loaded.fit)
    assert _table_values(step2) == before
    assert before["eta"][3] is True
