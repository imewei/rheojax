"""NUTS priors and sampler settings persist with the project (GW2-3)."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from rheojax.gui.foundation.project_codec import load_project_v2, save_project_v2
from rheojax.gui.foundation.state import AppState, FitState
from rheojax.gui.workspace.fit.step4_nuts import NutsStep


def _state():
    return FitState(
        model_key="maxwell",
        nlsq_result={"success": True, "params": {"G0": 1e5, "eta": 5e4}},
    )


def _edit_prior(step, name, loc):
    editor = step.priors_editor()
    row = editor._parameters.index(name)
    editor._table.selectRow(row)
    editor._param_spinboxes["loc"].setValue(loc)
    editor._apply_btn.click()


def test_user_prior_edit_is_stored_and_marks_dirty(qtbot):
    st = _state()
    step = NutsStep(st)
    qtbot.addWidget(step)
    step.load_suggested_priors()
    assert st.nuts_config.priors == {}

    with qtbot.waitSignal(step.config_edited, timeout=1000):
        _edit_prior(step, "G0", 34.5)

    assert st.nuts_config.priors["G0"]["loc"] == 34.5
    # Only the applied row is stored; seeded suggestion rows are not.
    assert set(st.nuts_config.priors) == {"G0"}
    assert st.nuts_config.priors["G0"] == step.priors_editor().to_numpyro_priors()["G0"]


def test_edited_priors_survive_save_and_reopen(qtbot, tmp_path):
    app = AppState()
    app.fit = _state()
    step = NutsStep(app.fit)
    qtbot.addWidget(step)
    step.load_suggested_priors()
    _edit_prior(step, "G0", 34.5)
    path = tmp_path / "p.rheojax"
    save_project_v2(app, path)

    reopened = load_project_v2(path)
    captured = {}

    def fake_sample_fn(priors, warm_start, config):
        captured["priors"] = priors
        return {"posterior_samples": {"G0": [1.0]}}

    step2 = NutsStep(reopened.fit, sample_fn=fake_sample_fn)
    qtbot.addWidget(step2)
    assert step2.priors_editor().to_numpyro_priors()["G0"]["loc"] == 34.5
    step2.run()
    assert captured["priors"]["G0"]["loc"] == 34.5
    assert captured["priors"]["G0"]["loc"] != step2.suggested_priors()["G0"]["loc"]


def test_sampler_setting_edit_marks_dirty_and_persists(qtbot, tmp_path):
    app = AppState()
    app.fit = _state()
    step = NutsStep(app.fit)
    qtbot.addWidget(step)
    with qtbot.waitSignal(step.config_edited, timeout=1000):
        step._warmup.setValue(321)
    with qtbot.waitSignal(step.config_edited, timeout=1000):
        step._target.setValue(0.9)
    path = tmp_path / "p.rheojax"
    save_project_v2(app, path)
    cfg = load_project_v2(path).fit.nuts_config
    assert cfg.num_warmup == 321
    assert cfg.target_accept == pytest.approx(0.9)


def test_automatic_suggestion_discards_stored_edits_without_dirtying(qtbot):
    st = _state()
    step = NutsStep(st)
    qtbot.addWidget(step)
    step.load_suggested_priors()
    _edit_prior(step, "G0", 34.5)
    assert st.nuts_config.priors

    fired = []
    step.config_edited.connect(lambda: fired.append(1))
    step.load_suggested_priors()  # e.g. a fresh NLSQ result arrives

    assert st.nuts_config.priors == {}
    assert fired == []
    assert step.priors_editor().to_numpyro_priors() == step.suggested_priors()


def test_reset_restores_suggestion_and_clears_stored_edits(qtbot):
    st = _state()
    step = NutsStep(st)
    qtbot.addWidget(step)
    step.load_suggested_priors()
    _edit_prior(step, "G0", 34.5)

    with qtbot.waitSignal(step.config_edited, timeout=1000):
        step.priors_editor()._reset_btn.click()

    assert st.nuts_config.priors == {}
    assert step.priors_editor().to_numpyro_priors() == step.suggested_priors()


def test_window_marks_project_dirty_for_prior_and_sampler_edits(qtbot):
    from rheojax.gui.workspace.window import WorkspaceWindow

    app = AppState()
    app.fit.model_key = "maxwell"
    app.fit.nlsq_result = {"success": True, "params": {"G0": 1e5, "eta": 5e4}}
    win = WorkspaceWindow(app)
    qtbot.addWidget(win)
    nuts = next(b for b in win._fit_bodies if isinstance(b, NutsStep))
    nuts.load_suggested_priors()
    assert app.project.dirty is False

    _edit_prior(nuts, "G0", 12.0)
    assert app.project.dirty is True

    app.project.dirty = False
    nuts._samples.setValue(nuts._samples.value() + 50)
    assert app.project.dirty is True
