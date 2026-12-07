"""Applied prior rows are tracked explicitly, not inferred from values (round 11)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from rheojax.gui.foundation.project_codec import load_project_v2, save_project_v2
from rheojax.gui.foundation.state import AppState, FitState
from rheojax.gui.workspace.fit.fit_controller import build_fit_controller
from rheojax.gui.workspace.fit.step4_nuts import NutsStep


def _state():
    return FitState(
        model_key="generalized_maxwell",
        protocol="relaxation",
        model_config={"n_modes": 1},
        nlsq_result={"params": {"G_inf": 100.0, "G_1": 1000.0, "tau_1": 0.1}},
    )


def _step(qtbot, state):
    sent = {}

    def sample(priors, init, cfg):
        sent.clear()
        sent.update(priors)
        return {"posterior_samples": {"tau_1": np.array([0.1])}}

    step = NutsStep(state, sample_fn=sample)
    qtbot.addWidget(step)
    return step, sent


def _apply_loc(step, name, offset):
    """Select a row, nudge its loc by offset and click Apply (real handler)."""
    ed = step.priors_editor()
    ed._current_param = name
    ed._load_prior_to_editor(name)
    box = ed._param_spinboxes["loc"]
    box.setValue(box.value() + offset)
    ed._apply_prior()


def test_untouched_rows_are_not_sent_as_overrides(qtbot):
    step, sent = _step(qtbot, _state())
    step.load_suggested_priors()
    step.run()
    assert "tau_1" not in sent  # the model's own tau prior applies
    assert step._state.nuts_config.priors == {}


@pytest.mark.parametrize("offset", [0.0, -1e-6, 1e-9, 0.2])
def test_applied_row_survives_whatever_its_distance_from_the_suggestion(qtbot, offset):
    state = _state()
    step, sent = _step(qtbot, state)
    step.load_suggested_priors()
    suggested_loc = step.suggested_priors()["tau_1"]["loc"]

    _apply_loc(step, "tau_1", offset)
    step.run()

    assert sent["tau_1"]["type"] == "lognormal"
    assert sent["tau_1"]["loc"] == pytest.approx(suggested_loc + offset, abs=2e-6)
    assert set(state.nuts_config.priors) == {"tau_1"}


def test_set_prior_counts_as_applied_even_at_the_suggested_value(qtbot):
    step, sent = _step(qtbot, _state())
    step.load_suggested_priors()
    s = step.suggested_priors()["tau_1"]
    step.priors_editor().set_prior("tau_1", "lognormal", loc=s["loc"], scale=s["scale"])
    step.run()
    assert "tau_1" in sent


def test_applied_flag_survives_project_round_trip(qtbot, tmp_path):
    app = AppState()
    app.fit = _state()
    step, _ = _step(qtbot, app.fit)
    step.load_suggested_priors()
    _apply_loc(step, "tau_1", 0.0)  # applied at exactly the displayed value
    path = tmp_path / "p.rheojax"
    save_project_v2(app, path)

    reopened = load_project_v2(path)
    step2, sent2 = _step(qtbot, reopened.fit)
    step2.run()
    assert "tau_1" in sent2
    assert set(reopened.fit.nuts_config.priors) == {"tau_1"}


def test_reopened_project_without_applied_rows_sends_no_model_covered_row(
    qtbot, tmp_path
):
    app = AppState()
    app.fit = _state()
    path = tmp_path / "p.rheojax"
    save_project_v2(app, path)
    step, sent = _step(qtbot, load_project_v2(path).fit)
    step.run()
    assert "tau_1" not in sent


def test_reset_clears_applied_rows(qtbot):
    state = _state()
    step, sent = _step(qtbot, state)
    step.load_suggested_priors()
    _apply_loc(step, "tau_1", 0.3)
    assert "tau_1" in state.nuts_config.priors
    step.priors_editor()._reset_priors()
    assert state.nuts_config.priors == {}
    step.run()
    assert "tau_1" not in sent


def test_set_prior_after_apply_wins(qtbot):
    step, sent = _step(qtbot, _state())
    step.load_suggested_priors()
    _apply_loc(step, "tau_1", 0.0)
    s = step.suggested_priors()["tau_1"]
    step.priors_editor().set_prior(
        "tau_1", "lognormal", loc=s["loc"] + 0.5, scale=s["scale"]
    )
    step.run()
    assert sent["tau_1"]["loc"] == pytest.approx(s["loc"] + 0.5, abs=2e-6)


@pytest.mark.parametrize(
    "step_index, signal", [(0, "edited"), (0, "config_edited"), (1, "edited")]
)
def test_upstream_switch_drops_applied_priors(qtbot, step_index, signal):
    app = AppState()
    app.fit = _state()
    _, bodies = build_fit_controller(app)
    for body in bodies:
        qtbot.addWidget(body)
    nuts = bodies[3]
    nuts.load_suggested_priors()
    _apply_loc(nuts, "tau_1", 0.3)
    assert "tau_1" in app.fit.nuts_config.priors

    getattr(bodies[step_index], signal).emit()

    assert app.fit.nuts_config.priors == {}
    assert nuts.priors_editor().get_all_priors() == {}


def test_set_prior_is_persisted(qtbot):
    state = _state()
    step, _ = _step(qtbot, state)
    step.load_suggested_priors()
    step.priors_editor().set_prior("tau_1", "lognormal", loc=0.5, scale=1.0)
    assert state.nuts_config.priors["tau_1"]["loc"] == 0.5
