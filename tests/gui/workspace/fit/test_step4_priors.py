from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from rheojax.gui.foundation.state import FitState
from rheojax.gui.workspace.fit.step4_nuts import NutsStep


def test_load_suggested_priors_seeds_editor(qtbot):
    st = FitState(nlsq_result={"params": {"a": 1.0, "b": 2.0}, "r_squared": 0.9})
    step = NutsStep(st)
    qtbot.addWidget(step)
    step.load_suggested_priors()
    priors = step.priors_editor().get_all_priors()
    assert set(priors.keys()) >= {"a", "b", "sigma"}


def test_run_falls_back_to_suggested_priors_when_editor_never_seeded(qtbot):
    # load_suggested_priors() is never called here -- the editor stays empty,
    # so to_numpyro_priors() returns {} and run() must fall back to the raw
    # suggested_priors() (map_centered_priors of the NLSQ MAP estimate)
    # rather than sampling with no priors at all.
    st = FitState(nlsq_result={"params": {"a": 1.0}, "r_squared": 0.9})
    captured = {}

    def fake_sample_fn(priors, warm_start, config):
        captured["priors"] = priors
        return {"posterior_samples": {"a": [1.0]}}

    step = NutsStep(st, sample_fn=fake_sample_fn)
    qtbot.addWidget(step)

    step.run()

    assert captured["priors"] == step.suggested_priors()
    assert captured["priors"]["a"]["type"] == "lognormal"
    assert "sigma" in captured["priors"]


def test_run_uses_edited_priors(qtbot):
    st = FitState(nlsq_result={"params": {"a": 1.0}, "r_squared": 0.9})
    captured = {}

    def fake_sample_fn(priors, warm_start, config):
        captured["priors"] = priors
        return {"posterior_samples": {"a": [1.0]}}

    step = NutsStep(st, sample_fn=fake_sample_fn)
    qtbot.addWidget(step)
    step.load_suggested_priors()
    step.priors_editor().set_prior("a", "normal", loc=5.0, scale=1.0)  # user override

    step.run()
    assert captured["priors"]["a"]["type"] == "normal"
    assert captured["priors"]["a"]["loc"] == 5.0


def _gmm_step(qtbot):
    import numpy as np

    st = FitState(
        model_key="generalized_maxwell",
        model_config={"n_modes": 1},
        nlsq_result={
            "params": {"G_inf": 5.0, "G_1": 1e3, "tau_1": 0.1},
            "r_squared": 0.99,
        },
    )
    captured = {}

    def fake_sample_fn(priors, warm_start, config):
        captured["priors"] = priors
        return {"posterior_samples": {"tau_1": np.array([0.1])}}

    step = NutsStep(st, sample_fn=fake_sample_fn)
    qtbot.addWidget(step)
    step.load_suggested_priors()
    return step, captured


def test_unedited_suggestions_defer_to_the_model_tau_prior(qtbot):
    """GMM's tau prior and data window apply unless the user edits the row."""
    import numpy as np

    from rheojax.models import GeneralizedMaxwell

    step, captured = _gmm_step(qtbot)
    step.run()
    sent = captured["priors"]
    assert "tau_1" not in sent
    assert sent["G_1"] == step.suggested_priors()["G_1"]  # no model prior for G_i

    # Applied as BayesianService does, the model keeps its data window.
    model = GeneralizedMaxwell(1)
    for name, spec in sent.items():
        if name in model.parameters:
            model.parameters.get(name).prior = spec
    t = np.logspace(-2, 0.5, 20)
    bounds = {n: model.parameters.get(n).bounds for n in model.parameters}
    out = model.bayesian_parameter_bounds(bounds, t, t, "relaxation")
    assert out["tau_1"] == pytest.approx((0.1 * t.min(), 10.0 * t.max()))


def test_edited_tau_row_stays_a_user_override(qtbot):
    step, captured = _gmm_step(qtbot)
    step.priors_editor().set_prior("tau_1", "lognormal", loc=1.0, scale=0.5)
    step.run()
    assert captured["priors"]["tau_1"] == {
        "type": "lognormal",
        "loc": pytest.approx(1.0),
        "scale": pytest.approx(0.5),
    }
