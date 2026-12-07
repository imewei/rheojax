"""Priors round trip editor <-> sampler <-> project, and reopened suggestions (E2E-3, E2E-4)."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from rheojax.core.numpyro_model_builder import prior_dict_to_dist
from rheojax.gui.foundation.project_codec import load_project_v2, save_project_v2
from rheojax.gui.foundation.state import AppState, FitState
from rheojax.gui.workspace.fit.step4_nuts import NutsStep

# One prior per family the editor offers, in editor (distribution/params) shape.
EDITOR_PRIORS = {
    "normal": {"loc": 3.0, "scale": 2.0},
    "lognormal": {"loc": 0.5, "scale": 0.7},
    "uniform": {"low": 1.0, "high": 9.0},
    "halfnormal": {"scale": 4.0},
    "exponential": {"scale": 4.0},
    "gamma": {"concentration": 3.0, "rate": 2.5},
    "beta": {"concentration0": 2.5, "concentration1": 4.0},
}


def _state(priors=None):
    st = FitState(
        model_key="maxwell",
        nlsq_result={"success": True, "params": {"G0": 1e5, "eta": 5e4}},
    )
    if priors is not None:
        st.nuts_config.priors = priors
    return st


def _numpyro_moments(spec):
    import numpyro.distributions as dist

    d = prior_dict_to_dist(spec, dist)
    return float(d.mean), float(d.variance)


@pytest.mark.parametrize("family", sorted(EDITOR_PRIORS))
def test_every_family_survives_sampler_to_editor_to_sampler(qtbot, family):
    step = NutsStep(_state())
    qtbot.addWidget(step)
    ed = step.priors_editor()
    ed.set_parameters(["p"])
    ed.set_prior("p", family, **EDITOR_PRIORS[family])
    sent = ed.to_numpyro_priors()

    # Persist as the project does (sampler shape), restore into a fresh step.
    step2 = NutsStep(_state(sent))
    qtbot.addWidget(step2)
    restored = step2.priors_editor().to_numpyro_priors()

    assert restored["p"].keys() == sent["p"].keys()
    for key, value in sent["p"].items():
        if key != "type":
            assert restored["p"][key] == pytest.approx(value), key
    assert _numpyro_moments(restored["p"]) == pytest.approx(_numpyro_moments(sent["p"]))


def test_exponential_editor_shows_scale_after_project_reopen(qtbot, tmp_path):
    app = AppState()
    app.fit = _state({"G0": {"type": "exponential", "rate": 0.25}})
    path = tmp_path / "p.rheojax"
    save_project_v2(app, path)
    reopened = load_project_v2(path)
    assert reopened.fit.nuts_config.priors["G0"] == {
        "type": "exponential",
        "rate": 0.25,
    }

    step = NutsStep(reopened.fit)
    qtbot.addWidget(step)
    entry = step.priors_editor().get_prior("G0")
    assert entry["distribution"] == "exponential"
    assert entry["params"] == {"scale": pytest.approx(4.0)}
    # The on-disk schema is untouched by merely opening the editor.
    assert reopened.fit.nuts_config.priors["G0"] == {
        "type": "exponential",
        "rate": 0.25,
    }


def test_reopened_project_without_edits_shows_suggestion_but_stores_nothing(qtbot):
    st = _state()
    assert st.nuts_config.priors == {}
    step = NutsStep(st)
    qtbot.addWidget(step)

    shown = step.priors_editor().to_numpyro_priors()
    assert set(shown) == {"G0", "eta", "sigma"}
    assert shown == step.suggested_priors()
    assert st.nuts_config.priors == {}  # "no edits" stays distinguishable


def test_no_nlsq_result_leaves_editor_empty(qtbot):
    step = NutsStep(FitState(model_key="maxwell"))
    qtbot.addWidget(step)
    assert step.priors_editor().to_numpyro_priors() == {}
