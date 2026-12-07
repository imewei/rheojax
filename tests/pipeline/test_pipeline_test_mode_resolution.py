"""Pipelines resolve a RheoData's test mode exactly like BaseModel.fit does."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.models import Maxwell
from rheojax.pipeline import BayesianPipeline, Pipeline
from rheojax.pipeline.builder import PipelineBuilder

W = np.logspace(-2, 2, 20)
G_STAR = 1e4 * (1j * W * 0.1) / (1 + 1j * W * 0.1)
PAIRED = np.c_[G_STAR.real, G_STAR.imag]


def _tagged() -> RheoData:
    # frequency domain + rad/s: conclusively detected as oscillation
    return RheoData(x=W, y=PAIRED, x_units="rad/s", domain="frequency")


def _untagged() -> RheoData:
    return RheoData(x=W, y=PAIRED.copy(), domain="frequency")


def _explicit() -> RheoData:
    return RheoData(
        x=W, y=PAIRED.copy(), domain="frequency", initial_test_mode="oscillation"
    )


def _reference() -> tuple[float, float]:
    m = Maxwell()
    m.fit(_tagged())
    return float(m.parameters["G0"].value), float(m.parameters["eta"].value)


@pytest.mark.unit
@pytest.mark.parametrize("make", [_tagged, _untagged, _explicit])
def test_pipeline_fit_matches_model_fit_on_paired_moduli(make):
    g0, eta = _reference()
    assert g0 == pytest.approx(1e4, rel=1e-3)
    p = Pipeline(data=make()).fit("maxwell")
    assert p._last_model.parameters["G0"].value == pytest.approx(g0, rel=1e-6)
    assert p._last_model.parameters["eta"].value == pytest.approx(eta, rel=1e-6)
    assert str(p._last_model._test_mode) in ("oscillation", "TestMode.OSCILLATION")


@pytest.mark.unit
@pytest.mark.parametrize("make", [_tagged, _untagged])
def test_bayesian_pipeline_fit_nlsq_records_oscillation(make):
    g0, _ = _reference()
    p = BayesianPipeline(data=make()).fit_nlsq("maxwell")
    assert p._last_model.parameters["G0"].value == pytest.approx(g0, rel=1e-6)
    assert p.data.metadata["test_mode"] == "oscillation"


@pytest.mark.unit
def test_bayesian_pipeline_runs_nuts_in_oscillation_mode():
    p = BayesianPipeline(data=_tagged()).fit_nlsq("maxwell")
    p.fit_bayesian(num_warmup=40, num_samples=40, num_chains=1, seed=0)
    g0 = float(np.mean(np.asarray(p._bayesian_result.posterior_samples["G0"])))
    assert g0 == pytest.approx(1e4, rel=0.05)


@pytest.mark.unit
def test_explicit_test_mode_kwarg_still_wins():
    p = Pipeline(data=_tagged()).fit("maxwell", test_mode="relaxation")
    assert str(p._last_model._test_mode).lower().endswith("relaxation")
    # the result reports the fitted protocol, not the dataset's detected one
    assert str(p.get_fit_result().protocol).lower().endswith("relaxation")


def _relaxation_on_frequency_domain() -> RheoData:
    t = np.geomspace(0.01, 5, 31)
    return RheoData(x=t, y=1000 * np.exp(-t), domain="frequency")


@pytest.mark.unit
def test_fit_result_protocol_follows_explicit_mode_over_domain():
    p = Pipeline(data=_relaxation_on_frequency_domain())
    p.fit("maxwell", test_mode="relaxation")
    assert str(p.get_fit_result().protocol).lower().endswith("relaxation")
    # default overlays predict in the fitted mode too
    p.plot_fit(show=False)
    assert p._current_figure is not None


@pytest.mark.unit
def test_bayesian_pipeline_result_protocol_follows_explicit_mode():
    p = BayesianPipeline(data=_relaxation_on_frequency_domain())
    p.fit_nlsq("maxwell", test_mode="relaxation")
    assert str(p.get_fit_result().protocol).lower().endswith("relaxation")


@pytest.mark.unit
def test_later_fit_without_override_reports_its_own_mode():
    p = Pipeline(data=_tagged())
    p.fit("maxwell", test_mode="relaxation")
    p.fit("maxwell")
    assert str(p.get_fit_result().protocol).lower().endswith("oscillation")


@pytest.mark.unit
def test_builder_replay_uses_resolved_mode(tmp_path):
    g0, _ = _reference()
    csv = tmp_path / "saos.csv"
    csv.write_text(
        "omega,Gp,Gpp\n"
        + "\n".join(f"{w},{a},{b}" for w, a, b in zip(W, PAIRED[:, 0], PAIRED[:, 1]))
        + "\n"
    )
    pipeline = (
        PipelineBuilder()
        .add_load_step(
            str(csv), x_col="omega", y_cols=["Gp", "Gpp"], test_mode="oscillation"
        )
        .add_fit_step("maxwell")
        .build()
    )
    assert pipeline._last_model.parameters["G0"].value == pytest.approx(g0, rel=1e-3)


@pytest.mark.unit
def test_heuristic_only_mode_warns_but_is_not_forwarded(caplog):
    t = np.linspace(0.1, 5, 15)
    data = RheoData(x=t, y=1000 * np.exp(-t), domain="time")
    assert not data.test_mode_confident
    with caplog.at_level(logging.WARNING):
        Pipeline(data=data).fit("maxwell")
    assert any("y-monotonicity" in r.getMessage() for r in caplog.records)


def test_clone_keeps_the_explicit_fitted_mode():
    import numpy as np

    from rheojax.core.data import RheoData
    from rheojax.pipeline import Pipeline

    t = np.geomspace(0.01, 5, 31)
    data = RheoData(x=t, y=1000 * np.exp(-t), domain="frequency")
    parent = Pipeline(data).fit("maxwell", test_mode="relaxation")
    assert parent.get_fit_result().protocol == "relaxation"
    assert parent.clone().get_fit_result().protocol == "relaxation"
