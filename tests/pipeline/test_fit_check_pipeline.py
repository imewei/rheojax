"""``fit_check`` and ``warm_start`` through ``Pipeline`` and ``BatchPipeline``."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.core.fit_check import FitCheckError
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.test_modes import TestMode
from rheojax.models import Zener
from rheojax.pipeline import BatchPipeline, Pipeline

_, jnp = safe_import_jax()

pytestmark = pytest.mark.filterwarnings(
    "ignore:Bayesian fit has questionable convergence:RuntimeWarning",
    "ignore:NUTS is starting without an NLSQ warm start",
)

TRUE = np.array([100.0, 1000.0, 1000.0])  # Ge, Gm, eta; far from model defaults
KW = {"num_warmup": 100, "num_samples": 100, "num_chains": 1, "progress_bar": False}


def relaxation_data() -> RheoData:
    t = np.logspace(-2.0, 2.0, 30)
    pred = np.asarray(
        Zener().model_function(t, jnp.asarray(TRUE), TestMode.RELAXATION)
    ).real
    y = pred * (1 + 0.01 * np.random.default_rng(0).standard_normal(t.size))
    return RheoData(
        x=t, y=y, domain="time", initial_test_mode="relaxation", validate=False
    )


def test_named_model_unfitted_warm_starts():
    pipeline = Pipeline(relaxation_data()).fit_bayesian(
        model="zener", fit_check="warn", **KW
    )
    assert pipeline._last_bayesian_result.fit_check.init.applied is True


def test_midpoint_when_warm_start_false(monkeypatch):
    seen = {}
    original = Zener.fit_bayesian

    def spy(self, *a, **k):
        seen.update(k)
        return original(self, *a, **k)

    monkeypatch.setattr(Zener, "fit_bayesian", spy)
    Pipeline(relaxation_data()).fit_bayesian(model="zener", warm_start=False, **KW)
    assert seen["warm_start"] is False
    assert set(seen["initial_values"]) == {"Ge", "Gm", "eta"}


@pytest.fixture(scope="module")
def strict_run():
    pipeline = Pipeline(relaxation_data())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(FitCheckError) as e:
            # explicit far-off start values (the model defaults) keep the start cold
            pipeline.fit_bayesian(
                model="zener",
                warm_start=False,
                fit_check="raise",
                initial_values={"Ge": 1e4, "Gm": 1e5, "eta": 1e3},
                **KW,
            )
    return pipeline, e.value


def test_strict_error_still_publishes_result(strict_run):
    pipeline, error = strict_run
    assert pipeline._last_bayesian_result is not None
    assert pipeline._last_bayesian_result.fit_check.status == "suspect"
    assert pipeline._last_model is not None
    assert pipeline.steps[-1][0] == "fit_bayesian"
    assert pipeline.history[-1][0] == "fit_bayesian"
    assert error.check.status == "suspect"


def test_batch_replay_carries_fit_check_and_fails_file(
    tmp_path, monkeypatch, strict_run
):
    _, error = strict_run
    for name in ("good", "bad"):
        data = relaxation_data()
        (tmp_path / f"{name}.csv").write_text(
            "t,G\n" + "\n".join(f"{a},{b}" for a, b in zip(data.x, data.y)) + "\n"
        )

    template = Pipeline(relaxation_data())
    model = Zener()
    model._last_fit_kwargs = {"test_mode": "relaxation"}
    model._last_bayesian_kwargs = {"fit_check": "raise", "num_samples": 100}
    template.steps = [("fit", model), ("fit_bayesian", model)]

    calls = []

    def fake(_self, _x, _y, **k):
        calls.append(k)
        if len(calls) == 2:
            raise error
        return object()

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    batch = BatchPipeline(template)
    with pytest.warns(UserWarning, match="Failed to process"):
        batch.process_files(
            [tmp_path / "good.csv", tmp_path / "bad.csv"],
            format="csv",
            x_col="t",
            y_col="G",
            parallel_io=False,
        )

    assert [c["fit_check"] for c in calls] == ["raise", "raise"]
    assert [p.name for p, _ in batch.errors] == ["bad.csv"]
    assert batch.errors[0][1] is error
    assert [p.name for p, _, _ in batch.results] == ["good.csv"]


# --- fix round 1 -----------------------------------------------------------


def write_csvs(tmp_path, names):
    for name in names:
        data = relaxation_data()
        (tmp_path / f"{name}.csv").write_text(
            "t,G\n" + "\n".join(f"{a},{b}" for a, b in zip(data.x, data.y)) + "\n"
        )
    return [tmp_path / f"{n}.csv" for n in names]


def replay(template, paths):
    batch = BatchPipeline(template)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        batch.process_files(
            paths, format="csv", x_col="t", y_col="G", parallel_io=False
        )
    return batch


def test_follow_up_call_on_unfitted_recorded_model_keeps_warm_start(monkeypatch):
    calls = []

    def fake(_self, _x, _y, **k):
        calls.append(k)
        return object()  # the model stays unfitted, as after a real warm start

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    pipeline = Pipeline(relaxation_data()).fit_bayesian(model="zener", **KW)
    pipeline.fit_bayesian(warm_start=True, **KW)
    assert [c["warm_start"] for c in calls] == [True, True]


def test_batch_replays_named_only_template_and_strict_error_fails_file(
    tmp_path, monkeypatch, strict_run
):
    _, error = strict_run
    paths = write_csvs(tmp_path, ["a", "b"])
    calls = []

    fitted = []

    def fake(_self, _x, _y, **k):
        calls.append(k)
        fitted.append(_self.fitted_)
        if len(calls) == 3:  # template, file a, file b
            raise error
        return object()

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    template = Pipeline(relaxation_data()).fit_bayesian(
        model="zener", fit_check="raise", **KW
    )
    batch = replay(template, paths)

    assert len(calls) == 3
    assert [c["fit_check"] for c in calls] == ["raise"] * 3
    # replayed on a model fitted by an implicit NLSQ replay, not on constructor values
    assert fitted[1:] == [True, True]
    assert all("warm_start" not in c for c in calls[1:])
    assert [p.name for p, _ in batch.errors] == ["b.csv"]
    assert [p.name for p, _, _ in batch.results] == ["a.csv"]


def test_batch_replays_bayesian_step_on_the_templates_model_class(
    tmp_path, monkeypatch
):
    from rheojax.models import Maxwell

    paths = write_csvs(tmp_path, ["a"])
    seen = []
    monkeypatch.setattr(
        Zener, "fit_bayesian", lambda s, x, y, **k: seen.append(("zener", k))
    )
    monkeypatch.setattr(
        Maxwell, "fit_bayesian", lambda s, x, y, **k: seen.append(("maxwell", k))
    )
    template = (
        Pipeline(relaxation_data())
        .fit("maxwell", test_mode="relaxation")
        .fit_bayesian(model="zener", fit_check="raise", **KW)
    )
    seen.clear()
    batch = replay(template, paths)

    assert [name for name, _ in seen] == ["zener"]
    assert seen[0][1]["fit_check"] == "raise"
    assert not batch.errors


def test_batch_replay_carries_likelihood_space(tmp_path, monkeypatch):
    paths = write_csvs(tmp_path, ["a"])
    calls = []

    def fake(_self, _x, _y, **k):
        calls.append(k)
        return object()

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    template = Pipeline(relaxation_data()).fit_bayesian(
        model="zener", fit_check="raise", likelihood_space="log", **KW
    )
    replay(template, paths)
    assert [c["likelihood_space"] for c in calls] == ["log", "log"]


def test_bayesian_pipeline_publishes_strict_error_and_records_policy(
    monkeypatch, strict_run
):
    from rheojax.pipeline import BayesianPipeline

    _, error = strict_run
    pipeline = BayesianPipeline(relaxation_data())
    pipeline.fit_nlsq("zener", test_mode="relaxation")
    model = pipeline._last_model

    def fake(_self, _x, _y, **k):
        raise error

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    with pytest.raises(FitCheckError):
        pipeline.fit_bayesian(
            fit_check="raise",
            likelihood_space="log",
            **{k: KW[k] for k in ("num_warmup", "num_samples", "num_chains")},
        )
    assert pipeline._bayesian_result.fit_check.status == "suspect"
    assert pipeline.steps[-1] == ("fit_bayesian", model)
    assert model._last_bayesian_kwargs["fit_check"] == "raise"
    assert model._last_bayesian_kwargs["likelihood_space"] == "log"


# --- fix round 2 -----------------------------------------------------------


def test_named_only_replay_reports_the_nlsq_fit(tmp_path, monkeypatch):
    paths = write_csvs(tmp_path, ["a"])
    monkeypatch.setattr(Zener, "fit_bayesian", lambda *_a, **_k: object())
    template = Pipeline(relaxation_data()).fit_bayesian(model="zener", **KW)
    batch = replay(template, paths)

    ((_, _, metrics),) = batch.results
    assert metrics["bayesian_completed"] is True
    assert metrics["model"] == "Zener"
    # constructor values are Ge=1e4, Gm=1e5; the data were made with 100, 1000
    assert metrics["parameters"]["Ge"] < 1e3
    assert metrics["r_squared"] > 0.99


def test_ordinary_fit_then_bayesian_replay_still_reports_metrics(tmp_path, monkeypatch):
    paths = write_csvs(tmp_path, ["a"])
    monkeypatch.setattr(Zener, "fit_bayesian", lambda *_a, **_k: object())
    template = (
        Pipeline(relaxation_data())
        .fit("zener", test_mode="relaxation")
        .fit_bayesian(**KW)
    )
    ((_, _, metrics),) = replay(template, paths).results
    assert metrics["bayesian_completed"] is True
    assert metrics["r_squared"] > 0.99


def test_consecutive_bayesian_only_steps_both_start_from_the_fit(tmp_path, monkeypatch):
    paths = write_csvs(tmp_path, ["a"])
    seen = []

    def fake(self, _x, _y, **_k):
        seen.append((id(self), self.fitted_))
        return object()

    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    template = Pipeline(relaxation_data()).fit_bayesian(model="zener", **KW)
    template.fit_bayesian(**KW)
    seen.clear()
    replay(template, paths)

    assert [fitted for _, fitted in seen] == [True, True]
    assert len({i for i, _ in seen}) == 1


def test_named_only_replay_rejects_the_wrong_flow_observable(monkeypatch):
    calls = []
    from rheojax.models import PowerLaw

    monkeypatch.setattr(PowerLaw, "fit_bayesian", lambda *_a, **k: calls.append(k))
    rate = np.logspace(-2, 2, 20)

    def flow(y, units, quantity):
        return RheoData(
            x=rate,
            y=y,
            x_units="1/s",
            y_units=units,
            domain="time",
            metadata={"test_mode": "rotation", "y_quantity": quantity},
            validate=False,
        )

    template = Pipeline(flow(2.0 * rate**-0.5, "Pa.s", "viscosity")).fit_bayesian(
        model="power_law", **KW
    )
    calls.clear()
    batch = BatchPipeline(template)
    _, metrics = batch._process_file(
        "x.csv", preloaded_data=flow(2.0 * rate**0.5, "Pa", "stress")
    )
    assert calls == []
    assert metrics["bayesian_replay_failed"] is True


def test_strict_bayesian_pipeline_publishes_protocol_and_history(
    monkeypatch, strict_run
):
    from rheojax.pipeline import BayesianPipeline

    _, error = strict_run

    def fake(_self, _x, _y, **_k):
        raise error

    pipeline = BayesianPipeline(relaxation_data())
    pipeline.fit_nlsq("zener", test_mode="relaxation")
    monkeypatch.setattr(Zener, "fit_bayesian", fake)
    with pytest.raises(FitCheckError):
        pipeline.fit_bayesian(
            test_mode="creep", fit_check="raise", num_warmup=7, num_samples=9
        )
    assert pipeline._fit_test_mode == "creep"
    div = error.result.diagnostics.get("divergences")
    assert pipeline.history[-1] == ("fit_bayesian", 9, 7, div if div is not None else 0)
