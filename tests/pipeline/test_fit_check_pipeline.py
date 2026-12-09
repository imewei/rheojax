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
