"""Hz-tagged frequency data is fitted as rad/s by every pipeline entry point."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.pipeline import Pipeline
from rheojax.pipeline.batch import BatchPipeline
from rheojax.pipeline.workflows import ModelComparisonPipeline

pytestmark = pytest.mark.unit

G0, TAU = 1.0e3, 1.0


def _maxwell_hz_sweep() -> RheoData:
    f = np.logspace(-2, 1, 30)
    w = 2 * np.pi * f
    Gs = G0 * (1j * w * TAU) / (1 + 1j * w * TAU)
    return RheoData(
        x=f,
        y=Gs,
        x_units="Hz",
        y_units="Pa",
        domain="frequency",
        metadata={"test_mode": "oscillation"},
    )


def _eta(params: dict) -> float:
    return float(params["eta"])


def test_batch_replay_matches_pipeline_fit_for_hz_data():
    data = _maxwell_hz_sweep()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = Pipeline(data).fit("maxwell")
        eta_ref = _eta(pipe.get_fitted_parameters())
        _, metrics = BatchPipeline(pipe)._process_file(
            Path("x.csv"), preloaded_data=data
        )
    assert eta_ref == pytest.approx(G0 * TAU, rel=1e-3)
    assert _eta(metrics["parameters"]) == pytest.approx(eta_ref, rel=1e-3)
    assert metrics["r_squared"] > 0.999
    # the caller's axis stays in Hz
    assert data.x_units == "Hz"
    assert float(data.x[-1]) == pytest.approx(10.0)


def test_model_comparison_fits_hz_data_as_rad_per_s():
    data = _maxwell_hz_sweep()
    x_before = np.array(data.x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cmp = ModelComparisonPipeline(["maxwell"]).run(data)
    params = cmp.get_model_result("maxwell")["parameters"]
    assert _eta(params) == pytest.approx(G0 * TAU, rel=1e-3)
    np.testing.assert_array_equal(np.asarray(data.x), x_before)
    assert data.x_units == "Hz"
