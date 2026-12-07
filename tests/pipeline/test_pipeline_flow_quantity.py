"""Pipelines apply the core flow-quantity check before extracting arrays."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.pipeline import BayesianPipeline, Pipeline

RATE = np.geomspace(0.1, 10, 28)


def _stress() -> RheoData:
    return RheoData(
        x=RATE,
        y=10 * RATE**0.5,
        x_units="1/s",
        y_units="Pa",
        metadata={"y_quantity": "stress"},
    )


def _viscosity() -> RheoData:
    return RheoData(
        x=RATE,
        y=10 * RATE**-0.5,
        x_units="1/s",
        y_units="Pa.s",
        metadata={"y_quantity": "viscosity"},
    )


@pytest.mark.unit
def test_pipeline_fit_rejects_stress_for_viscosity_model():
    with pytest.raises(ValueError, match="fits flow-curve viscosity"):
        Pipeline(data=_stress()).fit("power_law")


@pytest.mark.unit
def test_pipeline_fit_rejects_viscosity_for_stress_model():
    with pytest.raises(ValueError, match="fits flow-curve stress"):
        Pipeline(data=_viscosity()).fit("bingham")


@pytest.mark.unit
def test_pipeline_fit_rejects_units_only_mismatch():
    d = RheoData(x=RATE, y=10 * RATE**0.5, x_units="1/s", y_units="Pa")
    with pytest.raises(ValueError, match="fits flow-curve viscosity"):
        Pipeline(data=d).fit("power_law")


@pytest.mark.unit
def test_pipeline_fit_matching_quantity_still_fits():
    p = Pipeline(data=_viscosity()).fit("power_law")
    assert p._last_model.parameters["n"].value == pytest.approx(0.5, abs=0.02)
    p = Pipeline(data=_stress()).fit("herschel_bulkley")
    assert p._last_model is not None


@pytest.mark.unit
def test_bayesian_pipeline_fit_nlsq_rejects_mismatch():
    with pytest.raises(ValueError, match="fits flow-curve viscosity"):
        BayesianPipeline(data=_stress()).fit_nlsq("power_law")
    with pytest.raises(ValueError, match="fits flow-curve stress"):
        BayesianPipeline(data=_viscosity()).fit_nlsq("bingham")


@pytest.mark.unit
def test_fit_bayesian_rejects_mismatch_before_sampling():
    with pytest.raises(ValueError, match="fits flow-curve viscosity"):
        Pipeline(data=_stress()).fit_bayesian("power_law", num_warmup=5, num_samples=5)


@pytest.mark.unit
def test_compare_models_rejects_mismatch():
    with pytest.raises(ValueError, match="fits flow-curve"):
        Pipeline(data=_stress()).compare_models(["power_law", "bingham"])


@pytest.mark.unit
def test_explicit_flow_test_mode_keeps_the_check():
    d = RheoData(x=RATE, y=10 * RATE**0.5, x_units="1/s", y_units="Pa")
    d.metadata["y_quantity"] = "stress"
    with pytest.raises(ValueError, match="fits flow-curve viscosity"):
        Pipeline(data=d).fit("power_law", test_mode="rotation")
