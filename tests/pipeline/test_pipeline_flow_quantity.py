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


def _untagged_rate(quantity: str) -> RheoData:
    # shear-rate axis without units or protocol tags; only y_quantity is known
    return RheoData(
        x=RATE,
        y=10 * RATE**0.5,
        y_units="Pa",
        metadata={"y_quantity": quantity},
    )


@pytest.mark.unit
def test_flow_only_model_implies_flow_when_the_data_is_untagged():
    with pytest.raises(ValueError, match="fits flow-curve viscosity"):
        Pipeline(data=_untagged_rate("stress")).fit("power_law")
    with pytest.raises(ValueError, match="fits flow-curve stress"):
        Pipeline(data=_untagged_rate("viscosity")).fit("bingham")
    with pytest.raises(ValueError, match="fits flow-curve viscosity"):
        BayesianPipeline(data=_untagged_rate("stress")).fit_nlsq("power_law")


@pytest.mark.unit
def test_untagged_matching_quantity_still_fits():
    d = _untagged_rate("stress")
    assert Pipeline(data=d).fit("herschel_bulkley")._last_model is not None


@pytest.mark.unit
@pytest.mark.parametrize("make", [_stress, _viscosity])
def test_comparison_workflow_rejects_mixed_quantities(make):
    from rheojax.pipeline.workflows import ModelComparisonPipeline

    for parallel in (False, True):
        with pytest.raises(ValueError, match="Model comparison needs"):
            ModelComparisonPipeline(["power_law", "bingham"]).run(
                make(), parallel=parallel
            )


@pytest.mark.unit
def test_comparison_workflow_names_only_the_mismatching_model():
    from rheojax.pipeline.workflows import ModelComparisonPipeline

    with pytest.raises(ValueError) as err:
        ModelComparisonPipeline(["power_law", "cross"]).run(_stress())
    msg = str(err.value)
    assert "PowerLaw" in msg and "Cross" in msg
    # models that match the data's quantity compare normally
    cmp = ModelComparisonPipeline(["bingham", "herschel_bulkley"]).run(_stress())
    assert len(cmp.results) == 2


@pytest.mark.unit
def test_cloned_pipeline_keeps_the_fitted_protocol():
    t = np.geomspace(0.01, 5, 31)
    d = RheoData(x=t, y=1000 * np.exp(-t), domain="frequency")
    p = Pipeline(data=d).fit("maxwell", test_mode="relaxation")
    q = p.clone()
    assert str(q.get_fit_result().protocol).lower().endswith("relaxation")
    q.reset()
    assert q._fit_test_mode is None
    assert str(p.get_fit_result().protocol).lower().endswith("relaxation")


@pytest.mark.unit
def test_batch_replay_reports_a_quantity_mismatch(tmp_path):
    from rheojax.pipeline.batch import BatchPipeline

    csv = tmp_path / "visc.csv"
    csv.write_text(
        "Shear Rate (1/s),Viscosity (Pa.s)\n"
        + "\n".join(f"{r},{10 * r**-0.5}" for r in RATE)
        + "\n"
    )
    template = Pipeline(data=_stress()).fit("bingham")
    batch = BatchPipeline(template)
    batch.process_files(
        [str(csv)],
        format="csv",
        x_col="Shear Rate (1/s)",
        y_col="Viscosity (Pa.s)",
    )
    assert len(batch.results) == 0
    assert "fits flow-curve stress" in repr(batch.errors)


@pytest.mark.unit
def test_rejected_comparison_rerun_keeps_the_previous_run():
    from rheojax.pipeline.workflows import ModelComparisonPipeline

    cmp = ModelComparisonPipeline(["bingham"]).run(_stress())
    first_data, first_result = cmp.data, cmp.results["bingham"]
    with pytest.raises(ValueError, match="Model comparison needs"):
        cmp.run(_viscosity())
    assert cmp.data is first_data
    assert cmp.results["bingham"] is first_result


@pytest.mark.unit
def test_rejected_compare_models_keeps_pipeline_state():
    p = Pipeline(data=_stress()).fit("bingham")
    model, snapshot, mode = p._last_model, p._fit_snapshot, p._fit_test_mode
    p.data = _viscosity()
    with pytest.raises(ValueError, match="Model comparison needs"):
        p.compare_models(["bingham"])
    assert p._last_model is model
    assert p._fit_snapshot is snapshot
    assert p._fit_test_mode == mode
    assert p._last_comparison is None


def test_comparison_rerun_does_not_keep_results_of_the_previous_data():
    from rheojax.pipeline.workflows import ModelComparisonPipeline

    x = np.geomspace(0.1, 10, 28)
    flow = RheoData(x=x, y=10 * np.sqrt(x), x_units="1/s", y_units="Pa")
    relax = RheoData(
        x=x, y=np.exp(-x), y_units="Pa", metadata={"test_mode": "relaxation"}
    )
    comparison = ModelComparisonPipeline(["bingham"]).run(flow)
    assert "bingham" in comparison.results
    comparison.run(relax)
    assert "bingham" not in comparison.results
