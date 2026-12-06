"""A Hz-tagged RheoData is evaluated in rad/s at every model-input boundary.

Each test supplies the same spectrum as ``Hz`` (x = f) and as ``rad/s``
(x = 2*pi*f) and requires identical results, which also rules out double
conversion of the rad/s container.
"""

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.core.registry import ModelRegistry
from rheojax.pipeline import Pipeline
from rheojax.pipeline.bayesian import BayesianPipeline

F = np.logspace(-2, 1, 25)
W = 2.0 * np.pi * F
G0, ETA = 1.0e5, 1.0e5
G_STAR = G0 * (1j * W * ETA / G0) / (1.0 + 1j * W * ETA / G0)


def _pair():
    hz = RheoData(
        x=F,
        y=G_STAR,
        x_units="Hz",
        domain="frequency",
        metadata={"test_mode": "oscillation"},
    )
    rad = RheoData(
        x=W,
        y=G_STAR,
        x_units="rad/s",
        domain="frequency",
        metadata={"test_mode": "oscillation"},
    )
    return hz, rad


def _params(model):
    return {k: float(model.parameters.get_value(k)) for k in model.parameters.keys()}


@pytest.mark.smoke
class TestFitBoundaries:
    def test_public_fit_matches_rad_s(self):
        hz, rad = _pair()
        a = ModelRegistry.create("maxwell").fit(hz)
        b = ModelRegistry.create("maxwell").fit(rad)
        pa, pb = _params(a), _params(b)
        assert pa["eta"] == pytest.approx(ETA, rel=1e-3)
        assert pa == pytest.approx(pb, rel=1e-9)

    def test_pipeline_fit_matches_rad_s(self):
        hz, rad = _pair()
        a = Pipeline(data=hz).fit("maxwell")._last_model
        b = Pipeline(data=rad).fit("maxwell")._last_model
        assert _params(a) == pytest.approx(_params(b), rel=1e-9)
        assert _params(a)["eta"] == pytest.approx(ETA, rel=1e-3)  # absolute anchor

    def test_bayesian_pipeline_fit_nlsq_matches_rad_s(self):
        hz, rad = _pair()
        a = BayesianPipeline(data=hz).fit_nlsq("maxwell")._last_model
        b = BayesianPipeline(data=rad).fit_nlsq("maxwell")._last_model
        assert _params(a) == pytest.approx(_params(b), rel=1e-9)
        assert _params(a)["eta"] == pytest.approx(ETA, rel=1e-3)  # absolute anchor

    def test_pipeline_predict_matches_rad_s(self):
        hz, rad = _pair()
        model = ModelRegistry.create("maxwell").fit(rad)
        a = np.asarray(Pipeline(data=hz).fit(model).predict().y)
        b = np.asarray(Pipeline(data=rad).fit(model).predict().y)
        np.testing.assert_allclose(a, b, rtol=1e-9)

    def test_pipeline_predict_output_keeps_the_source_axis(self):
        hz, rad = _pair()
        model = ModelRegistry.create("maxwell").fit(rad)
        out = Pipeline(data=hz).fit(model).predict()
        np.testing.assert_array_equal(np.asarray(out.x), F)
        assert out.x_units == "Hz"
        # Feeding the output back must not convert a second time.
        again = Pipeline(data=out).predict(model=model)
        np.testing.assert_allclose(np.asarray(again.y), np.asarray(out.y), rtol=1e-9)

    def test_pipeline_predict_raw_x_is_rad_s_not_hz(self):
        hz, _ = _pair()
        model = ModelRegistry.create("maxwell").fit(_pair()[1])
        out = Pipeline(data=hz).fit(model).predict(X=W)
        np.testing.assert_array_equal(np.asarray(out.x), W)
        assert out.x_units == "rad/s"


@pytest.mark.smoke
@pytest.mark.parametrize(
    "name",
    [
        "fractional_kelvin_voigt",
        "fractional_maxwell_model",
        "fractional_maxwell_gel",
        "fractional_maxwell_liquid",
    ],
)
def test_fractional_predict_rheodata_matches_rad_s_and_keeps_axis(name):
    hz, rad = _pair()
    model = ModelRegistry.create(name)
    out_hz = model.predict(hz)
    out_rad = model.predict(rad)
    np.testing.assert_allclose(np.asarray(out_hz.y), np.asarray(out_rad.y), rtol=1e-9)
    # The caller's own axis and label are preserved.
    np.testing.assert_array_equal(np.asarray(out_hz.x), F)
    assert out_hz.x_units == "Hz"
    np.testing.assert_array_equal(np.asarray(out_rad.x), W)
    assert out_rad.x_units == "rad/s"


@pytest.mark.parametrize("tag", ["kHz", "MHz", "cycles/s", " GHz "])
def test_unsupported_frequency_unit_is_rejected_not_read_as_rad_s(tag):
    data = RheoData(
        x=F,
        y=G_STAR,
        x_units=tag,
        domain="frequency",
        metadata={"test_mode": "oscillation"},
    )
    with pytest.raises(ValueError, match="Unsupported frequency unit"):
        ModelRegistry.create("maxwell").fit(data)
