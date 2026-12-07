"""Pipeline plotting regressions: overlays, axis labels and transform dispatch."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.pipeline import Pipeline
from rheojax.transforms import FFTAnalysis

W = np.logspace(-2, 2, 30)
GSTAR = 1e5 * (0.5j * W) / (1 + 0.5j * W)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _oscillation(y, x=W, units="rad/s"):
    return Pipeline(
        RheoData(
            x=x,
            y=y,
            x_units=units,
            y_units="Pa",
            domain="frequency",
            metadata={"test_mode": "oscillation"},
            validate=False,
        )
    ).fit("maxwell")


@pytest.mark.parametrize(
    "y", [GSTAR, np.column_stack([GSTAR.real, GSTAR.imag])], ids=["complex", "pair"]
)
def test_plot_overlays_prediction_on_both_modulus_panels(y):
    pipeline = _oscillation(y)
    pipeline.plot(show=False, include_prediction=True)
    axes = pipeline._current_figure.axes
    prediction = np.asarray(pipeline.predict().y)
    for ax, expected in zip(axes, (prediction.real, prediction.imag), strict=True):
        assert [line.get_label() for line in ax.lines][1:] == ["Model Prediction"]
        np.testing.assert_allclose(ax.lines[1].get_ydata(), expected)
        assert len(ax.get_legend().get_texts()) == 2


@pytest.mark.parametrize("units", ["rad/s", "Hz"])
def test_plot_fit_labels_the_plotted_coordinate(units):
    pipeline = _oscillation(GSTAR, units=units)
    pipeline.plot_fit(show=False)
    axes = pipeline._current_figure.axes
    assert {ax.get_xlabel() for ax in axes} == {"Frequency (rad/s)"}
    factor = 2 * np.pi if units == "Hz" else 1.0
    np.testing.assert_allclose(axes[0].collections[0].get_offsets()[:, 0], W * factor)


def test_plot_fit_user_label_wins():
    pipeline = _oscillation(GSTAR)
    pipeline.plot_fit(show=False, x_label="omega")
    assert pipeline._current_figure.axes[0].get_xlabel() == "omega"


def _signal_pipeline():
    t = np.linspace(0, 10, 256)
    return Pipeline(RheoData(x=t, y=np.sin(2 * np.pi * t), x_units="s", domain="time"))


def _titles(pipeline):
    return [ax.get_title() for ax in pipeline._current_figure.axes]


@pytest.mark.parametrize("name", [None, "FFTAnalysis", "fft_analysis", "fft"])
def test_plot_transform_instance_uses_specific_layout(name):
    by_string = _signal_pipeline().transform("fft_analysis")
    by_string.plot_transform(show=False)
    by_instance = _signal_pipeline().transform(FFTAnalysis())
    by_instance.clone().plot_transform(name, show=False)
    by_instance.plot_transform(name, show=False)

    assert _titles(by_instance) == _titles(by_string)
    assert list(by_instance._transform_results) == ["FFTAnalysis"]
    assert ("transform", "FFTAnalysis") in by_instance.history


def test_plot_transform_unregistered_subclass_stays_generic():
    class MyFFT(FFTAnalysis):
        pass

    pipeline = _signal_pipeline().transform(MyFFT())
    pipeline.plot_transform(show=False)
    by_string = _signal_pipeline().transform("fft_analysis")
    by_string.plot_transform(show=False)
    assert _titles(pipeline) != _titles(by_string)
    with pytest.raises(ValueError, match="No cached result"):
        pipeline.plot_transform("fft", show=False)
