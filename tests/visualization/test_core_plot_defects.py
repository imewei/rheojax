"""Regression tests for core plotter defects: read the drawn artist data back."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.visualization.fit_plotter import FitPlotter, generate_diagnostic_suite
from rheojax.visualization.plotter import (
    plot_fit_with_uncertainty,
    plot_frequency_domain,
)
from rheojax.visualization.templates import (
    plot_mastercurve,
    plot_modulus_frequency,
    plot_stress_strain,
)

pytestmark = pytest.mark.filterwarnings("ignore:Removed .* non-positive:UserWarning")

W = np.logspace(-2, 2, 20)
GSTAR = 1e5 * (0.5j * W) / (1 + 0.5j * W)
PAIR = np.column_stack([GSTAR.real, GSTAR.imag])


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _vertices(collection):
    return np.concatenate([p.vertices for p in collection.get_paths()])


# --- VC-1 -------------------------------------------------------------------


def _sweep(temp, y, **kwargs):
    kwargs.setdefault("x", W)
    return RheoData(
        y=y,
        metadata={"temperature": temp, **kwargs.pop("meta", {})},
        validate=False,
        **kwargs,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(x_units="s", meta={"test_mode": "relaxation"}),
        dict(x_units="s"),
        dict(meta={"test_mode": "creep"}),
    ],
)
def test_mastercurve_time_axis_divides_by_shift(kwargs):
    t = np.logspace(-2, 2, 20)
    data = [_sweep(T, np.exp(-t), x=t, **dict(kwargs)) for T in (25, 50)]
    _, ax = plot_mastercurve(data, shift_factors={50: 0.01})
    np.testing.assert_allclose(ax.lines[1].get_xdata(), t / 0.01)
    assert ax.get_xlabel() == "Reduced time t/a_T (s)"


def test_mastercurve_time_axis_unshifted_label_and_y():
    data = _sweep(
        25, np.exp(-W), x_units="s", y_units="Pa", meta={"test_mode": "relaxation"}
    )
    _, ax = plot_mastercurve([data])
    assert ax.get_xlabel() == "Time (s)"
    assert ax.get_ylabel() == "Relaxation modulus G(t) (Pa)"


@pytest.mark.parametrize("y", [GSTAR, PAIR, GSTAR.real])
def test_mastercurve_default_domain_frequency_multiplies(y):
    # domain defaults to "time"; without time evidence it is a frequency sweep
    _, ax = plot_mastercurve([_sweep(50, y)], shift_factors={50: 0.01})
    np.testing.assert_allclose(ax.lines[0].get_xdata(), W * 0.01)
    assert ax.get_xlabel() == "Shifted Frequency (a_T x rad/s)"


@pytest.mark.parametrize(
    "first,second",
    [
        (dict(x_units="s"), dict(x_units="rad/s")),
        (dict(x_units="Hz"), dict(x_units="rad/s")),
    ],
)
def test_mastercurve_rejects_mixed_axes(first, second):
    with pytest.raises(ValueError, match="mix"):
        plot_mastercurve([_sweep(25, W, **first), _sweep(50, W, **second)])
    assert not plt.get_fignums()


# --- VC-3 -------------------------------------------------------------------

X = np.logspace(0, 2, 50)
FIT = np.full_like(X, 10.0)


def test_log_y_band_spans_full_range_and_keeps_gaps():
    lower = FIT - np.linspace(1, 20, 50)
    upper = FIT + np.linspace(1, 20, 50)
    upper[20:23] = np.nan
    _, ax = plot_fit_with_uncertainty(X, FIT, X, FIT, lower, upper)
    paths = ax.collections[0].get_paths()
    assert len(paths) == 2  # the interior gap is not bridged
    verts = _vertices(ax.collections[0])
    assert verts[:, 0].max() == pytest.approx(X.max())
    assert ax.get_ylim()[0] > 0


def test_log_y_nonpositive_lower_does_not_expand_limits():
    upper = FIT * 2
    _, ref = plot_fit_with_uncertainty(X, FIT, X, FIT, FIT, upper)
    _, ax = plot_fit_with_uncertainty(X, FIT, X, FIT, -FIT, upper)
    assert ax.get_ylim() == pytest.approx(ref.get_ylim())
    assert _vertices(ax.collections[0])[:, 1].min() < ax.get_ylim()[0]


def test_linear_x_log_y_band_keeps_negative_x():
    x = np.linspace(-5, 5, 21)
    y = np.full_like(x, 10.0)
    _, ax = plot_fit_with_uncertainty(x, y, x, y, y - 1, y + 1, log_x=False)
    assert _vertices(ax.collections[0])[:, 0].min() == pytest.approx(-5)


@pytest.mark.parametrize("complex_data", [False, True])
def test_fit_plotter_band_spans_full_range(complex_data):
    plotter = FitPlotter()
    scale = 1 + 1j if complex_data else 1.0
    lower = (FIT - np.linspace(1, 20, 50)) * scale
    upper = (FIT + np.linspace(1, 20, 50)) * scale
    from rheojax.visualization.plotter import _apply_style

    common = dict(
        y_lower=lower,
        y_upper=upper,
        show_residuals=False,
        model_name="m",
        band_label="CI",
        style_params=_apply_style(),
    )
    if complex_data:
        _, axes = plotter._plot_complex_fit(
            X,
            FIT * scale,
            X,
            FIT * scale,
            None,
            storage_label="G'",
            loss_label='G"',
            **common,
        )
        axes = list(axes[0])
    else:
        _, ax = plotter._plot_scalar_fit(
            X, FIT, X, FIT, None, log_x=True, log_y=True, **common
        )
        axes = [ax]
    for ax in axes:
        band = [c for c in ax.collections if c.get_label() == "CI"][0]
        assert _vertices(band)[:, 0].max() == pytest.approx(X.max())


# --- VC-4 / VC-5 / VC-6 -----------------------------------------------------


def _pair_data():
    return RheoData(
        x=W,
        y=PAIR,
        x_units="rad/s",
        y_units="Pa",
        domain="frequency",
        metadata={"temperature": 25},
        validate=False,
    )


@pytest.mark.parametrize("separate", [True, False])
def test_modulus_frequency_accepts_two_columns(separate):
    _, axes = plot_modulus_frequency(_pair_data(), separate_axes=separate)
    lines = [a.lines[0] for a in axes] if separate else list(axes.lines)
    np.testing.assert_allclose(lines[0].get_ydata(), PAIR[:, 0])
    np.testing.assert_allclose(lines[1].get_ydata(), PAIR[:, 1])


def test_mastercurve_accepts_two_columns():
    _, ax = plot_mastercurve([_pair_data()])
    np.testing.assert_allclose(ax.lines[1].get_ydata(), PAIR[:, 1])
    assert ax.get_ylabel() == "Modulus (Pa)"


@pytest.mark.parametrize(
    "mode,units,meta,expected",
    [
        ("relaxation", "Pa", {}, "Relaxation modulus G(t) (Pa)"),
        ("creep", "1/Pa", {}, "Creep compliance J(t) (1/Pa)"),
        ("creep", "unitless", {}, "Strain (unitless)"),
        ("relaxation", "Pa", {"y_label": "Stress (Pa)"}, "Stress (Pa)"),
    ],
)
def test_stress_strain_labels(mode, units, meta, expected):
    data = RheoData(
        x=W, y=W, x_units="s", y_units=units, metadata={"test_mode": mode, **meta}
    )
    _, ax = plot_stress_strain(data)
    assert ax.get_ylabel() == expected


def test_frequency_domain_color_applies_to_both_panels():
    _, axes = plot_frequency_domain(W, GSTAR, color="red")
    assert [a.lines[0].get_color() for a in axes] == ["red", "red"]
    _, axes = plot_frequency_domain(W, GSTAR)
    assert axes[0].lines[0].get_color() != axes[1].lines[0].get_color()


# --- FitPlotter -------------------------------------------------------------


def _model(fn, mode):
    model = SimpleNamespace(parameters={"a": None}, _test_mode=mode)

    def model_function(x, params, test_mode=None, **kwargs):
        assert not kwargs, f"plot options leaked into the model: {kwargs}"
        return fn(x, params[0])

    model.model_function = model_function
    return model


def _result(protocol, fitted):
    return SimpleNamespace(
        protocol=protocol,
        model_name="m",
        model_class_name="M",
        fitted_curve=fitted,
        optimization_result=SimpleNamespace(x=np.array([1.0]), pcov=None),
    )


def test_comparison_does_not_leak_a_figure():
    result = SimpleNamespace(optimization_result=None, protocol="relaxation")
    with pytest.raises(ValueError, match="optimization_result"):
        FitPlotter().plot_comparison(W, W, result, MagicMock(), MagicMock())
    assert not plt.get_fignums()


@pytest.mark.parametrize(
    "mode,units,xlabel,ylabel",
    [
        ("relaxation", {}, "Time (s)", "Relaxation modulus G(t) (Pa)"),
        ("creep", {"x_units": "min"}, "Time (min)", "Creep compliance J(t) (1/Pa)"),
        ("flow_curve", {"y_units": "Pa.s"}, "Shear Rate (1/s)", "Viscosity (Pa.s)"),
        ("startup", {"y_units": "Pa"}, "Time (s)", "Stress (Pa)"),
        (None, {}, "x", "y"),
        ("relaxation", {"x_label": "t", "y_label": "G"}, "t", "G"),
    ],
)
def test_nlsq_scalar_axis_labels(mode, units, xlabel, ylabel):
    model = _model(lambda x, a: a * x, mode)
    _, axes = FitPlotter().plot_nlsq(W, W, _result(mode, W), model, **units)
    assert (axes[0].get_ylabel(), axes[1].get_xlabel()) == (ylabel, xlabel)


def test_bayesian_and_comparison_axis_labels():
    model = _model(lambda x, a: a * x, "relaxation")
    bayes = SimpleNamespace(posterior_samples={"a": np.linspace(0.9, 1.1, 20)})
    _, ax = FitPlotter().plot_bayesian(W, W, bayes, model, x_units="s")
    assert ax.get_xlabel() == "Time (s)"
    assert ax.get_ylabel() == "Relaxation modulus G(t) (Pa)"
    _, axes = FitPlotter().plot_comparison(
        W, W, _result("relaxation", W), bayes, model, y_units="kPa"
    )
    assert [a.get_xlabel() for a in axes] == ["Time (s)", "Time (s)"]
    assert axes[0].get_ylabel() == "Relaxation modulus G(t) (kPa)"


@pytest.mark.parametrize("method", ["plot_nlsq", "plot_bayesian"])
def test_paired_moduli_in_fit_plotter(method):
    model = _model(lambda x, a: a * 1e5 * (0.5j * x) / (1 + 0.5j * x), "oscillation")
    if method == "plot_nlsq":
        result = _result("oscillation", PAIR)
    else:
        result = SimpleNamespace(posterior_samples={"a": np.linspace(0.9, 1.1, 20)})
    _, axes = getattr(FitPlotter(), method)(W, PAIR, result, model, show_residuals=True)
    np.testing.assert_allclose(
        axes[0, 0].collections[0].get_offsets()[:, 1], PAIR[:, 0]
    )
    np.testing.assert_allclose(
        axes[0, 1].collections[0].get_offsets()[:, 1], PAIR[:, 1]
    )
    assert axes[0, 0].get_ylabel() == "G' (Pa)"
    assert axes[0, 1].get_ylabel() == 'G" (Pa)'
    assert {a.get_xlabel() for a in axes.flat} == {"Frequency (rad/s)"}


@pytest.mark.parametrize(
    "x",
    [
        np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        np.concatenate([[0.0], np.logspace(-3, 3, 20)]),
        np.linspace(-1.0, 100.0, 20),
    ],
)
def test_pred_grid_covers_linear_axis(x):
    grid = FitPlotter()._make_pred_grid(x, 200)
    assert (grid[0], grid[-1], len(grid)) == (x.min(), pytest.approx(x.max()), 200)
    assert np.all(np.diff(grid) > 0)


def test_pred_grid_keeps_early_time_resolution_after_origin():
    x = np.concatenate([[0.0], np.logspace(-3, 3, 20)])
    assert FitPlotter()._make_pred_grid(x, 200)[1] == pytest.approx(1e-3)


def test_pred_grid_log_axis_uses_positive_subrange():
    grid = FitPlotter()._make_pred_grid(np.array([0.0, 0.1, 100.0]), 50, log_x=True)
    assert grid[0] == pytest.approx(0.1)


def test_diagnostic_suite_applies_style():
    az = pytest.importorskip("arviz")
    rng = np.random.default_rng(0)
    idata = az.from_dict(
        {"posterior": {n: rng.normal(size=(2, 100)) for n in ("a", "b")}}
    )
    result = SimpleNamespace(mcmc=object(), to_inference_data=lambda: idata)
    sizes = {}
    for style in ("publication", "presentation"):
        fig = generate_diagnostic_suite(result, style=style)["rank"]
        fig.canvas.draw()
        sizes[style] = fig.axes[0].get_xticklabels()[0].get_fontsize()
    assert sizes == {"publication": 9, "presentation": 13}


@pytest.mark.parametrize("units", ["seconds", "\u00b5s"])
def test_mastercurve_recognises_every_time_unit_spelling(units):
    _, ax = plot_mastercurve(
        [_sweep(50, W, x_units=units)], shift_factors={50: 0.01}
    )
    np.testing.assert_allclose(np.asarray(ax.get_lines()[0].get_xdata()), W / 0.01)
