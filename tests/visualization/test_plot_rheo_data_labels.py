"""Axis labels of plot_rheo_data must follow test mode and units."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.visualization.plotter import plot_rheo_data

_x = np.logspace(-2, 2, 20)


@pytest.mark.parametrize(
    "kwargs,y,expected",
    [
        (
            dict(
                x_units="s", y_units="Pa", domain="time", initial_test_mode="relaxation"
            ),
            1e3 * np.exp(-_x),
            "Relaxation modulus G(t) (Pa)",
        ),
        (
            dict(x_units="s", y_units="1/Pa", domain="time", initial_test_mode="creep"),
            1e-3 * (1 + _x),
            "Creep compliance J(t) (1/Pa)",
        ),
        (
            dict(x_units="1/s", y_units="Pa", initial_test_mode="flow_curve"),
            10 * _x**0.5,
            "Stress (Pa)",
        ),
        (
            dict(x_units="1/s", y_units="Pa.s", initial_test_mode="flow_curve"),
            10 * _x**-0.5,
            "Viscosity (Pa.s)",
        ),
        (
            dict(x_units="1/s", initial_test_mode="flow_curve"),
            10 * _x**0.5,
            "y",  # unitless flow curve: stress vs viscosity unknown
        ),
    ],
)
def test_y_label(kwargs, y, expected):
    fig, ax = plot_rheo_data(RheoData(x=_x, y=y, **kwargs))
    try:
        assert ax.get_ylabel() == expected
    finally:
        plt.close(fig)


def test_user_label_kwarg_wins():
    d = RheoData(
        x=_x,
        y=1e3 * np.exp(-_x),
        y_units="Pa",
        domain="time",
        initial_test_mode="relaxation",
    )
    fig, ax = plot_rheo_data(d, y_label="custom")
    try:
        assert ax.get_ylabel() == "custom"
    finally:
        plt.close(fig)
