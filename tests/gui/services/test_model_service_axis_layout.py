"""ModelService.fit: paired/complex layouts and descending axes (EX-1, E2E-6)."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.gui.services.model_service import ModelService, _is_unsorted_axis
from rheojax.models import _ensure_all_registered

W = np.geomspace(0.1, 30, 28)
G = 1000j * W / (1 + 1j * W)


def _fit(x, y):
    _ensure_all_registered()
    data = RheoData(x=x, y=y, x_units="rad/s", initial_test_mode="oscillation")
    return ModelService().fit("maxwell", data, {}, test_mode="oscillation")


@pytest.fixture(scope="module")
def reference():
    return _fit(W, G)


@pytest.mark.parametrize("layout", ["complex", "paired"])
@pytest.mark.parametrize("descending", [False, True])
def test_layouts_and_axis_order_fit_and_keep_caller_order(
    reference, layout, descending
):
    x, y = (W[::-1], G[::-1]) if descending else (W, G)
    if layout == "paired":
        y = np.column_stack((y.real, y.imag))
    res = _fit(x, y)

    assert res.success, res.message
    assert res.parameters["G0"] == pytest.approx(1000.0, rel=1e-6)
    assert res.parameters["eta"] == pytest.approx(1000.0, rel=1e-6)
    assert res.r_squared == pytest.approx(1.0)
    # Saved curves follow the caller's x order, not the internal ascending one.
    np.testing.assert_array_equal(res.x_fit, x)
    expected = reference.y_fit[::-1] if descending else reference.y_fit
    np.testing.assert_allclose(res.y_fit, expected, rtol=1e-6)
    assert np.shape(res.residuals) == (len(W),)


def test_residual_follows_caller_order_for_a_perturbed_point():
    y = G.copy()
    y[3] *= 1.5  # one visibly wrong point, at a known caller index
    res = _fit(W[::-1], y[::-1])
    assert np.argmax(np.abs(res.residuals)) == len(W) - 1 - 3


def test_is_unsorted_axis():
    assert _is_unsorted_axis(np.array([3.0, 2.0, 1.0]))
    assert not _is_unsorted_axis(np.array([1.0, 1.0, 2.0]))
    assert not _is_unsorted_axis(np.array([1.0]))
    assert not _is_unsorted_axis(np.ones((3, 2)))


def _isolated(x, gp, gpp):
    import multiprocessing as mp

    from rheojax.gui.jobs.subprocess_fit import run_fit_isolated

    return run_fit_isolated(
        "maxwell",
        x,
        gp,
        "oscillation",
        {},
        {},
        mp.Queue(),
        mp.Event(),
        y2_data=gpp,
    )


def test_shared_pipeline_path_matches_ascending_control_for_descending_data():
    asc = _isolated(W, G.real, G.imag)
    desc = _isolated(W[::-1], G.real[::-1], G.imag[::-1])

    assert asc["success"] and desc["success"], (asc.get("error"), desc.get("error"))
    for name in ("G0", "eta"):
        assert desc["parameters"][name] == pytest.approx(asc["parameters"][name])
    np.testing.assert_array_equal(desc["x_fit"], W[::-1])
    np.testing.assert_allclose(desc["y_fit"], asc["y_fit"][::-1], rtol=1e-8)
