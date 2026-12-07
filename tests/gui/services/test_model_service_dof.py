"""ModelService.fit refuses under-determined fits and drops zero-dof covariance (E2E-8)."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.gui.services.model_service import ModelService, _count_observations
from rheojax.models import _ensure_all_registered


def _relax(n):
    t = np.linspace(0.1, 2, n)
    return RheoData(
        x=t, y=1000 * np.exp(-t / 0.5), x_units="s", initial_test_mode="relaxation"
    )


def _fit(data, params=None, mode="relaxation"):
    _ensure_all_registered()
    return ModelService().fit("maxwell", data, params or {}, test_mode=mode)


def test_fewer_points_than_free_parameters_is_blocked():
    res = _fit(_relax(1))
    assert not res.success
    assert "Under-determined" in res.message
    assert "1 usable observation" in res.message and "2 free" in res.message
    assert res.parameters == {}


def test_equal_points_and_parameters_fit_without_uncertainties():
    res = _fit(_relax(2))
    assert res.success
    assert res.pcov is None
    assert "no residual degrees of freedom" in res.message


def test_enough_points_keep_normal_behaviour():
    res = _fit(_relax(8))
    assert res.success and "degrees of freedom" not in res.message


def test_fixed_parameter_is_excluded_from_free_count():
    # One point, but only one free parameter: determined.
    res = _fit(_relax(1), {"G0": {"value": 1000.0, "fixed": True}})
    assert res.success
    assert res.pcov is None  # 1 observation == 1 free parameter -> zero dof


def test_complex_point_counts_as_two_observations():
    w = np.array([1.0])
    g = 1000j * w / (1 + 1j * w)
    res = _fit(
        RheoData(x=w, y=g, x_units="rad/s", initial_test_mode="oscillation"),
        mode="oscillation",
    )
    assert res.success
    assert res.pcov is None  # 2 observations, 2 free parameters


def test_count_observations_masks_and_nonfinite():
    y = np.array([1.0, np.nan, 3.0, 4.0])
    assert _count_observations(y) == 3
    assert _count_observations(y, np.array([1.0, 1.0, 0.0, 1.0])) == 2
    assert _count_observations(np.array([1 + 1j, 2 + 0j])) == 4
    assert _count_observations(np.array([[1.0, 2.0], [3.0, np.nan]])) == 2
