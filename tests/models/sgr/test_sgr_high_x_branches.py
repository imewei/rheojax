"""SGRConventional steady shear and creep for x >= 2.

For x > 2 the mean trap time is finite: steady shear is a Newtonian plateau (a
clipped surrogate, continuous at x = 2) and the creep compliance grows at most
linearly, approaching linear growth from below.
"""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.models import SGRConventional


def _model(x):
    m = SGRConventional()
    m.parameters.set_value("x", x)
    return m


def _slope(x, y):
    return np.polyfit(np.log(x), np.log(np.abs(y)), 1)[0]


GD = np.logspace(-3, 1, 25)
T = np.logspace(0, 3, 40)


@pytest.mark.parametrize("x", [2.0, 2.2, 3.0])
def test_viscosity_is_a_newtonian_plateau_for_x_at_least_two(x):
    eta = np.asarray(_model(x).predict(GD, test_mode="steady_shear"))
    assert np.all(np.isfinite(eta))
    np.testing.assert_allclose(eta, eta[0], rtol=1e-9)


@pytest.mark.parametrize("x", [1.2, 1.5, 1.8])
def test_viscosity_keeps_the_shear_thinning_exponent_below_two(x):
    eta = np.asarray(_model(x).predict(GD, test_mode="steady_shear"))
    assert _slope(GD, eta) == pytest.approx(x - 2.0, abs=1e-6)


def test_viscosity_is_continuous_across_x_equals_two():
    lo = np.asarray(_model(2.0 - 1e-6).predict(GD, test_mode="steady_shear"))
    hi = np.asarray(_model(2.0 + 1e-6).predict(GD, test_mode="steady_shear"))
    np.testing.assert_allclose(hi, lo, rtol=1e-4)


@pytest.mark.parametrize("x", [2.2, 2.5, 3.0])
def test_creep_compliance_grows_at_most_linearly_for_x_at_least_two(x):
    J = np.asarray(_model(x).predict(T, test_mode="creep"))
    assert np.all(np.diff(J) >= 0.0)
    local = np.diff(np.log(J)) / np.diff(np.log(T))
    assert np.max(local) <= 1.0 + 1e-9
    # linear growth is approached from below (subleading t^(3-x) for 2 < x < 3)
    assert 0.95 <= _slope(T[-20:], J[-20:]) <= 1.0 + 1e-9


@pytest.mark.parametrize("x", [1.2, 1.5, 1.8])
def test_creep_exponent_below_two_is_x_minus_one(x):
    J = np.asarray(_model(x).predict(T, test_mode="creep"))
    assert _slope(T[-20:], J[-20:]) == pytest.approx(x - 1.0, abs=2e-2)


def test_creep_is_continuous_across_x_equals_two():
    lo = np.asarray(_model(2.0 - 1e-6).predict(T, test_mode="creep"))
    hi = np.asarray(_model(2.0 + 1e-6).predict(T, test_mode="creep"))
    np.testing.assert_allclose(hi, lo, rtol=1e-4)


# --- SGRGeneric: stress law and creep are capped the same way -------------

from rheojax.models import SGRGeneric  # noqa: E402


def _generic(x):
    m = SGRGeneric()
    m.parameters.set_value("x", x)
    return m


@pytest.mark.parametrize("x", [2.0, 2.5, 3.0])
def test_generic_stress_is_newtonian_for_x_at_least_two(x):
    sigma = np.asarray(_generic(x).predict(GD, test_mode="steady_shear"))
    np.testing.assert_allclose(sigma / GD, (sigma / GD)[0], rtol=1e-9)


@pytest.mark.parametrize("x", [1.2, 1.5, 1.8])
def test_generic_stress_exponent_below_two_is_x_minus_one(x):
    sigma = np.asarray(_generic(x).predict(GD, test_mode="steady_shear"))
    assert _slope(GD, sigma) == pytest.approx(x - 1.0, abs=1e-6)


@pytest.mark.parametrize("x", [2.5, 3.0])
def test_generic_creep_grows_at_most_linearly_for_x_at_least_two(x):
    J = np.asarray(_generic(x).predict(T, test_mode="creep"))
    local = np.diff(np.log(J)) / np.diff(np.log(T))
    assert np.max(local) <= 1.0 + 1e-9


@pytest.mark.parametrize("cls", [SGRConventional, SGRGeneric])
@pytest.mark.parametrize("x,slope", [(1.5, -0.5), (2.4, 0.0), (3.0, 0.0)])
def test_thixotropic_stress_viscosity_exponent_is_capped(cls, x, slope):
    m = cls()
    m.parameters.set_value("x", x)
    m.enable_thixotropy()
    t = np.linspace(0.0, 1.0, GD.size)
    sigma = m.predict_thixotropic_stress(t, GD, lambda_t=np.ones_like(GD))
    assert _slope(GD, sigma / GD) == pytest.approx(slope, abs=1e-6)
