"""Saramito oracles: Maxwell tan(delta), shear-normalized invariant, rate reversal."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.models import FluiditySaramitoLocal
from rheojax.models.fluidity.saramito._kernels import von_mises_stress_2d


def test_saos_is_a_maxwell_mode_with_lambda_one_over_G_f():
    m = FluiditySaramitoLocal()
    G = float(m.parameters.get_value("G"))
    f = float(m.parameters.get_value("f_age"))
    w = np.logspace(-3, 3, 7)
    g = np.asarray(m.predict(w, test_mode="oscillation"))
    # tan(delta) = 1/(w lambda) = G f / w, lambda = 1/(G f)
    np.testing.assert_allclose(g.imag / g.real, G * f / w, rtol=1e-6)


def test_invariant_is_abs_tau_xy_in_pure_shear_not_engineering_von_mises():
    tau_xy = 7.0
    assert float(von_mises_stress_2d(0.0, 0.0, tau_xy)) == pytest.approx(tau_xy)
    engineering = np.sqrt(3.0) * tau_xy
    assert float(von_mises_stress_2d(0.0, 0.0, tau_xy)) != pytest.approx(engineering)


def test_invariant_of_uniaxial_deviator_is_sqrt_three_halves_times_axial_over_sqrt3():
    # tau = diag(2s, -s, -s): tau:tau = 6 s^2, invariant sqrt(0.5 * 6 s^2) = sqrt(3) s
    s = 2.0
    assert float(von_mises_stress_2d(2 * s, -s, 0.0)) == pytest.approx(np.sqrt(3.0) * s)


def test_startup_is_odd_under_rate_reversal():
    m = FluiditySaramitoLocal()
    t = np.linspace(0.01, 50.0, 30)
    up = np.asarray(m.predict(t, test_mode="startup", gamma_dot=1.0))
    down = np.asarray(m.predict(t, test_mode="startup", gamma_dot=-1.0))
    np.testing.assert_allclose(down, -up, rtol=1e-6, atol=1e-9)
