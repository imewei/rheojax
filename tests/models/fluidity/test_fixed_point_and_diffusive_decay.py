"""Fluidity oracles: local transient fixed point, rate reversal, nonlocal decay.

Fluidity f is an inverse viscosity [Pa^-1 s^-1]: dsigma/dt = G (gdot - f sigma),
so the transient fixed point is sigma_ss = gdot / f_ss. The public ``flow_curve``
is a separate signed Herschel-Bulkley closure and is not the start-up limit.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from rheojax.models import FluidityLocal
from rheojax.models.fluidity._kernels import fluidity_nonlocal_pde_rhs

T = np.linspace(0.01, 200.0, 60)


def _f_ss(m, gdot):
    g = lambda k: float(m.parameters.get_value(k))  # noqa: E731
    r = g("a") * abs(gdot) ** g("n_rejuv")
    return (g("f_eq") / g("theta") + r * g("f_inf")) / (1.0 / g("theta") + r)


@pytest.mark.parametrize("gdot", [0.01, 0.1, 1.0])
def test_local_startup_converges_to_gdot_over_f_ss(gdot):
    m = FluidityLocal()
    y = np.asarray(m.predict(T, test_mode="startup", gamma_dot=gdot))
    assert y[-1] == pytest.approx(gdot / _f_ss(m, gdot), rel=5e-3)


def test_local_startup_is_odd_under_rate_reversal():
    m = FluidityLocal()
    up = np.asarray(m.predict(T, test_mode="startup", gamma_dot=1.0))
    down = np.asarray(m.predict(T, test_mode="startup", gamma_dot=-1.0))
    np.testing.assert_allclose(down, -up, rtol=1e-6, atol=1e-9)


def test_public_flow_curve_is_odd_and_distinct_from_the_transient_fixed_point():
    m = FluidityLocal()
    fc = np.asarray(m.predict(np.array([-1.0, 1.0]), test_mode="flow_curve"))
    assert fc[0] == pytest.approx(-fc[1])
    start = np.asarray(m.predict(T, test_mode="startup", gamma_dot=1.0))[-1]
    assert abs(start - fc[1]) > 0.1 * fc[1]


@pytest.mark.parametrize("mode_index", [1, 2])
def test_nonlocal_neumann_mode_decays_at_one_plus_xi2k2_over_theta(mode_index):
    n, length = 400, 1.0
    dy = length / n
    y = (np.arange(n) + 0.5) * dy
    theta, xi = 2.0, 0.05
    k = np.pi * mode_index / length
    f0, eps = 1e-3, 1e-7
    args = dict(
        G=1e3, tau_y=10.0, K=5.0, n_flow=0.5, theta=theta, xi=xi, dy=dy,
        mode=1, sigma_applied=5.0, gamma_dot=0.0,
    )  # fmt: skip
    mode = eps * np.cos(k * y)
    state = jnp.concatenate([jnp.array([5.0]), jnp.asarray(f0 + mode)])
    base = jnp.concatenate([jnp.array([5.0]), jnp.full(n, f0)])
    d = np.asarray(fluidity_nonlocal_pde_rhs(0.0, state, args)[1:])
    d0 = np.asarray(fluidity_nonlocal_pde_rhs(0.0, base, args)[1:])
    sl = slice(n // 10, -n // 10)  # away from the boundary cells
    rate = -(d - d0)[sl] / mode[sl]
    expected = (1.0 + xi**2 * k**2) / theta
    np.testing.assert_allclose(np.median(rate), expected, rtol=2e-3)
