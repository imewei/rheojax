"""FIKH / FMLIKH time convention: structure kernel, unit covariance, α-sensitivity.

The structure equation is ``D_t^α λ = (1-λ)/τ_thix - Γ λ |γ̇ᵖ|`` with times in
seconds. The explicit L1 kernel must reproduce the exact Mittag-Leffler
solution of the zero-flow problem and be covariant under a change of time unit
t' = k t with τ' = k^α τ, Γ' = k^(1-α) Γ, viscosities x k and rates / k.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models import FIKH, FMLIKH
from rheojax.models.fikh._caputo import update_history_buffer
from rheojax.models.fikh._kernels import solve_fractional_lambda_explicit
from rheojax.utils.laplace_inversion import talbot_invert

jax, jnp = safe_import_jax()

BASE = {
    "G": 1e3,
    "eta": 1e3,
    "C": 500.0,
    "gamma_dyn": 1.0,
    "sigma_y0": 10.0,
    "delta_sigma_y": 50.0,
    "tau_thix": 5.0,
    "Gamma": 0.5,
    "eta_inf": 0.1,
    "mu_p": 1e-3,
}


def _march(alpha, tau, dts):
    """Zero-flow λ(t) from λ(0)=0 with the production kernel on a given step list."""
    n = len(dts)
    hist = jnp.zeros(n)
    t_hist = -jnp.arange(
        n - 1, -1, -1, dtype=jnp.float64
    )  # strictly increasing, ends at 0
    out = []
    for dt in dts:
        lam = hist[-1]
        new = solve_fractional_lambda_explicit(
            lam, hist, 0.0, dt, alpha, tau, 0.0, t_hist
        )
        t_hist = update_history_buffer(t_hist, t_hist[-1] + dt)
        hist = update_history_buffer(hist, new)
        out.append(float(new))
    return np.array(out)


def _textbook_l1(alpha, tau, dts):
    """Independent general-grid L1 loop (full history, no truncation)."""
    t = np.concatenate([[0.0], np.cumsum(dts)])
    lam = [0.0]
    g = math.gamma(2 - alpha)
    for n in range(len(dts)):
        dt = t[n + 1] - t[n]
        mem = 0.0
        for i in range(n):
            w = (
                (t[n + 1] - t[i]) ** (1 - alpha) - (t[n + 1] - t[i + 1]) ** (1 - alpha)
            ) / (t[i + 1] - t[i])
            mem += w * (lam[i + 1] - lam[i])
        lam.append(lam[-1] + dt**alpha * (g * (1.0 - lam[-1]) / tau - mem))
    return np.array(lam[1:])


def _exact(alpha, tau, t):
    # λ = 1 - E_α(-t^α/τ),  L{E_α(-b t^α)} = s^(α-1)/(s^α + b)
    return 1.0 - np.asarray(
        talbot_invert(
            lambda s: s ** (alpha - 1) / (s**alpha + 1.0 / tau), jnp.asarray(t)
        )
    )


@pytest.mark.smoke
@pytest.mark.parametrize("alpha", [0.3, 0.6, 0.9])
def test_explicit_kernel_is_the_l1_scheme_and_tracks_mittag_leffler(alpha):
    tau, dt, n = 2.0, 0.01, 400
    dts = np.full(n, dt)
    got = _march(alpha, tau, dts)
    np.testing.assert_allclose(got, _textbook_l1(alpha, tau, dts), atol=1e-12)
    assert np.max(np.abs(got - _exact(alpha, tau, dt * np.arange(1, n + 1)))) < 2e-2


@pytest.mark.parametrize("alpha", [0.3, 0.6])
def test_explicit_kernel_on_a_nonuniform_grid(alpha):
    # fine steps, then a 10x coarser stretch, then fine again (user grid seams)
    tau = 2.0
    dts = np.concatenate([np.full(150, 0.01), np.full(40, 0.1), np.full(100, 0.01)])
    got = _march(alpha, tau, dts)
    np.testing.assert_allclose(got, _textbook_l1(alpha, tau, dts), atol=1e-12)
    t = np.cumsum(dts)
    assert np.max(np.abs(got - _exact(alpha, tau, t))) < 3e-2


def test_explicit_kernel_recovers_exponential_as_alpha_to_one():
    tau, dt, n = 2.0, 0.01, 400
    t = dt * np.arange(1, n + 1)
    got = _march(1.0 - 1e-9, tau, np.full(n, dt))
    np.testing.assert_allclose(got, 1.0 - np.exp(-t / tau), atol=5e-3)


@pytest.mark.parametrize("k", [1.0, 1e3, 1e-3, 60.0])
def test_substep_count_does_not_depend_on_the_time_unit(k):
    # dt = 5 * stable_dt exactly in every unit; round-off must not give 6
    m = FIKH(include_thermal=False, stable_dt=0.02 * k)
    t = jnp.asarray(np.arange(0.0, 2.01, 0.1) * k)
    assert m._compute_n_sub(t) == 5


def _model(alpha, k):
    m = FIKH(include_thermal=False, alpha_structure=alpha, stable_dt=0.02 * k)
    for name, v in BASE.items():
        if name in ("eta", "eta_inf", "mu_p"):
            v *= k
        elif name == "tau_thix":
            v *= k**alpha
        elif name == "Gamma":
            v *= k ** (1.0 - alpha)
        m.parameters.set_value(name, v)
    return m


@pytest.mark.parametrize("alpha", [0.3, 0.6, 0.95])
@pytest.mark.parametrize("k", [1e3, 1e-3])
def test_startup_is_covariant_under_a_change_of_time_unit(alpha, k):
    t = np.linspace(0.0, 20.0, 201)[1:]
    ref = np.asarray(_model(alpha, 1.0).predict_startup(t, gamma_dot=2.0))
    alt = np.asarray(_model(alpha, k).predict_startup(t * k, gamma_dot=2.0 / k))
    np.testing.assert_allclose(alt, ref, rtol=1e-9, atol=1e-9 * np.max(np.abs(ref)))


def test_alpha_is_not_identifiable_below_yield():
    w = np.array([0.1, 1.0, 10.0])
    a = np.asarray(_model(0.3, 1.0).predict_oscillation(w))
    b = np.asarray(_model(0.9, 1.0).predict_oscillation(w))
    np.testing.assert_allclose(a, b, rtol=1e-10)


def test_alpha_changes_startup_above_yield():
    t = np.linspace(0.0, 30.0, 151)[1:]
    a = np.asarray(_model(0.3, 1.0).predict_startup(t, gamma_dot=2.0))
    b = np.asarray(_model(0.9, 1.0).predict_startup(t, gamma_dot=2.0))
    assert np.max(np.abs(a - b)) / np.max(np.abs(a)) > 5e-3


def test_one_mode_fmlikh_matches_fikh():
    alpha = 0.6
    f = FMLIKH(n_modes=1, include_thermal=False, alpha_structure=alpha)
    m = FIKH(include_thermal=False, alpha_structure=alpha)
    for k, v in BASE.items():
        m.parameters.set_value(k, v)
    for k in f.parameters.keys():
        base = k[:-2] if k.endswith("_0") else k
        if base in BASE:
            f.parameters.set_value(k, BASE[base])
    t = np.linspace(0.0, 20.0, 101)[1:]
    a = np.asarray(m.predict_startup(t, gamma_dot=2.0))
    b = np.asarray(f.predict(t, test_mode="startup", strain=2.0 * t))
    np.testing.assert_allclose(b, a, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("k", [1e3, 1e-3])
def test_startup_covariance_on_a_nonuniform_grid_with_exact_substep_multiples(k):
    # seam between a 0.1 s and a 0.5 s stretch; every interval is an exact
    # multiple of stable_dt = 0.02 s (5 and 25 substeps)
    t = np.concatenate(
        [np.arange(0.1, 2.0 + 1e-9, 0.1), np.arange(2.5, 10.0 + 1e-9, 0.5)]
    )
    ref = np.asarray(_model(0.6, 1.0).predict_startup(t, gamma_dot=2.0))
    alt = np.asarray(_model(0.6, k).predict_startup(t * k, gamma_dot=2.0 / k))
    np.testing.assert_allclose(alt, ref, rtol=1e-9, atol=1e-9 * np.max(np.abs(ref)))


@pytest.mark.parametrize("thermal", [False, True])
def test_float32_time_axis_matches_float64(thermal):
    # float32 underflows tiny weights to 0: zero-width history intervals must
    # be masked, not divided
    out = {}
    for dtype in (np.float32, np.float64):
        t = np.linspace(0, 2, 201, dtype=dtype)
        res = []
        for a in (0.3, 0.9):
            m = FIKH(include_thermal=thermal, alpha_structure=a, stable_dt=0.02)
            m.parameters.set_values(
                {"G": 1e3, "eta": 1e3, "C": 500.0, "tau_thix": 5.0, "Gamma": 0.5}
            )
            res.append(np.asarray(m.predict(t, test_mode="startup", strain=2 * t)))
        out[dtype] = res
    for lo, hi in zip(out[np.float32], out[np.float64], strict=True):
        assert np.all(np.isfinite(lo))
        np.testing.assert_allclose(lo, hi, rtol=1e-3, atol=1e-3 * np.max(np.abs(hi)))
    # the alpha dependence survives in float32
    assert np.max(np.abs(out[np.float32][0] - out[np.float32][1])) > 1.0


def test_repeated_time_stamp_is_not_a_history_node():
    t = np.concatenate([[0.1, 0.2, 0.2], np.arange(0.3, 2.0, 0.1)])
    s = np.asarray(_model(0.6, 1.0).predict_startup(t, gamma_dot=2.0))
    assert np.all(np.isfinite(s))
