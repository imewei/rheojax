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
from rheojax.models.fikh._caputo import compute_l1_coefficients, update_history_buffer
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


def _march(alpha, tau, dt, n):
    b = compute_l1_coefficients(alpha, n)
    hist = jnp.zeros(n)
    lam = jnp.asarray(0.0)
    out = []
    for _ in range(n):
        new = solve_fractional_lambda_explicit(lam, hist, 0.0, dt, alpha, tau, 0.0, b)
        hist = update_history_buffer(hist, new)
        lam = new
        out.append(float(lam))
    return np.array(out)


def _textbook_l1(alpha, tau, dt, n):
    j = np.arange(n + 1)
    b = (j + 1.0) ** (1 - alpha) - j ** (1 - alpha)
    lam = [0.0]
    g = math.gamma(2 - alpha)
    for i in range(n):
        mem = sum(b[q] * (lam[i - q + 1] - lam[i - q]) for q in range(1, i + 1))
        lam.append(lam[-1] + g * dt**alpha * (1.0 - lam[-1]) / tau - mem)
    return np.array(lam[1:])


@pytest.mark.smoke
@pytest.mark.parametrize("alpha", [0.3, 0.6, 0.9])
def test_explicit_kernel_is_the_l1_scheme_and_tracks_mittag_leffler(alpha):
    tau, dt, n = 2.0, 0.01, 400
    got = _march(alpha, tau, dt, n)
    np.testing.assert_allclose(got, _textbook_l1(alpha, tau, dt, n), atol=1e-12)

    # exact: λ = 1 - E_α(-(t^α)/τ),  L{E_α(-b t^α)} = s^(α-1)/(s^α + b)
    t = dt * np.arange(1, n + 1)
    exact = 1.0 - np.asarray(
        talbot_invert(
            lambda s: s ** (alpha - 1) / (s**alpha + 1.0 / tau), jnp.asarray(t)
        )
    )
    assert np.max(np.abs(got - exact)) < 2e-2


def test_explicit_kernel_recovers_exponential_as_alpha_to_one():
    tau, dt, n = 2.0, 0.01, 400
    t = dt * np.arange(1, n + 1)
    got = _march(1.0 - 1e-9, tau, dt, n)
    np.testing.assert_allclose(got, 1.0 - np.exp(-t / tau), atol=5e-3)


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
