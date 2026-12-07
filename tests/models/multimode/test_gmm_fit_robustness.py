"""GeneralizedMaxwell fit robustness on exact and noisy Prony data.

Each case compares against the generating spectrum (exact data) or the
generating spectrum's own residual (noisy data).
"""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models import GeneralizedMaxwell

jax, jnp = safe_import_jax()


def _relaxation(t, G_inf, G_i, tau_i):
    G_i = np.asarray(G_i, dtype=float)
    tau_i = np.asarray(tau_i, dtype=float)
    return G_inf + np.sum(G_i[:, None] * np.exp(-t[None, :] / tau_i[:, None]), axis=0)


def _complex_modulus(w, G_inf, G_i, tau_i):
    G_i = np.asarray(G_i, dtype=float)
    wt = w[None, :] * np.asarray(tau_i, dtype=float)[:, None]
    gp = G_inf + np.sum(G_i[:, None] * wt**2 / (1 + wt**2), axis=0)
    gpp = np.sum(G_i[:, None] * wt / (1 + wt**2), axis=0)
    return gp + 1j * gpp


@pytest.mark.parametrize("optimization_factor", [None, 1.5])
def test_two_mode_relaxation_exact_data_recovers_spectrum(optimization_factor):
    """Exact 2-mode data: the fit must reach the generating spectrum."""
    t = np.logspace(-3, 3, 40)
    G = _relaxation(t, 10.0, [1e5, 1e3], [0.1, 10.0])
    model = GeneralizedMaxwell(2)
    model.fit(t, G, test_mode="relaxation", optimization_factor=optimization_factor)
    pred = np.asarray(model.predict(t, test_mode="relaxation"))
    assert np.max(np.abs(pred / G - 1)) < 1e-8


@pytest.mark.parametrize("seed", [0, 2])
def test_two_mode_relaxation_noisy_fit_beats_truth_residual(seed):
    """A least-squares fit can never leave more residual than the truth."""
    t = np.logspace(-3, 3, 40)
    G = _relaxation(t, 10.0, [1e5, 1e3], [0.1, 10.0])
    y = G * (1 + 0.01 * np.random.default_rng(seed).standard_normal(t.size))
    model = GeneralizedMaxwell(2)
    model.fit(t, y, test_mode="relaxation", optimization_factor=None)
    pred = np.asarray(model.predict(t, test_mode="relaxation"))
    assert np.sum((pred - y) ** 2) <= np.sum((G - y) ** 2)


def test_element_minimization_keeps_wide_spectrum_relaxation_fit():
    """Taus outside [1e-6, 1e6]: reduction must not degrade the exact fit."""
    t = np.logspace(-9, 9, 80)
    G = _relaxation(t, 1e2, [1e8, 1e6, 1e4], [1e-8, 1e-2, 1e7])
    model = GeneralizedMaxwell(3)
    model.fit(t, G, test_mode="relaxation")
    pred = np.asarray(model.predict(t, test_mode="relaxation"))
    assert np.max(np.abs(pred / G - 1)) < 1e-6
    assert model._n_modes == 3


def test_element_minimization_keeps_wide_spectrum_oscillation_fit():
    w = np.logspace(-9, 9, 80)
    Gs = _complex_modulus(w, 1e2, [1e8, 1e6, 1e4], [1e-8, 1e-2, 1e7])
    model = GeneralizedMaxwell(3)
    model.fit(w, Gs, test_mode="oscillation")
    pred = np.asarray(model.predict(w, test_mode="oscillation"))
    assert np.max(np.abs(pred / Gs - 1)) < 1e-6


def test_element_minimization_uses_log_residuals():
    """use_log_residuals must also govern the reduction (tail modes kept)."""
    t = np.logspace(-4, 5, 80)
    G = _relaxation(t, 1.0, [1e8, 1e5, 1e2], [1e-3, 1.0, 1e3])
    y = G * (1 + 0.01 * np.random.default_rng(1).standard_normal(t.size))
    model = GeneralizedMaxwell(3)
    model.fit(t, y, test_mode="relaxation", use_log_residuals=True)
    pred = np.asarray(model.predict(t, test_mode="relaxation"))
    assert np.max(np.abs(np.log10(pred / G))) < 0.01


def test_startup_fit_reaches_short_relaxation_times():
    """Moduli are bounded in Pa, not by the eta+ scale (Pa*s)."""
    t = np.logspace(-5, 0, 50)
    G_i = np.array([1e6, 1e5])
    tau_i = np.array([1e-3, 1e-2])
    eta = np.sum(G_i[:, None] * tau_i[:, None] * (1 - np.exp(-t / tau_i[:, None])), 0)
    model = GeneralizedMaxwell(2)
    model.fit(t, eta, test_mode="startup", optimization_factor=None)
    pred = np.asarray(model.predict(t, test_mode="startup"))
    assert np.max(np.abs(pred / eta - 1)) < 1e-6


def _modulus_upper(model):
    return model.parameters["G_1"].bounds[1]


def test_relaxation_fit_above_modulus_ceiling_does_not_crash():
    """A data-derived ceiling above the registered bound must not raise."""
    model = GeneralizedMaxwell(2)
    ceiling = _modulus_upper(model)
    t = np.logspace(-4, 2, 40)
    G = _relaxation(t, 1e5, [2.0 * ceiling, 1e7], [1e-3, 1.0])
    model.fit(t, G, test_mode="relaxation")
    for name in model.parameters.keys():
        lo, hi = model.parameters[name].bounds
        assert lo <= model.parameters.get_value(name) <= hi


def test_oscillation_fit_above_modulus_ceiling_does_not_crash():
    model = GeneralizedMaxwell(2)
    ceiling = _modulus_upper(model)
    w = np.logspace(-2, 4, 40)
    Gs = _complex_modulus(w, 1e5, [2.0 * ceiling, 1e7], [1e-3, 1.0])
    model.fit(w, Gs, test_mode="oscillation", optimization_factor=None)
    for name in model.parameters.keys():
        lo, hi = model.parameters[name].bounds
        assert lo <= model.parameters.get_value(name) <= hi


def test_flow_curve_fit_keeps_moduli_inside_bounds():
    model = GeneralizedMaxwell(3)
    ceiling = _modulus_upper(model)
    eta0 = 0.1 * ceiling  # flat viscosity whose naive guess exceeds the bound
    rate = np.logspace(-2, 2, 10)
    model.fit(rate, np.full(10, eta0), test_mode="flow_curve")
    np.testing.assert_allclose(model.predict(rate, test_mode="flow_curve"), eta0)


@pytest.mark.parametrize("mode", ["relaxation", "startup", "creep"])
def test_no_response_before_onset(mode):
    model = GeneralizedMaxwell(2)
    model.parameters.set_values(
        {"G_inf": 10.0, "G_1": 1e5, "G_2": 1e3, "tau_1": 0.1, "tau_2": 10.0}
    )
    t = np.array([-1.0, -0.1, 0.0, 1.0])
    out = np.asarray(model.predict(t, test_mode=mode))
    np.testing.assert_array_equal(out[:2], 0.0)
    assert np.all(np.isfinite(out))
    if mode == "relaxation":
        assert out[2] == pytest.approx(10.0 + 1e5 + 1e3)


def test_fit_bayesian_posterior_is_located_at_the_data():
    """NUTS must start from the NLSQ optimum, not a clamped 1e18 s tau."""
    t = np.logspace(-3, 3, 40)
    G = _relaxation(t, 10.0, [1e5, 1e3], [0.1, 10.0])
    y = G * (1 + 0.01 * np.random.default_rng(1).standard_normal(t.size))
    model = GeneralizedMaxwell(2)
    model.fit(t, y, test_mode="relaxation", optimization_factor=None)
    result = model.fit_bayesian(
        t,
        y,
        test_mode="relaxation",
        num_warmup=200,
        num_samples=200,
        num_chains=1,
        seed=0,
    )
    samples = result.posterior_samples
    tau = np.sort(np.stack([np.median(samples["tau_1"]), np.median(samples["tau_2"])]))
    assert tau[0] == pytest.approx(0.1, rel=0.05)
    assert np.median(samples["sigma"]) < 0.05 * np.max(y)
