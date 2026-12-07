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


def test_fit_bayesian_recovers_both_modes_and_converges():
    """Both posterior modes sit at the generating taus, with converged chains.

    Without a data window on tau the second mode drifted to ~1e26 s under
    the linear-uniform prior over the registered (1e-30, 1e30) s bounds.
    """
    t = np.logspace(-3, 3, 40)
    # Comparable mode amplitudes and additive noise, matching the
    # homoscedastic likelihood, so both modes are identifiable.
    G = _relaxation(t, 10.0, [1e3, 5e2], [0.1, 10.0])
    y = G + 5.0 * np.random.default_rng(1).standard_normal(t.size)
    model = GeneralizedMaxwell(2)
    model.fit(t, y, test_mode="relaxation", optimization_factor=None)
    result = model.fit_bayesian(
        t,
        y,
        test_mode="relaxation",
        num_warmup=200,
        num_samples=200,
        num_chains=2,
        seed=0,
    )
    samples = result.posterior_samples
    tau = np.sort([np.median(samples["tau_1"]), np.median(samples["tau_2"])])
    np.testing.assert_allclose(tau, [0.1, 10.0], rtol=0.1)
    for name in ("tau_1", "tau_2", "G_1", "G_2"):
        assert result.diagnostics["r_hat"][name] < 1.05, name
    assert np.median(samples["sigma"]) == pytest.approx(5.0, rel=0.3)


def test_fit_bayesian_weak_mode_stays_in_the_data_window():
    """A weakly identified mode stays inside the observable window.

    With 1% relative noise the 1e3 Pa mode is near the noise floor of the
    1e5 Pa mode, so its tau is broad. Under a linear-uniform prior on the
    registered bounds it drifted to ~1e26 s with R-hat ~2.7.
    """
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
        num_chains=2,
        seed=0,
    )
    samples = result.posterior_samples
    taus = np.stack([samples["tau_1"], samples["tau_2"]])
    fast = int(np.argmin(np.median(taus, axis=1)))
    assert np.median(taus[fast]) == pytest.approx(0.1, rel=0.05)
    lo, hi = np.percentile(taus[1 - fast], [5, 95])
    assert lo < 10.0 < hi
    assert hi <= 10.0 * t.max()
    assert max(result.diagnostics["r_hat"].values()) < 1.05


def test_fit_bayesian_flow_curve_tau_is_not_bounded_by_the_rate_axis():
    """Steady viscosity fixes G_1*tau_1, not a rate window, so tau_1=10 s
    must be recovered from rates 10..1000 1/s when G_1 is known."""
    model = GeneralizedMaxwell(1)
    for name, value in (("G_inf", 0.0), ("G_1", 100.0)):
        param = model.parameters.get(name)
        param.value = value
        param.bounds = (value, value)
    rate = np.geomspace(10.0, 1000.0, 24)
    y = 1000.0 * (1 + 0.01 * np.random.default_rng(0).standard_normal(rate.size))
    result = model.fit_bayesian(
        rate,
        y,
        test_mode="flow_curve",
        num_warmup=200,
        num_samples=200,
        num_chains=2,
        seed=0,
        initial_values={"G_inf": 0.0, "G_1": 100.0, "tau_1": 10.0},
    )
    tau = result.posterior_samples["tau_1"]
    assert np.median(tau) == pytest.approx(10.0, rel=0.02)
    assert result.diagnostics["r_hat"]["tau_1"] < 1.05


@pytest.mark.parametrize(
    ("mode", "taus", "reverse"),
    [
        ("relaxation", [0.3], False),
        ("relaxation", [0.3], True),
        ("oscillation", [0.022, 0.85], True),
    ],
)
def test_fit_bayesian_locates_modes_in_either_sweep_order(mode, taus, reverse):
    """The axis-derived window must not depend on the order of x.

    G_inf = 50 Pa keeps every parameter off its bounds, so R-hat measures
    mixing rather than a boundary pile-up at G_inf = 0.
    """
    rng = np.random.default_rng(3)
    G_i = [1e3] * len(taus)
    if mode == "relaxation":
        x = np.logspace(-2, 1, 30)
        y = _relaxation(x, 50.0, G_i, taus)
        y = y + 0.005 * np.max(y) * rng.standard_normal(x.size)
    else:
        x = np.logspace(-1, 2.5, 30)
        Gs = _complex_modulus(x, 50.0, G_i, taus)
        y = np.column_stack([Gs.real, Gs.imag])
        y = y + 0.005 * np.max(np.abs(Gs)) * rng.standard_normal(y.shape)
    if reverse:
        x, y = x[::-1], y[::-1]
    model = GeneralizedMaxwell(len(taus))
    model.fit(x, y, test_mode=mode, optimization_factor=None)
    result = model.fit_bayesian(
        x,
        y,
        test_mode=mode,
        num_warmup=200,
        num_samples=200,
        num_chains=2,
        seed=0,
    )
    samples = result.posterior_samples
    med = np.sort([np.median(samples[f"tau_{i + 1}"]) for i in range(len(taus))])
    np.testing.assert_allclose(med, taus, rtol=0.05)
    assert max(result.diagnostics["r_hat"].values()) < 1.05


def test_tau_prior_window_follows_the_data_and_user_prior_overrides():
    """tau bounds shrink to [x_min/10, x_max*10] (1/omega for oscillation)."""
    model = GeneralizedMaxwell(2)
    bounds = {n: model.parameters.get(n).bounds for n in model.parameters}
    t = np.logspace(-2, 1, 10)
    out = model.bayesian_parameter_bounds(dict(bounds), t, t, "relaxation")
    np.testing.assert_allclose(out["tau_1"], (1e-3, 1e2))
    assert out["G_1"] == bounds["G_1"]
    w = np.logspace(-1, 2, 10)
    out = model.bayesian_parameter_bounds(dict(bounds), w, w, "oscillation")
    np.testing.assert_allclose(out["tau_2"], (1e-3, 1e2))
    for mode in ("flow_curve", "laos"):
        out = model.bayesian_parameter_bounds(dict(bounds), w, w, mode)
        assert out["tau_1"] == bounds["tau_1"], mode
    assert model.bayesian_prior_factory("tau_1", 1e-3, 1e2) is not None
    model.parameters.get("tau_1").prior = {"type": "lognormal", "loc": 0, "scale": 1}
    out = model.bayesian_parameter_bounds(dict(bounds), t, t, "relaxation")
    assert out["tau_1"] == bounds["tau_1"]
    assert model.bayesian_prior_factory("tau_1", *bounds["tau_1"]) is None


def test_two_gpa_oscillation_is_recovered():
    """Glassy moduli of a few GPa lie inside the Prony modulus ceiling."""
    w = np.logspace(-2, 2, 40)
    Gs = _complex_modulus(w, 0.0, [2e9, 1e7], [0.1, 10.0])
    y = np.column_stack([Gs.real, Gs.imag])
    model = GeneralizedMaxwell(2)
    model.fit(w, y, test_mode="oscillation", optimization_factor=None)
    assert model._nlsq_result.success
    pred = np.asarray(model.predict(w, test_mode="oscillation"))
    pred = pred[:, 0] + 1j * pred[:, 1] if pred.ndim == 2 else pred
    assert np.linalg.norm(pred - Gs) / np.linalg.norm(Gs) < 1e-6


def _r2(obs_parts, pred_parts):
    """R² with each component centred about its own mean."""
    ss_res = sum(np.sum((p - o) ** 2) for o, p in zip(obs_parts, pred_parts))
    ss_tot = sum(np.sum((o - o.mean()) ** 2) for o in obs_parts)
    return 1.0 - ss_res / ss_tot


@pytest.mark.parametrize("n_modes, factor", [(1, None), (4, 1.5)])
def test_log_relaxation_r_squared_is_scored_in_log_space(n_modes, factor):
    """Log-residual fit: R² must compare log SS_res with log SS_tot."""
    t = np.logspace(-4, 6, 60)
    G = _relaxation(t, 10.0, [1e5, 1e3], [0.1, 100.0])
    if n_modes > 1:
        # one noisy mode: forces element reduction at R² < 1
        noise = np.random.default_rng(0).normal(0.0, 0.05, t.size)
        G = _relaxation(t, 10.0, [1e5], [0.1]) * (1.0 + noise)
    model = GeneralizedMaxwell(n_modes)
    model.fit(
        t,
        G,
        test_mode="relaxation",
        use_log_residuals=True,
        optimization_factor=factor,
    )
    if n_modes > 1:
        assert model._n_modes < n_modes
    pred = np.asarray(model.predict(t, test_mode="relaxation"))
    expected = _r2([np.log10(G)], [np.log10(pred)])
    assert model._nlsq_result._use_log_residuals is True
    assert model._nlsq_result.r_squared == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("two_column", [False, True])
@pytest.mark.parametrize("use_log, factor", [(True, None), (False, None), (False, 1.5)])
def test_oscillation_r_squared_matches_residual_space(use_log, factor, two_column):
    w = np.logspace(-4, 4, 50)
    Gs = _complex_modulus(w, 10.0, [1e5, 1e3], [0.1, 100.0])
    n_modes = 1
    if factor is not None:
        noise = np.random.default_rng(0).normal(0.0, 0.05, w.size)
        Gs = _complex_modulus(w, 10.0, [1e5], [0.1]) * (1.0 + noise)
        n_modes = 4
    y = np.column_stack([Gs.real, Gs.imag]) if two_column else Gs
    model = GeneralizedMaxwell(n_modes)
    model.fit(
        w,
        y,
        test_mode="oscillation",
        use_log_residuals=use_log,
        optimization_factor=factor,
    )
    if factor is not None:
        assert model._n_modes < n_modes
    pred = np.asarray(model.predict(w, test_mode="oscillation"))
    if not np.iscomplexobj(pred):
        pred = pred[:, 0] + 1j * pred[:, 1]
    obs = [Gs.real, Gs.imag]
    fit = [pred.real, pred.imag]
    if use_log:
        fit = [np.log10(p) for p in fit]
        obs = [np.log10(o) for o in obs]
    else:
        rms = [np.sqrt(np.mean(o**2)) for o in obs]
        fit = [p / s for p, s in zip(fit, rms)]
        obs = [o / s for o, s in zip(obs, rms)]
    result = model._nlsq_result
    assert result._use_log_residuals is use_log
    assert result.r_squared == pytest.approx(_r2(obs, fit), abs=1e-9)
    # RMSE stays in the optimiser's residual units (diagnostics-only change).
    ss_res = sum(np.sum((p - o) ** 2) for o, p in zip(obs, fit))
    assert result.rmse == pytest.approx(np.sqrt(ss_res / (2 * w.size)), abs=1e-9)


def test_log_flag_does_not_leak_into_a_later_creep_fit():
    t = np.logspace(-2, 2, 20)
    model = GeneralizedMaxwell(1)
    model.fit(
        t,
        _relaxation(t, 10.0, [1e3], [1.0]),
        test_mode="relaxation",
        use_log_residuals=True,
    )
    J = 1e-3 * (1.0 - 0.5 * np.exp(-t))
    model.fit(t, J, test_mode="creep", use_log_residuals=False, max_iter=20)
    assert model._nlsq_result._use_log_residuals is False


@pytest.mark.parametrize("n_modes", [1, 2])  # 2 -> reduced result
@pytest.mark.parametrize("test_mode", ["relaxation", "oscillation"])
def test_log_r_squared_uses_the_objective_floor_for_zero_observations(
    test_mode, n_modes
):
    """The objective clips observations at 1e-30; R² must use the same values."""
    x = np.geomspace(1e-3, 200.0, 50)
    if test_mode == "relaxation":
        y = 1000.0 * np.exp(-x) + 2.0 * np.exp(-x / 35.0)
        y[-8:] = 0.0
        obs = [y]
    else:
        Gs = _complex_modulus(x, 2.0, [1000.0], [1.0])
        loss = Gs.imag.copy()
        loss[:4] = 0.0
        y = Gs.real + 1j * loss
        obs = [Gs.real, loss]
    model = GeneralizedMaxwell(n_modes)
    model.fit(
        x,
        y,
        test_mode=test_mode,
        use_log_residuals=True,
        optimization_factor=1e9,
        max_iter=100,
    )
    assert model._n_modes == 1
    pred = np.asarray(model.predict(x, test_mode=test_mode))
    if test_mode == "relaxation":
        fit = [pred]
    elif np.iscomplexobj(pred):
        fit = [pred.real, pred.imag]
    else:
        fit = [pred[:, 0], pred[:, 1]]

    def log(values):
        return [np.log10(np.maximum(v, 1e-30)) for v in values]

    assert model._nlsq_result.r_squared == pytest.approx(
        _r2(log(obs), log(fit)), abs=1e-9
    )


@pytest.mark.parametrize("use_log", [False, True])
def test_element_scores_use_the_final_result_r_squared(use_log):
    w = np.geomspace(1e-3, 1e3, 60)
    Gs = _complex_modulus(w, 2.0, [1500.0, 20.0], [0.7, 35.0])
    rng = np.random.default_rng(17)
    y = Gs.real * (1 + 0.035 * rng.normal(size=w.size)) + 1j * Gs.imag * (
        1 + 0.035 * rng.normal(size=w.size)
    )
    model = GeneralizedMaxwell(2)
    model.fit(
        w,
        y,
        test_mode="oscillation",
        use_log_residuals=use_log,
        optimization_factor=1e9,
        max_iter=150,
    )
    diag = model.get_element_minimization_diagnostics()
    assert diag["n_optimal"] == 1
    score = diag["r2"][diag["n_modes"].index(1)]
    assert score == pytest.approx(model._nlsq_result.r_squared, abs=1e-12)
