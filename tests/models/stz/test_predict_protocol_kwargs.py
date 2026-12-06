"""STZConventional.predict(): protocol amplitudes passed per call are honoured.

The NaN-contract tests below force a failed ODE solve by patching the solver to
return NaN, so they do not depend on any parameter default.
"""

from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from rheojax.models import STZConventional

T = np.linspace(0.01, 5.0, 30)


def _force_solver_failure(monkeypatch):
    """Make both ODE entry points return NaN, as a failed diffrax solve does."""
    monkeypatch.setattr(
        STZConventional,
        "_simulate_transient_jit",
        lambda self, t, *a, **k: jnp.full(jnp.shape(t), jnp.nan),
    )
    monkeypatch.setattr(
        STZConventional,
        "_simulate_laos_internal",
        lambda self, t, *a, **k: (
            jnp.zeros(jnp.shape(t)),
            jnp.full(jnp.shape(t), jnp.nan),
        ),
    )


def _soft(variant="minimal"):
    m = STZConventional(variant=variant)
    m.parameters.set_value("G0", 1e6)
    m.parameters.set_value("sigma_y", 1e3)
    m.parameters.set_value("tau0", 1e-6)
    return m


def test_startup_kwarg_is_not_shadowed_by_the_first_call():
    m = _soft()
    lo = m.predict(T, test_mode="startup", gamma_dot=0.01)
    hi = m.predict(T, test_mode="startup", gamma_dot=1.0)
    again = m.predict(T, test_mode="startup", gamma_dot=0.01)
    assert not np.allclose(lo, hi)
    np.testing.assert_allclose(again, lo)


def test_relaxation_and_creep_kwargs_are_not_shadowed():
    m = _soft()
    a = m.predict(T, test_mode="relaxation", sigma_0=200.0)
    b = m.predict(T, test_mode="relaxation", sigma_0=800.0)
    # absolute tolerance 0: the relaxation stress decays to ~1e-10 here
    assert not np.allclose(a, b, rtol=1e-6, atol=0.0)
    c = m.predict(T, test_mode="creep", sigma_applied=500.0)
    d = m.predict(T, test_mode="creep", sigma_applied=1500.0)
    assert not np.allclose(c, d)


def test_predict_does_not_mutate_stored_protocol_state():
    m = _soft()
    m.predict(T, test_mode="startup", gamma_dot=0.5)
    assert m._gamma_dot_applied is None


def test_failed_ode_solve_warns_instead_of_returning_silent_nan(monkeypatch):
    _force_solver_failure(monkeypatch)
    m = STZConventional(variant="standard")
    with pytest.warns(RuntimeWarning, match="non-finite"):
        y = m.predict(T, test_mode="startup", gamma_dot=1.0)
    assert not np.all(np.isfinite(y))


def test_finite_prediction_does_not_warn():
    m = _soft()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        y = m.predict(T, test_mode="startup", gamma_dot=1.0)
    assert np.all(np.isfinite(y))


@pytest.mark.parametrize("variant", ["minimal", "standard", "full"])
def test_failed_laos_solve_warns(monkeypatch, variant):
    _force_solver_failure(monkeypatch)
    m = STZConventional(variant=variant)
    t = np.linspace(0.0, 6.0, 30)
    with pytest.warns(RuntimeWarning, match="non-finite"):
        y = m.predict(t, test_mode="laos", gamma_0=0.5, omega=1.0)
    assert not np.all(np.isfinite(y))


def test_warning_does_not_attribute_a_cause_it_did_not_diagnose():
    from rheojax.models.stz.conventional import _warn_if_nonfinite

    with pytest.warns(RuntimeWarning) as rec:
        _warn_if_nonfinite(np.array([1.0, np.nan]), "creep")
    msg = str(rec[0].message)
    assert "overshoot" not in msg and "grew far" not in msg
    assert "creep" in msg


def test_simulate_laos_warns_on_failed_solve(monkeypatch):
    _force_solver_failure(monkeypatch)
    m = STZConventional(variant="minimal")
    with pytest.warns(RuntimeWarning, match="non-finite"):
        _, stress = m.simulate_laos(0.5, 1.0, n_cycles=1, n_points_per_cycle=32)
    assert not np.all(np.isfinite(stress))


def test_simulate_laos_finite_does_not_warn():
    m = _soft()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _, stress = m.simulate_laos(0.5, 1.0, n_cycles=1, n_points_per_cycle=32)
    assert np.all(np.isfinite(stress))


def test_extract_harmonics_nan_input_gets_an_input_specific_warning_and_nan_ratios():
    m = _soft()
    stress = np.full(64, np.nan)
    with pytest.warns(RuntimeWarning, match="supplied stress trace") as rec:
        h = m.extract_harmonics(stress, n_points_per_cycle=64)
    assert "ODE" not in str(rec[0].message)
    assert np.isnan(h["I_3_I_1"]) and np.isnan(h["I_5_I_1"])


def test_extract_harmonics_finite_trace_is_unchanged_and_silent():
    m = _soft()
    th = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    stress = np.sin(th) + 0.1 * np.sin(3 * th)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        h = m.extract_harmonics(stress, n_points_per_cycle=64)
    assert h["I_3_I_1"] == pytest.approx(0.1, rel=1e-6)


def test_extract_harmonics_short_invalid_trace_returns_nan_for_every_amplitude():
    m = _soft()
    with pytest.warns(RuntimeWarning, match="supplied stress trace"):
        h = m.extract_harmonics(np.full(4, np.nan), n_points_per_cycle=4)
    assert all(np.isnan(h[k]) for k in ("I_1", "I_3", "I_5", "I_3_I_1", "I_5_I_1"))


@pytest.mark.parametrize(
    "trace", [np.array([np.nan]), np.array([]), np.array([np.nan, 1.0])]
)
def test_extract_harmonics_singleton_and_empty_invalid_traces_return_nan(trace):
    m = _soft()
    with pytest.warns(RuntimeWarning, match="supplied stress trace"):
        h = m.extract_harmonics(trace, n_points_per_cycle=4)
    assert all(np.isnan(h[k]) for k in ("I_1", "I_3", "I_5", "I_3_I_1", "I_5_I_1"))


def test_extract_harmonics_finite_singleton_does_not_raise():
    h = _soft().extract_harmonics(np.array([1.0]), n_points_per_cycle=4)
    assert h["I_1"] == 0.0 and h["I_3_I_1"] == 0.0


def test_creep_without_applied_stress_raises():
    """No call kwarg and no fitted state: creep must not silently return zeros."""
    m = _soft()
    with pytest.raises(ValueError, match="sigma_applied"):
        m.predict(T, test_mode="creep")
    params = np.array([m.parameters.get_value(k) for k in m.parameters.keys()])
    with pytest.raises(ValueError, match="sigma_applied"):
        m.model_function(T, params, test_mode="creep")


def test_creep_explicit_zero_stress_is_valid():
    m = _soft()
    out = m.predict(T, test_mode="creep", sigma_applied=0.0)
    np.testing.assert_allclose(out, 0.0, atol=1e-12)
