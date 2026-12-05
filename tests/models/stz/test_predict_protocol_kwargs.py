"""STZConventional.predict(): protocol amplitudes passed per call are honoured."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from rheojax.models import STZConventional

T = np.linspace(0.01, 5.0, 30)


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
    assert not np.allclose(a, b)
    c = m.predict(T, test_mode="creep", sigma_applied=500.0)
    d = m.predict(T, test_mode="creep", sigma_applied=1500.0)
    assert not np.allclose(c, d)


def test_predict_does_not_mutate_stored_protocol_state():
    m = _soft()
    m.predict(T, test_mode="startup", gamma_dot=0.5)
    assert m._gamma_dot_applied is None


def test_failed_ode_solve_warns_instead_of_returning_silent_nan():
    # standard variant at default tau0 (1e-12): the start-up ODE solve fails
    m = STZConventional(variant="standard")
    with pytest.warns(RuntimeWarning, match="non-finite"):
        y = m.predict(T, test_mode="startup", gamma_dot=1.0)
    assert not np.all(np.isfinite(y))


def test_finite_prediction_does_not_warn():
    m = _soft()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y = m.predict(T, test_mode="startup", gamma_dot=1.0)
    assert np.all(np.isfinite(y))


@pytest.mark.parametrize("variant", ["minimal", "standard", "full"])
def test_failed_laos_solve_warns(variant):
    # default tau0=1e-12 is far below the cycle time: the LAOS ODE solve fails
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


def test_simulate_laos_warns_on_failed_solve():
    m = STZConventional(variant="minimal")  # default tau0=1e-12: solve fails
    with pytest.warns(RuntimeWarning, match="non-finite"):
        _, stress = m.simulate_laos(0.5, 1.0, n_cycles=1, n_points_per_cycle=32)
    assert not np.all(np.isfinite(stress))


def test_simulate_laos_finite_does_not_warn():
    m = _soft()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, stress = m.simulate_laos(0.5, 1.0, n_cycles=1, n_points_per_cycle=32)
    assert np.all(np.isfinite(stress))
