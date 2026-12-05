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
    # standard variant at default tau0 (1e-12): stress overshoots and cosh overflows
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
