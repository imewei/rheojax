"""STZConventional: protocol time origin (t=0) and per-call protocol kwargs."""

import numpy as np
import pytest

from rheojax.models import STZConventional

T = np.linspace(0.0, 1e-3, 40)


def _fresh(mode, t=T, **kw):
    return np.asarray(STZConventional().predict(t, test_mode=mode, **kw))


@pytest.mark.unit
@pytest.mark.parametrize(
    "mode,kw",
    [
        ("startup", dict(gamma_dot=10.0)),
        ("creep", dict(sigma_applied=5e5)),
        ("relaxation", dict(sigma_0=1e5)),
        ("laos", dict(gamma_0=0.05, omega=2000.0)),
    ],
)
def test_grid_origin_does_not_shift_protocol(mode, kw):
    """Grid starting at t0>0 equals the same times on a grid starting at 0."""
    t = np.linspace(2e-4, 6e-4, 5)
    a = _fresh(mode, t, **kw)
    b = _fresh(mode, np.concatenate([[0.0], t]), **kw)[1:]
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9 * np.abs(b).max())


@pytest.mark.unit
def test_startup_kwarg_overrides_earlier_call():
    # predict(gamma_dot=100) after predict(gamma_dot=1) returned the gd=1 curve
    m = STZConventional()
    m.predict(T, test_mode="startup", gamma_dot=1.0)
    s = np.asarray(m.predict(T, test_mode="startup", gamma_dot=100.0))
    np.testing.assert_allclose(s, _fresh("startup", gamma_dot=100.0), rtol=1e-9)
    assert not np.allclose(s, _fresh("startup", gamma_dot=1.0))


@pytest.mark.unit
def test_creep_kwarg_overrides_earlier_call():
    t = np.linspace(0.0, 1e-2, 30)
    m = STZConventional()
    m.predict(t, test_mode="creep", sigma_applied=5e5)
    g = np.asarray(m.predict(t, test_mode="creep", sigma_applied=2e6))
    np.testing.assert_allclose(g, _fresh("creep", t, sigma_applied=2e6), rtol=1e-9)


@pytest.mark.unit
def test_laos_kwargs_override_earlier_call():
    kw = dict(omega=2000.0)
    m = STZConventional()
    m.predict(T, test_mode="laos", gamma_0=0.01, **kw)
    s = np.asarray(m.predict(T, test_mode="laos", gamma_0=0.05, **kw))
    np.testing.assert_allclose(s, _fresh("laos", gamma_0=0.05, **kw), rtol=1e-9)


@pytest.mark.unit
def test_fit_time_value_stays_default_for_calls_without_kwargs():
    # Emulate a fitted model (a real fit takes ~100 s on the stiff ODE).
    m = STZConventional()
    m._test_mode = "startup"
    m._gamma_dot_applied = 1.0
    default = np.asarray(m.predict(T))
    over = np.asarray(m.predict(T, gamma_dot=100.0))
    again = np.asarray(m.predict(T))
    np.testing.assert_allclose(default, _fresh("startup", gamma_dot=1.0), rtol=1e-9)
    np.testing.assert_allclose(over, _fresh("startup", gamma_dot=100.0), rtol=1e-9)
    np.testing.assert_allclose(again, default, rtol=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize(
    "mode,kw",
    [
        ("startup", dict(gamma_dot=10.0)),
        ("creep", dict(sigma_applied=5e5)),
        ("relaxation", dict(sigma_0=1e5)),
        ("laos", dict(gamma_0=0.05, omega=2000.0)),
    ],
)
def test_negative_first_sample_is_the_protocol_origin(mode, kw):
    t_sub = np.array([-2e-4, 2e-4, 6e-4])
    t_full = np.array([-2e-4, 0.0, 2e-4, 4e-4, 6e-4])
    a = _fresh(mode, t_sub, **kw)
    b = _fresh(mode, t_full, **kw)[[0, 2, 4]]
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-9 * np.abs(b).max())


@pytest.mark.unit
def test_simulate_laos_does_not_mutate_fitted_laos_state():
    m = STZConventional()
    m._gamma_0, m._omega_laos = 0.01, 1.0
    t = np.linspace(0, 12, 50)
    before = np.asarray(m.predict(t, test_mode="laos"))
    m.simulate_laos(gamma_0=0.05, omega=3.0)
    assert (m._gamma_0, m._omega_laos) == (0.01, 1.0)
    np.testing.assert_allclose(np.asarray(m.predict(t, test_mode="laos")), before)
