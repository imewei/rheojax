"""Giesekus creep with default eta_s = 0 stays finite at long times."""

import numpy as np
import pytest

from rheojax.models.giesekus import GiesekusSingleMode


@pytest.mark.parametrize("T", [30.0, 1000.0])
def test_long_time_creep_is_finite_and_monotone(T):
    m = GiesekusSingleMode()  # lambda_1 = 1, eta_s = 0
    y = np.asarray(m.simulate_creep(np.linspace(0, T, 50), sigma_applied=20.0))
    assert np.isfinite(y).all()
    assert np.all(np.diff(y.ravel()) > 0)


def test_short_time_creep_value_unchanged():
    y = np.asarray(
        GiesekusSingleMode().simulate_creep(np.linspace(0, 10, 50), sigma_applied=20.0)
    ).ravel()
    # Exact zero-solvent constraint; the former 1e-4*eta_p solvent floor gave
    # 2.2551213405 (the eta_s = 0.01 value). See test_zero_solvent_is_limit.
    assert y[-1] == pytest.approx(2.2553858175, rel=1e-6)


def _creep_end(eta_s, alpha=0.3):
    m = GiesekusSingleMode()
    m.parameters.set_value("alpha", alpha)
    m.parameters.set_value("eta_s", eta_s)
    t = np.linspace(0, 10, 50)
    return float(np.asarray(m.simulate_creep(t, sigma_applied=20.0)).ravel()[-1])


def test_zero_solvent_is_limit_of_resolved_solvent():
    """eta_s = 0 equals the linear extrapolation of exactly integrated eta_s > 0."""
    y1, y2 = _creep_end(1e-3), _creep_end(2e-3)
    assert _creep_end(0.0) == pytest.approx(2.0 * y1 - y2, rel=1e-7)


def _jeffreys(t, sigma, eta_p, lam, eta_s):
    eta_0 = eta_p + eta_s
    G = eta_p / lam
    return sigma * (
        t / eta_0 + (eta_p / eta_0) ** 2 / G * (1 - np.exp(-t * eta_0 / (lam * eta_s)))
    )


@pytest.mark.parametrize("eta_s", [1e-11, 1e-10, 1e-8, 1e-6, 1e-3, 5.0])
def test_alpha_zero_small_solvent_matches_jeffreys(eta_s):
    """alpha = 0 is UCM + solvent; finite and exact for any small eta_s."""
    m = GiesekusSingleMode()  # eta_p = 100, lambda_1 = 1
    m.parameters.set_value("alpha", 0.0)
    m.parameters.set_value("eta_s", eta_s)
    t = np.linspace(0.01, 5.0, 20)
    y = np.asarray(m.simulate_creep(t, sigma_applied=100.0)).ravel()
    np.testing.assert_allclose(y, _jeffreys(t, 100.0, 100.0, 1.0, eta_s), rtol=1e-5)


@pytest.mark.parametrize("eta_s", [1e-11, 1e-8, 1e-6])
def test_small_solvent_creep_is_finite(eta_s):
    m = GiesekusSingleMode()
    m.parameters.set_value("eta_s", eta_s)
    y = np.asarray(m.simulate_creep(np.linspace(0.01, 5, 20), sigma_applied=100.0))
    assert np.isfinite(y).all()


def test_creep_fit_from_default_start_recovers_solvent():
    """scipy moves the default eta_s = 0 to 1e-10; the fit must still work."""
    t = np.linspace(0.01, 5.0, 40)
    truth = GiesekusSingleMode()
    truth.parameters.set_value("eta_s", 5.0)
    data = np.asarray(truth.simulate_creep(t, sigma_applied=100.0)).ravel()
    model = GiesekusSingleMode()
    model.fit(t, data, test_mode="creep", sigma_applied=100.0)
    pred = np.asarray(model.predict(t, test_mode="creep", sigma_applied=100.0))
    assert np.isfinite(pred).all()
    assert model.parameters.get_value("eta_s") == pytest.approx(5.0, rel=0.05)
