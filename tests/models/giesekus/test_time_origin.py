"""Protocol time origin: transient protocols start at t=0, not at t[0]."""

import numpy as np
import pytest

from rheojax.models.giesekus import GiesekusMultiMode, GiesekusSingleMode

T_FULL = np.linspace(0.0, 5.0, 101)  # contains the 0.5-grid below
T_LATE = T_FULL[10:]  # starts at 0.5


def _single():
    m = GiesekusSingleMode()
    m.parameters.set_value("eta_p", 100.0)
    m.parameters.set_value("lambda_1", 1.0)
    m.parameters.set_value("alpha", 0.3)
    m.parameters.set_value("eta_s", 2.0)
    return m


@pytest.mark.parametrize(
    "call",
    [
        lambda m, t: m.simulate_startup(t, gamma_dot=1.0),
        lambda m, t: m.simulate_relaxation(t, gamma_dot_preshear=1.0),
        lambda m, t: m.simulate_creep(t, sigma_applied=20.0),
        lambda m, t: m.simulate_laos(t, gamma_0=0.5, omega=2.0)["stress"],
    ],
    ids=["startup", "relaxation", "creep", "laos"],
)
def test_single_late_grid_matches_origin_grid(call):
    m = _single()
    full = np.asarray(call(m, T_FULL))
    late = np.asarray(call(m, T_LATE))
    np.testing.assert_allclose(late, full[10:], rtol=1e-5, atol=1e-8)
    assert np.all(np.isfinite(late))


def test_multi_startup_late_grid_matches_origin_grid():
    m = GiesekusMultiMode(n_modes=2)
    m.set_mode_params(0, eta_p=100.0, lambda_1=1.0, alpha=0.3)
    m.set_mode_params(1, eta_p=50.0, lambda_1=0.1, alpha=0.2)
    full = np.asarray(m.simulate_startup(T_FULL, gamma_dot=1.0))
    late = np.asarray(m.simulate_startup(T_LATE, gamma_dot=1.0))
    np.testing.assert_allclose(late, full[10:], rtol=1e-5, atol=1e-8)
    assert late[0] > 0.0  # was exactly 0 when t[0] was treated as the origin


def test_unsorted_time_rejected():
    with pytest.raises(ValueError, match="sorted"):
        _single().simulate_startup(np.array([1.0, 0.5, 2.0]), gamma_dot=1.0)


def test_maxwell_limit_startup_fit_recovers_parameters():
    """alpha=0: sigma = gdot*(eta_p*(1-exp(-t/lam)) + eta_s); fit over t in [0.5, 5]."""
    eta_p, lam, eta_s, gdot = 80.0, 1.5, 0.0, 1.0
    t = np.linspace(0.5, 5.0, 40)
    sigma = gdot * eta_p * (1.0 - np.exp(-t / lam))

    m = GiesekusSingleMode()
    m.parameters.set_value("alpha", 0.0)
    m.parameters.set_value("eta_s", eta_s)
    m.parameters.get("alpha").bounds = (0.0, 1e-12)
    m.fit(t, sigma, test_mode="startup", gamma_dot=gdot)
    assert m.eta_p == pytest.approx(eta_p, rel=2e-2)
    assert m.lambda_1 == pytest.approx(lam, rel=2e-2)
