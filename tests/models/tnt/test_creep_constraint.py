"""Creep at constant stress against independent oracles.

Covers the zero-solvent stress constraint (elastic jump at t=0+, then
sigma_elastic == sigma_applied) and the absence of any added regularising
viscosity in the steady creep rate.
"""

import numpy as np
import pytest

from rheojax.models.tnt import (
    TNTCates,
    TNTLoopBridge,
    TNTMultiSpecies,
    TNTSingleMode,
    TNTStickyRouse,
)

T_GRID = np.linspace(0.01, 10.0, 20)


def _ucm_creep(t, sigma, G, tau):
    """Exact UCM shear creep: S_yy stays 1, so gamma = sigma/G (1 + t/tau)."""
    return sigma / G * (1.0 + t / tau)


def _jeffreys_creep(t, sigma, G, tau, eta_s):
    """Exact Jeffreys (UCM + solvent) creep strain, gamma(0) = 0."""
    eta_p = G * tau
    eta_0 = eta_p + eta_s
    lam_r = tau * eta_s / eta_0
    return sigma * (t / eta_0 + (eta_p / eta_0) ** 2 / G * (1 - np.exp(-t / lam_r)))


@pytest.mark.parametrize("sigma", [100.0, 500.0, 1000.0])
def test_single_mode_zero_solvent_creep_is_exact(sigma):
    model = TNTSingleMode()  # G=1000, tau_b=1, eta_s=0
    gamma = np.asarray(model.predict(T_GRID, test_mode="creep", sigma_applied=sigma))
    np.testing.assert_allclose(gamma, _ucm_creep(T_GRID, sigma, 1000.0, 1.0), rtol=1e-5)


@pytest.mark.parametrize("sigma", [100.0, 1000.0])
def test_cates_zero_solvent_creep_is_exact(sigma):
    model = TNTCates()
    gamma = np.asarray(model.predict(T_GRID, test_mode="creep", sigma_applied=sigma))
    expected = _ucm_creep(T_GRID, sigma, model.G_0, model.tau_d)
    np.testing.assert_allclose(gamma, expected, rtol=1e-5)


def test_single_mode_positive_solvent_matches_jeffreys():
    model = TNTSingleMode()
    model.parameters.set_value("eta_s", 50.0)
    t = np.linspace(0.0, 5.0, 26)
    gamma = np.asarray(model.predict(t, test_mode="creep", sigma_applied=300.0))
    expected = _jeffreys_creep(t, 300.0, 1000.0, 1.0, 50.0)
    assert gamma[0] == 0.0
    np.testing.assert_allclose(gamma[1:], expected[1:], rtol=1e-4)


def test_single_mode_small_solvent_transient_matches_jeffreys():
    """eta_s = 1e-3: retardation time 1e-6 s resolved, no jump at t = 0."""
    G, tau, eta_s, sigma = 1000.0, 1.0, 1e-3, 500.0
    model = TNTSingleMode()
    model.parameters.set_value("eta_s", eta_s)
    t = np.array([0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4])
    gamma, gamma_dot = model.simulate_creep(t, sigma_applied=sigma, return_rate=True)
    eta_p = G * tau
    eta_0 = eta_p + eta_s
    lam_r = tau * eta_s / eta_0
    rate = sigma / eta_0 + sigma * (eta_p / eta_0) ** 2 / (G * lam_r) * np.exp(
        -t / lam_r
    )
    assert gamma_dot[0] == pytest.approx(sigma / eta_s, rel=1e-9)
    assert gamma[3] == pytest.approx(0.316060, abs=1e-5)
    np.testing.assert_allclose(
        gamma, _jeffreys_creep(t, sigma, G, tau, eta_s), rtol=1e-4, atol=1e-12
    )
    # gamma_dot = (sigma - G*S_xy)/eta_s amplifies the solver's relative error
    # (rtol 1e-6) in S_xy by G/eta_s, i.e. an absolute floor ~ rtol*sigma/eta_s
    np.testing.assert_allclose(gamma_dot, rate, rtol=1e-4, atol=2e-6 * sigma / eta_s)


def test_single_mode_simulate_creep_rate_matches_oracle():
    model = TNTSingleMode()
    gamma, gamma_dot = model.simulate_creep(
        T_GRID, sigma_applied=500.0, return_rate=True
    )
    np.testing.assert_allclose(gamma, _ucm_creep(T_GRID, 500.0, 1000.0, 1.0), rtol=1e-5)
    np.testing.assert_allclose(gamma_dot, 500.0 / 1000.0, rtol=1e-5)


@pytest.mark.parametrize(
    ("breakage", "stress"), [("bell", "linear"), ("constant", "fene")]
)
def test_nonlinear_zero_solvent_matches_small_solvent_limit(breakage, stress):
    """eta_s=0 (elastic jump) and eta_s -> 0+ (no jump) agree after the transient."""
    t = np.linspace(0.5, 5.0, 10)
    out = []
    for eta_s in (0.0, 1e-3):
        model = TNTSingleMode(breakage=breakage, stress_type=stress)
        model.parameters.set_value("eta_s", eta_s)
        out.append(np.asarray(model.predict(t, test_mode="creep", sigma_applied=500.0)))
    assert np.all(np.isfinite(out[0]))
    np.testing.assert_allclose(out[0], out[1], rtol=1e-4)


def _steady_rate(model, sigma):
    t = np.linspace(0.0, 300.0, 3001)
    gamma = np.asarray(model.predict(t, test_mode="creep", sigma_applied=sigma))
    return (gamma[-1] - gamma[-101]) / (t[-1] - t[-101])


def _low_rate_viscosity(model):
    gd = 1e-4
    return (
        float(np.asarray(model.predict(np.array([gd]), test_mode="flow_curve"))[0]) / gd
    )


@pytest.mark.parametrize("cls", [TNTMultiSpecies, TNTStickyRouse])
@pytest.mark.parametrize("sigma", [10.0, 1e4, 1e5])
def test_multimode_steady_creep_rate_is_sigma_over_eta0(cls, sigma):
    model = cls()
    eta_0 = _low_rate_viscosity(model)
    assert _steady_rate(model, sigma) == pytest.approx(sigma / eta_0, rel=1e-4)


def test_multi_species_elastic_jump():
    model = TNTMultiSpecies()
    t = np.array([1e-9, 1.0])
    gamma = np.asarray(model.predict(t, test_mode="creep", sigma_applied=100.0))
    assert gamma[0] == pytest.approx(100.0 / 1000.0, rel=1e-6)  # sigma / sum(G)


def test_loop_bridge_steady_creep_matches_flow_curve():
    """Steady creep rate under sigma equals the rate whose flow stress is sigma."""
    model = TNTLoopBridge()
    gd = 0.3
    sigma = float(np.asarray(model.predict(np.array([gd]), test_mode="flow_curve"))[0])
    assert _steady_rate(model, sigma) == pytest.approx(gd, rel=1e-3)


@pytest.mark.parametrize("f_b", [0.1, 0.5, 0.9])
def test_loop_bridge_single_equilibrium(f_b):
    """f_B_eq is the rest state of the kinetics; flow, SAOS and eta_0 agree."""
    model = TNTLoopBridge()
    model.parameters.set_value("f_B_eq", f_b)
    eta_flow = _low_rate_viscosity(model)
    omega = 1e-3
    g_star = complex(
        np.asarray(model.predict(np.array([omega]), test_mode="oscillation"))[0]
    )
    assert eta_flow == pytest.approx(model.eta_0, rel=1e-3)
    assert g_star.imag / omega == pytest.approx(model.eta_0, rel=1e-3)
    assert model.eta_0 == pytest.approx(f_b * model.G * model.tau_b, rel=1e-12)


def test_loop_bridge_slow_startup_is_linear_maxwell():
    model = TNTLoopBridge()
    model.parameters.set_value("f_B_eq", 0.2)
    gd = 1e-3
    t = np.array([1.0, 5.0, 60.0])
    stress = np.asarray(model.predict(t, test_mode="startup", gamma_dot=gd))
    G_eff = 0.2 * model.G
    expected = G_eff * model.tau_b * gd * (1 - np.exp(-t / model.tau_b))
    np.testing.assert_allclose(stress, expected, rtol=1e-3)
