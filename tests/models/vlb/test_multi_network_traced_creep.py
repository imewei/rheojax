"""VLBMultiNetwork: traced permanent-network paths and resolved-solvent creep.

Oracles: SLS compliance (vlb_creep_compliance_dual), exact Jeffreys creep,
and an independent scipy Radau solve of the linear network ODE.
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.vlb._kernels import vlb_creep_compliance_dual
from rheojax.models.vlb.multi_network import VLBMultiNetwork

jax, jnp = safe_import_jax()

G, KD, SIGMA = 1000.0, 1.0, 10.0


def _radau_creep(t, G_modes, kd_modes, G_e, eta_s, sigma):
    """sigma = sum G_i mu_i + G_e*gamma + eta_s*gdot, mu_i' = -kd_i mu_i + gdot."""
    G_modes, kd_modes = np.asarray(G_modes), np.asarray(kd_modes)

    def rhs(_, y):
        gd = (sigma - G_modes @ y[1:] - G_e * y[0]) / eta_s
        return np.concatenate([[gd], -kd_modes * y[1:] + gd])

    sol = solve_ivp(
        rhs,
        (0.0, t[-1]),
        np.zeros(1 + len(G_modes)),
        method="Radau",
        t_eval=t,
        rtol=1e-11,
        atol=1e-14,
    )
    return sol.y[0]


@pytest.mark.parametrize("mode", ["creep", "flow_curve"])
@pytest.mark.parametrize("n_modes", [1, 2])
def test_permanent_network_jit_and_grad(mode, n_modes):
    m = VLBMultiNetwork(n_modes=n_modes, include_permanent=True)
    m.parameters.set_value("G_e", 5.0)
    p = jnp.array([m.parameters.get_value(n) for n in m.parameters.keys()])
    x = jnp.linspace(0.1, 5.0, 6)
    kw = {"sigma_applied": SIGMA} if mode == "creep" else {}

    def loss(q):
        return jnp.sum(m.model_function(x, q, test_mode=mode, **kw))

    eager = float(loss(p))
    assert float(jax.jit(loss)(p)) == pytest.approx(eager, rel=1e-10)
    assert np.all(np.isfinite(np.asarray(jax.grad(loss)(p))))


def test_permanent_network_zero_solvent_is_sls():
    m = VLBMultiNetwork(n_modes=1, include_permanent=True)
    t = np.logspace(-2, 2, 15)
    y = np.asarray(
        m.model_function(
            t, jnp.array([G, KD, 0.0, 5.0]), test_mode="creep", sigma_applied=SIGMA
        )
    )
    J = np.array([float(vlb_creep_compliance_dual(ti, G, KD, 5.0)) for ti in t])
    # ODE path (PID rtol=1e-6, atol=1e-8 on strains ~1e-2): ~2e-5 global error
    np.testing.assert_allclose(y, SIGMA * J, rtol=1e-4)


def test_permanent_network_with_solvent_matches_radau():
    m = VLBMultiNetwork(n_modes=1, include_permanent=True)
    t = np.logspace(-4, 1, 15)
    y = np.asarray(
        m.model_function(
            t, jnp.array([G, KD, 1e-2, 5.0]), test_mode="creep", sigma_applied=SIGMA
        )
    )
    np.testing.assert_allclose(
        y, _radau_creep(t, [G], [KD], 5.0, 1e-2, SIGMA), rtol=1e-5
    )


def _jeffreys(t, eta_s):
    eta_p = G / KD
    eta_0 = eta_p + eta_s
    lam = eta_s / (KD * eta_0)
    return SIGMA * (t / eta_0 + (eta_p / eta_0) ** 2 / G * (1 - np.exp(-t / lam)))


@pytest.mark.parametrize("eta_s", [5e-5, 2e-4, 1e-3, 1e-2, 1e-1])
def test_solvent_creep_matches_jeffreys_across_threshold(eta_s):
    """Threshold 1e-7*G/k_d = 1e-4: 5e-5 below (outer), the rest resolved."""
    m = VLBMultiNetwork(n_modes=1)
    lam = eta_s / (KD * (G / KD + eta_s))
    t = np.logspace(np.log10(lam) - 1, np.log10(lam) + 2, 12)
    if eta_s < 1e-4:
        t = t[t > 50 * lam]  # boundary layer collapsed below the threshold
    y = np.asarray(
        m.model_function(
            t, jnp.array([G, KD, eta_s]), test_mode="creep", sigma_applied=SIGMA
        )
    )
    # PID rtol=1e-6, atol=1e-8 on strains ~1e-3: ~7e-5 global error; the old
    # lagged balance was 40% low at t = lam
    np.testing.assert_allclose(y, _jeffreys(t, eta_s), rtol=2e-4)


def test_permanent_creep_nuts_runs():
    m = VLBMultiNetwork(n_modes=1, include_permanent=True)
    m.parameters.set_value("G_e", 5.0)
    t = np.logspace(-2, 1, 12)
    y = SIGMA * (1 / 1005 + t / 1000)
    result = m.fit_bayesian(
        t,
        y,
        test_mode="creep",
        sigma_applied=SIGMA,
        num_warmup=3,
        num_samples=3,
        num_chains=1,
        seed=0,
    )
    assert result is not None
