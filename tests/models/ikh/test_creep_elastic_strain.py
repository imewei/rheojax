"""MIKH / ML-IKH creep: elastic strain follows the branch stress sigma_M(t)/G.

Above the initial yield, eta_inf carries part of the stress while the material
flows; as flow arrests sigma_M rises back to sigma_applied. Freezing the
elastic strain at sigma_M(0)/G made the arrested strain depend on eta_inf.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rheojax.models import MIKH, MLIKH

pytestmark = pytest.mark.unit

T = np.linspace(0.0, 60.0, 121)[1:]


def _params(m, **over):
    names = list(m.parameters.keys())
    p = np.array([m.parameters.get_value(n) for n in names], float)
    for k, v in over.items():
        p[names.index(k)] = v
    return jnp.asarray(p)


def _creep(m, p, sigma=100.0, t=T):
    return np.asarray(m.model_function(t, p, test_mode="creep", sigma_applied=sigma))


@pytest.mark.parametrize(
    "factory",
    [MIKH, MLIKH, lambda: MLIKH(yield_mode="weighted_sum")],
    ids=["MIKH", "MLIKH", "MLIKH_ws"],
)
def test_arrested_strain_independent_of_eta_inf(factory):
    """Without structure breakdown the arrest is path-independent: exact."""
    m = factory()
    no_break = {k: 0.0 for k in m.parameters.keys() if k.startswith("Gamma")}
    # ref at 1e-3: MLIKH per_mode creep integrates the solvent constraint
    # explicitly and fails (NaN) at eta_inf ~ 1e-6 (stiff, time scale
    # eta_inf / sum(G)); reported separately.
    ref = _creep(m, _params(m, eta_inf=1e-3, **no_break))[-1]
    for ei in (0.01, 0.1):
        g = _creep(m, _params(m, eta_inf=ei, **no_break))[-1]
        assert g == pytest.approx(ref, rel=1e-5)


@pytest.mark.parametrize(
    "factory",
    [MIKH, MLIKH, lambda: MLIKH(yield_mode="weighted_sum")],
    ids=["MIKH", "MLIKH", "MLIKH_ws"],
)
def test_default_arrested_strain_eta_inf_only_via_thixotropic_path(factory):
    """Defaults (structure breakdown on): only the small aging-path effect."""
    m = factory()
    ref = _creep(m, _params(m, eta_inf=1e-6))[-1]
    g = _creep(m, _params(m, eta_inf=0.1))[-1]
    assert g == pytest.approx(ref, rel=1e-3)


def test_mikh_arrested_strain_matches_hand_solution():
    """gamma(10) = 100/G + gp + 100*10/eta, gp from the fast-arrest balance
    500(1 - e^-gp) = 90 - 50 e^(-0.5 gp) (structure lambda = e^(-Gamma gp))."""
    from scipy.optimize import brentq

    gp = brentq(lambda x: 500 * (1 - np.exp(-x)) - 90 + 50 * np.exp(-0.5 * x), 0, 1)
    m = MIKH()
    expected = 0.1 + gp + 100.0 * 10.0 / m.parameters.get_value("eta")
    for ei in (1e-6, 0.1):
        g10 = _creep(m, _params(m, eta_inf=ei), 100.0, np.array([5.0, 10.0]))[-1]
        assert g10 == pytest.approx(expected, rel=2e-3)


def test_initial_jump_uses_branch_stress():
    """t = 0 sample: gamma(0) = sigma_M(0)/G < sigma/G when eta_inf flows."""
    m = MIKH()
    t = np.array([0.0, 1.0])
    g = _creep(m, _params(m, eta_inf=0.1), 100.0, t)
    G = m.parameters.get_value("G")
    assert g[0] < 100.0 / G
    assert g[0] > 0.0


def test_creep_gradient_traced_finite():
    m = MIKH()
    t = jnp.linspace(0.1, 20.0, 40)

    def loss(p):
        return jnp.sum(m.model_function(t, p, test_mode="creep", sigma_applied=100.0))

    grad = np.asarray(jax.grad(loss)(_params(m, eta_inf=0.1)))
    assert np.all(np.isfinite(grad))
