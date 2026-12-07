"""TNTSingleMode creep with Gordon-Schowalter slip (xi != 0).

Oracle: in the linear regime the slip model is a Maxwell element of modulus
G*(1-xi) and relaxation time tau_b, J(t) = (1 + t/tau_b) / (G*(1-xi)).
"""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.tnt import TNTSingleMode
from rheojax.models.tnt._kernels import affine_step_conformation, gs_step_conformation

jax, jnp = safe_import_jax()

G, TAU = 1000.0, 1.0
T = np.array([1e-3, 0.01, 0.1, 1.0, 10.0])


def _creep(xi, eta_s, sigma):
    m = TNTSingleMode(xi=xi)
    return np.asarray(
        m.model_function(
            T, jnp.array([G, TAU, eta_s]), test_mode="creep", sigma_applied=sigma
        )
    )


@pytest.mark.parametrize("eta_s", [0.0, 9e-5, 1.1e-4])
def test_linear_slip_creep_matches_maxwell(eta_s):
    xi = 0.3
    J = (1 + T / TAU) / (G * (1 - xi))
    np.testing.assert_allclose(_creep(xi, eta_s, 1.0), J, rtol=2e-3)


def test_jump_continuous_across_solvent_threshold():
    """Threshold 1e-7*G*tau = 1e-4 Pa.s; the jump must not switch branches."""
    below, above = _creep(0.3, 9e-5, 100.0), _creep(0.3, 1.1e-4, 100.0)
    np.testing.assert_allclose(below, above, rtol=1e-4)


def test_gs_step_conformation_xi_zero_limit():
    for g in [0.0, 0.3, 2.0]:
        np.testing.assert_allclose(
            np.asarray(gs_step_conformation(jnp.asarray(g), 0.0)),
            np.asarray(affine_step_conformation(jnp.asarray(g))),
            atol=1e-14,
        )
        np.testing.assert_allclose(
            np.asarray(gs_step_conformation(jnp.asarray(g), 1e-13)),
            np.asarray(affine_step_conformation(jnp.asarray(g))),
            atol=1e-10,
        )


def test_gs_step_conformation_solves_convected_ode():
    """Integrate dS/dgamma (convective GS terms only) from S=I numerically."""
    from scipy.integrate import solve_ivp

    xi, g = 0.3, 1.7

    def rhs(_, s):
        sxx, syy, szz, sxy = s
        return [(2 - xi) * sxy, -xi * sxy, 0.0, syy - 0.5 * xi * (sxx + syy)]

    ref = solve_ivp(rhs, (0, g), [1, 1, 1, 0], rtol=1e-12, atol=1e-14).y[:, -1]
    np.testing.assert_allclose(
        np.asarray(gs_step_conformation(jnp.asarray(g), xi)), ref, rtol=1e-9
    )


def test_xi_small_limit_matches_xi_zero():
    np.testing.assert_allclose(
        _creep(1e-9, 1e-3, 100.0), _creep(0.0, 1e-3, 100.0), rtol=1e-6
    )


@pytest.mark.parametrize("xi", [0.0, 0.3])
@pytest.mark.parametrize("eta_s", [0.0, 9e-5, 1.1e-4, 1e-2])
def test_creep_odd_in_stress(xi, eta_s):
    """Reversing the applied stress reverses the strain (shear symmetry)."""
    pos, neg = _creep(xi, eta_s, 100.0), _creep(xi, eta_s, -100.0)
    np.testing.assert_allclose(neg, -pos, rtol=1e-12, atol=1e-15)
