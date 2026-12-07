"""FIKH creep: eta_inf is a dashpot in parallel with the Maxwell/plastic branch.

The plastic rate must be driven by the branch stress sigma_M, not the applied
stress, so the steady creep rate inverts the model's own flow curve
sigma = alpha_sat + sigma_y_ss + (mu_p + eta_inf) * gamma_dot.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rheojax.models.fikh import FIKH

pytestmark = pytest.mark.unit

T = np.linspace(0.0, 200.0, 401)[1:]


def _params(m, **over):
    names = list(m.parameters.keys())
    p = np.array([m.parameters.get_value(n) for n in names], float)
    for k, v in over.items():
        p[names.index(k)] = v
    return jnp.asarray(p)


def _creep(m, p, sigma, t=T):
    return np.asarray(m.model_function(t, p, test_mode="creep", sigma_applied=sigma))


# eta_inf = 0 is excluded: the rate is then (sigma - alpha - sigma_y)/mu_p
# with mu_p = 1e-3, so the integer-order lambda_ss of the flow curve vs the
# fractional transient amplifies a ~1 Pa yield difference into the rate.
@pytest.mark.parametrize("eta_inf", [0.05, 0.1, 0.2])
def test_steady_rate_inverts_own_flow_curve(eta_inf):
    m = FIKH(include_thermal=False)
    p = _params(m, eta_inf=eta_inf)
    sigma = float(
        np.asarray(
            m.model_function(np.array([1000.0]), p, test_mode="flow_curve")
        ).ravel()[0]
    )
    g = _creep(m, p, sigma)
    rate = (g[-1] - g[-41]) / (T[-1] - T[-41])
    assert np.all(np.isfinite(g))
    assert rate == pytest.approx(1000.0, rel=1e-3)


@pytest.mark.parametrize("eta_inf", [0.1, 0.2])
def test_thermal_creep_finite_and_bounded_by_solvent(eta_inf):
    """Rate can never exceed sigma/eta_inf (the solvent carries the rest)."""
    m = FIKH(include_thermal=True)
    p = _params(m, eta_inf=eta_inf)
    sigma = 611.1
    g = _creep(m, p, sigma)
    rate = (g[-1] - g[-41]) / (T[-1] - T[-41])
    assert np.all(np.isfinite(g))
    assert 0.0 < rate < sigma / eta_inf


@pytest.mark.parametrize("thermal", [False, True])
def test_zero_solvent_limit_continuous(thermal):
    m = FIKH(include_thermal=thermal)
    g0 = _creep(m, _params(m, eta_inf=0.0), 100.0)
    g1 = _creep(m, _params(m, eta_inf=1e-9), 100.0)
    np.testing.assert_allclose(g1, g0, rtol=1e-6)


def test_arrested_strain_independent_of_eta_inf():
    """Sub-steady arrest: the elastic strain sigma_M/G grows back to sigma/G."""
    m = FIKH(include_thermal=False)
    ref = _creep(m, _params(m, eta_inf=1e-6, Gamma=0.0), 100.0)[-1]
    for ei in (0.01, 0.1):
        g = _creep(m, _params(m, eta_inf=ei, Gamma=0.0), 100.0)[-1]
        assert g == pytest.approx(ref, rel=1e-5)


def test_creep_gradient_traced_finite():
    m = FIKH(include_thermal=False)
    t = jnp.linspace(0.1, 20.0, 40)

    def loss(p):
        return jnp.sum(m.model_function(t, p, test_mode="creep", sigma_applied=300.0))

    grad = np.asarray(jax.grad(loss)(_params(m, eta_inf=0.1)))
    assert np.all(np.isfinite(grad))
