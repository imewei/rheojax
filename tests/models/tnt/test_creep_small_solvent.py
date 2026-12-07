"""Creep with a small positive solvent viscosity.

Below CREEP_ETA_S_REL_MIN*G*tau the solvent boundary layer (width eta_s/G)
is collapsed into the initial strain; above it the exact balance is
integrated. Both are checked against the exact Jeffreys (UCM + solvent)
creep strain, which is independent of the creep ODE.
"""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.tnt import (
    TNTCates,
    TNTLoopBridge,
    TNTMultiSpecies,
    TNTSingleMode,
    TNTStickyRouse,
)
from rheojax.models.tnt._kernels import CREEP_ETA_S_REL_MIN

jax, jnp = safe_import_jax()

G, TAU = 1000.0, 1.0
T_OUT = np.array([1e-4, 1e-2, 0.1, 1.0, 5.0])


def _jeffreys_creep(t, sigma, eta_s):
    eta_p = G * TAU
    eta_0 = eta_p + eta_s
    lam_r = TAU * eta_s / eta_0
    return sigma * (t / eta_0 + (eta_p / eta_0) ** 2 / G * (1 - np.exp(-t / lam_r)))


def _single_mode(eta_s, **kwargs):
    model = TNTSingleMode(**kwargs)
    model.parameters.set_value("G", G)
    model.parameters.set_value("tau_b", TAU)
    model.parameters.set_value("eta_s", eta_s)
    return model


@pytest.mark.parametrize("sigma_over_G", [0.5, 100.0])
@pytest.mark.parametrize("eta_s", [1e-10, 1e-9, 1e-6, 1e-2])
def test_single_mode_small_solvent_matches_jeffreys(eta_s, sigma_over_G):
    sigma = sigma_over_G * G
    gamma = np.asarray(
        _single_mode(eta_s).predict(T_OUT, test_mode="creep", sigma_applied=sigma)
    )
    # The integrator runs at PID rtol=1e-6, so the global error inside the solvent
    # boundary layer (t=1e-4 = 10*lam_r at eta_s=1e-2) reaches ~1.1e-6. It does not
    # change for Newton thresholds 1e-2..1e-6, so this is truncation error, not root-finding.
    np.testing.assert_allclose(gamma, _jeffreys_creep(T_OUT, sigma, eta_s), rtol=2e-6)


@pytest.mark.parametrize("eta_s", [1e-9, 1e-6, 1e-2])
def test_fene_small_solvent_high_stress_is_finite(eta_s):
    model = _single_mode(eta_s, stress_type="fene")
    gamma = np.asarray(model.predict(T_OUT, test_mode="creep", sigma_applied=100.0 * G))
    reference = np.asarray(
        _single_mode(0.0, stress_type="fene").predict(
            T_OUT, test_mode="creep", sigma_applied=100.0 * G
        )
    )
    assert np.all(np.isfinite(gamma))
    if eta_s < 1e-3:
        # below the threshold: zero-solvent limit to O(eta_s/(G tau))
        np.testing.assert_allclose(gamma, reference, rtol=1e-4)


def test_threshold_is_continuous():
    """Just below / above the threshold: collapsed vs integrated layer agree."""
    eta_c = CREEP_ETA_S_REL_MIN * G * TAU
    t = np.linspace(0.01, 5.0, 8)
    below, above = (
        np.asarray(
            _single_mode(eta_c * f).predict(t, test_mode="creep", sigma_applied=500.0)
        )
        for f in (0.99, 1.01)
    )
    np.testing.assert_allclose(below, above, rtol=1e-8)
    np.testing.assert_allclose(
        above, _jeffreys_creep(t, 500.0, eta_c * 1.01), rtol=1e-8
    )


def test_eta_s_gradient_at_zero_matches_jeffreys():
    """d gamma/d eta_s at eta_s = 0 equals the Jeffreys derivative."""
    sigma, t = 500.0, jnp.array([1.0, 5.0])
    model = _single_mode(0.0)

    def strain(eta_s):
        params = jnp.array([G, TAU, eta_s])
        return model.model_function(t, params, test_mode="creep", sigma_applied=sigma)

    grad = np.asarray(jax.jacrev(strain)(0.0))
    # d/d eta_s of sigma*(t/eta_0 + (eta_p/eta_0)^2/G) at eta_s = 0
    expected = -sigma * (np.asarray(t) / (G * TAU) ** 2 + 2.0 / (G * G * TAU))
    np.testing.assert_allclose(grad, expected, rtol=1e-6)


@pytest.mark.parametrize(
    "cls", [TNTCates, TNTMultiSpecies, TNTStickyRouse, TNTLoopBridge]
)
@pytest.mark.parametrize("eta_s", [1e-10, 1e-6])
def test_other_models_small_solvent_finite(cls, eta_s):
    t = np.linspace(0.01, 5.0, 10)
    model = cls()
    zero = np.asarray(model.predict(t, test_mode="creep", sigma_applied=100.0))
    model.parameters.set_value("eta_s", eta_s)
    small = np.asarray(model.predict(t, test_mode="creep", sigma_applied=100.0))
    assert np.all(np.isfinite(small))
    np.testing.assert_allclose(small, zero, rtol=1e-4)


def test_fit_from_default_start_is_finite():
    """scipy moves the default eta_s = 0 to 1e-10; the fit must stay finite."""
    t = np.linspace(0.01, 5.0, 40)
    data = _jeffreys_creep(t, 500.0, 50.0)
    model = TNTSingleMode()
    model.fit(t, data, test_mode="creep", sigma_applied=500.0)
    pred = np.asarray(model.predict(t, test_mode="creep", sigma_applied=500.0))
    assert model.fitted_
    assert np.all(np.isfinite(pred))


def test_non_finite_fit_is_not_marked_fitted():
    model = TNTSingleMode()
    model.model_function = lambda X, params, test_mode=None, **kw: jnp.full(
        jnp.shape(X), jnp.nan
    )
    t = np.linspace(0.01, 5.0, 20)
    with pytest.raises(RuntimeError, match="not finite"):
        model.fit(t, 1.0 + t, test_mode="creep", sigma_applied=500.0)
    assert not model.fitted_
