"""Executable oracles for SGR linear viscoelasticity (SAOS, G(t), creep).

Reference spectrum (Sollich 1998): with l = ln(tau/tau0) = E/x and a = x - 1,
P_eq(l) dl = a exp(-a l) dl, tau = tau0 exp(l).
"""

import numpy as np
import pytest
from scipy.integrate import quad

from rheojax.models.sgr.sgr_conventional import SGRConventional
from rheojax.models.sgr.sgr_generic import SGRGeneric

MODELS = [SGRConventional, SGRGeneric]


def _model(cls, x, G0=1000.0, tau0=1e-3):
    m = cls()
    m.parameters.set_value("x", x)
    m.parameters.set_value("G0", G0)
    m.parameters.set_value("tau0", tau0)
    return m


def _saos_exact(x, z):
    a = x - 1.0
    L = max(-np.log(z), 0.0)
    pts = [0.0, L, L + 30.0, L + 80.0]

    def part(p):
        def f(l):
            y = z * np.exp(l)
            return a * np.exp(-a * l) * (y * y if p == 0 else y) / (1 + y * y)

        return sum(
            quad(f, pts[i], pts[i + 1], limit=1000, epsabs=0, epsrel=1e-13)[0]
            for i in range(3)
        )

    return part(0) + np.exp(-a * (L + 80.0)), part(1)


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("x", [1.3, 1.5, 1.8, 2.5])
def test_oscillation_matches_equilibrium_spectrum(cls, x):
    G0, tau0 = 1000.0, 1e-3
    m = _model(cls, x, G0, tau0)
    w = np.array([1e-2, 1e-1, 1.0, 10.0])
    pred = np.asarray(m.predict(w, test_mode="oscillation"))
    ex = np.array([_saos_exact(x, wi * tau0) for wi in w])
    np.testing.assert_allclose(pred.real, G0 * ex[:, 0], rtol=1e-8)
    np.testing.assert_allclose(pred.imag, G0 * ex[:, 1], rtol=1e-8)


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("x", [1.2, 1.5, 1.8])
def test_relaxation_matches_spectrum_quadrature(cls, x):
    G0, tau0 = 1000.0, 1e-3
    a = x - 1.0
    m = _model(cls, x, G0, tau0)
    t = np.array([1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0])
    pred = np.asarray(m.predict(t, test_mode="relaxation"))
    ex = np.array(
        [
            quad(
                lambda l, s=ti / tau0: a * np.exp(-a * l) * np.exp(-s * np.exp(-l)),
                0,
                400,
                points=[max(np.log(ti / tau0), 1.0)],
                limit=1000,
                epsabs=0,
                epsrel=1e-12,
            )[0]
            for ti in t
        ]
    )
    np.testing.assert_allclose(pred, G0 * ex, rtol=1e-8)


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("x", [1.2, 1.5, 1.8, 2.5])
def test_creep_satisfies_convolution_identity(cls, x):
    """int_0^T G(T-s) J(s) ds = T, with G, J from the model's own predict()."""
    m = _model(cls, x)
    for T in (1e-3, 1.0, 100.0):
        u = np.concatenate([[0.0], np.logspace(-12, np.log10(T), 20000)])
        G = np.asarray(m.predict(u + 1e-15, test_mode="relaxation"))
        # predict() requires increasing times: evaluate at reversed T - u
        tj = np.maximum(T - u, 1e-15)[::-1]
        J = np.asarray(m.predict(tj, test_mode="creep"))[::-1]
        np.testing.assert_allclose(np.trapezoid(G * J, u) / T, 1.0, atol=1.5e-2)


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("x", [1.999999, 2.0 - 1e-9, 2.0, 2.000001])
def test_time_domain_predictions_finite_near_x2(cls, x):
    """a = x - 1 = 1 is a removable singularity of the startup/creep closed forms."""
    m = _model(cls, x)
    t = np.logspace(-2, 2, 9)
    creep = np.asarray(m.predict(t, test_mode="creep"))
    startup = np.asarray(m.predict(t, test_mode="startup", gamma_dot=1.0))
    ref = _model(cls, 2.0)
    creep_ref = np.asarray(ref.predict(t, test_mode="creep"))
    startup_ref = np.asarray(ref.predict(t, test_mode="startup", gamma_dot=1.0))
    assert np.all(np.isfinite(creep)) and np.all(np.isfinite(startup))
    np.testing.assert_allclose(creep, creep_ref, rtol=1e-4)
    np.testing.assert_allclose(startup, startup_ref, rtol=1e-4)
