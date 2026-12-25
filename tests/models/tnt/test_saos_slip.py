"""Linear response of TNTSingleMode with Gordon-Schowalter slip.

In simple shear the slip scales the linear modulus to G*(1 - xi), so SAOS and
G(t) must agree with the low-rate limits of the nonlinear protocols.
"""

import numpy as np
import pytest

from rheojax.models.tnt import TNTSingleMode

G, TAU, ETA_S = 1000.0, 2.0, 5.0


def _model(xi, **kwargs):
    m = TNTSingleMode(xi=xi, **kwargs)
    m.parameters.set_value("G", G)
    m.parameters.set_value("tau_b", TAU)
    m.parameters.set_value("eta_s", ETA_S)
    return m


@pytest.mark.unit
@pytest.mark.parametrize("breakage", ["constant", "bell"])
@pytest.mark.parametrize("xi", [0.0, 0.3])
def test_saos_viscosity_matches_flow_curve(xi, breakage):
    m = _model(xi, breakage=breakage)
    rate = np.array([1e-3])
    _, g2 = m.predict_saos(rate)
    np.testing.assert_allclose(g2, m.predict_flow_curve(rate), rtol=1e-3)


@pytest.mark.unit
def test_saos_paths_and_relaxation_modulus_scale_with_slip():
    xi = 0.3
    m = _model(xi)
    w = np.logspace(-2, 2, 20)
    g1, g2 = m.predict_saos(w)
    wt = w * TAU
    np.testing.assert_allclose(g1, G * (1 - xi) * wt**2 / (1 + wt**2), rtol=1e-12)
    # The solvent term must not be scaled.
    expected = G * (1 - xi) * wt / (1 + wt**2) + ETA_S * w
    np.testing.assert_allclose(g2, expected, rtol=1e-12)

    g_star = np.asarray(m.predict(w, test_mode="oscillation"))
    np.testing.assert_allclose(g_star, g1 + 1j * g2, rtol=1e-12)

    t, g_t = m.get_relaxation_spectrum(np.array([0.1, 1.0]))
    np.testing.assert_allclose(g_t, G * (1 - xi) * np.exp(-t / TAU), rtol=1e-12)


@pytest.mark.unit
def test_saos_fit_recovers_network_modulus():
    xi = 0.3
    w = np.logspace(-2, 2, 30)
    wt = w * TAU
    g_star = G * (1 - xi) * 1j * wt / (1 + 1j * wt) + 1j * ETA_S * w
    m = TNTSingleMode(xi=xi)
    m.fit(w, g_star, test_mode="oscillation")
    assert m.G == pytest.approx(G, rel=1e-3)
    assert m.tau_b == pytest.approx(TAU, rel=1e-3)
