"""VLBVariant creep against the exact Maxwell / Jeffreys creep strain.

A Jeffreys fluid (Maxwell network G0, k_d plus solvent eta_s) has no elastic
jump: gamma(0+) = 0 for eta_s > 0, gamma(0+) = sigma/G0 only for eta_s = 0.
"""

import numpy as np
import pytest

from rheojax.models.vlb import VLBVariant

G0, K_D, SIGMA = 1000.0, 1.0, 100.0
T = np.linspace(0.01, 5.0, 20)


def _jeffreys(t, eta_s):
    eta_p = G0 / K_D
    eta_0 = eta_p + eta_s
    if eta_s == 0.0:
        return SIGMA / G0 * (1.0 + K_D * t)
    lam_r = eta_s / (K_D * eta_0)
    return SIGMA * (t / eta_0 + (eta_p / eta_0) ** 2 / G0 * (1 - np.exp(-t / lam_r)))


def _model(eta_s):
    m = VLBVariant()
    m.parameters.set_value("G0", G0)
    m.parameters.set_value("k_d_0", K_D)
    m.parameters.set_value("eta_s", eta_s)
    return m


def test_zero_solvent_is_exact_maxwell():
    y = np.asarray(_model(0.0).simulate_creep(T, sigma_applied=SIGMA))
    np.testing.assert_allclose(y, _jeffreys(T, 0.0), rtol=1e-10)


@pytest.mark.parametrize("eta_s", [1e-10, 1e-6, 1e-3, 1.0, 100.0, 1000.0])
def test_positive_solvent_matches_jeffreys(eta_s):
    y = np.asarray(_model(eta_s).simulate_creep(T, sigma_applied=SIGMA))
    np.testing.assert_allclose(y, _jeffreys(T, eta_s), rtol=1e-4)


def test_positive_solvent_has_no_elastic_jump():
    y = np.asarray(_model(100.0).simulate_creep(np.array([0.0, 0.01]), SIGMA))
    assert y[0] == 0.0
    assert y[1] == pytest.approx(_jeffreys(np.array([0.01]), 100.0)[0], rel=1e-4)
