"""TNT FENE-P oracles: S=I fixed point, small-Wi UCM benchmark, L -> large.

The FENE stress is sigma = G f(tr S)(S - I) with f = (L^2-3)/(L^2 - tr S) and
f(I) = 1, so the linear (UCM / Maxwell) response is recovered near equilibrium.
"""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.models import TNTSingleMode

G, TAU = 1000.0, 1.0
T = np.linspace(0.0, 10.0, 41)


def _model(stress_type, L=None):
    m = TNTSingleMode(breakage="constant", stress_type=stress_type)
    if L is not None:
        m.parameters.set_value("L_max", L)
    return m


def _maxwell(gd):
    return G * TAU * gd * (1.0 - np.exp(-T / TAU))


@pytest.mark.parametrize("L", [2.5, 10.0, 100.0])
def test_small_wi_startup_is_the_ucm_maxwell_response_for_any_extensibility(L):
    gd = 1e-3
    y = np.asarray(_model("fene", L).predict(T, test_mode="startup", gamma_dot=gd))
    np.testing.assert_allclose(y[1:], _maxwell(gd)[1:], rtol=1e-4)


def test_large_extensibility_recovers_the_linear_stress_at_wi_one():
    gd = 1.0
    lin = np.asarray(_model("linear").predict(T, test_mode="startup", gamma_dot=gd))
    fene = np.asarray(
        _model("fene", 100.0).predict(T, test_mode="startup", gamma_dot=gd)
    )
    np.testing.assert_allclose(fene[1:], lin[1:], rtol=1e-3)


def test_finite_extensibility_reduces_stress_at_high_rate_monotonically_in_L():
    gd = 1.0
    end = [
        float(
            np.asarray(_model("fene", L).predict(T, test_mode="startup", gamma_dot=gd))[
                -1
            ]
        )
        for L in (3.5, 10.0, 100.0)
    ]
    assert end[0] < end[1] < end[2] <= G * TAU * gd * (1 + 1e-6)


def test_quiescent_state_is_the_isotropic_fixed_point():
    y = np.asarray(_model("fene", 3.5).predict(T, test_mode="startup", gamma_dot=0.0))
    np.testing.assert_allclose(y, 0.0, atol=1e-8)
