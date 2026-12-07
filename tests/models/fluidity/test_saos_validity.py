"""Small-amplitude limits of the fluidity models' own dynamics vs their SAOS kernels.

Pins what the time-domain equations give at strain amplitude far below yield,
so the documented scope of each SAOS ("oscillation") kernel stays honest:

- FluidityLocal: f relaxes to f_eq at rest, so the Maxwell kernel with
  tau = 1/(G f_eq) is the exact linear response (control).
- FluiditySaramitoLocal: below yield the plasticity factor alpha -> 0, so the
  stress equation is elastic: G' = G, G'' = 0. The Maxwell kernel at f_age is
  the alpha = 1 response and is not produced by these dynamics.
- FluidityNonlocal: f relaxes to f_loc(sigma ~ 0) = 0 on the time scale theta.
  While the test lasts much less than theta, the field is still f_eq and the
  Maxwell kernel holds; at long times the response becomes elastic.
"""

import warnings

import numpy as np
import pytest

from rheojax.models.fluidity import FluidityLocal, FluidityNonlocal
from rheojax.models.fluidity.saramito import FluiditySaramitoLocal


def _first_harmonic(model, gamma_0, omega, n_cycles, npc, cycle):
    period = 2 * np.pi / omega
    t = np.linspace(0, n_cycles * period, n_cycles * npc, endpoint=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = np.asarray(model.predict(t, test_mode="laos", gamma_0=gamma_0, omega=omega))
    sl = slice(cycle * npc, (cycle + 1) * npc)
    tc, sc = t[sl], s[sl]
    g1 = 2 * np.mean(sc * np.sin(omega * tc)) / gamma_0
    g2 = 2 * np.mean(sc * np.cos(omega * tc)) / gamma_0
    return g1, g2


def _saos(model, omega):
    return complex(
        np.asarray(model.predict(np.array([omega]), test_mode="oscillation"))[0]
    )


def test_local_saos_kernel_matches_own_dynamics():
    model = FluidityLocal()
    g1, g2 = _first_harmonic(model, 1e-6, 1.0, 8, 128, cycle=7)
    k = _saos(model, 1.0)
    assert g1 == pytest.approx(k.real, rel=2e-2)
    assert g2 == pytest.approx(k.imag, rel=2e-2)


def test_saramito_local_below_yield_is_elastic():
    model = FluiditySaramitoLocal()
    G = model.parameters.get_value("G")
    g1, g2 = _first_harmonic(model, 1e-4, 0.01, 6, 256, cycle=5)
    assert g1 == pytest.approx(G, rel=1e-3)
    assert abs(g2) < 1e-3 * G


def test_nonlocal_saos_kernel_is_short_time_response():
    model = FluidityNonlocal(N_y=8)
    theta = model.parameters.get_value("theta")
    G = model.parameters.get_value("G")
    # Test duration 2*pi/omega << theta: field still at f_eq
    omega = 100.0
    assert 2 * np.pi / omega < 1e-2 * theta
    g1, g2 = _first_harmonic(model, 1e-6, omega, 1, 256, cycle=0)
    k = _saos(model, omega)
    assert g1 == pytest.approx(k.real, rel=1e-2)
    assert g2 == pytest.approx(k.imag, rel=1e-2)
    # Duration >> theta: elastic limit, not the kernel
    omega = 0.1
    g1, g2 = _first_harmonic(model, 1e-6, omega, 8, 128, cycle=7)
    assert g1 == pytest.approx(G, rel=1e-2)
    assert abs(g2) < 1e-3 * G
    assert abs(_saos(model, omega).imag) > 1e2 * abs(g2)


def test_nonlocal_oscillation_identifiability_matches_kernel():
    rep = FluidityNonlocal.identifiability_check("oscillation", verbose=False)
    assert set(rep["identifiable"]) == {"G", "f_eq"}
    model = FluidityNonlocal(N_y=8)
    base = _saos(model, 1.0)
    model.parameters.set_value("theta", 10.0 * model.parameters.get_value("theta"))
    assert _saos(model, 1.0) == base
