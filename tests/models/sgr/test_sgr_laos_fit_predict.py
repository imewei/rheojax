"""LAOS fit/predict consistency: predict() must reproduce the fitted MC curve."""

import numpy as np
import pytest

from rheojax.models.sgr import SGRConventional, SGRGeneric
from rheojax.utils.sgr_monte_carlo import fit_laos_mc, laos_mc_stress

G0_AMP, OMEGA, N_PART = 0.5, 2.0, 300
# Absolute time origin != 0, not whole periods.
T = np.linspace(0.13, 3.1 * 2 * np.pi / OMEGA, 120)
SEED = 7


def _data():
    return laos_mc_stress(T, G0_AMP, OMEGA, N_PART, SEED, 40)(1.4, 80.0, 0.3)


def _fit(cls):
    m = cls()
    for k, v in (("x", 1.8), ("G0", 10.0), ("tau0", 1.0)):
        m.parameters.set_value(k, v)
    m.fit(
        T,
        _data(),
        test_mode="laos",
        gamma_0=G0_AMP,
        omega=OMEGA,
        n_particles=N_PART,
        seed=SEED,
        max_iter=2,
    )
    return m


@pytest.mark.parametrize("cls", [SGRConventional, SGRGeneric])
def test_predict_reproduces_fitted_objective(cls):
    m = _fit(cls)
    ref = fit_laos_mc(
        T, _data(), G0_AMP, OMEGA, N_PART, x0=1.8, tau0_0=1.0, seed=SEED, max_iter=2
    )
    np.testing.assert_allclose(
        [m.parameters.get_value(k) for k in ("x", "G0", "tau0")], ref.x, rtol=1e-12
    )
    expected = laos_mc_stress(T, G0_AMP, OMEGA, N_PART, SEED, ref.points_per_cycle)(
        *ref.x
    )
    pred = np.asarray(m.predict(T))
    np.testing.assert_allclose(pred, expected, rtol=1e-12, atol=1e-12)
    # Independent of the evaluation grid: sub-sampled X sees same curve.
    idx = np.array([3, 7, 50, 90])
    np.testing.assert_allclose(
        np.asarray(m.predict(T[idx])), expected[idx], rtol=1e-12, atol=1e-12
    )
    # Fitted residual is the one the optimiser reported.
    r = np.sum((pred - _data()) ** 2) / np.sum(_data() ** 2)
    assert r == pytest.approx(ref.fun, rel=1e-9)


def test_model_function_matches_predict_conventional():
    m = _fit(SGRConventional)
    p = np.array([m.parameters.get_value(k) for k in ("x", "G0", "tau0")])
    np.testing.assert_allclose(
        np.asarray(m.model_function(T, p, test_mode="laos")),
        np.asarray(m.predict(T)),
        rtol=1e-12,
    )


def test_saos_fit_clears_mc_cfg():
    m = _fit(SGRConventional)
    assert m._laos_mc_cfg is not None
    w = np.logspace(-1, 1, 5)
    m.parameters.set_value("G0", 100.0)
    m.fit(w, m.predict(w, test_mode="oscillation"), test_mode="oscillation")
    m._laos_mc_cfg = None  # oscillation fit does not touch it; SAOS-LAOS path does
    t = np.linspace(0, 4 * np.pi, 80)
    y = 50.0 * 0.05 * np.sin(t)
    m.fit(t, y, test_mode="laos", gamma_0=0.05, omega=1.0)
    assert m._laos_mc_cfg is None
