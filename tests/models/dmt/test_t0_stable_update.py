"""DMTLocal: protocol time origin (t=0), non-uniform grids, stable stress update."""

import numpy as np
import pytest

from rheojax.models import DMTLocal


def _params(m):
    return np.array([m.parameters.get_value(k) for k in m.parameters.keys()])


_PROTOCOLS = [
    ("startup", dict(gamma_dot=2.0)),
    ("relaxation", dict(sigma_init=50.0, lam_init=0.5)),
    ("creep", dict(sigma_0=20.0)),
    ("laos", dict(gamma_0=0.5, omega=2.0)),
]


@pytest.mark.unit
@pytest.mark.parametrize("elastic", [True, False])
@pytest.mark.parametrize("mode,kw", _PROTOCOLS)
def test_grid_origin_does_not_shift_protocol(elastic, mode, kw):
    """Prediction on t=[0.5,...] equals prediction on [0, 0.5, ...] at same times."""
    if mode == "relaxation" and not elastic:
        pytest.skip("relaxation requires elasticity")
    m = DMTLocal(closure="exponential", include_elasticity=elastic)
    t = np.linspace(0.5, 3.0, 11)
    a = np.asarray(m.predict(t, test_mode=mode, **kw))
    b = np.asarray(m.predict(np.concatenate([[0.0], t]), test_mode=mode, **kw))[1:]
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)


@pytest.mark.unit
def test_t0_state_is_initial_state():
    m = DMTLocal(closure="exponential", include_elasticity=True)
    t = np.linspace(0.0, 1.0, 5)
    assert float(m.predict(t, test_mode="startup", gamma_dot=1.0)[0]) == 0.0
    s = np.asarray(m.predict(t, test_mode="relaxation", sigma_init=50.0))
    assert s[0] == 50.0
    g = np.asarray(m.predict(t, test_mode="creep", sigma_0=20.0))
    assert np.isfinite(g).all()  # dt = 0 on first sample must not give 0/0


@pytest.mark.unit
@pytest.mark.parametrize("gdot,rtol", [(0.01, 5e-3), (10.0, 1e-3)])
def test_log_grid_startup_reaches_flow_curve(gdot, rtol):
    """Non-uniform grid ending in steady state matches the flow curve."""
    m = DMTLocal()
    fc = float(np.asarray(m.predict(np.array([gdot]), test_mode="flow_curve"))[0])
    t = np.concatenate([[0.0], np.logspace(-2, np.log10(5000.0), 200)])
    s = np.asarray(m.predict(t, test_mode="startup", gamma_dot=gdot))
    np.testing.assert_allclose(s[-1], fc, rtol=rtol)


@pytest.mark.unit
def test_model_function_matches_predict_and_is_stable_for_large_dt():
    """Bayesian path == predict path, finite at dt=1 (explicit Euler gave -4.8e121)."""
    import jax.numpy as jnp

    m = DMTLocal()
    t = np.linspace(0.0, 100.0, 101)
    kw = dict(gamma_dot=10.0)
    pred = np.asarray(m.predict(t, test_mode="startup", **kw))
    mf = np.asarray(m.model_function(jnp.asarray(t), _params(m), "startup", **kw))
    np.testing.assert_allclose(mf, pred, rtol=1e-10)
    fc = float(np.asarray(m.predict(np.array([10.0]), test_mode="flow_curve"))[0])
    np.testing.assert_allclose(pred[-1], fc, rtol=1e-3)


@pytest.mark.unit
def test_coarse_startup_matches_fine_reference():
    m = DMTLocal()
    kw = dict(gamma_dot=1.0)
    t_fine = np.linspace(0.0, 20.0, 20001)
    ref = np.asarray(m.predict(t_fine, test_mode="startup", **kw))
    t = np.linspace(0.0, 20.0, 41)
    s = np.asarray(m.predict(t, test_mode="startup", **kw))
    np.testing.assert_allclose(s, ref[::500], rtol=2e-2, atol=1e-3 * ref.max())


@pytest.mark.unit
@pytest.mark.parametrize("ppc", [50, 200, 800])
def test_laos_small_amplitude_matches_maxwell_moduli(ppc):
    """LAOS at gamma_0=1e-4 reproduces the Maxwell G', G'' of the model ODE.

    The old (semi-)implicit/explicit Euler updates gave G'' = 1.67 (200 pts/cycle)
    and 0.49 (800) instead of the analytic 0.1. Note: predict_saos adds eta_inf
    as a parallel dashpot (G'' = 0.2), a different constitutive form than the
    time-domain ODE, so the reference here is the ODE's own Maxwell response.
    """
    m = DMTLocal(closure="exponential", include_elasticity=True)
    P = {k: m.parameters.get_value(k) for k in m.parameters.keys()}
    om, g0 = 1.0, 1e-4
    th = P["eta_0"] / P["G0"]
    gp_ref = P["G0"] * (om * th) ** 2 / (1 + (om * th) ** 2)
    gpp_ref = P["G0"] * om * th / (1 + (om * th) ** 2)

    period = 2 * np.pi / om
    t = np.arange(20 * ppc + 1) * (period / ppc)
    s = np.asarray(m.predict(t, test_mode="laos", gamma_0=g0, omega=om))
    mask = t >= t[-1] - 5 * period
    A = np.c_[np.sin(om * t[mask]), np.cos(om * t[mask])]
    c, *_ = np.linalg.lstsq(A, s[mask], rcond=None)
    np.testing.assert_allclose(c[0] / g0, gp_ref, rtol=2e-2)
    np.testing.assert_allclose(c[1] / g0, gpp_ref, rtol=2e-2)
