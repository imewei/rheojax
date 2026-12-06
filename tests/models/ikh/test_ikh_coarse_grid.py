"""Coarse-grid stability and t=0 protocol start for MIKH / MLIKH.

Regression tests for two defects:
  - the explicit Armstrong-Frederick backstress update in the return mapping
    diverged once ``gamma_dyn * d_gamma_p > 2`` (startup at 10 1/s with a step
    of 2.1 strain units gave 239 Pa, 2.5 gave -218 Pa, dt = 1 gave -85000 Pa,
    versus 519.3 Pa on a fine grid);
  - time-domain protocols started at ``t[0]`` instead of ``t = 0``.
"""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.ikh._kernels import ikh_scan_kernel
from rheojax.models.ikh.mikh import MIKH
from rheojax.models.ikh.ml_ikh import MLIKH

jax, jnp = safe_import_jax()

GDOT = 10.0
T_END = 100.0


def _model(name):
    return MIKH() if name == "mikh" else MLIKH(n_modes=2)


@pytest.fixture(scope="module")
def fine_startup():
    t = np.linspace(0.0, T_END, 20001)
    return {
        n: np.asarray(_model(n).predict(t, test_mode="startup", gamma_dot=GDOT))
        for n in ("mikh", "mlikh")
    }


@pytest.mark.smoke
@pytest.mark.parametrize("name", ["mikh", "mlikh"])
@pytest.mark.parametrize("dgamma", [0.5, 1.9, 2.1, 2.5, 5.0, 10.0])
def test_startup_coarse_grid_matches_fine(name, dgamma, fine_startup):
    dt = dgamma / GDOT
    t = np.arange(0.0, T_END + dt / 2, dt)
    s = np.asarray(_model(name).predict(t, test_mode="startup", gamma_dot=GDOT))
    ref = fine_startup[name]
    assert np.isfinite(s).all()
    assert s.min() >= 0.0  # startup stress never goes negative
    assert s.max() <= 1.05 * ref.max()  # no divergence / overshoot
    np.testing.assert_allclose(s[-1], ref[-1], rtol=0.02)


@pytest.mark.smoke
@pytest.mark.parametrize("name", ["mikh", "mlikh"])
def test_laos_coarse_grid_bounded(name):
    m = _model(name)
    ref = np.abs(
        np.asarray(
            m.predict(
                np.linspace(0, 20, 40001), test_mode="laos", gamma_0=1.0, omega=1.0
            )
        )
    ).max()
    for dt in (0.1, 0.5, 1.0):
        t = np.arange(0.0, 20.0 + dt / 2, dt)
        s = np.asarray(m.predict(t, test_mode="laos", gamma_0=1.0, omega=1.0))
        assert np.isfinite(s).all()
        assert np.abs(s).max() <= 1.05 * ref


@pytest.mark.smoke
@pytest.mark.parametrize("name", ["mikh", "mlikh"])
@pytest.mark.parametrize(
    "mode,kw",
    [
        ("startup", {"gamma_dot": GDOT}),
        ("creep", {"sigma_applied": 50.0}),
        ("relaxation", {"sigma_0": 50.0}),
    ],
)
def test_protocol_starts_at_t0_zero(name, mode, kw):
    """A grid starting at 0.5 equals the same times on a grid starting at 0."""
    m = _model(name)
    t = np.array([0.5, 1.0, 1.5, 2.0, 3.0])
    late = np.asarray(m.predict(t, test_mode=mode, **kw))
    from0 = np.asarray(m.predict(np.r_[0.0, t], test_mode=mode, **kw))[1:]
    np.testing.assert_allclose(late, from0, rtol=1e-6)
    if mode == "startup":
        assert late[0] > 0.0  # not reset to zero at t[0]


def test_scan_kernel_grad_with_late_start():
    params = dict(
        zip(MIKH().parameters.keys(), MIKH().parameters.get_values(), strict=True)
    )
    t = jnp.linspace(1.0, 5.0, 20)

    def loss(G):
        p = dict(params, G=G)
        return jnp.sum(ikh_scan_kernel(t, GDOT * t, use_viscosity=True, **p))

    g = jax.jit(jax.grad(loss))(params["G"])
    assert np.isfinite(float(g))


@pytest.mark.smoke
@pytest.mark.parametrize("m_exp", [0.5, 0.7])
def test_laos_recovery_exponent_below_one_accurate(m_exp):
    """m < 1: g ~ |alpha|^(m-1) is huge at alpha ~ 0; it must be evaluated at the
    step-mean |alpha| (frozen-g over-damped: 4.1% / 2.5% at 201 points)."""
    m = MIKH()
    m.parameters.set_value("m", m_exp)
    kw = {"test_mode": "laos", "gamma_0": 1.0, "omega": 1.0}
    tr = np.linspace(0.0, 20.0, 100001)
    ref = np.asarray(m.predict(tr, **kw)).ravel()
    t = np.linspace(0.0, 20.0, 201)
    y = np.asarray(m.predict(t, **kw)).ravel()
    err = np.abs(y - np.interp(t, tr, ref)).max() / np.abs(ref).max()
    assert err < 0.01


@pytest.mark.smoke
@pytest.mark.parametrize("m_exp", [0.5, 0.7])
@pytest.mark.parametrize("dgamma", [2.5, 10.0])
def test_startup_coarse_grid_m_below_one(m_exp, dgamma):
    m = MIKH()
    m.parameters.set_value("m", m_exp)
    tf = np.linspace(0.0, T_END, 20001)
    ref = np.asarray(m.predict(tf, test_mode="startup", gamma_dot=GDOT)).ravel()
    dt = dgamma / GDOT
    t = np.arange(0.0, T_END + dt / 2, dt)
    s = np.asarray(m.predict(t, test_mode="startup", gamma_dot=GDOT)).ravel()
    assert np.isfinite(s).all()
    assert s.min() >= 0.0
    assert s.max() <= 1.05 * ref.max()
    np.testing.assert_allclose(s[-1], ref[-1], rtol=0.02)


@pytest.mark.parametrize("m_exp", [0.5, 1.0, 2.0])
def test_scan_kernel_grad_wrt_recovery_exponent_finite(m_exp):
    params = dict(
        zip(MIKH().parameters.keys(), MIKH().parameters.get_values(), strict=True)
    )
    t = jnp.linspace(0.0, 5.0, 100)

    def loss(v):
        p = dict(params, m=v[0], C=v[1], gamma_dyn=v[2])
        return jnp.sum(ikh_scan_kernel(t, jnp.sin(t), use_viscosity=True, **p))

    v0 = jnp.array([m_exp, params["C"], params["gamma_dyn"]])
    assert np.isfinite(np.asarray(jax.jit(jax.grad(loss))(v0))).all()


@pytest.mark.parametrize("m_exp", [1.5, 2.0])
@pytest.mark.parametrize(
    "mode,kw", [("relaxation", {"sigma_0": 50.0}), ("creep", {"sigma_applied": 50.0})]
)
def test_ode_protocols_finite_for_recovery_exponent_above_one(m_exp, mode, kw):
    """Coarse first trial step overflowed |alpha|^(m-1) alpha: all-NaN output."""
    m = MIKH()
    m.parameters.set_value("m", m_exp)
    y = np.asarray(m.predict(np.linspace(0.0, 20.0, 4001), test_mode=mode, **kw))
    assert np.isfinite(y).all()
    if mode == "relaxation":  # Kvaerno5 reference: 39.8590 Pa at t = 5e-3 (m = 2)
        assert 39.0 < y[-1] < y[1] < 40.0
