"""Time-domain protocols start at t=0, not at the first sample time."""

import warnings

import jax
import numpy as np
import pytest

import rheojax.models as M

_T_SHIFTED = np.linspace(0.5, 3.0, 6)
_T_FROM_0 = np.concatenate([[0.0], _T_SHIFTED])

_MODELS = [
    ("FluidityLocal", {}),
    ("FluidityNonlocal", {"N_y": 8}),
    ("FluiditySaramitoLocal", {}),
    ("FluiditySaramitoNonlocal", {"N_y": 8}),
]
_PROTOCOLS = [
    ("startup", {"gamma_dot": 1.0}),
    ("creep", {"sigma_applied": 400.0}),
    ("relaxation", {}),
    ("laos", {"gamma_0": 0.5, "omega": 2.0}),
]


def _predict(m, t, mode, kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(m.predict(t, test_mode=mode, **kw)).ravel()


@pytest.mark.parametrize("name,ctor", _MODELS)
@pytest.mark.parametrize("mode,kw", _PROTOCOLS)
def test_shifted_grid_matches_grid_from_zero(name, ctor, mode, kw):
    m = getattr(M, name)(**ctor)
    try:
        b = _predict(m, _T_FROM_0, mode, kw)[1:]
    except ValueError as exc:
        if "Unsupported test_mode" in str(exc):
            pytest.skip(f"{name} has no {mode} protocol")
        raise
    a = _predict(m, _T_SHIFTED, mode, kw)
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_startup_not_zero_at_first_sample():
    # Old behaviour started the clock at t[0], so sigma(t[0]) == 0.
    m = M.FluidityLocal()
    out = _predict(m, np.linspace(1.0, 3.0, 5), "startup", {"gamma_dot": 1.0})
    assert out[0] > 0.0


def test_grad_through_shifted_grid_is_finite():
    m = M.FluidityLocal()
    t = _T_SHIFTED

    params = {k: m.parameters.get_value(k) for k in m.parameters.keys()}

    def loss(g):
        return m._simulate_transient(t, params, "startup", g, None, None).sum()

    g = jax.grad(loss)(1.0)
    assert np.isfinite(float(g))
