"""FluidityLocal transient/LAOS on a stiff in-bounds parameter set.

The stiffness scale is G*f (up to G*f_inf ~ 1e7 1/s here). The solver must
integrate it, and a failed solve must be reported by public prediction
(NaN plus a RuntimeWarning) rather than returned as silent zeros or raised
from the fit/NUTS path.
"""

import warnings

import numpy as np
import pytest

import rheojax.models.fluidity.local as local_mod
from rheojax.models.fluidity import FluidityLocal

_STIFF = {
    "G": 4.08e8,
    "tau_y": 2.2e4,
    "K": 1.06e-3,
    "n_flow": 1.73,
    "f_eq": 2.01e-12,
    "f_inf": 0.0239,
    "theta": 0.756,
    "a": 86.3,
    "n_rejuv": 1.08,
}


def _stiff_model():
    model = FluidityLocal()
    for k, v in _STIFF.items():
        model.parameters.set_value(k, v)
    return model


def _params(model):
    return [model.parameters.get_value(k) for k in model.parameters.keys()]


def test_stiff_startup_is_integrated():
    model = _stiff_model()
    gd = 0.5
    # Short horizon: elastic loading sigma = G*gd*t while G*f*t << 1
    t_short = np.array([1e-9, 2e-9, 1e-8])
    s_short = np.asarray(model.predict(t_short, test_mode="startup", gamma_dot=gd))
    np.testing.assert_allclose(s_short, _STIFF["G"] * gd * t_short, rtol=1e-3)
    # Long horizon: finite and nonzero, with no failure warning
    t = np.logspace(-2, 1, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        stress = np.asarray(model.predict(t, test_mode="startup", gamma_dot=gd))
    assert np.all(np.isfinite(stress))
    # Late time reaches the ODE's own fixed point: f_ss from
    # 0 = (f_eq - f)/theta + a*gd^n*(f_inf - f), then sigma_ss = gd / f_ss
    rejuv = _STIFF["a"] * gd ** _STIFF["n_rejuv"]
    f_ss = (_STIFF["f_eq"] / _STIFF["theta"] + rejuv * _STIFF["f_inf"]) / (
        1.0 / _STIFF["theta"] + rejuv
    )
    assert stress[-1] == pytest.approx(gd / f_ss, rel=1e-5)


def test_stiff_laos_is_integrated():
    model = _stiff_model()
    t = np.logspace(-2, 1, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        stress = np.asarray(model.predict(t, test_mode="laos", gamma_0=0.5, omega=1.0))
    assert np.all(np.isfinite(stress))


@pytest.mark.parametrize(
    ("mode", "kw", "limit"),
    [
        ("startup", {"gamma_dot": 1.0}, "_MAX_STEPS_TRANSIENT"),
        ("laos", {"gamma_0": 0.5, "omega": 1.0}, "_MAX_STEPS_LAOS"),
    ],
)
def test_solver_failure_is_reported_not_silent(mode, kw, limit, monkeypatch):
    monkeypatch.setattr(local_mod, limit, 2)
    model = FluidityLocal()
    t = np.linspace(0.1, 10.0, 10)
    with pytest.warns(RuntimeWarning, match="solver"):
        out = np.asarray(model.predict(t, test_mode=mode, **kw))
    assert np.all(np.isnan(out))
    # Fit/NUTS path: no raise, non-finite trial for the optimizer to reject
    mf = np.asarray(model.model_function(t, _params(model), test_mode=mode, **kw))
    assert not np.all(np.isfinite(mf))
