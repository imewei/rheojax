"""FluiditySaramitoLocal waiting-time (t_wait) semantics.

f_init(t_wait) = f_age + (f_flow - f_age) exp(-t_wait / t_a) for any t_wait >= 0,
so t_wait = 0 is the just-flowed state f_flow and the map is continuous at 0.
t_wait = None (the default) is the fully aged state f_age (relaxation: f_flow,
the post-step state). predict and model_function honour the same override.
"""

import numpy as np
import pytest

from rheojax.models.fluidity.saramito import FluiditySaramitoLocal

_T = np.linspace(0.1, 5.0, 12)
_LOADS = {"startup": {"gamma_dot": 1.0}, "creep": {"sigma_applied": 150.0}}


def _params(model):
    return [model.parameters.get_value(k) for k in model.parameters.keys()]


@pytest.mark.parametrize("mode", sorted(_LOADS))
def test_predict_honours_t_wait_like_model_function(mode):
    model = FluiditySaramitoLocal()
    kw = _LOADS[mode]
    pred = np.asarray(model.predict(_T, test_mode=mode, t_wait=1.0, **kw))
    mf = np.asarray(
        model.model_function(_T, _params(model), test_mode=mode, t_wait=1.0, **kw)
    )
    np.testing.assert_allclose(pred, mf, rtol=1e-10)
    aged = np.asarray(model.predict(_T, test_mode=mode, **kw))
    assert not np.allclose(pred, aged, rtol=1e-3)


@pytest.mark.parametrize("mode", sorted(_LOADS))
def test_t_wait_continuous_at_zero(mode):
    model = FluiditySaramitoLocal()
    kw = _LOADS[mode]
    at_zero = np.asarray(model.predict(_T, test_mode=mode, t_wait=0.0, **kw))
    near_zero = np.asarray(model.predict(_T, test_mode=mode, t_wait=1e-9, **kw))
    np.testing.assert_allclose(at_zero, near_zero, rtol=1e-6)


@pytest.mark.parametrize("mode", sorted(_LOADS))
def test_default_is_fully_aged(mode):
    model = FluiditySaramitoLocal()
    kw = _LOADS[mode]
    default = np.asarray(model.predict(_T, test_mode=mode, **kw))
    long_wait = np.asarray(model.predict(_T, test_mode=mode, t_wait=1e9, **kw))
    np.testing.assert_allclose(default, long_wait, rtol=1e-10)
    assert model.get_initial_fluidity() == model.parameters.get_value("f_age")
    assert model.get_initial_fluidity(0.0) == model.parameters.get_value("f_flow")


def test_explicit_t_wait_beats_cached_value():
    model = FluiditySaramitoLocal()
    model._t_wait = 1.0
    cached = np.asarray(model.predict(_T, test_mode="creep", sigma_applied=150.0))
    explicit = np.asarray(
        model.predict(_T, test_mode="creep", sigma_applied=150.0, t_wait=1.0)
    )
    np.testing.assert_array_equal(cached, explicit)
    aged = np.asarray(
        model.predict(_T, test_mode="creep", sigma_applied=150.0, t_wait=1e9)
    )
    assert not np.allclose(cached, aged, rtol=1e-3)


@pytest.mark.parametrize("t_wait", [None, 3.0])
def test_simulate_relaxation_matches_predict(t_wait):
    model = FluiditySaramitoLocal()
    t = np.linspace(0.0, 20.0, 30)
    stress, _ = model.simulate_relaxation(t, gamma_0=0.05, t_wait=t_wait)
    kw = {} if t_wait is None else {"t_wait": t_wait}
    pred = np.asarray(model.predict(t, test_mode="relaxation", gamma_0=0.05, **kw))
    np.testing.assert_allclose(pred, stress, rtol=1e-6)


@pytest.mark.parametrize("mode", sorted(_LOADS))
def test_simulate_matches_predict(mode):
    model = FluiditySaramitoLocal()
    t = np.linspace(0.0, 5.0, 12)
    if mode == "startup":
        _, sim, _ = model.simulate_startup(t, 1.0, t_wait=2.0)
    else:
        sim, _ = model.simulate_creep(t, 150.0, t_wait=2.0)
    pred = np.asarray(model.predict(t, test_mode=mode, t_wait=2.0, **_LOADS[mode]))
    np.testing.assert_allclose(pred, sim, rtol=1e-6)
