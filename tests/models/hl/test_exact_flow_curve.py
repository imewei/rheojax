"""HL flow curve against the stationary solution of the HL equation.

Reference values (sigma_c = tau = 1) come from an independent finite-difference
solve of the stationary equation. The earlier time-marched kernel returned
sigma ~= 1.5e4 * rate at low rates and was off by up to 3x above that.
"""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models import HebraudLequeux
from rheojax.utils.hl_kernels import (
    HLState,
    make_grid,
    run_flow_curve,
    run_startup,
    step_hl,
)

jax, jnp = safe_import_jax()


def _stress(rates, alpha, tau=1.0, sigma_c=1.0, **kwargs):
    return np.asarray(run_flow_curve(jnp.asarray(rates), alpha, tau, sigma_c, **kwargs))


@pytest.mark.smoke
@pytest.mark.parametrize("alpha,eta0", [(0.6, 12.3073), (0.7, 4.4337), (0.9, 2.0984)])
def test_newtonian_plateau(alpha, eta0):
    rates = np.array([1e-9, 1e-7, 1e-6, 1e-5])
    np.testing.assert_allclose(_stress(rates, alpha) / rates, eta0, rtol=1e-4)


@pytest.mark.smoke
def test_glass_yield_stress():
    np.testing.assert_allclose(_stress([1e-9, 1e-8], 0.3), 0.2204, rtol=2e-3)


@pytest.mark.smoke
def test_high_rate_stress_matches_the_noise_free_limit():
    # alpha -> 0: elements load to sigma_c in 1/w, then yield at rate 1, giving
    # sigma = w (1/(2 w^2) + 1/w + 1) / (1/w + 1). Far beyond any stress grid.
    w = np.array([5.0, 10.0, 1e3])
    exact = w * (0.5 / w**2 + 1.0 / w + 1.0) / (1.0 / w + 1.0)
    np.testing.assert_allclose(_stress(w, 1e-6), exact, rtol=1e-5)


def test_scales_with_sigma_c_tau_and_modulus():
    base = _stress([0.2, 2.0], 0.3)
    np.testing.assert_allclose(
        _stress([0.4, 4.0], 0.3, tau=0.5, sigma_c=3.0), 3.0 * base, rtol=1e-10
    )
    np.testing.assert_allclose(
        _stress([0.1, 1.0], 0.3, sigma_c=1.0, modulus=2.0), base, rtol=1e-10
    )


def test_odd_in_rate_and_zero_at_rest():
    s = _stress([-0.1, 0.0, 0.1], 0.3)
    assert s[1] == 0.0
    np.testing.assert_allclose(s[0], -s[2], rtol=1e-12)


@pytest.mark.parametrize("alpha", [0.3, 0.6])
@pytest.mark.parametrize("rate", [1e-4, 0.1, 5.0])
def test_gradients_match_finite_differences(alpha, rate):
    def f(p):
        return run_flow_curve(jnp.asarray([rate]), p[0], p[1], p[2])[0]

    p = jnp.array([alpha, 1.3, 2.0])
    grad = np.asarray(jax.grad(f)(p))
    h = 1e-6
    fd = [(f(p.at[i].add(h)) - f(p.at[i].add(-h))) / (2 * h) for i in range(3)]
    np.testing.assert_allclose(grad, np.asarray(fd), rtol=1e-5, atol=1e-9)


def test_predict_and_fit_use_the_exact_curve():
    truth = HebraudLequeux()
    for name, value in (("alpha", 0.35), ("tau", 0.5), ("sigma_c", 40.0)):
        truth.parameters.set_value(name, value)
    rates = np.logspace(-4, 1, 20)
    stress = np.asarray(truth.predict(rates, test_mode="flow_curve"))
    np.testing.assert_allclose(stress, _stress(rates, 0.35, 0.5, 40.0), rtol=1e-12)

    model = HebraudLequeux()
    model.fit(rates, stress, test_mode="flow_curve")
    np.testing.assert_allclose(np.asarray(model.predict(rates)), stress, rtol=1e-3)


def test_model_function_matches_predict():
    model = HebraudLequeux()
    model._test_mode = "flow_curve"
    rates = np.array([1e-3, 1.0, 100.0])
    out = model.model_function(rates, jnp.array([0.3, 0.7, 25.0]))
    np.testing.assert_allclose(
        np.asarray(out), _stress(rates, 0.3, 0.7, 25.0), rtol=1e-12
    )


def test_transient_step_keeps_a_symmetric_state_unstressed():
    # Grid nodes fall on +-sigma_c; a strict threshold counted only one of them
    # as yielded (linspace rounding), pumping stress into a resting sample.
    grid = make_grid(5.0, 501)
    P = jnp.exp(-0.5 * grid.sigma**2)
    state = HLState(P / (jnp.sum(P) * grid.ds), 0.0, 0.0, 0.0, 0.0)
    for _ in range(20):
        state = step_hl(state, 0.0, grid, 0.6, 1.0, 1.0, 0.005)
    assert abs(float(state.stress)) < 1e-12


@pytest.mark.parametrize("alpha", [0.6, 0.9])
def test_startup_plateau_matches_the_flow_curve(alpha):
    rate = 0.01
    t = jnp.linspace(0.0, 400.0, 401)
    stress = run_startup(t, rate, alpha, 1.0, 1.0, 0.01, 5.0, 501)
    np.testing.assert_allclose(float(stress[-1]), _stress([rate], alpha)[0], rtol=0.02)


def test_fit_uses_the_same_modulus_as_predict():
    rates = np.geomspace(1e-3, 5.0, 8)
    stress = np.asarray(run_flow_curve(rates, 0.7, 0.5, 40.0, modulus=80.0))
    model = HebraudLequeux()
    model.parameters.fix("alpha", 0.7)
    model.parameters.fix("sigma_c", 40.0)
    model.fit(rates, stress, test_mode="flow_curve", _G0_relax=80.0)
    assert model.parameters.get_value("tau") == pytest.approx(0.5, rel=1e-3)
    np.testing.assert_allclose(model.predict(rates), stress, rtol=1e-3)


def test_run_flow_curve_accepts_a_list_with_a_legacy_schedule():
    out = run_flow_curve([0.1, 1.0], 0.6, 1.0, 1.0, per_rate_schedule=[(0.01, 10)] * 2)
    assert np.asarray(out).shape == (2,)
