"""HL creep: exact stress control with an elastic jump (no controller gain)."""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.hl import HebraudLequeux
from rheojax.utils import hl_kernels as hk

jax, jnp = safe_import_jax()

# alpha, tau, sigma_c, modulus
PARAMS = (0.3, 1.0, 1.0, 2.0)


def _scan(stress, sigma_max=5.0, n_bins=201, n_steps=400, dt=0.01, params=PARAMS):
    alpha, tau, sc, g0 = params
    return hk._creep_scan(n_steps, stress, alpha, tau, sc, dt, sigma_max, n_bins, g0)


@pytest.mark.parametrize(
    "stress,sigma_max",
    [
        (0.3, 5.0),  # below the threshold
        (1.5, 5.0),  # beyond the threshold: blocks yield and the sample flows
        (0.9, 2.0),  # small requested grid (widened by the kernel to hold sigma*)
    ],
    ids=["elastic", "yielding", "grid_boundary"],
)
def test_mean_stress_is_held_at_the_target_after_every_update(stress, sigma_max):
    gamma_jump, _, s_hist = _scan(stress, sigma_max=sigma_max)
    np.testing.assert_allclose(np.asarray(s_hist), stress, rtol=1e-10, atol=1e-12)
    assert float(gamma_jump) == pytest.approx(stress / PARAMS[3], rel=1e-14)


def test_requested_grid_too_small_for_the_target_is_widened():
    """A grid that cannot hold sigma* (mass leaving it is reinjected at 0, so
    no finite rate keeps the mean at sigma*) is widened to 2 sigma* + 2
    sigma_c; the target is then held and the run stays finite."""
    _, g_hist, s_hist = _scan(1.5, sigma_max=3.0, n_bins=161, n_steps=3000, dt=0.002)
    assert np.all(np.isfinite(np.asarray(g_hist)))
    np.testing.assert_allclose(np.asarray(s_hist), 1.5, rtol=1e-10, atol=1e-12)


def test_elastic_jump_gives_instantaneous_compliance_one_over_modulus():
    alpha, tau, sc, g0 = PARAMS
    t = jnp.asarray([0.0, 0.01, 0.1])
    J = np.asarray(hk.run_creep(t, 0.3, alpha, tau, sc, 1.0, 0.001, 5.0, 201, g0))
    assert J[0] * g0 == pytest.approx(1.0, rel=1e-14)
    # Below the threshold only slow creep is added to the jump.
    assert 1.0 <= J[1] * g0 < 1.05


def test_compliance_does_not_depend_on_any_gain_and_is_monotone():
    alpha, tau, sc, g0 = PARAMS
    t = jnp.linspace(0.0, 5.0, 26)
    runs = [
        np.asarray(hk.run_creep(t, 1.5, alpha, tau, sc, kp, 0.01, 5.0, 201, g0))
        for kp in (1.0, 10.0, 100.0)
    ]
    for J in runs[1:]:
        np.testing.assert_array_equal(J, runs[0])
    assert np.all(np.diff(runs[0]) >= -1e-12)


def test_long_time_creep_rate_matches_the_flow_curve():
    """Independent oracle: above the yield stress the steady creep rate is the
    shear rate at which the strain-controlled flow curve gives sigma*."""
    alpha, tau, sc, g0 = PARAMS
    stress, dt, n = 1.5, 0.01, 3000
    _, g_hist, _ = _scan(stress, n_steps=n, dt=dt)
    g_hist = np.asarray(g_hist)
    rate = (g_hist[-1] - g_hist[-501]) / (500 * dt)
    sigma_fc = float(
        hk.run_flow_curve(
            jnp.asarray([rate]), alpha, tau, sc, dt, 5.0, 201, steps=n, modulus=g0
        )[0]
    )
    assert sigma_fc == pytest.approx(stress, rel=1e-3)


def test_model_creep_prediction_starts_at_one_over_modulus():
    m = HebraudLequeux()
    t = np.array([0.0, 0.05, 0.1])
    J = np.asarray(m.predict(t, test_mode="creep", sigma_applied=0.5))
    sc = m.parameters.get_value("sigma_c")
    assert J[0] * sc == pytest.approx(1.0, rel=1e-12)
    assert J[1] * sc > 0.99


@pytest.mark.parametrize("sigma_applied", [10.0, 1000.0])
def test_unfitted_default_creep_predict_with_a_target_beyond_the_grid(sigma_applied):
    """The default grid (sigma_max = 5) does not contain a large creep stress;
    the elastic jump must still land on the grid, giving a finite J with
    J(0) = 1/G0 (G0 = sigma_c by default)."""
    m = HebraudLequeux()
    t = np.linspace(0.01, 10.0, 51)
    J = np.asarray(
        m.predict(np.r_[0.0, t], test_mode="creep", sigma_applied=sigma_applied)
    )
    assert np.all(np.isfinite(J))
    assert J[0] * m.parameters.get_value("sigma_c") == pytest.approx(1.0, rel=1e-12)
    assert np.ptp(J) > 0
