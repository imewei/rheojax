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
    no finite rate keeps the mean at sigma*) is widened to 12 sigma* + 2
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
    shear rate at which the exact flow curve gives sigma*. The creep grid is
    widened to 12 sigma*, so it needs many bins (201 bins: 3% high)."""
    alpha, tau, sc, g0 = PARAMS
    stress, dt, n = 1.5, 0.01, 3000
    _, g_hist, _ = _scan(stress, n_steps=n, dt=dt, n_bins=801)
    g_hist = np.asarray(g_hist)
    rate = (g_hist[-1] - g_hist[-501]) / (500 * dt)
    sigma_fc = float(
        hk.run_flow_curve(jnp.asarray([rate]), alpha, tau, sc, modulus=g0)[0]
    )
    assert sigma_fc == pytest.approx(stress, rel=5e-3)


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


@pytest.mark.parametrize("n_bins", [199, 200, 201, 64])
@pytest.mark.parametrize("stress", [1.5, 50.0, 1000.0])
def test_initial_density_is_finite_and_holds_the_target_on_any_grid(n_bins, stress):
    """The shifted initial density can be much narrower than a widened grid's
    spacing; it must not underflow to a zero vector (0/0), and its discrete
    first moment must equal sigma* for odd and even bin counts. The target is
    held through the flowing transient (10 s, about 10 tau) as well."""
    dt = hk.creep_stable_dt(0.02, 5.0, n_bins, stress, 0.3, 1.0, 1.0)
    _, g_hist, s_hist = _scan(
        stress, sigma_max=5.0, n_bins=n_bins, n_steps=int(10.0 / dt), dt=dt
    )
    assert np.all(np.isfinite(np.asarray(g_hist)))
    np.testing.assert_allclose(np.asarray(s_hist), stress, rtol=1e-12)
    t = jnp.asarray([0.0, 0.01, 0.1])
    J = np.asarray(hk.run_creep(t, stress, 0.3, 1.0, 1.0, 1.0, 0.01, 5.0, n_bins, 2.0))
    assert np.all(np.isfinite(J))
    assert J[0] == pytest.approx(0.5, rel=1e-14)


def _refined_creep(m, t, stress, dt=0.002):
    a, tau, sc = (m.parameters.get_value(k) for k in ("alpha", "tau", "sigma_c"))
    sm, nb = m._get_grid_params()
    return np.asarray(hk.run_creep(jnp.asarray(t), stress, a, tau, sc, 1.0, dt, sm, nb))


@pytest.mark.parametrize("alpha", [0.3, 0.6])
def test_default_creep_predict_is_diffusion_stable(alpha):
    """At the default grid (501 bins) and a 10 s record the creep step must
    respect the explicit diffusion limit D dt_sub / ds^2 <= 1/2 with
    D <= alpha sigma_c^2 / tau; otherwise the first updates cannot hold sigma*
    and J carries a spurious offset. predict and model_function must agree
    with a refined-dt run."""
    m = HebraudLequeux()
    m.parameters.set_value("alpha", alpha)
    t = np.r_[0.0, np.linspace(0.05, 10.0, 40)]
    ref = _refined_creep(m, t, 1.5)
    J = np.asarray(m.predict(t, test_mode="creep", sigma_applied=1.5))
    np.testing.assert_allclose(J, ref, rtol=2e-2)
    p = jnp.asarray([m.parameters.get_value(k) for k in m.parameters.keys()])
    Jm = np.asarray(m.model_function(t, p, test_mode="creep", sigma_applied=1.5))
    np.testing.assert_allclose(Jm, ref, rtol=2e-2)


_PROTOCOLS = {
    "creep": (np.linspace(0.0, 0.03, 7), {"sigma_applied": 1.5}),
    "relaxation": (np.linspace(0.01, 0.05, 5), {"gamma0": 0.5, "_G0_relax": 1.3}),
    "startup": (np.linspace(0.01, 0.05, 5), {"gamma_dot": 1.0}),
    "laos": (np.linspace(0.01, 0.05, 5), {"gamma0": 0.5, "omega": 1.0}),
    "flow_curve": (np.array([0.5, 2.0]), {}),
    "oscillation": (np.array([1.0, 3.0]), {"gamma0": 0.01, "n_cycles": 2}),
}


@pytest.mark.parametrize("mode", list(_PROTOCOLS))
def test_model_function_is_jit_and_grad_safe(mode):
    """The static scan schedule is host arithmetic on concrete values, so the
    NUTS model function compiles under jit, matches the eager value, and has
    a finite parameter gradient in every protocol.

    Off-creep cases keep the yield threshold off a grid node (ds = 0.2): a
    node exactly on it is classified by round-off in the hard |sigma| >
    sigma_c mask, which differs between eager and jit (reported separately).
    Creep uses the reported repro values (its widened grid is off-node)."""
    m = HebraudLequeux()
    t, kw = _PROTOCOLS[mode]
    if mode != "creep":
        m.parameters.set_value("sigma_c", 1.1)
    m._fit_data_metadata = {"t_max": float(t[-1])}
    p = jnp.asarray([m.parameters.get_value(k) for k in m.parameters.keys()])

    def f(q):
        return m.model_function(t, q, test_mode=mode, _n_bins=51, **kw)

    eager = np.asarray(f(p))
    jitted = np.asarray(jax.jit(f)(p))
    assert np.all(np.isfinite(eager))
    np.testing.assert_allclose(jitted, eager, rtol=1e-10, atol=1e-12)
    g = np.asarray(jax.grad(lambda q: jnp.sum(jnp.real(f(q))))(p))
    assert np.all(np.isfinite(g))


# Four warmup and four draws on one chain cannot yield R-hat or ESS, and the
# run starts cold on purpose: the test checks that tracing succeeds.
@pytest.mark.filterwarnings(
    "ignore:Bayesian fit has questionable convergence:RuntimeWarning",
    "ignore:NUTS is starting without an NLSQ warm start:RuntimeWarning",
    "ignore:invalid value encountered in divide:RuntimeWarning",
)
def test_tiny_creep_nuts_run_completes():
    """A real NUTS creep run traces the model function with sampled
    parameters; the scan schedule must not need their concrete values."""
    m = HebraudLequeux()
    t = np.linspace(0.0, 0.03, 7)
    p = jnp.asarray([m.parameters.get_value(k) for k in m.parameters.keys()])
    m._fit_data_metadata = {"t_max": 0.03}
    y = np.asarray(m.model_function(t, p, test_mode="creep", sigma_applied=1.5))
    res = m.fit_bayesian(
        t,
        y,
        test_mode="creep",
        sigma_applied=1.5,
        num_warmup=4,
        num_samples=4,
        num_chains=1,
        max_tree_depth=3,
        seed=0,
    )
    for k in ("alpha", "tau", "sigma_c"):
        assert np.all(np.isfinite(np.asarray(res.posterior_samples[k])))


@pytest.mark.parametrize("as_list", [False, True], ids=["array", "list"])
@pytest.mark.parametrize("mode", ["creep", "relaxation", "startup", "laos"])
def test_traced_time_axis_falls_back_to_cached_t_max(mode, as_list):
    """A traced time axis (array, or a Python list of traced elements) cannot
    be copied to the host; the scan length then comes from the cached fit
    t_max, which here equals X[-1], so the result matches the eager one."""
    m = HebraudLequeux()
    t, kw = _PROTOCOLS[mode]
    if mode != "creep":
        m.parameters.set_value("sigma_c", 1.1)  # off-node threshold, see above
    m._fit_data_metadata = {"t_max": float(t[-1])}
    p = jnp.asarray([m.parameters.get_value(k) for k in m.parameters.keys()])

    def f(xs):
        x = [xs[i] for i in range(len(t))] if as_list else xs
        return m.model_function(x, p, test_mode=mode, _n_bins=51, **kw)

    eager = np.asarray(f(jnp.asarray(t)))
    jitted = np.asarray(jax.jit(f)(jnp.asarray(t)))
    assert np.all(np.isfinite(jitted))
    np.testing.assert_allclose(jitted, eager, rtol=1e-10, atol=1e-12)
