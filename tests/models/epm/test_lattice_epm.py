"""Tests for Lattice EPM model."""

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.core.jax_config import safe_import_jax
from rheojax.models.epm.lattice import LatticeEPM
from rheojax.models.epm.tensor import TensorialEPM

jax, jnp = safe_import_jax()


@pytest.mark.unit
def test_lattice_epm_initialization():
    """Test LatticeEPM initialization and parameter defaults."""
    model = LatticeEPM(L=32, dt=0.01)

    assert model.L == 32
    assert model.dt == 0.01
    assert model.parameters.get_value("mu") == 1.0
    assert model.parameters.get_value("tau_pl") == 1.0

    # Check propagator shape (Real-FFT: last dim is L//2 + 1)
    assert model._propagator_q_norm.shape == (32, 32 // 2 + 1)
    # Check singularity
    assert model._propagator_q_norm[0, 0] == 0.0


@pytest.mark.unit
def test_lattice_epm_smoothing_width_constructor_kwarg():
    """smoothing_width must be settable at construction, like every other
    documented Parameter (mu, tau_pl, sigma_c_mean, sigma_c_std, ...).

    Regression: it was hardcoded to 0.1 inside EPMBase.__init__ even though
    the class docstring documents it as a configurable Parameter.
    """
    model = LatticeEPM(L=16, dt=0.01, smoothing_width=0.05)
    assert model.parameters.get_value("smoothing_width") == pytest.approx(0.05)


@pytest.mark.unit
def test_lattice_epm_fit_requires_test_mode():
    """Test that _fit requires test_mode parameter."""
    model = LatticeEPM(L=8, dt=0.1)
    # _fit now works but requires test_mode
    with pytest.raises(ValueError, match="test_mode must be specified"):
        model._fit(jnp.array([0.1, 1.0]), jnp.array([0.5, 1.0]))


@pytest.mark.unit
def test_lattice_epm_flow_curve():
    """Test flow curve simulation (steady state stress vs shear rate)."""
    model = LatticeEPM(L=16, dt=0.01)

    shear_rates = jnp.array([0.01, 0.1, 1.0])
    data = RheoData(x=shear_rates, y=jnp.zeros_like(shear_rates))

    # Run prediction
    result = model.predict(data, test_mode="flow_curve", seed=42)

    assert result.x.shape == (3,)
    assert result.y.shape == (3,)
    # Stress should be positive and monotonic with rate roughly
    assert jnp.all(result.y > 0)
    assert result.y[2] > result.y[0]


@pytest.mark.unit
def test_lattice_epm_startup():
    """Test startup shear simulation."""
    model = LatticeEPM(L=16, dt=0.01)

    time = jnp.linspace(0, 5.0, 50)
    data = RheoData(x=time, y=jnp.zeros_like(time), metadata={"gamma_dot": 0.1})

    result = model.predict(data, test_mode="startup", seed=42)

    assert result.y.shape == time.shape
    # Initial linear elastic regime: stress ~ mu * gdot * t
    # For very short times
    t_short = time[1]
    expected_stress = 1.0 * 0.1 * t_short
    assert jnp.isclose(result.y[1], expected_stress, rtol=0.1)


@pytest.mark.unit
def test_lattice_epm_creep_controller():
    """Test adaptive creep controller maintains target stress."""
    model = LatticeEPM(L=16, dt=0.01)

    time = jnp.linspace(0, 10.0, 100)
    target_stress = 0.5
    # Input y can be used as target stress
    data = RheoData(x=time, y=jnp.full_like(time, target_stress))

    # Predict returns strain
    result = model.predict(data, test_mode="creep", seed=42)

    strain = result.y
    assert strain.shape == time.shape

    # Strain should be increasing (creep)
    assert strain[-1] > strain[0]

    # Since we don't expose the stress history from predict (only strain),
    # we can't directly verify the stress matching here without exposing internals.
    # But we can verify strain rate is positive.
    strain_rate = jnp.gradient(strain, time)
    assert jnp.mean(strain_rate) > 0


@pytest.mark.unit
@pytest.mark.smoke
def test_lattice_epm_creep_metadata_stress_respected():
    """metadata['stress'] must drive the creep controller even when y is zero.

    Regression: _run_creep used `if data.y is not None: target = mean(y)` which
    silently ignored metadata['stress'] whenever the caller passed a dummy y
    (the idiomatic predict-time shape). That produced target_stress=0 and a
    flat-zero strain prediction (see examples/epm/04_epm_creep.ipynb).
    """
    model = LatticeEPM(L=16, dt=0.01, sigma_c_mean=0.5, sigma_c_std=0.1)
    time = jnp.linspace(0.5, 10.0, 20)  # dt_data=0.5 (coarse, like notebook)
    data = RheoData(
        x=time,
        y=jnp.zeros_like(time),
        initial_test_mode="creep",
        metadata={"stress": 1.0},  # above yield → unbounded creep expected
    )
    pred = model.predict(data, smooth=True, seed=0).y
    # Above-yield creep must produce a clearly non-zero strain trajectory
    assert float(jnp.max(jnp.abs(pred))) > 0.5, (
        f"metadata['stress'] ignored: strain stayed near zero, max={float(jnp.max(pred)):.4f}"
    )


@pytest.mark.unit
@pytest.mark.smoke
def test_lattice_epm_creep_coarse_dt_matches_fine_dt():
    """Creep prediction must be insensitive to data spacing (controller substep).

    Regression: _jit_creep_kernel used dt = time[1]-time[0] as the ODE step,
    so coarse data grids (dt_data=0.5) produced 50x-oversized Euler steps,
    underdriving the P-controller by ~40%. After the fix, the kernel substeps
    at self.dt internally so results agree across grid resolutions.
    """
    model = LatticeEPM(L=16, dt=0.01, sigma_c_mean=0.5, sigma_c_std=0.1)
    target = 1.0  # above yield

    def run(n):
        t = jnp.linspace(0.5, 10.0, n)
        d = RheoData(x=t, y=jnp.full_like(t, target), initial_test_mode="creep")
        return float(model.predict(d, smooth=True, seed=0).y[-1])

    coarse = run(20)  # dt_data=0.5
    fine = run(951)  # dt_data=0.01 (== self.dt, ground truth)
    rel_err = abs(coarse - fine) / max(abs(fine), 1e-6)
    assert rel_err < 0.15, (
        f"coarse strain[-1]={coarse:.4f} diverges from fine={fine:.4f} "
        f"(rel err {rel_err:.2%}) — controller substep missing"
    )


@pytest.mark.unit
@pytest.mark.slow
def test_lattice_epm_creep_round_trip_fit():
    """Round-trip: fit EPM to its own creep simulation, recover R² > 0.9.

    Regression: examples/epm/04_epm_creep.ipynb reported R²=-36.74 because
    (1) predict-time metadata was ignored and (2) the JIT kernel underdrove
    the controller at coarse dt. With both fixed, the model must cleanly fit
    a ground-truth creep curve it generated itself.
    """
    truth = LatticeEPM(
        L=16, dt=0.01, mu=1.0, tau_pl=1.0, sigma_c_mean=0.5, sigma_c_std=0.1
    )
    target = 1.0  # above yield → growing unbounded creep
    t = jnp.linspace(0.5, 10.0, 20)
    gamma = truth.predict(
        RheoData(
            x=t,
            y=jnp.zeros_like(t),
            initial_test_mode="creep",
            metadata={"stress": target},
        ),
        smooth=True,
        seed=0,
    ).y

    fit_model = LatticeEPM(
        L=16, dt=0.01, mu=0.8, tau_pl=2.0, sigma_c_mean=0.8, sigma_c_std=0.2
    )
    fit_model.fit(
        np.asarray(t),
        np.asarray(gamma),
        test_mode="creep",
        stress=target,
        method="scipy",
        seed=0,  # match truth-generator seed for deterministic lattice
    )
    pred = fit_model.predict(
        RheoData(
            x=t,
            y=jnp.zeros_like(t),
            initial_test_mode="creep",
            metadata={"stress": target},
        ),
        smooth=True,
        seed=0,
    ).y
    g = np.asarray(gamma)
    p = np.asarray(pred)
    ss_res = float(np.sum((g - p) ** 2))
    ss_tot = float(np.sum((g - g.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    assert r2 > 0.9, f"Round-trip R²={r2:.4f} (expected >0.9)"


@pytest.mark.unit
@pytest.mark.smoke
def test_lattice_epm_relaxation_honours_fluidity_form():
    """Fit path (JIT) and predict path (Python) must agree on relaxation.

    Regression: _jit_relaxation_kernel hardcoded plastic_rate = activation * σ *
    fluidity (linear Bingham) while _run_relaxation → epm_step honours the
    model's fluidity_form (overstress by default). On above-yield step strains
    the two paths diverge, making NLSQ round-trip fits impossible (same
    pattern as the pre-fix creep kernel).
    """
    model = LatticeEPM(
        L=16,
        dt=0.01,
        mu=1.0,
        tau_pl=1.0,
        sigma_c_mean=0.3,
        sigma_c_std=0.05,
        n_fluid=2.0,
    )
    time = jnp.linspace(0.01, 5.0, 50)
    strain = 1.0  # mu·γ = 1.0 >> σ_c_mean = 0.3 → sites yield, forms diverge

    # Predict path (Python, uses epm_step with overstress).
    # Set _cached_gamma before predict() so the protocol input survives
    # BaseModel.predict's RheoData→X.x strip (which discards metadata).
    model._cached_gamma = float(strain)
    pred_py = np.asarray(
        model.predict(
            time,
            test_mode="relaxation",
            smooth=True,
            seed=0,
        ).y
    )

    # Fit path (JIT kernel) via model_function
    model._test_mode = "relaxation"
    model._cached_seed = 0
    params_arr = jnp.asarray(
        [model.parameters.get_value(n) for n in model.parameters.keys()],
        dtype=jnp.float64,
    )
    pred_jit = np.asarray(
        model.model_function(
            time,
            params_arr,
            test_mode="relaxation",
            gamma=strain,
            seed=0,
        )
    )

    max_rel_diff = float(np.max(np.abs(pred_jit - pred_py) / (np.abs(pred_py) + 1e-12)))
    assert max_rel_diff < 0.05, (
        f"Fit path (JIT) and predict path (Python) diverge on above-yield "
        f"relaxation: max rel diff = {max_rel_diff:.4f}. The JIT kernel is "
        f"ignoring fluidity_form."
    )


@pytest.mark.unit
def test_lattice_epm_relaxation_uses_rheodata_gamma_metadata():
    """RheoData gamma metadata must reach the EPM relaxation runner.

    BaseModel.predict unwraps RheoData before calling ``_predict``.  The EPM
    boundary must preserve the protocol metadata during that unwrap, including
    overriding any gamma cached by an earlier fit.
    """
    model = LatticeEPM(
        L=16,
        dt=0.01,
        mu=1.0,
        tau_pl=1.0,
        sigma_c_mean=0.3,
        sigma_c_std=0.05,
        n_fluid=2.0,
    )
    time = jnp.linspace(0.01, 5.0, 50)
    strain = 1.0
    model._cached_gamma = 0.1

    public = np.asarray(
        model.predict(
            RheoData(
                x=time,
                y=jnp.zeros_like(time),
                initial_test_mode="relaxation",
                metadata={"gamma": strain},
            ),
            smooth=True,
            seed=0,
        ).y
    )
    params = jnp.asarray(model.parameters.get_values(), dtype=jnp.float64)
    expected = np.asarray(
        model.model_function(
            time,
            params,
            test_mode="relaxation",
            gamma=strain,
            seed=0,
        )
    )

    np.testing.assert_allclose(public, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.unit
@pytest.mark.slow
def test_lattice_epm_relaxation_round_trip_fit():
    """Round-trip: fit EPM to its own relaxation simulation, recover R² > 0.9.

    Regression: same bug as the creep round-trip — before the fluidity_form
    port, the JIT relaxation kernel (linear Bingham) and the Python predict
    path (overstress HB) disagreed on above-yield parameters, so NLSQ could
    never converge to a point that matches the ground-truth trajectory.
    """
    truth = LatticeEPM(
        L=16,
        dt=0.01,
        mu=1.0,
        tau_pl=1.0,
        sigma_c_mean=0.3,
        sigma_c_std=0.05,
        n_fluid=2.0,
    )
    strain = 1.0  # above yield
    t = jnp.linspace(0.01, 5.0, 50)  # uniformly spaced, matches kernel assumption
    g = truth.predict(
        RheoData(
            x=t,
            y=jnp.zeros_like(t),
            initial_test_mode="relaxation",
            metadata={"gamma": strain},
        ),
        smooth=True,
        seed=0,
    ).y

    fit_model = LatticeEPM(
        L=16,
        dt=0.01,
        mu=0.8,
        tau_pl=2.0,
        sigma_c_mean=0.5,
        sigma_c_std=0.1,
        n_fluid=2.0,
    )
    fit_model.fit(
        np.asarray(t),
        np.asarray(g),
        test_mode="relaxation",
        gamma=strain,
        method="scipy",
        seed=0,
        use_log_residuals=False,
    )
    pred = fit_model.predict(
        RheoData(
            x=t,
            y=jnp.zeros_like(t),
            initial_test_mode="relaxation",
            metadata={"gamma": strain},
        ),
        smooth=True,
        seed=0,
    ).y
    g_arr = np.asarray(g)
    p = np.asarray(pred)
    ss_res = float(np.sum((g_arr - p) ** 2))
    ss_tot = float(np.sum((g_arr - g_arr.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    assert r2 > 0.9, f"Round-trip relaxation R²={r2:.4f} (expected >0.9)"


@pytest.mark.unit
def test_lattice_epm_relaxation_backward_compat():
    """Test relaxation protocol for backward compatibility after EPMBase refactoring."""
    model = LatticeEPM(L=16, dt=0.01)

    time = jnp.linspace(0, 5.0, 50)
    data = RheoData(x=time, y=jnp.zeros_like(time), metadata={"gamma": 0.1})

    result = model.predict(data, test_mode="relaxation", seed=42)

    # Should return modulus that decays
    assert result.y.shape == time.shape
    assert result.y[0] > 0  # Initial modulus
    # Relaxation: G(t) should decay or stay constant
    assert result.y[-1] <= result.y[0] + 1e-6


@pytest.mark.unit
def test_lattice_epm_oscillation_backward_compat():
    """Test oscillation protocol for backward compatibility."""
    model = LatticeEPM(L=16, dt=0.01)

    time = jnp.linspace(0, 2 * jnp.pi, 100)
    data = RheoData(
        x=time, y=jnp.zeros_like(time), metadata={"gamma0": 0.01, "omega": 1.0}
    )

    result = model.predict(data, test_mode="oscillation", seed=42)

    # Should return oscillating stress
    assert result.y.shape == time.shape
    assert jnp.var(result.y) > 0  # Should oscillate


@pytest.mark.unit
def test_lattice_epm_parameters_after_refactoring():
    """Test that LatticeEPM still has correct parameters after EPMBase refactoring."""
    model = LatticeEPM(L=32, dt=0.01)

    # Should have base EPM parameters
    assert model.parameters.get_value("mu") == 1.0
    assert model.parameters.get_value("tau_pl") == 1.0
    assert model.parameters.get_value("sigma_c_mean") == 1.0
    assert model.parameters.get_value("sigma_c_std") == 0.1

    # Should NOT have tensorial parameters (check via get method instead)
    assert model.parameters.get("nu") is None
    assert model.parameters.get("tau_pl_shear") is None


@pytest.mark.unit
def test_tensorial_epm_scaffold():
    """Test that TensorialEPM is constructable and its forward / fit paths work.

    TensorialEPM used to raise NotImplementedError from fit(). After the
    overstress tensorial kernel port, fit() now inherits from EPMBase and
    runs real NLSQ optimization. This test checks:
        1. The model can be constructed with the default fluidity_form.
        2. predict() returns a correctly-shaped result.
        3. fit() is callable (no NotImplementedError) when given 1D data
           and a test_mode. We do NOT run a full fit here — that would be
           prohibitively slow for a unit test. The integration test
           `test_tensorial_epm_overstress_matches_analytical_hb_flow_curve`
           in tests/models/epm/test_tensorial_epm.py covers real fitting.
    """
    model = TensorialEPM(L=16)  # small L for speed
    # Default fluidity form should be overstress (HB-capable)
    assert model.fluidity_form == "overstress"

    # Prediction should work
    result = model.predict(
        RheoData(x=jnp.array([0.1]), y=jnp.array([0.0])),
        test_mode="flow_curve",
        seed=42,
    )
    assert result.y.shape == (1,)

    # Fitting with 2D y (combined σ_xy + N₁) should still raise — that mode
    # is deliberately unsupported for now.
    y_2d = jnp.zeros((2, 1))
    with pytest.raises(NotImplementedError, match="shear-only"):
        model._fit(jnp.zeros((1,)), y_2d, test_mode="flow_curve")


@pytest.mark.unit
def test_lattice_epm_predict_array_honors_protocol_kwargs():
    """Array-input predict() must use gamma_dot kwarg (was silently ignored)."""
    model = LatticeEPM(L=8, dt=0.01, mu=1.0, tau_pl=1.0, sigma_c_mean=1.0)
    t = np.linspace(0.1, 5.0, 20)
    lo = model.predict(t, test_mode="startup", smooth=True, seed=0, gamma_dot=0.1).y
    hi = model.predict(t, test_mode="startup", smooth=True, seed=0, gamma_dot=5.0).y
    assert not np.allclose(np.asarray(lo), np.asarray(hi))


@pytest.mark.unit
def test_lattice_epm_score_works():
    """BaseModel.score used to raise TypeError (float - RheoData)."""
    model = LatticeEPM(L=8, dt=0.01, mu=1.0, tau_pl=1.0, sigma_c_mean=1.0)
    t = np.linspace(0.1, 5.0, 20)
    y = np.asarray(
        model.predict(t, test_mode="startup", smooth=True, seed=0, gamma_dot=1.0).y
    )
    model._test_mode = "startup"
    model._cached_gamma_dot = 1.0
    # score() predicts with smooth=False, so only approximately 1
    assert model.score(t, y) > 0.9


@pytest.mark.parametrize("cls", [LatticeEPM, TensorialEPM])
@pytest.mark.parametrize("n_pts", [11, 1001])
@pytest.mark.parametrize("sigma", [0.1, 0.3, -0.3])
def test_epm_creep_below_yield_strain_is_sigma_over_mu(cls, n_pts, sigma):
    """Exact stress control: below yield gamma(t) = sigma*/mu (no 2x overshoot)."""
    t = np.linspace(0, 10 if n_pts == 11 else 100, n_pts)
    y = np.asarray(cls(L=16).predict(t, test_mode="creep", sigma_applied=sigma).y)
    mu = 1.0
    np.testing.assert_allclose(y, sigma / mu, rtol=2e-2)


def test_epm_creep_stress_aliases_agree():
    t = np.linspace(0, 5, 11)
    ref = np.asarray(LatticeEPM(L=16).predict(t, test_mode="creep", stress=0.2).y)
    for kw in ("sigma_applied", "sigma", "stress_target"):
        y = np.asarray(LatticeEPM(L=16).predict(t, test_mode="creep", **{kw: 0.2}).y)
        np.testing.assert_allclose(y, ref)


def test_epm_creep_above_yield_flows_and_unloads():
    """Above yield strain keeps growing; the controller is not one-sided."""
    t = np.linspace(0, 20, 41)
    y = np.asarray(LatticeEPM(L=16).predict(t, test_mode="creep", stress=2.0).y)
    assert y[-1] > 3 * y[0]
    assert np.all(np.diff(y) >= -1e-9)


def test_epm_creep_jit_kernel_matches_predict_below_yield():
    """The fit-path JIT kernel also holds sigma* (strain = sigma*/mu)."""
    import jax

    m = LatticeEPM(L=16)
    t = np.linspace(0, 10, 11)
    mu = 1.0
    pa = np.array([mu, 1.0, 1.0, 0.1, 1.0, 0.1])
    out = np.asarray(
        m._run_creep_kernel(
            t,
            jax.random.PRNGKey(0),
            m._propagator_q_norm * mu,
            pa,
            0.3,
            m.dt,
            10,
            16,
        )
    )
    np.testing.assert_allclose(out, 0.3, rtol=2e-2)


@pytest.mark.unit
@pytest.mark.parametrize(
    "alias", ["stress", "sigma_applied", "sigma", "stress_target", "stress_0"]
)
def test_fit_creep_stress_aliases_cached(alias):
    """fit(..., test_mode='creep', <alias>=s) must cache s, not the 1.0 default."""
    t = np.linspace(0, 5, 11)
    y = np.asarray(LatticeEPM(L=8, dt=0.05).predict(t, test_mode="creep", stress=2.0).y)
    m = LatticeEPM(L=8, dt=0.05)
    m.fit(t, y, test_mode="creep", max_iter=3, **{alias: 2.0})
    assert m._cached_stress == 2.0


# Non-uniform (log-spaced) time grids: the fit path (model_function, used by
# NLSQ and NUTS) must integrate over the actual intervals, like predict().
_LOG_GRID = np.concatenate([[0.0], np.logspace(-2, 1, 30)])
_LOG_GRID_PROTOCOLS = [
    ("startup", {"gamma_dot": 0.5}),
    ("relaxation", {"gamma": 2.0}),
    ("oscillation", {"gamma0": 0.5, "omega": 1.0}),
    ("creep", {"stress": 1.5}),
]


@pytest.mark.unit
@pytest.mark.parametrize("model_cls", [LatticeEPM, TensorialEPM])
@pytest.mark.parametrize("mode,kw", _LOG_GRID_PROTOCOLS)
def test_model_function_matches_predict_on_log_grid(model_cls, mode, kw):
    m = model_cls(L=8)
    p = np.array([m.parameters.get_value(k) for k in m.parameters.keys()])
    pred = np.asarray(
        m.predict(_LOG_GRID, test_mode=mode, smooth=True, seed=42, **kw).y
    )
    fit_path = np.asarray(m.model_function(_LOG_GRID, p, test_mode=mode, **kw))
    np.testing.assert_allclose(fit_path, pred, rtol=1e-6, atol=1e-9)


@pytest.mark.unit
@pytest.mark.parametrize("model_cls", [LatticeEPM, TensorialEPM])
def test_creep_predict_log_grid_matches_uniform_grid(model_cls):
    """Creep strain at t=10 s must not depend on how the samples are spaced."""
    m = model_cls(L=8)
    t_lin = np.linspace(0.0, 10.0, 1001)
    lin = np.asarray(m.predict(t_lin, test_mode="creep", stress=1.5).y)
    log = np.asarray(m.predict(_LOG_GRID, test_mode="creep", stress=1.5).y)
    np.testing.assert_allclose(log[-1], lin[-1], rtol=0.05)
    np.testing.assert_allclose(log, np.interp(_LOG_GRID, t_lin, lin), rtol=0.05)


_SPARSE_GRID = np.array([0.0, 0.01, 0.02, 5.02, 10.02])
_DENSE_GRID = np.linspace(0.0, 10.02, 1003)  # dt = 0.01 = model.dt


@pytest.mark.unit
@pytest.mark.parametrize("model_cls", [LatticeEPM, TensorialEPM])
@pytest.mark.parametrize(
    "mode,kw",
    [
        ("startup", {"gamma_dot": 0.5}),
        ("relaxation", {"gamma": 2.0}),
        ("oscillation", {"gamma0": 0.5, "omega": 1.0}),
        ("creep", {"stress": 1.5}),
    ],
)
def test_long_intervals_are_substepped(model_cls, mode, kw):
    """A 5 s sampling gap must not become one explicit Euler step."""
    m = model_cls(L=8)
    p = np.array([m.parameters.get_value(k) for k in m.parameters.keys()])
    dense = np.asarray(m.model_function(_DENSE_GRID, p, test_mode=mode, **kw))
    sparse = np.asarray(m.model_function(_SPARSE_GRID, p, test_mode=mode, **kw))
    ref = np.interp(_SPARSE_GRID, _DENSE_GRID, dense)
    np.testing.assert_allclose(sparse, ref, rtol=1e-6, atol=1e-9)
    pred = np.asarray(
        m.predict(_SPARSE_GRID, test_mode=mode, smooth=True, seed=42, **kw).y
    )
    np.testing.assert_allclose(pred, sparse, rtol=1e-6, atol=1e-9)


@pytest.mark.unit
@pytest.mark.parametrize("model_cls", [LatticeEPM, TensorialEPM])
def test_creep_schedule_is_a_function_of_time_only(model_cls):
    """Fresh model (no fit cache): eager and traced-time creep agree."""
    m = model_cls(L=8)
    p = jnp.asarray([m.parameters.get_value(k) for k in m.parameters.keys()])
    t = np.concatenate([[0.0], np.geomspace(0.01, 2.0, 15)])
    eager = m.model_function(t, p, test_mode="creep", stress=1.5)
    traced = jax.jit(
        lambda tt, q: m.model_function(tt, q, test_mode="creep", stress=1.5)
    )(jnp.asarray(t), p)
    np.testing.assert_allclose(np.asarray(traced), np.asarray(eager), rtol=1e-12)


@pytest.mark.unit
def test_transient_bayesian_reverse_mode_is_opt_in():
    """Reverse-mode NUTS stays available on request for a transient protocol."""
    m = LatticeEPM(L=4)
    t = np.array([0.0, 0.05, 0.5, 1.0])
    y = np.asarray(m.predict(t, test_mode="relaxation", gamma=0.5, smooth=True).y)
    result = m.fit_bayesian(
        t,
        y,
        test_mode="relaxation",
        gamma=0.5,
        num_warmup=2,
        num_samples=2,
        num_chains=1,
        forward_mode_differentiation=False,
    )
    assert np.all(np.isfinite(np.asarray(result.posterior_samples["mu"])))


class _NutsBuilt(Exception):
    pass


def _nuts_kwargs(monkeypatch, m, t, y, **kw):
    """kwargs fit_bayesian hands to numpyro NUTS (construction is aborted)."""
    import numpyro.infer

    seen = {}

    def fake_nuts(model, **nuts_kwargs):
        seen.update(nuts_kwargs)
        raise _NutsBuilt

    monkeypatch.setattr(numpyro.infer, "NUTS", fake_nuts)
    with pytest.raises(_NutsBuilt):
        m.fit_bayesian(t, y, num_warmup=2, num_samples=2, num_chains=1, **kw)
    return seen


@pytest.mark.unit
@pytest.mark.parametrize("model_cls", [LatticeEPM, TensorialEPM])
@pytest.mark.parametrize(
    "mode,kw",
    [
        ("startup", {"gamma_dot": 0.5}),
        ("relaxation", {"gamma": 0.5}),
        ("creep", {"stress": 1.5}),
        ("oscillation", {"gamma0": 0.1, "omega": 2.0}),
    ],
)
def test_transient_nuts_defaults_to_forward_mode(monkeypatch, model_cls, mode, kw):
    """Reverse mode through every substep stores n_substeps x L^2 residuals
    (tens of GB for long records); the transient NUTS default is forward mode,
    and an explicit choice wins."""
    m = model_cls(L=4)
    t = np.array([0.0, 0.05, 0.5, 1.0])
    y = np.ones_like(t)
    seen = _nuts_kwargs(monkeypatch, m, t, y, test_mode=mode, **kw)
    assert seen.get("forward_mode_differentiation") is True
    seen = _nuts_kwargs(
        monkeypatch, m, t, y, test_mode=mode, forward_mode_differentiation=False, **kw
    )
    assert not seen.get("forward_mode_differentiation", False)
    for key in kw:
        assert key not in seen


@pytest.mark.unit
def test_flow_curve_nuts_keeps_reverse_mode(monkeypatch):
    m = LatticeEPM(L=4)
    g = np.logspace(-1, 0, 3)
    seen = _nuts_kwargs(monkeypatch, m, g, g, test_mode="flow_curve")
    assert not seen.get("forward_mode_differentiation", False)


@pytest.mark.unit
def test_forward_gradient_memory_is_bounded_on_long_records():
    """The NUTS gradient route (forward mode) on 1e5 substeps of a 16x16
    lattice compiles to O(L^2) temporaries, not O(n_substeps L^2) (the
    reverse-mode route needs about 2.5 GB here)."""
    m = LatticeEPM(L=16)
    p = jnp.asarray([m.parameters.get_value(k) for k in m.parameters.keys()])
    t = jnp.asarray(np.concatenate([[0.0], np.logspace(-2, 3, 30)]))

    def loss(q):
        return jnp.sum(m.model_function(t, q, test_mode="relaxation", gamma=0.1))

    compiled = jax.jit(jax.jacfwd(loss)).lower(p).compile()
    assert compiled.memory_analysis().temp_size_in_bytes < 50e6


@pytest.mark.unit
@pytest.mark.parametrize("model_cls", [LatticeEPM, TensorialEPM])
@pytest.mark.parametrize(
    "mode,kw,canonical",
    [
        ("relaxation", {"gamma": 0.5}, {"gamma": 0.5}),
        ("relaxation", {"strain": 0.5}, {"gamma": 0.5}),
        ("creep", {"stress": 1.5}, {"stress": 1.5}),
        ("creep", {"sigma_applied": 1.5}, {"stress": 1.5}),
        ("startup", {"gamma_dot": 0.5}, {"gamma_dot": 0.5}),
    ],
)
def test_fit_bayesian_protocol_inputs_match_predict(model_cls, mode, kw, canonical):
    """fit_bayesian accepts the protocol inputs (and aliases) that fit and
    predict accept, and the likelihood's forward model sees the same inputs
    as predict."""
    m = model_cls(L=4)
    t = np.array([0.0, 0.05, 0.5, 1.0])
    y = np.asarray(m.predict(t, test_mode=mode, smooth=True, seed=42, **kw).y)
    calls = []
    original = m.model_function

    def spy(X, params, test_mode=None, **protocol_kwargs):
        calls.append(protocol_kwargs)
        return original(X, params, test_mode=test_mode, **protocol_kwargs)

    m.model_function = spy
    m.fit_bayesian(
        t, y, test_mode=mode, num_warmup=2, num_samples=2, num_chains=1, **kw
    )
    del m.model_function
    assert calls
    p = jnp.asarray([m.parameters.get_value(k) for k in m.parameters.keys()])
    ref = np.asarray(m.predict(t, test_mode=mode, smooth=True, seed=42, **canonical).y)
    got = np.asarray(original(t, p, test_mode=mode, **calls[-1]))
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("model_cls", [LatticeEPM, TensorialEPM])
@pytest.mark.parametrize(
    "mode,kw",
    [
        ("startup", {"gamma_dot": 0.5}),
        ("relaxation", {"gamma": 2.0}),
        ("creep", {"stress": 1.5}),
    ],
)
@pytest.mark.parametrize(
    "t", [np.linspace(0.0, 0.1, 11), _SPARSE_GRID], ids=["uniform", "long_gap"]
)
def test_model_function_reverse_mode_matches_forward_mode(model_cls, mode, kw, t):
    """jax.grad (NUTS default) works on concrete time grids and agrees with
    jax.jacfwd and central differences."""
    m = model_cls(L=8)
    p = jnp.asarray([m.parameters.get_value(k) for k in m.parameters.keys()])

    def loss(q):
        return jnp.sum(m.model_function(t, q, test_mode=mode, **kw))

    g_rev = np.asarray(jax.grad(loss)(p))
    g_fwd = np.asarray(jax.jacfwd(loss)(p))
    np.testing.assert_allclose(g_rev, g_fwd, rtol=1e-8, atol=1e-10)
    i, h = 0, 1e-6  # mu
    e = jnp.zeros_like(p).at[i].set(h)
    fd = (float(loss(p + e)) - float(loss(p - e))) / (2 * h)
    np.testing.assert_allclose(g_rev[i], fd, rtol=1e-4, atol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize("model_cls", [LatticeEPM, TensorialEPM])
def test_transient_bayesian_with_jit_model_args(model_cls):
    """With jit_model_args=True the times are traced inside NUTS, so the
    substep count is data dependent and NUTS must use forward-mode AD."""
    m = model_cls(L=4)
    t = np.array([0.0, 0.05, 0.5, 1.0])
    y = np.asarray(m.predict(t, test_mode="relaxation", gamma=0.5, smooth=True).y)
    result = m.fit_bayesian(
        t,
        y,
        test_mode="relaxation",
        gamma=0.5,
        num_warmup=2,
        num_samples=2,
        num_chains=1,
        jit_model_args=True,
    )
    assert np.all(np.isfinite(np.asarray(result.posterior_samples["mu"])))


@pytest.mark.unit
@pytest.mark.parametrize("model_cls", [LatticeEPM, TensorialEPM])
def test_parameter_gradient_with_traced_time(model_cls):
    """With t passed as a jit argument the parameter gradient is available in
    forward mode and equals the concrete-time reverse-mode gradient."""
    m = model_cls(L=8)
    p = jnp.asarray([m.parameters.get_value(k) for k in m.parameters.keys()])
    t = np.asarray(_SPARSE_GRID)

    def loss(q, tt):
        return jnp.sum(m.model_function(tt, q, test_mode="startup", gamma_dot=0.5))

    g_traced = jax.jit(jax.jacfwd(loss))(p, jnp.asarray(t))
    g_concrete = jax.grad(loss)(p, t)
    np.testing.assert_allclose(
        np.asarray(g_traced), np.asarray(g_concrete), rtol=1e-8, atol=1e-10
    )
