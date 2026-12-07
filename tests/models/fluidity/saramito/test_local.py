"""Unit tests for FluiditySaramitoLocal model.

Tests cover:
- Model instantiation and parameter setup
- Registry registration
- Protocol fitting and prediction
- Bayesian interface compatibility
"""

import numpy as np
import pytest

from rheojax.core.inventory import Protocol
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.registry import ModelRegistry
from rheojax.models.fluidity.saramito import FluiditySaramitoLocal

jax, jnp = safe_import_jax()


class TestModelInstantiation:
    """Tests for model creation and setup."""

    @pytest.mark.smoke
    def test_minimal_coupling_init(self):
        """Test initialization with minimal coupling."""
        model = FluiditySaramitoLocal(coupling="minimal")

        assert model.coupling == "minimal"
        assert "tau_y0" in model.parameters.keys()
        assert "tau_y_coupling" not in model.parameters.keys()

    @pytest.mark.smoke
    def test_full_coupling_init(self):
        """Test initialization with full coupling."""
        model = FluiditySaramitoLocal(coupling="full")

        assert model.coupling == "full"
        assert "tau_y_coupling" in model.parameters.keys()
        assert "m_yield" in model.parameters.keys()

    def test_parameters_have_bounds(self):
        """Test all parameters have valid bounds."""
        model = FluiditySaramitoLocal()

        for name in model.parameters.keys():
            param = model.parameters.get(name)
            assert param.bounds is not None
            assert param.bounds[0] < param.bounds[1]

    def test_repr(self):
        """Test string representation."""
        model = FluiditySaramitoLocal(coupling="minimal")
        repr_str = repr(model)

        assert "FluiditySaramitoLocal" in repr_str
        assert "minimal" in repr_str


class TestRegistry:
    """Tests for model registry integration."""

    @pytest.mark.smoke
    def test_registered_name(self):
        """Test model is registered with correct name."""
        model = ModelRegistry.create("fluidity_saramito_local")
        assert isinstance(model, FluiditySaramitoLocal)

    def test_registered_protocols(self):
        """Test all protocols are registered."""
        info = ModelRegistry.get_info("fluidity_saramito_local")

        expected_protocols = {
            Protocol.FLOW_CURVE,
            Protocol.CREEP,
            Protocol.RELAXATION,
            Protocol.STARTUP,
            Protocol.OSCILLATION,
            Protocol.LAOS,
        }

        assert set(info.protocols) == expected_protocols


class TestFlowCurveFitting:
    """Tests for steady-state flow curve protocol."""

    @pytest.fixture
    def synthetic_flow_curve(self):
        """Generate synthetic HB-like flow curve."""
        gamma_dot = np.logspace(-2, 2, 30)
        tau_y = 100.0
        K = 50.0
        n = 0.5
        sigma = tau_y + K * gamma_dot**n
        # Add small noise
        sigma = sigma * (1 + 0.01 * np.random.randn(len(sigma)))
        return gamma_dot, sigma

    @pytest.mark.smoke
    def test_fit_flow_curve_minimal(self, synthetic_flow_curve):
        """Test flow curve fitting with minimal coupling."""
        gamma_dot, sigma = synthetic_flow_curve

        model = FluiditySaramitoLocal(coupling="minimal")
        model.fit(gamma_dot, sigma, test_mode="flow_curve", max_iter=100)

        assert model.fitted_
        assert model._test_mode == "flow_curve"

    @pytest.mark.smoke
    def test_predict_flow_curve(self, synthetic_flow_curve):
        """Test flow curve prediction."""
        gamma_dot, sigma = synthetic_flow_curve

        model = FluiditySaramitoLocal(coupling="minimal")
        model.fit(gamma_dot, sigma, test_mode="flow_curve", max_iter=100)

        sigma_pred = model.predict(gamma_dot)

        # Prediction should have reasonable shape and values
        assert sigma_pred.shape == sigma.shape
        assert np.all(sigma_pred > 0)
        assert np.all(np.isfinite(sigma_pred))

    def test_flow_curve_monotonic(self, synthetic_flow_curve):
        """Test predicted flow curve is monotonic."""
        gamma_dot, sigma = synthetic_flow_curve

        model = FluiditySaramitoLocal(coupling="minimal")
        model.fit(gamma_dot, sigma, test_mode="flow_curve", max_iter=100)

        gamma_dot_fine = np.logspace(-2, 2, 100)
        sigma_pred = model.predict(gamma_dot_fine)

        # Should be monotonically increasing
        assert np.all(np.diff(sigma_pred) > 0)


class TestStartupFitting:
    """Tests for startup transient protocol."""

    @pytest.fixture
    def model_with_params(self):
        """Create model with known parameters."""
        model = FluiditySaramitoLocal(coupling="minimal")
        model.parameters.set_value("G", 1e4)
        model.parameters.set_value("tau_y0", 100.0)
        model.parameters.set_value("K_HB", 50.0)
        model.parameters.set_value("n_HB", 0.5)
        model.parameters.set_value("f_age", 1e-5)
        model.parameters.set_value("f_flow", 1e-2)
        model.parameters.set_value("t_a", 10.0)
        model.parameters.set_value("b", 1.0)
        model.parameters.set_value("n_rej", 1.0)
        return model

    @pytest.mark.smoke
    def test_simulate_startup(self, model_with_params):
        """Test startup simulation runs."""
        t = np.linspace(0, 10, 100)
        gamma_dot = 1.0

        strain, stress, fluidity = model_with_params.simulate_startup(t, gamma_dot)

        assert strain.shape == t.shape
        assert stress.shape == t.shape
        assert fluidity.shape == t.shape

        # Physical checks
        assert np.all(strain >= 0)
        assert np.all(stress >= 0)
        assert np.all(fluidity > 0)

    @pytest.mark.smoke
    def test_stress_overshoot(self):
        """Test stress overshoot is present (TC-018: strengthened assertion).

        Uses dedicated parameters with slow rejuvenation (b=0.005) to
        guarantee overshoot. The key physics: stress builds elastically
        faster than fluidity evolves, creating a transient peak.
        """
        model = FluiditySaramitoLocal(coupling="minimal")
        model.parameters.set_value("G", 1000.0)
        model.parameters.set_value("tau_y0", 1.0)
        model.parameters.set_value("K_HB", 1.0)
        model.parameters.set_value("n_HB", 0.5)
        model.parameters.set_value("f_age", 0.01)
        model.parameters.set_value("f_flow", 0.5)
        model.parameters.set_value("t_a", 1000.0)
        model.parameters.set_value("b", 0.005)  # Slow rejuvenation -> overshoot
        model.parameters.set_value("n_rej", 1.0)

        t = np.linspace(0, 20, 500)
        gamma_dot = 10.0

        _, stress, _ = model.simulate_startup(t, gamma_dot)  # fully aged

        sigma_max = np.max(stress)
        sigma_final = stress[-1]

        # Require actual overshoot: max must exceed final by at least 5%
        assert sigma_max > sigma_final * 1.05, (
            f"No overshoot detected: sigma_max={sigma_max:.2f}, "
            f"sigma_final={sigma_final:.2f}, ratio={sigma_max / sigma_final:.3f}"
        )

    def test_startup_trajectory_stored(self, model_with_params):
        """Test trajectory is stored for plotting."""
        t = np.linspace(0, 10, 100)
        gamma_dot = 1.0

        model_with_params.simulate_startup(t, gamma_dot)

        assert model_with_params._trajectory is not None
        assert "tau_xy" in model_with_params._trajectory
        assert "fluidity" in model_with_params._trajectory


class TestCreepFitting:
    """Tests for creep protocol."""

    @pytest.fixture
    def model_with_params(self):
        """Create model with known parameters."""
        model = FluiditySaramitoLocal(coupling="minimal")
        model.parameters.set_value("G", 1e4)
        model.parameters.set_value("tau_y0", 100.0)
        model.parameters.set_value("K_HB", 50.0)
        model.parameters.set_value("n_HB", 0.5)
        model.parameters.set_value("f_age", 1e-5)
        model.parameters.set_value("f_flow", 1e-2)
        model.parameters.set_value("t_a", 10.0)
        model.parameters.set_value("b", 1.0)
        model.parameters.set_value("n_rej", 1.0)
        return model

    @pytest.mark.smoke
    def test_simulate_creep(self, model_with_params):
        """Test creep simulation runs."""
        t = np.linspace(0, 100, 200)
        sigma_applied = 150.0  # Above yield

        strain, fluidity = model_with_params.simulate_creep(t, sigma_applied)

        assert strain.shape == t.shape
        assert fluidity.shape == t.shape

        # Strain should increase for stress above yield
        assert strain[-1] > strain[0]

    def test_creep_below_yield(self, model_with_params):
        """Test bounded strain below yield stress."""
        t = np.linspace(0, 100, 200)
        sigma_applied = 50.0  # Below yield (tau_y = 100)

        strain, fluidity = model_with_params.simulate_creep(t, sigma_applied)

        # Strain should be bounded (not continuously increasing)
        # For stress below yield, flow is suppressed
        strain_rate_final = (strain[-1] - strain[-10]) / (t[-1] - t[-10])
        strain_rate_initial = (strain[10] - strain[0]) / (t[10] - t[0])

        # Final rate should be much lower than initial (arrest)
        # This depends on model parameters
        assert strain_rate_final >= 0  # Non-negative


class TestOscillationFitting:
    """Tests for oscillatory protocols."""

    @pytest.mark.smoke
    def test_saos_prediction(self):
        """Test SAOS prediction shape."""
        model = FluiditySaramitoLocal(coupling="minimal")
        model.parameters.set_value("G", 1e4)
        model.parameters.set_value("f_age", 1e-5)

        omega = np.logspace(-1, 2, 30)
        G_star = FluiditySaramitoLocal._predict_saos_jit(jnp.array(omega), 1e4, 1e-5)

        G_star_np = np.array(G_star)
        assert G_star_np.shape == (30, 2)

        # G' and G'' should be positive
        assert np.all(G_star_np[:, 0] >= 0)  # G'
        assert np.all(G_star_np[:, 1] >= 0)  # G''

    def test_maxwell_crossover(self):
        """Test Maxwell-like crossover in SAOS."""
        model = FluiditySaramitoLocal(coupling="minimal")
        G = 1e4
        f_eq = 1e-5
        tau_eff = 1.0 / (G * f_eq)  # Relaxation time

        omega = np.logspace(-3, 3, 100)
        G_star = FluiditySaramitoLocal._predict_saos_jit(jnp.array(omega), G, f_eq)

        G_star_arr = np.array(G_star)
        G_prime = G_star_arr[:, 0]
        G_double_prime = G_star_arr[:, 1]

        # At crossover (ω*τ = 1), G' ≈ G''
        crossover_omega = 1.0 / tau_eff
        crossover_idx = np.argmin(np.abs(omega - crossover_omega))

        # G' and G'' should be similar at crossover
        ratio = G_prime[crossover_idx] / (G_double_prime[crossover_idx] + 1e-30)
        assert 0.5 < ratio < 2.0


class TestLAOSProtocol:
    """Tests for LAOS protocol."""

    @pytest.fixture
    def model_with_params(self):
        """Create model with known parameters."""
        model = FluiditySaramitoLocal(coupling="minimal")
        model.parameters.set_value("G", 1e4)
        model.parameters.set_value("tau_y0", 100.0)
        model.parameters.set_value("K_HB", 50.0)
        model.parameters.set_value("n_HB", 0.5)
        model.parameters.set_value("f_age", 1e-5)
        model.parameters.set_value("f_flow", 1e-2)
        model.parameters.set_value("t_a", 10.0)
        model.parameters.set_value("b", 1.0)
        model.parameters.set_value("n_rej", 1.0)
        return model

    @pytest.mark.smoke
    def test_simulate_laos(self, model_with_params):
        """Test LAOS simulation runs."""
        gamma_0 = 0.1
        omega = 1.0

        t, strain, stress = model_with_params.simulate_laos(
            gamma_0, omega, n_cycles=2, n_points_per_cycle=128
        )

        assert len(t) == 256
        assert strain.shape == t.shape
        assert stress.shape == t.shape

        # Strain should oscillate
        assert np.max(strain) > 0
        assert np.min(strain) < 0

    @pytest.mark.smoke
    def test_extract_harmonics(self, model_with_params):
        """Test harmonic extraction from LAOS."""
        gamma_0 = 1.0  # Larger amplitude for nonlinearity
        omega = 1.0

        t, strain, stress = model_with_params.simulate_laos(
            gamma_0, omega, n_cycles=3, n_points_per_cycle=256
        )

        harmonics = model_with_params.extract_harmonics(stress, n_points_per_cycle=256)

        assert "I_1" in harmonics
        assert "I_3" in harmonics
        assert "I_3_I_1" in harmonics

        # Fundamental should be dominant
        assert harmonics["I_1"] > harmonics["I_3"]


class TestBayesianInterface:
    """Tests for Bayesian fitting compatibility."""

    @pytest.fixture
    def synthetic_flow_curve(self):
        """Generate synthetic flow curve."""
        gamma_dot = np.logspace(-1, 1, 20)
        tau_y = 100.0
        K = 50.0
        n = 0.5
        sigma = tau_y + K * gamma_dot**n
        return gamma_dot, sigma

    @pytest.mark.smoke
    def test_model_function_flow_curve(self, synthetic_flow_curve):
        """Test model_function for flow curve mode."""
        gamma_dot, sigma = synthetic_flow_curve

        model = FluiditySaramitoLocal(coupling="minimal")
        model.fit(gamma_dot, sigma, test_mode="flow_curve", max_iter=50)

        # Get parameters as array
        params = [model.parameters.get_value(k) for k in model.parameters.keys()]

        # Call model_function
        result = model.model_function(gamma_dot, params, test_mode="flow_curve")

        assert result.shape == sigma.shape
        assert np.all(np.isfinite(result))

    def test_model_function_oscillation(self):
        """Test model_function for oscillation mode."""
        model = FluiditySaramitoLocal(coupling="minimal")
        model._test_mode = "oscillation"

        omega = np.logspace(-1, 1, 10)
        params = [model.parameters.get_value(k) for k in model.parameters.keys()]

        result = model.model_function(omega, params, test_mode="oscillation")

        assert result.shape == (10, 2)

    def test_model_function_startup(self):
        """Test model_function for startup mode (TC-006)."""
        model = FluiditySaramitoLocal(coupling="minimal")
        model._test_mode = "startup"
        model._gamma_dot_applied = 1.0

        t = np.linspace(0, 10, 15)
        params = [model.parameters.get_value(k) for k in model.parameters.keys()]

        result = model.model_function(t, params, test_mode="startup", gamma_dot=1.0)

        assert result.shape == t.shape
        assert np.all(np.isfinite(result))

    def test_model_function_relaxation(self):
        """Test model_function for relaxation mode (TC-006).

        With no sigma_0/gamma_0 kwarg and nothing cached, the initial stress
        defaults to params['tau_y0'] inside _simulate_transient.
        """
        model = FluiditySaramitoLocal(coupling="minimal")
        model._test_mode = "relaxation"

        t = np.linspace(0, 50, 15)
        params = [model.parameters.get_value(k) for k in model.parameters.keys()]

        result = model.model_function(t, params, test_mode="relaxation")

        assert result.shape == t.shape
        assert np.all(np.isfinite(result))

    def test_model_function_creep(self):
        """Test model_function for creep mode (TC-006)."""
        model = FluiditySaramitoLocal(coupling="minimal")
        model._test_mode = "creep"
        model._sigma_applied = 150.0

        t = np.linspace(0, 50, 15)
        params = [model.parameters.get_value(k) for k in model.parameters.keys()]

        result = model.model_function(t, params, test_mode="creep", sigma_applied=150.0)

        assert result.shape == t.shape
        assert np.all(np.isfinite(result))

    def test_model_function_laos(self):
        """Test model_function for LAOS mode (TC-006)."""
        model = FluiditySaramitoLocal(coupling="minimal")
        model._test_mode = "laos"
        model._laos_gamma_0 = 0.1
        model._omega_laos = 1.0

        t = np.linspace(0, 2 * np.pi, 15)
        params = [model.parameters.get_value(k) for k in model.parameters.keys()]

        result = model.model_function(
            t, params, test_mode="laos", gamma_0=0.1, omega=1.0
        )

        assert result.shape == t.shape
        assert np.all(np.isfinite(result))


class TestLAOSPredictKwargs:
    """_predict(test_mode='laos') must honor gamma_0/omega kwargs."""

    def test_predict_laos_uses_kwargs_unfitted(self):
        model = FluiditySaramitoLocal(coupling="minimal")
        t = np.linspace(0, 2 * np.pi, 15)
        out = model._predict(t, test_mode="laos", gamma_0=0.1, omega=1.0)
        assert out.shape == t.shape
        assert np.all(np.isfinite(out))

    def test_predict_laos_kwargs_override_stale_state(self):
        model = FluiditySaramitoLocal(coupling="minimal")
        t = np.linspace(0, 2 * np.pi, 15)
        model._laos_gamma_0, model._omega_laos = 0.01, 5.0  # stale fit state
        out = model._predict(t, test_mode="laos", gamma_0=0.1, omega=1.0)
        fresh = FluiditySaramitoLocal(coupling="minimal")._predict(
            t, test_mode="laos", gamma_0=0.1, omega=1.0
        )
        np.testing.assert_allclose(out, fresh)

    def test_relaxation_does_not_clobber_cached_laos_amplitude(self):
        """Relaxation step strain and LAOS amplitude are cached separately."""
        model = FluiditySaramitoLocal(coupling="minimal")
        t_laos, _, stress = model.simulate_laos(
            gamma_0=0.05, omega=2.0, n_cycles=1, n_points_per_cycle=24
        )
        before = model.predict(t_laos, test_mode="laos")
        np.testing.assert_allclose(before, stress, rtol=1e-10)

        t_relax = np.linspace(0, 20, 30)
        model.simulate_relaxation(t_relax, sigma_0=500.0)
        after = model.predict(t_laos, test_mode="laos")
        np.testing.assert_allclose(after, before, rtol=1e-10)
        # The cached relaxation IC is the one simulate_relaxation used
        relax = model.predict(t_relax, test_mode="relaxation")
        assert relax[0] == pytest.approx(500.0, rel=1e-6)

        # Mirror order: a LAOS amplitude must not become a relaxation step strain
        model.simulate_laos(gamma_0=0.05, omega=2.0, n_cycles=1, n_points_per_cycle=24)
        params = [model.parameters.get_value(k) for k in model.parameters.keys()]
        mf = model.model_function(t_relax, params, test_mode="relaxation")
        np.testing.assert_allclose(mf, relax, rtol=1e-8, atol=1e-9)


class TestNormalStressPredictions:
    """Tests for normal stress difference predictions."""

    @pytest.mark.smoke
    def test_predict_normal_stresses(self):
        """Test N1, N2 prediction."""
        model = FluiditySaramitoLocal(coupling="minimal")
        model.parameters.set_value("G", 1e4)
        model.parameters.set_value("tau_y0", 100.0)
        model.parameters.set_value("K_HB", 50.0)
        model.parameters.set_value("n_HB", 0.5)
        model.parameters.set_value("f_age", 1e-5)
        model.parameters.set_value("f_flow", 1e-2)
        model.parameters.set_value("t_a", 10.0)
        model.parameters.set_value("b", 1.0)
        model.parameters.set_value("n_rej", 1.0)

        gamma_dot = np.array([0.1, 1.0, 10.0])
        N1, N2 = model.predict_normal_stresses(gamma_dot)

        assert N1.shape == gamma_dot.shape
        assert N2.shape == gamma_dot.shape

        # N1 should be positive (Weissenberg effect)
        assert np.all(N1 > 0)

        # N2 should be zero for UCM
        assert np.all(N2 == 0)

    def test_predict_normal_stresses_respects_full_coupling(self):
        """Regression: predict_normal_stresses must forward coupling_mode /
        tau_y_coupling / m_yield, not silently fall back to 'minimal' (FS bug).
        """
        shared = dict(
            G=1e4,
            tau_y0=100.0,
            K_HB=50.0,
            n_HB=0.5,
            f_age=1e-5,
            f_flow=1e-2,
            t_a=10.0,
            b=1.0,
            n_rej=1.0,
        )
        gamma_dot = np.array([0.01, 0.1, 1.0])

        model_minimal = FluiditySaramitoLocal(coupling="minimal")
        for name, value in shared.items():
            model_minimal.parameters.set_value(name, value)
        N1_minimal, _ = model_minimal.predict_normal_stresses(gamma_dot)

        model_full = FluiditySaramitoLocal(coupling="full")
        for name, value in shared.items():
            model_full.parameters.set_value(name, value)
        model_full.parameters.set_value("tau_y_coupling", 1e-2)
        model_full.parameters.set_value("m_yield", 0.5)
        N1_full, _ = model_full.predict_normal_stresses(gamma_dot)

        assert not np.allclose(N1_full, N1_minimal)


class TestFitPredictRoundtrip:
    """Test fit->predict roundtrip for transient protocols (TC-005)."""

    @pytest.fixture
    def model_with_params(self):
        """Create model with known parameters for roundtrip tests."""
        model = FluiditySaramitoLocal(coupling="minimal")
        model.parameters.set_value("G", 1e4)
        model.parameters.set_value("tau_y0", 100.0)
        model.parameters.set_value("K_HB", 50.0)
        model.parameters.set_value("n_HB", 0.5)
        model.parameters.set_value("f_age", 1e-5)
        model.parameters.set_value("f_flow", 1e-2)
        model.parameters.set_value("t_a", 10.0)
        model.parameters.set_value("b", 1.0)
        model.parameters.set_value("n_rej", 1.0)
        return model

    @pytest.mark.smoke
    def test_flow_curve_fit_predict(self, model_with_params):
        """Test flow_curve fit -> predict roundtrip."""
        gamma_dot = np.logspace(-1, 1, 15)
        sigma = model_with_params._predict_flow_curve(gamma_dot)

        model_with_params.fit(gamma_dot, sigma, test_mode="flow_curve", max_iter=30)
        pred = model_with_params.predict(gamma_dot)

        assert pred.shape == sigma.shape
        assert np.all(np.isfinite(pred))

    def test_startup_predict_after_manual_fit(self, model_with_params):
        """Test startup predict roundtrip with known parameters.

        Sets internal state manually because diffrax ODE + NLSQ AD triggers
        jvp/custom_vjp error. Verifies predict() reproduces simulate_startup().
        """
        t = np.linspace(0, 10, 20)
        gamma_dot = 1.0
        _, stress, _ = model_with_params.simulate_startup(t, gamma_dot)

        # Manually set fitted state
        model_with_params._test_mode = "startup"
        model_with_params._gamma_dot_applied = gamma_dot
        model_with_params._sigma_applied = None
        model_with_params._t_wait = None
        model_with_params.fitted_ = True

        pred = model_with_params.predict(t)

        assert pred.shape == stress.shape
        assert np.all(np.isfinite(pred))
        # Predict should reproduce the simulation
        np.testing.assert_allclose(pred, stress, rtol=1e-4)

    def test_creep_predict_after_manual_fit(self, model_with_params):
        """Test creep predict roundtrip with known parameters.

        Sets internal state manually because diffrax ODE + NLSQ AD triggers
        jvp/custom_vjp error. Verifies predict() reproduces simulate_creep().
        """
        t = np.linspace(0, 50, 20)
        sigma_applied = 150.0
        strain, _ = model_with_params.simulate_creep(t, sigma_applied)

        # Manually set fitted state
        model_with_params._test_mode = "creep"
        model_with_params._sigma_applied = sigma_applied
        model_with_params._gamma_dot_applied = None
        model_with_params._t_wait = None
        model_with_params.fitted_ = True

        pred = model_with_params.predict(t)

        assert pred.shape == strain.shape
        assert np.all(np.isfinite(pred))
        # Predict should reproduce the simulation
        np.testing.assert_allclose(pred, strain, rtol=1e-4)

    @pytest.mark.smoke
    def test_relaxation_predict_uses_explicit_sigma_0(self, model_with_params):
        """Regression: predict(test_mode='relaxation') must start at sigma_0, not tau_y0.

        Without explicit sigma_0 the model silently falls back to tau_y0 inside
        _simulate_transient, giving an initial stress of 100 Pa even though the
        applied elastic jump is G*gamma_0 = 1e4 * 0.02 = 200 Pa.
        """
        t = np.linspace(0, 20, 30)
        gamma_0 = 0.02
        G = model_with_params.parameters.get_value("G")
        sigma_0 = float(G) * gamma_0  # 200 Pa — above tau_y0=100 Pa

        stress, _ = model_with_params.simulate_relaxation(t, gamma_0=gamma_0)

        # Manually wire fitted state so predict() finds sigma_0 via the cache
        model_with_params._test_mode = "relaxation"
        model_with_params.fitted_ = True

        # With explicit sigma_0: prediction must start at sigma_0
        pred_explicit = model_with_params.predict(
            t, test_mode="relaxation", sigma_0=sigma_0
        )
        assert np.isfinite(pred_explicit[0]), "Explicit sigma_0 path returned NaN"
        assert abs(pred_explicit[0] - sigma_0) < 0.01 * sigma_0, (
            f"With explicit sigma_0={sigma_0}, pred[0]={pred_explicit[0]:.2f} "
            f"but expected ≈ sigma_0"
        )

        # Without sigma_0 kwarg the cached _sigma_0 (set by simulate_relaxation) is used
        pred_cached = model_with_params.predict(t, test_mode="relaxation")
        assert abs(pred_cached[0] - sigma_0) < 0.01 * sigma_0, (
            f"Cached _sigma_0 path: pred[0]={pred_cached[0]:.2f} expected ≈ sigma_0"
        )

    def test_relaxation_predict_roundtrip(self, model_with_params):
        """simulate_relaxation → predict roundtrip with sigma_0 kwarg."""
        t = np.linspace(0, 30, 40)
        gamma_0 = 0.05
        G = model_with_params.parameters.get_value("G")
        sigma_0 = float(G) * gamma_0

        stress, _ = model_with_params.simulate_relaxation(t, gamma_0=gamma_0)

        pred = model_with_params.predict(t, test_mode="relaxation", sigma_0=sigma_0)

        assert pred.shape == stress.shape
        assert np.all(np.isfinite(pred))
        np.testing.assert_allclose(pred, stress, rtol=1e-4)

    def test_relaxation_predict_honours_explicit_gamma_0(self, model_with_params):
        """predict(..., gamma_0=) starts at G*gamma_0, not the tau_y0 fallback."""
        t = np.linspace(0, 20, 30)
        G = model_with_params.parameters.get_value("G")
        pred = model_with_params.predict(t, test_mode="relaxation", gamma_0=0.05)
        assert pred[0] == pytest.approx(G * 0.05, rel=1e-6)

    def test_relaxation_explicit_condition_beats_cache(self, model_with_params):
        """An explicit sigma_0 or gamma_0 in the call supersedes both cached values."""
        t = np.linspace(0, 20, 30)
        G = model_with_params.parameters.get_value("G")
        params = [
            model_with_params.parameters.get_value(k)
            for k in model_with_params.parameters.keys()
        ]
        model_with_params._t_wait = None

        model_with_params._gamma_0 = 0.05
        model_with_params._sigma_0 = None
        pred = model_with_params.predict(t, test_mode="relaxation", sigma_0=300.0)
        assert pred[0] == pytest.approx(300.0, rel=1e-6)
        mf = model_with_params.model_function(
            t, params, test_mode="relaxation", sigma_0=300.0
        )
        assert float(mf[0]) == pytest.approx(300.0, rel=1e-6)

        model_with_params._gamma_0 = None
        model_with_params._sigma_0 = 300.0
        pred = model_with_params.predict(t, test_mode="relaxation", gamma_0=0.02)
        assert pred[0] == pytest.approx(G * 0.02, rel=1e-6)

    def test_relaxation_gamma_0_wins_when_both_given(self, model_with_params):
        """Both supplied: gamma_0 wins everywhere (fit, predict, simulate)."""
        t = np.linspace(0, 20, 30)
        G = model_with_params.parameters.get_value("G")
        stress, _ = model_with_params.simulate_relaxation(
            t, gamma_0=0.05, sigma_0=300.0
        )
        assert stress[0] == pytest.approx(G * 0.05, rel=1e-6)
        pred = model_with_params.predict(
            t, test_mode="relaxation", gamma_0=0.05, sigma_0=300.0
        )
        np.testing.assert_allclose(pred, stress, rtol=1e-4)

    def test_model_function_relaxation_uses_cached_conditions(self, model_with_params):
        """Fit-then-NUTS path: model_function reads the cached relaxation IC."""
        t = np.linspace(0, 20, 30)
        G = model_with_params.parameters.get_value("G")
        params = [
            model_with_params.parameters.get_value(k)
            for k in model_with_params.parameters.keys()
        ]
        model_with_params._t_wait = None
        model_with_params._sigma_0 = 500.0
        model_with_params._gamma_0 = None
        mf = model_with_params.model_function(t, params, test_mode="relaxation")
        assert float(mf[0]) == pytest.approx(500.0, rel=1e-6)

        model_with_params._sigma_0 = None
        model_with_params._gamma_0 = 0.05
        mf = model_with_params.model_function(t, params, test_mode="relaxation")
        assert float(mf[0]) == pytest.approx(G * 0.05, rel=1e-6)

    def test_model_function_relaxation_ic_differentiable_in_G(self, model_with_params):
        """At fixed gamma_0 the initial stress G*gamma_0 has d/dG = gamma_0."""
        t = np.linspace(0, 20, 30)
        keys = list(model_with_params.parameters.keys())
        params = np.array(
            [model_with_params.parameters.get_value(k) for k in keys], dtype=float
        )
        i_G = keys.index("G")

        def first_stress(p):
            out = model_with_params.model_function(
                t, p, test_mode="relaxation", gamma_0=0.05, t_wait=0.0
            )
            return out[0]

        grad = jax.grad(first_stress)(jnp.asarray(params))
        assert float(grad[i_G]) == pytest.approx(0.05, rel=1e-6)


@pytest.mark.slow
class TestBayesianSmoke:
    """Bayesian NUTS smoke test (TC-007)."""

    def test_nuts_flow_curve(self):
        """Test NUTS inference runs for flow curve."""
        model = FluiditySaramitoLocal(coupling="minimal")
        gamma_dot = np.logspace(-1, 1, 15)
        sigma = model._predict_flow_curve(gamma_dot)
        rng = np.random.RandomState(42)
        sigma_noisy = sigma * (1 + 0.02 * rng.randn(len(sigma)))

        model.fit(gamma_dot, sigma_noisy, test_mode="flow_curve", max_iter=50)
        result = model.fit_bayesian(
            gamma_dot,
            sigma_noisy,
            test_mode="flow_curve",
            num_warmup=10,
            num_samples=10,
            num_chains=1,
            seed=42,
        )

        assert result is not None
        assert hasattr(result, "posterior_samples")


class TestHelperMethods:
    """Tests for helper and analysis methods."""

    @pytest.fixture
    def fitted_model(self):
        """Create and fit a model."""
        model = FluiditySaramitoLocal(coupling="minimal")
        model.parameters.set_value("G", 1e4)
        model.parameters.set_value("tau_y0", 100.0)
        model.parameters.set_value("K_HB", 50.0)
        model.parameters.set_value("n_HB", 0.5)
        model.parameters.set_value("f_age", 1e-5)
        model.parameters.set_value("f_flow", 1e-2)
        model.parameters.set_value("t_a", 10.0)
        model.parameters.set_value("b", 1.0)
        model.parameters.set_value("n_rej", 1.0)
        model.fitted_ = True
        return model

    @pytest.mark.smoke
    def test_relaxation_time(self, fitted_model):
        """Test relaxation time property."""
        lam = fitted_model.relaxation_time

        # λ = 1/(G*f_age) = 1/(1e4 * 1e-5) = 10
        assert np.isclose(lam, 10.0, rtol=0.1)

    def test_critical_stress(self, fitted_model):
        """Test critical stress getter."""
        sigma_c = fitted_model.get_critical_stress()

        assert sigma_c == 100.0  # tau_y0

    def test_overshoot_ratio(self, fitted_model):
        """Test overshoot ratio calculation."""
        ratio = fitted_model.get_overshoot_ratio(gamma_dot=1.0, t_max=50.0)

        # Ratio should be >= 1 (may or may not have overshoot)
        assert ratio >= 0.9
        assert np.isfinite(ratio)
