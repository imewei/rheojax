"""Tests for GiesekusMultiMode model.

Tests cover:
- Instantiation with different n_modes
- Per-mode parameter management
- SAOS predictions (multi-mode superposition)
- Flow curve predictions
- ODE-based startup simulation
- Relaxation spectrum
"""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.giesekus import GiesekusMultiMode

jax, jnp = safe_import_jax()


class TestInstantiation:
    """Tests for multi-mode instantiation."""

    @pytest.mark.smoke
    def test_default_instantiation(self):
        """Test model instantiates with default 3 modes."""
        model = GiesekusMultiMode()

        assert model.n_modes == 3
        assert model.eta_s == 0.0

    @pytest.mark.smoke
    def test_custom_n_modes(self):
        """Test instantiation with custom number of modes."""
        for n in [1, 2, 5, 10]:
            model = GiesekusMultiMode(n_modes=n)
            assert model.n_modes == n

    def test_invalid_n_modes(self):
        """Test error for invalid n_modes."""
        with pytest.raises(ValueError):
            GiesekusMultiMode(n_modes=0)

        with pytest.raises(ValueError):
            GiesekusMultiMode(n_modes=-1)

    @pytest.mark.smoke
    def test_parameter_creation(self):
        """Test parameters are created for each mode."""
        model = GiesekusMultiMode(n_modes=3)

        # Check per-mode parameters exist
        for i in range(3):
            assert f"eta_p_{i}" in model.parameters.keys()
            assert f"lambda_{i}" in model.parameters.keys()
            assert f"alpha_{i}" in model.parameters.keys()

        # Check shared solvent viscosity
        assert "eta_s" in model.parameters.keys()


class TestParameterManagement:
    """Tests for per-mode parameter management."""

    @pytest.mark.smoke
    def test_get_mode_params(self):
        """Test getting mode parameters."""
        model = GiesekusMultiMode(n_modes=3)

        params = model.get_mode_params(0)

        assert "eta_p" in params
        assert "lambda_1" in params
        assert "alpha" in params

    @pytest.mark.smoke
    def test_set_mode_params(self):
        """Test setting mode parameters."""
        model = GiesekusMultiMode(n_modes=3)

        model.set_mode_params(1, eta_p=75.0, lambda_1=5.0, alpha=0.2)

        params = model.get_mode_params(1)
        assert params["eta_p"] == 75.0
        assert params["lambda_1"] == 5.0
        assert params["alpha"] == 0.2

    def test_mode_index_bounds(self):
        """Test error for out-of-bounds mode index."""
        model = GiesekusMultiMode(n_modes=3)

        with pytest.raises(IndexError):
            model.get_mode_params(3)

        with pytest.raises(IndexError):
            model.set_mode_params(-1, eta_p=100.0)

    @pytest.mark.smoke
    def test_get_mode_arrays(self):
        """Test getting all mode parameters as arrays."""
        model = GiesekusMultiMode(n_modes=3)
        model.set_mode_params(0, eta_p=100.0, lambda_1=10.0, alpha=0.3)
        model.set_mode_params(1, eta_p=50.0, lambda_1=1.0, alpha=0.2)
        model.set_mode_params(2, eta_p=20.0, lambda_1=0.1, alpha=0.1)

        eta_p, lambda_vals, alpha = model.get_mode_arrays()

        assert len(eta_p) == 3
        assert len(lambda_vals) == 3
        assert len(alpha) == 3

        assert np.isclose(eta_p[0], 100.0)
        assert np.isclose(lambda_vals[1], 1.0)
        assert np.isclose(alpha[2], 0.1)

    def test_eta_0_property(self):
        """Test total zero-shear viscosity."""
        model = GiesekusMultiMode(n_modes=3)
        model.parameters.set_value("eta_s", 5.0)
        model.set_mode_params(0, eta_p=100.0)
        model.set_mode_params(1, eta_p=50.0)
        model.set_mode_params(2, eta_p=20.0)

        # η₀ = η_s + Σ η_p,i = 5 + 100 + 50 + 20 = 175
        assert np.isclose(model.eta_0, 175.0)


class TestSAOSPredictions:
    """Tests for multi-mode SAOS predictions."""

    @pytest.mark.smoke
    def test_predict_saos(self):
        """Test SAOS prediction."""
        model = GiesekusMultiMode(n_modes=3)

        omega = np.logspace(-2, 2, 20)
        G_prime, G_double_prime = model.predict_saos(omega)

        assert G_prime.shape == omega.shape
        assert G_double_prime.shape == omega.shape
        assert np.all(G_prime >= 0)
        assert np.all(G_double_prime >= 0)

    @pytest.mark.smoke
    def test_saos_superposition(self):
        """Test SAOS is sum of Maxwell modes."""
        model = GiesekusMultiMode(n_modes=2)
        model.set_mode_params(0, eta_p=100.0, lambda_1=10.0)
        model.set_mode_params(1, eta_p=50.0, lambda_1=1.0)
        model.parameters.set_value("eta_s", 0.0)

        omega = 1.0
        G_prime, G_double_prime = model.predict_saos(np.array([omega]))

        # Manual calculation
        G1 = 100.0 / 10.0  # = 10
        wl1 = omega * 10.0
        Gp1 = G1 * wl1**2 / (1 + wl1**2)
        Gpp1 = G1 * wl1 / (1 + wl1**2)

        G2 = 50.0 / 1.0  # = 50
        wl2 = omega * 1.0
        Gp2 = G2 * wl2**2 / (1 + wl2**2)
        Gpp2 = G2 * wl2 / (1 + wl2**2)

        expected_Gp = Gp1 + Gp2
        expected_Gpp = Gpp1 + Gpp2

        assert np.isclose(G_prime[0], expected_Gp, rtol=0.01)
        assert np.isclose(G_double_prime[0], expected_Gpp, rtol=0.01)

    def test_saos_broad_spectrum(self):
        """Test multi-mode captures broad frequency range."""
        model = GiesekusMultiMode(n_modes=5)

        # Set logarithmically spaced relaxation times
        for i in range(5):
            model.set_mode_params(i, eta_p=100.0 / (i + 1), lambda_1=10.0 ** (2 - i))

        omega = np.logspace(-3, 3, 50)
        G_prime, G_double_prime = model.predict_saos(omega)

        # Should have reasonable moduli across 6 decades
        assert np.all(G_prime > 0)
        assert np.all(G_double_prime > 0)

        # Check transitions visible
        log_omega = np.log10(omega)
        log_Gp = np.log10(G_prime)

        # G' should increase with frequency overall
        assert log_Gp[-1] > log_Gp[0]


class TestFlowCurvePredictions:
    """Tests for multi-mode flow curve predictions."""

    @pytest.mark.smoke
    def test_predict_flow_curve(self):
        """Test flow curve prediction."""
        model = GiesekusMultiMode(n_modes=3)

        gamma_dot = np.logspace(-2, 2, 20)
        sigma = model.predict_flow_curve(gamma_dot)

        assert sigma.shape == gamma_dot.shape
        assert np.all(sigma > 0)

    @pytest.mark.smoke
    def test_flow_curve_via_predict(self):
        """Test flow curve via predict() method."""
        model = GiesekusMultiMode(n_modes=3)

        gamma_dot = np.logspace(-2, 2, 20)
        sigma = model.predict(gamma_dot, test_mode="flow_curve")

        assert sigma.shape == gamma_dot.shape

    def test_flow_curve_with_viscosity(self):
        """Test flow curve with viscosity return."""
        model = GiesekusMultiMode(n_modes=3)

        gamma_dot = np.logspace(-2, 2, 20)
        sigma, eta = model.predict_flow_curve(gamma_dot, return_components=True)

        assert sigma.shape == gamma_dot.shape
        assert eta.shape == gamma_dot.shape
        assert np.all(eta > 0)

    def test_model_function_accepts_numpy_params(self):
        """model_function with a NumPy vector matches predict and the JAX path."""
        model = GiesekusMultiMode(n_modes=3)
        gamma_dot = np.logspace(-1, 1, 4)
        p_np = np.array(
            [model.parameters.get_value(k) for k in model.parameters.keys()]
        )

        y_np = model.model_function(gamma_dot, p_np, test_mode="flow_curve")
        y_jnp = model.model_function(
            gamma_dot, jnp.asarray(p_np), test_mode="flow_curve"
        )

        np.testing.assert_allclose(np.asarray(y_np), np.asarray(y_jnp), rtol=1e-12)
        np.testing.assert_allclose(
            np.asarray(y_np), model.predict_flow_curve(gamma_dot), rtol=1e-10
        )
        grads = jax.grad(
            lambda p: jnp.sum(
                model.model_function(gamma_dot, p, test_mode="flow_curve")
            )
        )(jnp.asarray(p_np))
        assert np.all(np.isfinite(np.asarray(grads)))


class TestStartupSimulation:
    """Tests for multi-mode startup simulation."""

    @pytest.mark.slow
    def test_simulate_startup(self):
        """Test startup simulation runs.

        Note: Multi-mode ODE has JIT compatibility issues with diffrax.
        Marked as slow pending investigation.
        """
        model = GiesekusMultiMode(n_modes=2)
        model.set_mode_params(0, eta_p=100.0, lambda_1=1.0, alpha=0.3)
        model.set_mode_params(1, eta_p=50.0, lambda_1=0.1, alpha=0.2)

        t = np.linspace(0, 5, 50)
        sigma = model.simulate_startup(t, gamma_dot=1.0)

        assert sigma.shape == t.shape
        assert np.all(np.isfinite(sigma))

    @pytest.mark.slow
    def test_startup_reaches_steady_state(self):
        """Test startup approaches steady state."""
        model = GiesekusMultiMode(n_modes=2)
        model.set_mode_params(0, eta_p=100.0, lambda_1=1.0, alpha=0.3)
        model.set_mode_params(1, eta_p=50.0, lambda_1=0.1, alpha=0.2)

        t = np.linspace(0, 20, 200)
        sigma = model.simulate_startup(t, gamma_dot=10.0)

        # Stress should approach steady value
        # (variance of last 10% should be small)
        final_stress = sigma[int(0.9 * len(sigma)) :]
        cv = np.std(final_stress) / np.mean(final_stress)

        assert cv < 0.05  # Less than 5% coefficient of variation

    def test_startup_full_return(self):
        """Test startup with per-mode stress return."""
        model = GiesekusMultiMode(n_modes=2)

        t = np.linspace(0, 5, 50)
        result = model.simulate_startup(t, gamma_dot=10.0, return_full=True)

        assert "t" in result
        assert "tau_xy_0" in result
        assert "tau_xy_1" in result
        assert "tau_xy_total" in result

    @pytest.mark.smoke
    def test_startup_via_predict(self):
        """Test startup via predict() with protocol kwargs."""
        model = GiesekusMultiMode(n_modes=2)
        model.set_mode_params(0, eta_p=100.0, lambda_1=1.0, alpha=0.3)
        model.set_mode_params(1, eta_p=50.0, lambda_1=0.1, alpha=0.2)

        t = np.linspace(0, 5, 50)
        sigma = model.predict(t, test_mode="startup", gamma_dot=10.0)

        assert sigma.shape == t.shape
        assert np.all(np.isfinite(sigma))
        assert np.all(sigma >= 0)


class TestRelaxationSpectrum:
    """Tests for relaxation spectrum analysis."""

    @pytest.mark.smoke
    def test_get_relaxation_spectrum(self):
        """Test discrete spectrum retrieval."""
        model = GiesekusMultiMode(n_modes=3)
        model.set_mode_params(0, eta_p=100.0, lambda_1=10.0)
        model.set_mode_params(1, eta_p=50.0, lambda_1=1.0)
        model.set_mode_params(2, eta_p=20.0, lambda_1=0.1)

        lambdas, G_i = model.get_relaxation_spectrum()

        assert len(lambdas) == 3
        assert len(G_i) == 3

        # G_i = η_p,i / λ_i
        assert np.isclose(G_i[0], 100.0 / 10.0)  # After sorting

    def test_continuous_spectrum(self):
        """Test continuous G(t) computation."""
        model = GiesekusMultiMode(n_modes=3)
        model.set_mode_params(0, eta_p=100.0, lambda_1=10.0)
        model.set_mode_params(1, eta_p=50.0, lambda_1=1.0)
        model.set_mode_params(2, eta_p=20.0, lambda_1=0.1)

        t, G_t = model.get_continuous_spectrum(n_points=100)

        assert len(t) == 100
        assert len(G_t) == 100

        # G(t) should decay
        assert G_t[0] > G_t[-1]


class TestRegistryIntegration:
    """Tests for model registry integration."""

    @pytest.mark.smoke
    def test_registry_create(self):
        """Test model creation via registry."""
        from rheojax.core.registry import ModelRegistry

        model = ModelRegistry.create("giesekus_multi")
        assert isinstance(model, GiesekusMultiMode)

        model2 = ModelRegistry.create("giesekus_multimode")
        assert isinstance(model2, GiesekusMultiMode)


class TestModelFunction:
    """Tests for model_function (Bayesian interface)."""

    @pytest.mark.smoke
    def test_model_function_saos(self):
        """Test model_function for SAOS."""
        model = GiesekusMultiMode(n_modes=2)

        # Interleaved: [eta_s, eta_p_0, lambda_0, alpha_0, eta_p_1, lambda_1, alpha_1]
        params = jnp.array([5.0, 100.0, 10.0, 0.3, 50.0, 1.0, 0.2])

        omega = jnp.logspace(-1, 1, 10)
        y = model.model_function(omega, params, test_mode="oscillation")

        assert y.shape == (len(omega), 2)  # G_prime and G_double_prime
        assert np.all(y > 0)

    @pytest.mark.smoke
    def test_model_function_matches_predict_oscillation(self):
        """Test model_function output matches predict_saos for oscillation.

        Divergence means Bayesian posteriors would be wrong.
        """
        model = GiesekusMultiMode(n_modes=2)
        model.parameters.set_value("eta_s", 5.0)
        model.set_mode_params(0, eta_p=100.0, lambda_1=10.0, alpha=0.3)
        model.set_mode_params(1, eta_p=50.0, lambda_1=1.0, alpha=0.2)

        omega = np.logspace(-2, 2, 20)

        # Interleaved: [eta_s, eta_p_0, lambda_0, alpha_0, eta_p_1, lambda_1, alpha_1]
        params = jnp.array([5.0, 100.0, 10.0, 0.3, 50.0, 1.0, 0.2])

        mf_result = np.array(
            model.model_function(omega, params, test_mode="oscillation")
        )
        G_prime, G_double_prime = model.predict_saos(omega)

        np.testing.assert_allclose(mf_result[:, 0], G_prime, rtol=1e-6)
        np.testing.assert_allclose(mf_result[:, 1], G_double_prime, rtol=1e-6)

    @pytest.mark.smoke
    def test_model_function_matches_predict_flow_curve(self):
        """Test model_function output matches predict for flow_curve."""
        model = GiesekusMultiMode(n_modes=2)
        model.parameters.set_value("eta_s", 5.0)
        model.set_mode_params(0, eta_p=100.0, lambda_1=1.0, alpha=0.3)
        model.set_mode_params(1, eta_p=50.0, lambda_1=0.1, alpha=0.2)

        gamma_dot = np.logspace(-1, 2, 20)

        # Interleaved: [eta_s, eta_p_0, lambda_0, alpha_0, eta_p_1, lambda_1, alpha_1]
        params = jnp.array([5.0, 100.0, 1.0, 0.3, 50.0, 0.1, 0.2])

        mf_result = np.array(
            model.model_function(gamma_dot, params, test_mode="flow_curve")
        )
        predict_result = np.array(model.predict(gamma_dot, test_mode="flow_curve"))

        np.testing.assert_allclose(mf_result, predict_result, rtol=1e-6)

    @pytest.mark.unit
    def test_model_function_unknown_test_mode_raises(self):
        """An unrecognized test_mode must raise, not silently substitute
        oscillation predictions for whatever protocol was actually asked
        for (the project's no-silent-data-loss principle)."""
        model = GiesekusMultiMode(n_modes=2)
        params = jnp.array([5.0, 100.0, 10.0, 0.3, 50.0, 1.0, 0.2])
        x = jnp.logspace(-1, 1, 10)

        with pytest.raises(ValueError, match="Unknown test_mode"):
            model.model_function(x, params, test_mode="not_a_real_mode")

    @pytest.mark.unit
    def test_unknown_test_mode_message_lists_only_supported(self):
        """Error message must not advertise modes the model rejects."""
        model = GiesekusMultiMode(n_modes=2)
        params = jnp.array([5.0, 100.0, 10.0, 0.3, 50.0, 1.0, 0.2])
        x = jnp.logspace(-1, 1, 10)

        with pytest.raises(ValueError) as exc:
            model.model_function(x, params, test_mode="laos")
        msg = str(exc.value)
        for bad in ("relaxation", "creep", "laos."):
            assert f"{bad}" not in msg.split("Supported modes:")[1]


class TestParameterSetRoundtrip:
    """Tests for ParameterSet→model_function roundtrip (the actual NUTS path).

    During NUTS, params are built from ParameterSet.keys() iteration order.
    The stride-3 slicing in model_function depends on this ordering being
    [eta_s, eta_p_0, lambda_0, alpha_0, eta_p_1, lambda_1, alpha_1, ...].
    """

    @pytest.mark.smoke
    def test_parameterset_to_model_function_flow_curve(self):
        """Verify params built from ParameterSet.keys() match predict for flow_curve."""
        model = GiesekusMultiMode(n_modes=3)
        model.parameters.set_value("eta_s", 3.0)
        model.set_mode_params(0, eta_p=200.0, lambda_1=5.0, alpha=0.35)
        model.set_mode_params(1, eta_p=80.0, lambda_1=0.5, alpha=0.25)
        model.set_mode_params(2, eta_p=30.0, lambda_1=0.05, alpha=0.15)

        gamma_dot = np.logspace(-1, 2, 15)

        # Build params the way _predict() / NUTS does it
        param_names = list(model.parameters.keys())
        params = jnp.array(
            [model.parameters.get_value(n) for n in param_names], dtype=jnp.float64
        )

        mf_result = np.array(
            model.model_function(gamma_dot, params, test_mode="flow_curve")
        )
        predict_result = np.array(model.predict(gamma_dot, test_mode="flow_curve"))

        np.testing.assert_allclose(mf_result, predict_result, rtol=1e-6)

    @pytest.mark.smoke
    def test_parameterset_to_model_function_oscillation(self):
        """Verify params built from ParameterSet.keys() match predict for oscillation."""
        model = GiesekusMultiMode(n_modes=3)
        model.parameters.set_value("eta_s", 3.0)
        model.set_mode_params(0, eta_p=200.0, lambda_1=5.0, alpha=0.35)
        model.set_mode_params(1, eta_p=80.0, lambda_1=0.5, alpha=0.25)
        model.set_mode_params(2, eta_p=30.0, lambda_1=0.05, alpha=0.15)

        omega = np.logspace(-2, 2, 15)

        param_names = list(model.parameters.keys())
        params = jnp.array(
            [model.parameters.get_value(n) for n in param_names], dtype=jnp.float64
        )

        mf_result = np.array(
            model.model_function(omega, params, test_mode="oscillation")
        )
        G_prime, G_double_prime = model.predict_saos(omega)

        np.testing.assert_allclose(mf_result[:, 0], G_prime, rtol=1e-6)
        np.testing.assert_allclose(mf_result[:, 1], G_double_prime, rtol=1e-6)


class TestFlowModeAlias:
    """Regression: test_mode='flow' must return steady-shear stress.

    'flow' is a first-class test-mode string here (BaseModel.predict's
    docstring, the GUI data service, utils/initialization/auto_p0), but the
    multi-mode dispatch listed only flow_curve/steady_shear/rotation. 'flow'
    fell through to the unknown-mode branch and silently returned oscillation
    [G', G''] instead of stress, while the single-mode sibling's unknown-mode
    branch happened to fall back to steady shear.
    """

    @staticmethod
    def _stress(model, gamma_dot, mode):
        from rheojax.core.data import RheoData

        data = RheoData(x=gamma_dot, y=np.zeros_like(gamma_dot), domain="time")
        data.metadata["test_mode"] = mode
        return np.asarray(model.predict(data))

    @staticmethod
    def _configure_multi(model):
        for name, value in {
            "eta_s": 0.1,
            "eta_p_0": 10.0,
            "lambda_0": 1.0,
            "alpha_0": 0.3,
        }.items():
            model.parameters.set_value(name, value)
        return model

    @pytest.mark.smoke
    def test_flow_alias_matches_flow_curve(self):
        model = self._configure_multi(GiesekusMultiMode(1))
        gamma_dot = np.logspace(-2, 2, 12)

        via_alias = self._stress(model, gamma_dot, "flow")
        via_canonical = self._stress(model, gamma_dot, "flow_curve")

        assert via_alias.shape == gamma_dot.shape
        np.testing.assert_allclose(via_alias, via_canonical, rtol=1e-12)

    @pytest.mark.smoke
    def test_flow_alias_matches_single_mode_sibling(self):
        from rheojax.models.giesekus import GiesekusSingleMode

        multi = self._configure_multi(GiesekusMultiMode(1))

        single = GiesekusSingleMode()
        for name, value in {
            "eta_p": 10.0,
            "lambda_1": 1.0,
            "alpha": 0.3,
            "eta_s": 0.1,
            "beta_cc": 1.0,
        }.items():
            single.parameters.set_value(name, value)

        gamma_dot = np.logspace(-2, 2, 12)
        np.testing.assert_allclose(
            self._stress(multi, gamma_dot, "flow"),
            self._stress(single, gamma_dot, "flow"),
            rtol=1e-10,
        )
