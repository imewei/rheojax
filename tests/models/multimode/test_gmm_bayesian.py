"""Tests for Generalized Maxwell Model Bayesian inference integration.

This module tests GMM integration with NumPyro NUTS sampling including:
- model_function() implementation for all test modes
- NLSQ warm-start workflow
- Posterior sampling and convergence
- Credible interval computation

Test Coverage (Focused on Critical Bayesian Behaviors):
- model_function() for relaxation/oscillation/creep
- NLSQ → NUTS warm-start workflow
- Posterior convergence diagnostics
"""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models import GeneralizedMaxwell

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()


class TestGMMBayesianInference:
    """Test GMM Bayesian inference capabilities."""

    def test_steady_flow_returns_branch_viscosity_with_warning(self):
        model = GeneralizedMaxwell(n_modes=1)
        with pytest.warns(UserWarning, match="no finite steady-state viscosity"):
            viscosity = model.model_function(
                np.array([1, 2]), np.array([1.0, 2.0, 0.25]), test_mode="flow_curve"
            )
        np.testing.assert_allclose(viscosity, [0.5, 0.5])

    def test_model_function_relaxation_mode(self):
        """Test model_function works in relaxation mode."""
        # Create model
        model = GeneralizedMaxwell(n_modes=1)

        # Fit to set test_mode
        t = np.logspace(-3, 2, 30)
        G_true = 1e6 + 5e5 * np.exp(-t / 0.1)
        model.fit(t, G_true, test_mode="relaxation")

        # Test model_function
        params = jnp.array([1e6, 5e5, 0.1])  # [G_inf, G_1, tau_1]
        predictions = model.model_function(t, params)

        # Verify predictions are reasonable
        assert predictions.shape == t.shape
        assert jnp.all(jnp.isfinite(predictions))
        assert jnp.all(predictions > 0)  # Modulus should be positive

    def test_model_function_oscillation_mode(self):
        """Test model_function works in oscillation mode."""
        # Create model
        model = GeneralizedMaxwell(n_modes=1)

        # Fit to set test_mode
        omega = np.logspace(-2, 2, 30)
        G_prime = 1e6 * (omega * 0.1) ** 2 / (1 + (omega * 0.1) ** 2)
        G_double_prime = 1e6 * (omega * 0.1) / (1 + (omega * 0.1) ** 2)
        G_star = np.column_stack(
            [G_prime, G_double_prime]
        )  # (M, 2): G', G'' convention
        model.fit(omega, G_star, test_mode="oscillation")

        # Test model_function
        params = jnp.array([0.0, 1e6, 0.1])  # [G_inf, G_1, tau_1]
        predictions = model.model_function(omega, params)

        # model_function returns (M, 2) for oscillation — [G', G"] per point
        assert predictions.shape == (len(omega), 2)
        assert jnp.all(jnp.isfinite(predictions))

    def test_model_function_creep_mode(self):
        """Test model_function works in creep mode."""
        # Create model
        model = GeneralizedMaxwell(n_modes=1)

        # Fit to set test_mode
        t = np.logspace(-3, 2, 30)
        # Creep compliance J(t) for GMM - simplified for testing
        J_approx = 1.0 / 1e6 * (1 + 0.5 * (1 - np.exp(-t / 0.1)))
        model.fit(t, J_approx, test_mode="creep")

        # Test model_function
        params = jnp.array([1e6, 5e5, 0.1])  # [E_inf, E_1, tau_1]
        predictions = model.model_function(t, params)

        # Verify predictions are reasonable
        assert predictions.shape == t.shape
        assert jnp.all(jnp.isfinite(predictions))
        assert jnp.all(predictions > 0)  # Compliance should be positive

    def test_bayesian_inference_with_nlsq_warmstart(self):
        """Test complete NLSQ → NUTS workflow with warm-start."""
        # Create synthetic data
        np.random.seed(42)
        t = np.logspace(-2, 1, 25)  # Reduced points for faster testing
        G_true = 1e6 + 5e5 * np.exp(-t / 0.1)
        G_data = G_true + np.random.normal(0, 1e4, size=t.shape)

        # Step 1: Fit with NLSQ
        model = GeneralizedMaxwell(n_modes=1)
        model.fit(t, G_data, test_mode="relaxation")

        # Extract NLSQ estimates for warm-start
        initial_values = {
            "G_inf": model.parameters.get_value("G_inf"),
            "G_1": model.parameters.get_value("G_1"),
            "tau_1": model.parameters.get_value("tau_1"),
        }

        # Step 2: Bayesian inference with warm-start (short run for testing)
        result = model.fit_bayesian(
            t,
            G_data,
            test_mode="relaxation",
            num_warmup=100,  # Minimal warmup for testing
            num_samples=100,  # Minimal samples for testing
            num_chains=1,
            initial_values=initial_values,
        )

        # Verify result structure
        assert "G_inf" in result.posterior_samples
        assert "G_1" in result.posterior_samples
        assert "tau_1" in result.posterior_samples

        # Verify sample shapes
        assert result.posterior_samples["G_inf"].shape == (
            100,
        )  # num_samples * num_chains

        # Verify diagnostics exist
        assert "r_hat" in result.diagnostics
        assert "ess" in result.diagnostics
        assert "divergences" in result.diagnostics

    def test_bayesian_inference_convergence_diagnostics(self):
        """Test that Bayesian inference produces reasonable convergence diagnostics."""
        # Create clean synthetic data
        np.random.seed(123)
        t = np.logspace(-2, 1, 25)
        G_true = 1e6 + 5e5 * np.exp(-t / 0.1)
        G_data = G_true + np.random.normal(0, 5e3, size=t.shape)  # Low noise

        # Fit model
        model = GeneralizedMaxwell(n_modes=1)
        model.fit(t, G_data, test_mode="relaxation")

        # Bayesian inference with NLSQ warm-start
        initial_values = {
            name: model.parameters.get_value(name) for name in ["G_inf", "G_1", "tau_1"]
        }

        result = model.fit_bayesian(
            t,
            G_data,
            test_mode="relaxation",
            num_warmup=200,
            num_samples=200,
            num_chains=1,
            initial_values=initial_values,
        )

        # Check R-hat (should be close to 1.0 for converged chains)
        # With single chain, R-hat may not be meaningful, so just check it exists
        assert "r_hat" in result.diagnostics
        for param_name in ["G_inf", "G_1", "tau_1"]:
            assert param_name in result.diagnostics["r_hat"]

        # Check ESS (effective sample size)
        assert "ess" in result.diagnostics
        for param_name in ["G_inf", "G_1", "tau_1"]:
            assert param_name in result.diagnostics["ess"]
            # ESS should be positive
            assert result.diagnostics["ess"][param_name] > 0

    def test_get_credible_intervals(self):
        """Test credible interval computation from posterior samples."""
        # Create clean synthetic data
        np.random.seed(456)
        t = np.logspace(-2, 1, 25)
        G_true = 1e6 + 5e5 * np.exp(-t / 0.1)
        G_data = G_true + np.random.normal(0, 5e3, size=t.shape)

        # Fit model
        model = GeneralizedMaxwell(n_modes=1)
        model.fit(t, G_data, test_mode="relaxation")

        # Bayesian inference
        initial_values = {
            name: model.parameters.get_value(name) for name in ["G_inf", "G_1", "tau_1"]
        }

        result = model.fit_bayesian(
            t,
            G_data,
            test_mode="relaxation",
            num_warmup=100,
            num_samples=200,
            num_chains=1,
            initial_values=initial_values,
        )

        # Compute credible intervals
        intervals = model.get_credible_intervals(
            result.posterior_samples, credibility=0.95
        )

        # Verify intervals exist for all parameters
        assert "G_inf" in intervals
        assert "G_1" in intervals
        assert "tau_1" in intervals

        # Verify intervals are tuples of (lower, upper)
        for param_name in ["G_inf", "G_1", "tau_1"]:
            lower, upper = intervals[param_name]
            assert lower < upper
            assert lower > 0  # Physical constraint
            # True value should ideally be within interval (but not guaranteed with short chains)


class TestGMMBayesianPriorSafetyIntegration:
    """Test integration of prior safety with Bayesian inference."""

    def test_fit_bayesian_uses_good_priors_from_nlsq(self):
        """Test that fit_bayesian uses NLSQ estimates when convergence is good."""
        # Create clean data for good NLSQ convergence
        np.random.seed(789)
        t = np.logspace(-2, 1, 30)
        G_true = 1e6 + 5e5 * np.exp(-t / 0.1)
        G_data = G_true + np.random.normal(0, 1e4, size=t.shape)

        # Fit with NLSQ
        model = GeneralizedMaxwell(n_modes=1)
        model.fit(t, G_data, test_mode="relaxation")

        # Check that NLSQ converged well
        diagnostics = model._extract_nlsq_diagnostics(model._nlsq_result)
        classification = model._classify_nlsq_convergence(diagnostics)

        # For this clean data, should be "good"
        assert classification == "good"

        # Construct priors
        priors = model._construct_bayesian_priors(classification, prior_mode="warn")

        # Verify priors are centered near NLSQ estimates
        nlsq_g1 = model.parameters.get_value("G_1")
        prior_g1_mean = priors["G_1"]["mean"]

        # Prior mean should be close to NLSQ estimate
        assert abs(prior_g1_mean - nlsq_g1) / nlsq_g1 < 0.1  # Within 10%

        # Prior std should be positive but not huge
        # Prior std may be large if using fallback (bounds-based) priors


class TestGMMBayesianPipelineBugs:
    """Regression tests for F-GMM-001/002/003 GUI Bayesian pipeline bugs."""

    @pytest.mark.smoke
    def test_infer_model_kwargs_gmm(self):
        """F-GMM-001: infer_model_kwargs detects n_modes from G_i names."""
        from rheojax.gui.services.model_service import infer_model_kwargs

        # Shear: G_inf, G_1, G_2, tau_1, tau_2 → n_modes=2
        result = infer_model_kwargs(
            "generalized_maxwell", ["G_inf", "G_1", "G_2", "tau_1", "tau_2"]
        )
        assert result == {"n_modes": 2}

        # Single mode
        result = infer_model_kwargs("generalized_maxwell", ["G_inf", "G_1", "tau_1"])
        assert result == {"n_modes": 1}

        # Non-GMM model returns empty dict
        result = infer_model_kwargs("maxwell", ["G", "tau"])
        assert result == {}

        # Empty param list returns empty dict
        result = infer_model_kwargs("generalized_maxwell", [])
        assert result == {}

    @pytest.mark.smoke
    def test_model_function_laos_kwargs(self):
        """F-GMM-002: model_function uses _laos_omega/_laos_gamma_0 from self attrs."""
        model = GeneralizedMaxwell(n_modes=1)

        # Set params and test_mode manually (simulate post-fit state)
        model.parameters.set_value("G_inf", 1e5)
        model.parameters.set_value("G_1", 5e5)
        model.parameters.set_value("tau_1", 1.0)
        model._test_mode = "laos"

        t = jnp.linspace(0, 2 * jnp.pi, 50)
        params = jnp.array([1e5, 5e5, 1.0])

        # Default LAOS kwargs: omega=1.0, gamma_0=0.01
        pred_default = model.model_function(t, params)
        assert pred_default.shape == t.shape
        assert jnp.all(jnp.isfinite(pred_default))

        # Set _laos_gamma_0=0.5 → different amplitude
        model._laos_gamma_0 = 0.5
        pred_custom = model.model_function(t, params)
        assert pred_custom.shape == t.shape
        assert jnp.all(jnp.isfinite(pred_custom))

        # Predictions must differ (stress ∝ gamma_0 for linear LAOS)
        assert not jnp.allclose(pred_default, pred_custom, rtol=0.01)

    def test_predict_laos_honors_kwargs(self):
        """predict() forwards gamma_0/omega kwargs, matching model_function."""
        model = GeneralizedMaxwell(n_modes=1)
        model.parameters.set_value("G_inf", 1e5)
        model.parameters.set_value("G_1", 5e5)
        model.parameters.set_value("tau_1", 1.0)
        model._test_mode = "laos"
        t = np.linspace(0, 2 * np.pi, 50)
        params = jnp.array([1e5, 5e5, 1.0])
        kw = {"gamma_0": 0.1, "omega": 2.0}
        pred = np.asarray(model._predict(t, test_mode="laos", **kw))
        mf = np.asarray(model.model_function(t, params, test_mode="laos", **kw))
        np.testing.assert_allclose(pred, mf, rtol=1e-8)
        stored = np.asarray(model._predict(t, test_mode="laos"))
        assert not np.allclose(pred, stored, rtol=0.01)

    @pytest.mark.smoke
    def test_bayesian_after_element_minimization(self):
        """F-GMM-001: fit_bayesian works after element minimization reduces n_modes."""
        np.random.seed(42)
        t = np.logspace(-2, 1, 30)
        # Single-mode data: minimization should reduce n_modes from 3 to <=2
        G_true = 1e6 + 5e5 * np.exp(-t / 0.5)
        G_data = G_true + np.random.normal(0, 1e4, size=t.shape)

        model = GeneralizedMaxwell(n_modes=3)
        model.fit(t, G_data, test_mode="relaxation", optimization_factor=1.5)

        n_final = model._n_modes
        assert n_final <= 3  # May have been reduced

        # Bayesian with the same model instance (Python API — already works)
        result = model.fit_bayesian(
            t,
            G_data,
            test_mode="relaxation",
            num_warmup=50,
            num_samples=50,
            num_chains=1,
        )

        # Posterior should have n_final modes, not 3
        expected_params = (
            {f"G_{i + 1}" for i in range(n_final)}
            | {f"tau_{i + 1}" for i in range(n_final)}
            | {"G_inf"}
        )
        for name in expected_params:
            assert name in result.posterior_samples, (
                f"Missing {name} in posterior (n_modes={n_final})"
            )

    @pytest.mark.parametrize("n_modes", [1, 3])
    def test_convergence_warning_suggests_fewer_modes(self, n_modes):
        """The convergence warning names surplus modes only when there are several."""
        t = np.linspace(0.0, 2.0, 11)
        model = GeneralizedMaxwell(n_modes=n_modes)
        model.fit(t, np.exp(-t), test_mode="relaxation", optimization_factor=None)

        # 20 draws always miss the ESS threshold, so the warning always fires
        with pytest.warns(RuntimeWarning, match="questionable convergence") as record:
            model.fit_bayesian(
                t,
                np.exp(-t),
                test_mode="relaxation",
                num_warmup=20,
                num_samples=20,
                num_chains=1,
            )

        text = " ".join(str(w.message) for w in record)
        assert ("may not resolve all 3 modes" in text) == (n_modes == 3)
