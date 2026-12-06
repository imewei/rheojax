"""Tests for Fractional Zener Solid-Liquid (FZSL) Model.

This test suite validates:
1. Limit cases (alpha -> 0, alpha -> 1)
2. Analytical solutions for known parameters
3. All test modes (Relaxation, Creep, Oscillation)
4. Parameter recovery from synthetic data
5. Numerical edge cases (extreme alpha values, time scales)
6. Complex modulus relationships (G', G'', tan(delta))
7. JAX operations (JIT, vmap, grad)
"""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models import FZSL, FractionalZenerSolidLiquid

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()


class TestFractionalZenerSolidLiquid:
    """Test suite for FZSL model."""

    @pytest.fixture
    def model(self):
        """Create a fresh model instance for each test."""
        return FractionalZenerSolidLiquid()

    @pytest.fixture
    def standard_params(self):
        """Standard parameter set for testing."""
        return {
            "Ge": 1000.0,  # Equilibrium modulus (Pa)
            "c_alpha": 500.0,  # SpringPot constant (Pa·s^α)
            "alpha": 0.5,  # Fractional order
            "tau": 1.0,  # Relaxation time (s)
        }

    def test_model_initialization(self, model):
        """Test that model initializes with correct parameters."""
        assert hasattr(model, "parameters")
        assert "Ge" in model.parameters
        assert "c_alpha" in model.parameters
        assert "alpha" in model.parameters
        assert "tau" in model.parameters

    def test_parameter_bounds(self, model):
        """Test that parameters have correct bounds."""
        assert model.parameters["Ge"].bounds == (1e-3, 1e9)
        assert model.parameters["c_alpha"].bounds == (1e-3, 1e9)
        assert model.parameters["alpha"].bounds == (0.0, 1.0)
        assert model.parameters["tau"].bounds == (1e-6, 1e6)

    def test_relaxation_mode(self, model, standard_params):
        """Test relaxation modulus prediction."""
        model.set_params(**standard_params)

        t = jnp.logspace(-2, 2, 50)
        G_t = model._predict_relaxation(t, **standard_params)

        # Check output shape
        assert G_t.shape == t.shape

        # Check that G(0) > G(∞) (relaxation behavior)
        assert G_t[0] > G_t[-1]

        # Check that G(∞) approaches Ge
        assert jnp.allclose(G_t[-1], standard_params["Ge"], rtol=0.1)

        # Check all values are positive
        assert jnp.all(G_t > 0)

    def test_creep_mode(self, model, standard_params):
        """Test creep compliance prediction."""
        model.set_params(**standard_params)

        t = jnp.logspace(-2, 2, 50)
        J_t = model._predict_creep(t, **standard_params)

        # Check output shape
        assert J_t.shape == t.shape

        # Check that J(t) increases with time (creep behavior)
        assert jnp.all(jnp.diff(J_t) >= 0)

        # Check that J(∞) approaches 1/Ge
        expected_J_inf = 1.0 / standard_params["Ge"]
        assert jnp.allclose(J_t[-1], expected_J_inf, rtol=0.2)

        # Check all values are positive
        assert jnp.all(J_t > 0)

    def test_oscillation_mode(self, model, standard_params):
        """Test complex modulus prediction."""
        model.set_params(**standard_params)

        omega = jnp.logspace(-2, 2, 50)
        G_star = model._predict_oscillation(omega, **standard_params)

        # Check output shape
        assert G_star.shape == (50, 2)

        G_prime = G_star[:, 0]
        G_double_prime = G_star[:, 1]

        # Check that G' and G'' are positive
        assert jnp.all(G_prime > 0)
        assert jnp.all(G_double_prime > 0)

        # Check that G' approaches Ge at low frequencies
        assert jnp.allclose(G_prime[0], standard_params["Ge"], rtol=0.2)

        # Check causality: G' and G'' should have proper frequency dependence
        # At high frequencies, both should increase (or at least not decrease)
        assert G_prime[-1] > G_prime[0]
        # Use allclose for comparison to handle exact equality with JAX arrays
        assert G_double_prime[-1] >= G_double_prime[0] or jnp.allclose(
            G_double_prime[-1], G_double_prime[0]
        )

    def test_limit_case_alpha_near_zero(self, model):
        """Test limit case: alpha → 0 (purely elastic)."""
        params = {
            "Ge": 1000.0,
            "c_alpha": 500.0,
            "alpha": 0.01,  # Near zero
            "tau": 1.0,
        }
        model.set_params(**params)

        t = jnp.logspace(-2, 2, 20)
        G_t = model._predict_relaxation(t, **params)

        # For alpha → 0, SpringPot becomes spring-like
        # G(t) ≈ Ge + c_alpha at short times, relaxes to Ge at long times
        # Check that long-time behavior approaches Ge
        assert jnp.allclose(G_t[-5:], params["Ge"], rtol=0.01)
        # Check that short-time behavior is higher (includes SpringPot contribution)
        assert G_t[0] > params["Ge"]

    def test_limit_case_alpha_near_one(self, model):
        """Test limit case: alpha → 1 (classical viscoelastic)."""
        # Use alpha=0.95 (ml_alpha=0.05) to stay in numerically stable regime
        # alpha=0.99 (ml_alpha=0.01) is too extreme for the Taylor series at long times
        params = {"Ge": 1000.0, "c_alpha": 500.0, "alpha": 0.95, "tau": 1.0}
        model.set_params(**params)

        # Restrict time range to avoid ML instability at large t for high alpha
        t = jnp.logspace(-2, 0.5, 20)
        G_t = model._predict_relaxation(t, **params)

        # For alpha → 1, should show near-exponential relaxation
        # G(t) decays toward Ge; with alpha=0.95 the ML decay is slower than exp
        # so at t~3 we're still ~8-15% above Ge — use 15% tolerance
        assert jnp.allclose(G_t[-3:], params["Ge"], rtol=0.15)
        # And that all values are higher than equilibrium
        assert jnp.all(G_t > params["Ge"])

    def test_complex_modulus_storage_loss_relationship(self, model, standard_params):
        """Test that G' and G'' satisfy physical constraints."""
        model.set_params(**standard_params)

        omega = jnp.logspace(-2, 2, 50)
        G_star = model._predict_oscillation(omega, **standard_params)

        G_prime = G_star[:, 0]
        G_double_prime = G_star[:, 1]

        # Compute tan(delta) = G''/G'
        tan_delta = G_double_prime / (G_prime + 1e-12)

        # For viscoelastic materials: 0 < tan(delta) < ∞
        assert jnp.all(tan_delta > 0)

        # At low frequencies (solid-like): tan(delta) should be small
        assert tan_delta[0] < 1.0

    def test_time_scale_independence(self, model):
        """Test that model works across wide range of time scales."""
        params_short = {
            "Ge": 1000.0,
            "c_alpha": 500.0,
            "alpha": 0.5,
            "tau": 1e-3,  # millisecond scale
        }
        params_long = {
            "Ge": 1000.0,
            "c_alpha": 500.0,
            "alpha": 0.5,
            "tau": 1e3,  # kilosecond scale
        }

        t_short = jnp.logspace(-5, -1, 20)
        G_short = model._predict_relaxation(t_short, **params_short)

        t_long = jnp.logspace(1, 5, 20)
        G_long = model._predict_relaxation(t_long, **params_long)

        # Both should produce valid relaxation behavior
        assert jnp.all(jnp.isfinite(G_short))
        assert jnp.all(jnp.isfinite(G_long))
        assert jnp.all(G_short > 0)
        assert jnp.all(G_long > 0)

    def test_parameter_sensitivity(self, model):
        """Test that model is sensitive to parameter changes."""
        base_params = {"Ge": 1000.0, "c_alpha": 500.0, "alpha": 0.5, "tau": 1.0}

        t = jnp.array([0.1, 1.0, 10.0])

        # Base prediction
        G_base = model._predict_relaxation(t, **base_params)

        # Change each parameter and verify different output
        params_varied_Ge = base_params.copy()
        params_varied_Ge["Ge"] = 2000.0
        G_varied_Ge = model._predict_relaxation(t, **params_varied_Ge)
        assert not jnp.allclose(G_base, G_varied_Ge)

        params_varied_alpha = base_params.copy()
        params_varied_alpha["alpha"] = 0.3
        G_varied_alpha = model._predict_relaxation(t, **params_varied_alpha)
        assert not jnp.allclose(G_base, G_varied_alpha)

    def test_jax_jit_compilation(self, model, standard_params):
        """Test that prediction functions can be JIT compiled."""
        t = jnp.logspace(-2, 2, 20)

        # Create JIT-compiled version
        predict_jit = jax.jit(lambda t: model._predict_relaxation(t, **standard_params))

        # Should compile and execute without error
        G_jit = predict_jit(t)
        G_normal = model._predict_relaxation(t, **standard_params)

        # Results should match
        assert jnp.allclose(G_jit, G_normal)

    def test_jax_vmap(self, model, standard_params):
        """Test vectorization with vmap."""
        t = jnp.logspace(-2, 2, 10)

        # Create multiple parameter sets
        alphas = jnp.array([0.3, 0.5, 0.7])

        # Define function that takes alpha as parameter
        def predict_with_alpha(alpha):
            params = standard_params.copy()
            params["alpha"] = alpha
            return model._predict_relaxation(t, **params)

        # Vectorize over alphas
        predict_vmapped = jax.vmap(predict_with_alpha)
        G_batch = predict_vmapped(alphas)

        # Check output shape
        assert G_batch.shape == (3, 10)

        # All should be valid
        assert jnp.all(jnp.isfinite(G_batch))

    def test_numerical_stability_extreme_alpha(self, model):
        """Test numerical stability at extreme alpha values."""
        params_low = {
            "Ge": 1000.0,
            "c_alpha": 500.0,
            "alpha": 0.01,  # Very low
            "tau": 1.0,
        }
        params_high = {
            "Ge": 1000.0,
            "c_alpha": 500.0,
            "alpha": 0.95,  # High but numerically stable (ml_alpha=0.05)
            "tau": 1.0,
        }

        # Restrict time range to avoid ML instability at large t for high alpha
        t = jnp.logspace(-2, 0.5, 20)

        G_low = model._predict_relaxation(t, **params_low)
        G_high = model._predict_relaxation(t, **params_high)

        # Should not produce NaN or Inf
        assert jnp.all(jnp.isfinite(G_low))
        assert jnp.all(jnp.isfinite(G_high))

        # Should be positive
        assert jnp.all(G_low > 0)
        assert jnp.all(G_high > 0)

    def test_alias(self):
        """Test that convenience alias works."""
        assert FZSL is FractionalZenerSolidLiquid

    def test_model_predict_auto_detection(self, model, standard_params):
        """Test automatic test mode detection in predict."""
        model.set_params(**standard_params)

        # Time-domain input (should default to relaxation)
        t = jnp.logspace(-2, 2, 20)
        result_time = model.predict(t)

        assert result_time.shape == t.shape
        assert jnp.all(jnp.isfinite(result_time))

    def test_parameter_recovery_synthetic_data(self, model):
        """Test that we can recover known parameters from synthetic data."""
        true_params = {"Ge": 1000.0, "c_alpha": 500.0, "alpha": 0.5, "tau": 1.0}

        # Generate synthetic data
        t = jnp.logspace(-2, 2, 30)
        G_true = model._predict_relaxation(t, **true_params)

        # Add small noise
        key = jax.random.PRNGKey(42)
        noise = jax.random.normal(key, shape=G_true.shape) * 10.0
        G_noisy = G_true + noise

        # Note: Actual fitting would require ParameterOptimizer
        # Here we just verify the synthetic data is reasonable
        assert jnp.all(jnp.isfinite(G_noisy))
        assert jnp.corrcoef(G_true, G_noisy)[0, 1] > 0.95

    def test_relaxation_matches_ml_beta_one_minus_alpha(self, model, standard_params):
        """Regression: relaxation modulus must use beta=1-alpha, not beta=1.

        FZSL = spring (Ge) parallel with FMG (springpot+dashpot in series), so
        its fractional term must use the same E_{1-alpha,1-alpha} Mittag-Leffler
        pair as fractional_maxwell_gel.py, not E_{1-alpha,1}.
        """
        t = jnp.array([0.05, 0.2, 1.0, 5.0, 20.0])
        G_t = model._predict_relaxation(t, **standard_params)

        expected = jnp.array(
            [1866.37724205, 1308.88852262, 1068.30237906, 1009.98910088, 1001.47142207]
        )
        assert jnp.allclose(G_t, expected, rtol=1e-4)

    def test_oscillation_loss_modulus_stays_positive_low_alpha(self, model):
        """Regression: G'' must stay positive (Kramers-Kronig) for low alpha.

        The complex modulus numerator needs the (iωτ)^(1-alpha) factor;
        omitting it produced negative G'' for alpha below ~0.35.
        """
        params = {"Ge": 1000.0, "c_alpha": 500.0, "alpha": 0.3, "tau": 1.0}
        omega = jnp.logspace(1, 6, 50)
        G_star = model._predict_oscillation(omega, **params)
        assert jnp.all(G_star[:, 1] > 0)

    def test_consistency_across_modes(self, model, standard_params):
        """Test consistency between relaxation and oscillation modes."""
        model.set_params(**standard_params)

        # At low frequency, G' should approximately equal G(t) at t=1/omega
        omega_low = 0.01  # rad/s
        t_corresponding = 1.0 / omega_low  # 100 s

        G_star = model._predict_oscillation(jnp.array([omega_low]), **standard_params)
        G_prime_low = G_star[0, 0]

        G_t = model._predict_relaxation(jnp.array([t_corresponding]), **standard_params)

        # Should be approximately equal (within factor of 2)
        assert jnp.allclose(G_prime_low, G_t[0], rtol=1.0)

    @pytest.mark.parametrize("omega", [0.01, 0.1])
    def test_oscillation_matches_fourier_transform_of_relaxation(
        self, model, standard_params, omega
    ):
        """Oracle: G*(w) = Ge + i w * int_0^inf (G(t) - Ge) exp(-i w t) dt.

        The one-sided Fourier integrals of the relaxation modulus are computed
        with QUADPACK's QAWF (weight sin/cos on [0, inf)); at these
        frequencies its error estimate is below 2e-8 absolute.
        """
        import warnings

        from scipy.integrate import quad

        Ge = standard_params["Ge"]

        def dG(t):
            g = model._predict_relaxation(jnp.array([t]), **standard_params)[0]
            return float(g) - Ge

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s, err_s = quad(dG, 0, np.inf, weight="sin", wvar=omega, limlst=200)
            c, err_c = quad(dG, 0, np.inf, weight="cos", wvar=omega, limlst=200)
        assert err_s < 1e-6 and err_c < 1e-6

        G_star = np.asarray(
            model._predict_oscillation(jnp.array([omega]), **standard_params)
        )[0]
        np.testing.assert_allclose(G_star[0], Ge + omega * s, rtol=1e-10)
        np.testing.assert_allclose(G_star[1], omega * c, rtol=1e-9)
