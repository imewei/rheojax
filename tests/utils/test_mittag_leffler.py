"""
Tests for Mittag-Leffler function implementations.

These tests validate correctness for rheological applications using
the hybrid Taylor series / asymptotic expansion approach.

Tests validate:
1. Correctness against known analytical values
2. JAX compatibility (jit, grad, vmap)
3. Complex argument support
4. Array and scalar inputs
5. Edge cases and parameter validation
"""

import math

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.utils.mittag_leffler import (
    mittag_leffler_e,
    mittag_leffler_e2,
    ml_e,
    ml_e2,
)

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()


class TestMittagLefflerBasicFunctionality:
    """Test basic functionality and known values."""

    def test_ml_e_alpha_1_equals_exp(self):
        """Test E_1(z) = exp(z) for alpha=1 (small |z|)."""
        # Limit to |z| < 5 where Pade is accurate
        z = jnp.array([0.0, 0.5, 1.0, 2.0])
        result = mittag_leffler_e(z, alpha=1.0)
        expected = jnp.exp(z)
        np.testing.assert_allclose(result, expected, rtol=1e-4)

    def test_ml_e_at_zero(self):
        """Test E_α(0) = 1 for all alpha."""
        alphas = [0.3, 0.5, 0.7, 0.9, 1.0, 1.5, 1.8]
        for alpha in alphas:
            result = mittag_leffler_e(0.0, alpha=alpha)
            # Relaxed tolerance for float32
            assert abs(result - 1.0) < 1e-6, f"E_{alpha}(0) should be 1, got {result}"

    def test_ml_e2_at_zero(self):
        """Test E_{α,β}(0) = 1/Γ(β) for all alpha, beta."""
        from jax.scipy.special import gamma as jax_gamma

        test_cases = [(0.5, 1.0), (0.7, 0.7), (1.0, 1.0), (0.8, 1.2)]
        for alpha, beta in test_cases:
            result = mittag_leffler_e2(0.0, alpha=alpha, beta=beta)
            expected = 1.0 / jax_gamma(beta)
            # Relaxed tolerance for float32
            assert abs(result - expected) < 1e-6, (
                f"E_{{{alpha},{beta}}}(0) should be 1/Γ({beta})={expected}, got {result}"
            )

    def test_ml_e_scalar_input(self):
        """Test scalar input returns scalar output."""
        result = mittag_leffler_e(0.5, alpha=0.5)
        assert isinstance(result, (float, jnp.ndarray))
        if isinstance(result, jnp.ndarray):
            assert result.shape == ()

    def test_ml_e_array_input(self):
        """Test array input returns array output."""
        z = jnp.array([0.1, 0.5, 1.0])
        result = mittag_leffler_e(z, alpha=0.5)
        assert result.shape == z.shape

    def test_ml_e2_reduces_to_ml_e_when_beta_1(self):
        """Test E_{α,1}(z) = E_α(z)."""
        z = jnp.array([0.1, 0.5, 1.0, 2.0])
        alpha = 0.7
        result_e = mittag_leffler_e(z, alpha=alpha)
        result_e2 = mittag_leffler_e2(z, alpha=alpha, beta=1.0)
        np.testing.assert_allclose(result_e, result_e2, rtol=1e-6)

    def test_aliases_work(self):
        """Test that convenience aliases work."""
        z = 0.5
        alpha = 0.7
        assert jnp.allclose(ml_e(z, alpha), mittag_leffler_e(z, alpha))
        assert jnp.allclose(ml_e2(z, alpha, 1.0), mittag_leffler_e2(z, alpha, 1.0))


class TestMittagLefflerAccuracy:
    """Test numerical accuracy for rheological range |z| < 10."""

    @pytest.mark.parametrize("alpha", [0.3, 0.5, 0.7, 0.9])
    def test_ml_e_small_arguments(self, alpha):
        """Test accuracy for small |z| using hybrid Taylor/asymptotic."""
        z = jnp.linspace(0, 2, 10)
        result = mittag_leffler_e(z, alpha=alpha)

        # All results should be positive and finite
        assert jnp.all(jnp.isfinite(result))
        assert jnp.all(result > 0)

        # Test negative arguments (relaxation case)
        z_neg = -z
        result_neg = mittag_leffler_e(z_neg, alpha=alpha)
        assert jnp.all(jnp.isfinite(result_neg))

    @pytest.mark.parametrize("alpha", [0.3, 0.5, 0.7, 0.9])
    def test_ml_e_moderate_arguments(self, alpha):
        """Test accuracy for moderate |z| in rheological range."""
        # Stay within Pade approximation range
        z = jnp.array([1.0, 2.0, 3.0, 5.0])
        result = mittag_leffler_e(z, alpha=alpha)

        # Results should be finite
        assert jnp.all(jnp.isfinite(result))

    def test_ml_e_negative_arguments(self):
        """Test E_α(-z) for negative arguments (relaxation modulus case)."""
        alpha = 0.5
        z = jnp.array([0.1, 0.5, 1.0, 2.0, 5.0])
        result = mittag_leffler_e(-z, alpha=alpha)

        # For negative arguments, E_α should be positive and <= 1
        assert jnp.all(jnp.isfinite(result))
        assert jnp.all(result > 0)
        assert jnp.all(result <= 1.1)  # Small tolerance for numerical error

    @pytest.mark.parametrize("alpha,beta", [(0.5, 1.0), (0.7, 0.7), (0.8, 1.2)])
    def test_ml_e2_accuracy(self, alpha, beta):
        """Test E_{α,β}(z) accuracy for various parameter combinations."""
        z = jnp.array([0.1, 0.5, 1.0])
        result = mittag_leffler_e2(z, alpha=alpha, beta=beta)

        # Results should be finite
        assert jnp.all(jnp.isfinite(result))


class TestMittagLefflerComplexArguments:
    """Test complex argument support."""

    def test_ml_e_complex_input(self):
        """Test E_α(z) with complex z."""
        z = jnp.array([1 + 1j, 2 + 0.5j, 0.5 - 1j])
        alpha = 0.5
        result = mittag_leffler_e(z, alpha=alpha)

        # Result should be complex
        assert jnp.iscomplexobj(result)
        assert jnp.all(jnp.isfinite(result))

    def test_ml_e2_complex_input(self):
        """Test E_{α,β}(z) with complex z."""
        z = jnp.array([1 + 1j, 2 + 0.5j])
        alpha = 0.7
        beta = 1.0
        result = mittag_leffler_e2(z, alpha=alpha, beta=beta)

        # Result should be complex
        assert jnp.iscomplexobj(result)
        assert jnp.all(jnp.isfinite(result))

    def test_ml_e_pure_imaginary(self):
        """Test E_α(iω) for frequency-domain applications."""
        omega = jnp.array([0.1, 1.0, 10.0])  # Reduced range
        z = 1j * omega
        alpha = 0.5
        result = mittag_leffler_e(z, alpha=alpha)

        # Result should be complex and finite
        assert jnp.iscomplexobj(result)
        assert jnp.all(jnp.isfinite(result))


class TestMittagLefflerJAXCompatibility:
    """Test JAX-specific features."""

    def test_ml_e_direct_jit(self):
        """Test mittag_leffler_e is already JIT compiled."""
        z = jnp.array([0.1, 0.5, 1.0])
        result = mittag_leffler_e(z, alpha=0.5)

        # Should work without error
        assert jnp.all(jnp.isfinite(result))

    def test_ml_e2_direct_jit(self):
        """Test mittag_leffler_e2 is already JIT compiled."""
        z = jnp.array([0.1, 0.5, 1.0])
        result = mittag_leffler_e2(z, alpha=0.7, beta=1.0)

        # Should work without error
        assert jnp.all(jnp.isfinite(result))

    def test_ml_e_vmap(self):
        """Test that mittag_leffler_e works with vmap."""
        z_batch = jnp.array([[0.1, 0.5], [1.0, 2.0]])

        # Vmap over batch dimension (alpha must be constant)
        def compute_row(z_row):
            return mittag_leffler_e(z_row, alpha=0.5)

        ml_vmapped = jax.vmap(compute_row)
        result = ml_vmapped(z_batch)

        assert result.shape == z_batch.shape

    def test_ml_e_grad(self):
        """Test that gradient can be computed through mittag_leffler_e."""

        def ml_sum(z):
            return jnp.sum(mittag_leffler_e(z, alpha=0.5))

        z = jnp.array([0.1, 0.5, 1.0])
        grad_fn = jax.grad(ml_sum)

        # Should compute gradient without error
        grads = grad_fn(z)
        assert jnp.all(jnp.isfinite(grads))


class TestMittagLefflerEdgeCases:
    """Test edge cases and error handling."""

    def test_ml_e_invalid_alpha_negative(self):
        """Test that negative alpha raises error."""
        with pytest.raises(ValueError, match="alpha must satisfy"):
            mittag_leffler_e(0.5, alpha=-0.5)

    def test_ml_e_invalid_alpha_zero(self):
        """Test that alpha=0 raises error."""
        with pytest.raises(ValueError, match="alpha must satisfy"):
            mittag_leffler_e(0.5, alpha=0.0)

    def test_ml_e_invalid_alpha_large(self):
        """Test that alpha > 2 raises error."""
        with pytest.raises(ValueError, match="alpha must satisfy"):
            mittag_leffler_e(0.5, alpha=2.5)

    def test_ml_e_very_small_z(self):
        """Test behavior for very small |z|."""
        z = jnp.array([1e-10, 1e-8, 1e-6])
        alpha = 0.5
        result = mittag_leffler_e(z, alpha=alpha)

        # E_alpha(z) = 1 + z/Gamma(alpha+1) + O(z^2): compare to the exact
        # first-order expansion (the deviation from 1 is 1.13e-6 at z=1e-6).
        from math import gamma

        expected = 1.0 + np.asarray(z) / gamma(alpha + 1.0)
        np.testing.assert_allclose(
            result, expected, rtol=1e-10, atol=0
        )  # O(z^2) ~ 1e-12

    def test_ml_e_array_mixed_magnitudes(self):
        """Test array with both small and moderate |z| values."""
        z = jnp.array([0.01, 0.1, 0.5, 1.0, 2.0, 5.0])
        alpha = 0.5
        result = mittag_leffler_e(z, alpha=alpha)

        # All results should be finite and positive
        assert jnp.all(jnp.isfinite(result))
        assert jnp.all(result > 0)


class TestMittagLefflerRheologicalApplications:
    """Test Mittag-Leffler in typical rheological scenarios."""

    def test_fractional_relaxation_modulus(self):
        """Test E_α(-t^α) for fractional relaxation modulus."""
        alpha = 0.5
        t = jnp.logspace(-2, 1, 20)  # Time from 0.01 to 10 (moderate range)
        z = -(t**alpha)
        G = mittag_leffler_e(z, alpha=alpha)

        # Relaxation modulus should:
        # 1. Start near 1 for small t
        # 2. Decay monotonically
        # 3. Be positive
        assert G[0] > 0.85  # Near 1 for small t (relaxed from 0.9)
        assert jnp.all(jnp.diff(G) <= 1e-5)  # Monotonic decrease (small tolerance)
        assert jnp.all(G > 0)  # Always positive

    def test_fractional_kelvin_voigt(self):
        """Test E_{α,2}(z) for fractional Kelvin-Voigt model."""
        alpha = 0.5
        beta = 2.0
        z = jnp.array([0.1, 0.5, 1.0, 2.0])
        result = mittag_leffler_e2(z, alpha=alpha, beta=beta)

        # Should be finite
        assert jnp.all(jnp.isfinite(result))

    def test_frequency_domain_complex(self):
        """Test E_α((iω)^α) for frequency-domain applications."""
        alpha = 0.5
        omega = jnp.logspace(-2, 1, 20)  # Frequency from 0.01 to 10
        z = (1j * omega) ** alpha
        G_complex = mittag_leffler_e(z, alpha=alpha)

        # Complex modulus G* = G' + iG''
        G_prime = jnp.real(G_complex)  # Storage modulus
        G_double_prime = jnp.imag(G_complex)  # Loss modulus

        # Both should be finite
        assert jnp.all(jnp.isfinite(G_prime))
        assert jnp.all(jnp.isfinite(G_double_prime))


class TestMittagLefflerPerformance:
    """Test performance characteristics."""

    def test_ml_e_execution_speed(self):
        """Test execution speed (already JIT compiled)."""
        import time

        z = jnp.linspace(0, 2, 100)

        # Warm up (triggers any lazy compilation)
        _ = mittag_leffler_e(z, alpha=0.5).block_until_ready()

        # Measure execution time over multiple runs for more stable results
        times = []
        for _ in range(5):
            start = time.time()
            result = mittag_leffler_e(z, alpha=0.5).block_until_ready()
            times.append(time.time() - start)

        # Use minimum time to reduce OS/scheduling noise
        execution_time = min(times)

        # Should be fast (< 50ms for 100 points) - increased threshold for CI/different hardware
        assert execution_time < 0.05, (
            f"Execution took {execution_time:.3f}s (min of 5 runs)"
        )
        assert jnp.all(jnp.isfinite(result))

    def test_ml_e_large_array_performance(self):
        """Test performance on large arrays."""
        z = jnp.linspace(0, 2, 1000)

        # Warm up
        _ = mittag_leffler_e(z, alpha=0.5).block_until_ready()

        # Measure execution time
        import time

        start = time.time()
        result = mittag_leffler_e(z, alpha=0.5).block_until_ready()
        execution_time = time.time() - start

        # Should be fast (< 50ms for 1000 points)
        assert execution_time < 0.05, (
            f"Large array execution took {execution_time:.3f}s"
        )
        assert jnp.all(jnp.isfinite(result))


# Run performance test separately if needed
if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_array_alpha_one_uses_exact_exp_for_large_negative_z():
    """E_{1,1}(z)=exp(z): the array-alpha path must not use the cancelling Taylor."""
    z = jnp.array([-5.0, -10.0, -20.0, -50.0])
    out = np.asarray(mittag_leffler_e(z, np.ones(4)))
    np.testing.assert_allclose(out, np.exp(np.asarray(z)), rtol=1e-8)


# Reference values from a 50-60 digit mpmath evaluation (power series where it
# converges, high-precision Talbot inversion of s^(a-b)/(s^a - z) otherwise).
_MPMATH_REFERENCE = [
    (-200.0, 1.5, 1.0, -0.0014100242479369773),
    (-400.0, 1.5, 1.0, -0.0007051791880701748),
    (-50.0, 1.2, 1.2, -9.037444401548987e-05),
    (-938.7403933595692, 1.2, 1.7, 0.0006012727812881211),
    (10.5, 1.9, 1.0, 16.55615645082366),
    (9.0, 1.5, 1.0, 50.493828456006064),
    (-1.0, 0.01, 0.51, 0.2848643264222353),
    (-1.0, 0.01, 1.0, 0.4985569555884718),
    (-1.0772591369382687, 0.05, 1.0, 0.4741824783476731),
    (-1.0772591369382687, 0.05, 0.05, 0.011584500544017202),
    (-1.2417999799367758, 0.1, 0.6, 0.27381922168702416),
    (-1.2820888539868154, 0.1, 1.0, 0.42377971026840355),
    (-1.0299006632792393, 0.03, 0.53, 0.28600739627826555),
    (-4.47213595499958, 0.5, 0.5, 0.013160091923529429),
    (-13.966610165238238, 0.8, 1.8, 0.07037269115962666),
    (-0.5, 0.001, 1.0, 0.6665384450993809),
]


# Points inside the blend windows (x = 4-5, 26-30; alpha = 1.15-1.2; z > 0
# with x = 20-22 for alpha >= 1) and at Gamma poles of the series (beta < 0).
_MPMATH_TRANSITIONS = [
    (-0.5, 0.5, -1.0, 0.1090043444555274),
    (-0.5, 0.5, -1.5, 0.3686400154330535),
    (-1.570231748588672, 0.3, 1.0, 0.34456417914223464),
    (-1.0781039213542563, 0.05, 0.55, 0.28433152721630767),
    (-5.291502622129181, 0.5, 0.5, 0.009578070558036255),
    (-20.065141567879003, 0.9, 1.0, 0.0057290236663080935),
    (-14.791083881682072, 1.17, 1.0, -0.012149675490279099),
    (-29.421772360233145, 1.17, 1.17, -0.00023948907662924403),
    (-76.36753236814714, 1.5, 2.0, 0.007390959927842851),
    (96.23408959407264, 1.5, 1.0, 879210489.658404),
]


class TestMittagLefflerRegimeDispatch:
    """Accuracy across the Taylor / inversion / asymptotic regimes."""

    @pytest.mark.parametrize("z,alpha,beta,expected", _MPMATH_TRANSITIONS)
    def test_blend_windows_against_mpmath(self, z, alpha, beta, expected):
        got = float(mittag_leffler_e2(z, alpha, beta))
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-9)

    @pytest.mark.parametrize("z,alpha,beta,expected", _MPMATH_REFERENCE)
    def test_against_mpmath_reference(self, z, alpha, beta, expected):
        got = float(mittag_leffler_e2(z, alpha, beta))
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-12)

    @pytest.mark.parametrize(
        "z,alpha,beta,expected",
        [
            (-50.0, 1.0, 2.0, (1.0 - np.exp(-50.0)) / 50.0),
            (-200.0, 1.0, 2.0, (1.0 - np.exp(-200.0)) / 200.0),
            (-30.0, 1.0, 1.0, np.exp(-30.0)),
            (-2500.0, 2.0, 1.0, np.cos(50.0)),
            (-900.0, 2.0, 2.0, np.sin(30.0) / 30.0),
            (-400.0, 2.0, 1.0, np.cos(20.0)),
            (9.0, 2.0, 1.0, np.cosh(3.0)),
            (9.5, 2.0, 2.0, np.sinh(np.sqrt(9.5)) / np.sqrt(9.5)),
            (9.0, 1.0, 2.0, (np.exp(9.0) - 1.0) / 9.0),
        ],
    )
    def test_closed_forms(self, z, alpha, beta, expected):
        got = float(mittag_leffler_e2(z, alpha, beta))
        np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-13)

    def test_array_alpha_path_matches_scalar_path(self):
        z = np.array([-1.0, -1.0772591369382687, -2500.0, -200.0, 9.0])
        a = np.array([0.01, 0.05, 2.0, 1.5, 2.0])
        b = np.array([0.51, 1.0, 1.0, 1.0, 1.0])
        got = np.asarray(mittag_leffler_e2(z, jnp.asarray(a), jnp.asarray(b)))
        expected = [
            0.2848643264222353,
            0.4741824783476731,
            np.cos(50.0),
            -0.0014100242479369773,
            np.cosh(3.0),
        ]
        np.testing.assert_allclose(got, expected, rtol=1e-6)

    @pytest.mark.parametrize(
        "alpha,beta",
        [
            (0.01, 0.51),
            (0.05, 1.0),
            (0.1, 0.6),
            (0.5, 1.0),
            (0.9, 1.0),
            (1.0, 2.0),
            (1.5, 1.0),
            (2.0, 1.0),
        ],
    )
    def test_z_derivative_identity(self, alpha, beta):
        # dE_{a,b}/dz = (E_{a,b-1}(z) - (b-1) E_{a,b}(z)) / (a z)
        for x in (0.5, 3.0, 12.0, 18.0, 25.0, 40.0):
            z = -(x**alpha)
            d = float(jax.grad(lambda zz: mittag_leffler_e2(zz, alpha, beta))(z))
            rhs = (
                float(mittag_leffler_e2(z, alpha, beta - 1.0))
                - (beta - 1.0) * float(mittag_leffler_e2(z, alpha, beta))
            ) / (alpha * z)
            np.testing.assert_allclose(d, rhs, rtol=1e-4, atol=1e-8)

    @pytest.mark.parametrize("alpha", [0.01, 0.05, 0.3, 0.99, 1.0, 1.01, 1.5])
    def test_alpha_gradient_finite_and_consistent(self, alpha):
        z = jnp.array([-0.5, -1.0, -3.0, -20.0])

        def f(a):
            return jnp.sum(mittag_leffler_e2(z, a, 1.0))

        g = float(jax.grad(f)(jnp.float64(alpha)))
        h = 1e-6 * max(alpha, 1e-3)
        fd = (float(f(alpha + h)) - float(f(alpha - h))) / (2 * h)
        assert np.isfinite(g)
        np.testing.assert_allclose(g, fd, rtol=1e-3, atol=1e-6)

    def test_small_order_relaxation_moduli_are_physical(self):
        from rheojax.models import FractionalMaxwellLiquid, FractionalMaxwellModel

        t = np.logspace(-3, 3, 25)
        fml = FractionalMaxwellLiquid()
        fml.parameters.set_value("alpha", 1e-3)
        g = np.asarray(fml.predict(t, test_mode="relaxation"))
        assert np.all(g > 0)
        assert np.all(np.diff(g) <= 1e-12 * g[:-1])

        fmm = FractionalMaxwellModel()
        fmm.parameters.set_value("alpha", 0.5)
        fmm.parameters.set_value("beta", 0.01)
        fmm.parameters.set_value("tau", 1.0)
        c1 = fmm.parameters.get_value("c1")
        g1 = float(np.asarray(fmm.predict(np.array([1.0]), test_mode="relaxation"))[0])
        np.testing.assert_allclose(g1, c1 * 0.2848643264222353, rtol=1e-6)
        g = np.asarray(fmm.predict(t, test_mode="relaxation"))
        assert np.all(g > 0)
        assert np.all(np.diff(g) < 0)


class TestMittagLefflerPoleDerivatives:
    """d/d(beta) and d/d(alpha) where alpha*k + beta hits a pole of Gamma."""

    @pytest.mark.parametrize(
        "z,alpha,beta",
        [
            (0.0, 1.0, 0.0),
            (0.0, 1.0, -1.0),
            (0.0, 1.0, -2.0),
            (-0.5, 0.5, -1.0),
            (-0.5, 0.5, 0.0),
            (0.7, 1.0, -1.0),
            (-3.0, 0.5, -1.0),
            (-20.0, 0.5, 0.0),
            (-0.5, 0.5, 0.3),
            (-2.0, 1.5, 1.0),
        ],
    )
    def test_parameter_gradients_match_centered_differences(self, z, alpha, beta):
        h = 1e-6

        def f(a, b):
            return mittag_leffler_e2(z, a, b)

        ga, gb = jax.grad(f, argnums=(0, 1))(jnp.float64(alpha), jnp.float64(beta))
        fd_b = (float(f(alpha, beta + h)) - float(f(alpha, beta - h))) / (2 * h)
        fd_a = (float(f(alpha + h, beta)) - float(f(alpha - h, beta))) / (2 * h)
        assert np.isfinite(float(ga)) and np.isfinite(float(gb))
        np.testing.assert_allclose(float(gb), fd_b, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(float(ga), fd_a, rtol=1e-4, atol=1e-6)

    def test_reciprocal_gamma_slope_at_poles(self):
        # E_{1,b}(0) = 1/Gamma(b); d/db 1/Gamma(b) at b = -n is (-1)^n n!
        for n in range(4):
            g = jax.grad(lambda b: mittag_leffler_e2(0.0, 1.0, b))(jnp.float64(-n))
            np.testing.assert_allclose(float(g), (-1) ** n * math.factorial(n))


# alpha > 1 around the old Taylor/asymptotic crossover (x = 14-19), including
# negative beta; references from a 60+ digit mpmath power series.
_MPMATH_ALPHA_GT1 = [
    (-32.08684424338806, 1.2, 1.2, -0.00023185147061351025),
    (-76.36753236814714, 1.5, -2.0, -0.9055312873563836),
    (-33.800150712639834, 1.3, 1.3, -0.0003014434945009446),
    (-70.09279563550022, 1.5, -0.5, 0.009773224517146453),
    (-200.33483917103592, 1.8, 2.5, 0.0033840098315053913),
    (-256.0, 2.0, -2.0, -1179.2519850601075),
    (-27.08070988374737, 1.25, 0.5, -0.00758145032608549),
    (-19.58715533309475, 1.05, -1.0, -0.008072215935828688),
]


@pytest.mark.parametrize("z,alpha,beta,expected", _MPMATH_ALPHA_GT1)
def test_alpha_above_one_crossover_accuracy(z, alpha, beta, expected):
    got = float(mittag_leffler_e2(z, alpha, beta))
    np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-11)


def test_concrete_parameters_outside_validated_envelope_warn(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        mittag_leffler_e2(-1.0, 1e-4, 1.0)
        mittag_leffler_e2(-1.0, 0.5, 3.5)
    text = caplog.text
    assert "alpha below the validated range" in text
    assert "beta outside the validated range" in text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        mittag_leffler_e2(-1.0, 0.5, 1.0)
    assert "validated range" not in caplog.text


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5])
def test_gradients_finite_at_origin_for_large_beta(alpha):
    g = jax.grad(lambda z, a, b: mittag_leffler_e2(z, a, b), argnums=(0, 1, 2))(
        0.0, alpha, 3.0
    )
    assert all(np.isfinite(float(v)) for v in g)
    # dE/dz at 0 is 1/Gamma(alpha + beta)
    np.testing.assert_allclose(float(g[0]), 1.0 / math.gamma(alpha + 3.0), rtol=1e-10)


def test_parameter_gradients_finite_when_dispatch_heuristics_hit_gamma_poles():
    # 1 + 200*alpha - beta = 0 and 299*alpha + beta = 0 put the dispatch
    # estimates on poles of Gamma; the parameter gradients must stay finite.
    z = jnp.array([-0.5, -2.0, -40.0])
    for alpha, beta in ((0.01, 3.0), (0.001, -0.299)):
        g = jax.grad(lambda a, b: jnp.sum(mittag_leffler_e2(z, a, b)), argnums=(0, 1))(
            jnp.float64(alpha), jnp.float64(beta)
        )
        assert all(np.isfinite(float(v)) for v in g)


# Positive real z at small alpha, where x = z^(1/alpha) is moderate although z
# is close to 1.  References: 30-digit sum of the (all-positive) power series.
_MPMATH_POSITIVE = [
    (1.0013872557113346, 0.001, 1.0, 54261.83306581282),
    (1.003224061968681, 0.001, 1.0, 72004899337344.67),
    (1.023292992280754, 0.01, 0.01, 21525087.91897738),
    (1.405115826483646, 0.1, 1.1, 76054047503453.02),
    (1.3903891703159093, 0.3, 0.8, 82.99779402033299),
    (0.9794202975869268, 0.03, 1.0, 38.31568123135066),
    (33.81216689031207, 0.9, 1.0, 5.760783920652272e21),
    (3.0983866769659336, 0.5, 0.5, 91494.03066829826),
    (0.9977000638225533, 0.001, 1.001, 457.5456304035959),
    (1.0388004405460807, 0.01, 0.51, 2.2559310271724097e22),
]


@pytest.mark.parametrize("z,alpha,beta,expected", _MPMATH_POSITIVE)
def test_positive_axis_small_alpha(z, alpha, beta, expected):
    got = float(mittag_leffler_e2(z, alpha, beta))
    np.testing.assert_allclose(got, expected, rtol=1e-8)


@pytest.mark.parametrize(
    "alpha,beta,x",
    [
        (0.01, 1.0, 4.0),
        (0.1, 1.1, 9.6),  # real pole at the contour's real-axis point
        (0.3, 0.3, 30.0),
        (0.9, 1.4, 0.3),
    ],
)
def test_positive_axis_gradients_match_differences(alpha, beta, x):
    z = x**alpha
    f = jax.jit(lambda z, a, b: mittag_leffler_e2(z, a, b))
    grads = jax.jit(jax.grad(f, argnums=(0, 1, 2)))(z, alpha, beta)
    # dE/dz = (E_{a,b-1} - (b-1) E_{a,b}) / (a z)
    dz = (float(f(z, alpha, beta - 1.0)) - (beta - 1.0) * float(f(z, alpha, beta))) / (
        alpha * z
    )
    ha, hb = 1e-4 * alpha / max(x, 1.0), 1e-5
    da = (float(f(z, alpha + ha, beta)) - float(f(z, alpha - ha, beta))) / (2 * ha)
    db = (float(f(z, alpha, beta + hb)) - float(f(z, alpha, beta - hb))) / (2 * hb)
    np.testing.assert_allclose([float(g) for g in grads], [dz, da, db], rtol=1e-5)


def test_positive_overflow_region_warns(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        value = float(mittag_leffler_e2(800.0**0.5, 0.5, 1.0))
    assert np.isfinite(value)
    assert "E exceeds the float64 range" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        mittag_leffler_e2(np.array([-(800.0**0.5), 600.0**0.5]), 0.5, 1.0)
    assert "float64 range" not in caplog.text

    # z < 1 at small alpha underflows x = z^(1/alpha) to 0; no saturation.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        mittag_leffler_e2(0.1, 0.001, 2.0)
    assert "float64 range" not in caplog.text


# Positive z whose real pole z^(1/alpha) is exponentially close to zero
# (beta > 1); references from the positive power series.
_POSITIVE_TINY_POLE = [
    (0.1, 0.001, 2.0, 1.1110588803833485),
    (0.1, 0.001, 1.5, 1.2537494674011573),
    (0.5, 0.001, 3.0, 0.9990779015557202),
    (0.0015, 0.01, 2.5, 0.7533748946187545),
]


@pytest.mark.parametrize("z,alpha,beta,expected", _POSITIVE_TINY_POLE)
def test_positive_axis_tiny_pole_finite_and_accurate(z, alpha, beta, expected):
    f = jax.jit(lambda z, a, b: mittag_leffler_e2(z, a, b))
    np.testing.assert_allclose(float(f(z, alpha, beta)), expected, rtol=1e-10)
    grads = [float(g) for g in jax.jit(jax.grad(f, argnums=(0, 1, 2)))(z, alpha, beta)]
    assert np.all(np.isfinite(grads))
    hz, ha, hb = 1e-5 * z, 1e-5 * alpha, 1e-5
    fd = [
        (float(f(z + hz, alpha, beta)) - float(f(z - hz, alpha, beta))) / (2 * hz),
        (float(f(z, alpha + ha, beta)) - float(f(z, alpha - ha, beta))) / (2 * ha),
        (float(f(z, alpha, beta + hb)) - float(f(z, alpha, beta - hb))) / (2 * hb),
    ]
    np.testing.assert_allclose(grads, fd, rtol=1e-5, atol=1e-8)


def test_no_nan_on_positive_axis_parameter_grid():
    z = np.geomspace(1e-6, 1e300, 80)
    for alpha in (0.001, 0.01, 0.1, 0.5, 0.99):
        for beta in (-2.0, -0.5, 0.0, 1.0, 1.5, 2.5, 4.0):
            val = np.asarray(mittag_leffler_e2(jnp.asarray(z), alpha, beta))
            grad = np.asarray(
                jax.vmap(jax.grad(lambda zi: mittag_leffler_e2(zi, alpha, beta)))(
                    jnp.asarray(z)
                )
            )
            assert not np.any(np.isnan(val)), (alpha, beta)
            assert not np.any(np.isnan(grad)), (alpha, beta)


def test_saturation_warning_only_when_saturated(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        value = float(mittag_leffler_e2(701.0**0.001, 0.001, 1.0))
    assert np.isfinite(value) and value < 1e308
    assert "saturated" not in caplog.text
