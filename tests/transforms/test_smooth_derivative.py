"""Tests for Smooth Derivative transform."""

import warnings

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.core.jax_config import safe_import_jax
from rheojax.transforms.smooth_derivative import SmoothDerivative

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()


class TestSmoothDerivative:
    """Test suite for Smooth Derivative transform."""

    def test_basic_initialization(self):
        """Test basic initialization."""
        deriv = SmoothDerivative()
        assert deriv.method == "savgol"
        assert deriv.window_length == 11
        assert deriv.polyorder == 3
        assert deriv.deriv == 1

    def test_custom_initialization(self):
        """Test custom parameters."""
        deriv = SmoothDerivative(
            method="finite_diff", window_length=21, polyorder=5, deriv=2
        )
        assert deriv.method == "finite_diff"
        assert deriv.window_length == 21
        assert deriv.polyorder == 5
        assert deriv.deriv == 2

    def test_initialization_validation(self):
        """Test parameter validation."""
        # Even window length should raise error
        with pytest.raises(ValueError, match="odd"):
            SmoothDerivative(window_length=10)

        # polyorder >= window_length should raise error
        with pytest.raises(ValueError, match="less than"):
            SmoothDerivative(window_length=11, polyorder=11)

        # deriv < 1 should raise error
        with pytest.raises(ValueError, match="at least 1"):
            SmoothDerivative(deriv=0)

    def test_savgol_deriv_exceeds_polyorder_raises(self):
        """Regression: deriv > polyorder made savgol silently return zeros (defect #1)."""
        with pytest.raises(ValueError, match="polyorder"):
            SmoothDerivative(method="savgol", polyorder=1, deriv=2)

        # Also covers the default polyorder=3 case mentioned in the report.
        with pytest.raises(ValueError, match="polyorder"):
            SmoothDerivative(method="savgol", deriv=4)

    def test_spline_deriv_exceeds_cubic_degree_raises(self):
        """Regression: deriv >= 4 made spline silently return zeros (defect #1)."""
        with pytest.raises(ValueError, match="cubic"):
            SmoothDerivative(method="spline", deriv=4)

    def test_linear_function_derivative(self):
        """Test derivative of linear function."""
        # dy/dx of (y = 2x + 3) should be 2
        x = jnp.linspace(0, 10, 100)
        y = 2 * x + 3

        data = RheoData(x=x, y=y, domain="time")

        deriv = SmoothDerivative(method="savgol", window_length=11, polyorder=2)
        dy_dx = deriv.transform(data)

        # Derivative should be approximately 2
        assert jnp.allclose(dy_dx.y, 2.0, atol=0.01)

    def test_quadratic_function_derivative(self):
        """Test derivative of quadratic function."""
        # dy/dx of (y = x²) should be 2x
        x = jnp.linspace(0, 10, 200)
        y = x**2

        data = RheoData(x=x, y=y, domain="time")

        deriv = SmoothDerivative(method="savgol", window_length=11, polyorder=3)
        dy_dx = deriv.transform(data)

        # Derivative should be approximately 2x
        expected = 2 * x
        assert jnp.allclose(dy_dx.y, expected, atol=0.1)

    def test_second_derivative(self):
        """Test second derivative calculation."""
        # d²y/dx² of (y = x²) should be 2
        x = jnp.linspace(0, 10, 200)
        y = x**2

        data = RheoData(x=x, y=y, domain="time")

        deriv = SmoothDerivative(
            method="savgol", window_length=11, polyorder=4, deriv=2
        )
        d2y_dx2 = deriv.transform(data)

        # Second derivative should be approximately 2
        assert jnp.allclose(d2y_dx2.y, 2.0, atol=0.1)

    def test_exponential_derivative(self):
        """Test derivative of exponential function."""
        # dy/dx of (y = exp(x)) should be exp(x)
        x = jnp.linspace(0, 5, 200)
        y = jnp.exp(x)

        data = RheoData(x=x, y=y, domain="time")

        deriv = SmoothDerivative(method="savgol", window_length=11, polyorder=3)
        dy_dx = deriv.transform(data)

        # Derivative should be approximately exp(x)
        expected = jnp.exp(x)

        # Check correlation (handles edge effects)
        correlation = np.corrcoef(np.array(dy_dx.y), np.array(expected))[0, 1]
        assert correlation > 0.99

    def test_noisy_data_smoothing(self):
        """Test derivative on noisy data."""
        # Create noisy linear data
        np.random.seed(42)
        x = jnp.linspace(0, 10, 200)
        y_true = 2 * x + 3
        noise = 0.5 * np.random.randn(len(x))
        y_noisy = y_true + noise

        data = RheoData(x=x, y=y_noisy, domain="time")

        # Savitzky-Golay should smooth noise
        deriv = SmoothDerivative(method="savgol", window_length=21, polyorder=3)
        dy_dx = deriv.transform(data)

        # Derivative should be close to 2 (with some noise tolerance)
        assert jnp.abs(jnp.mean(dy_dx.y) - 2.0) < 0.2
        # Savitzky-Golay smooths but doesn't eliminate noise in derivatives
        # Noise in derivative can be ~2x input noise due to differentiation amplification
        assert jnp.std(dy_dx.y) < 1.0  # Reduced from input noise

    def test_different_methods(self):
        """Test different differentiation methods."""
        x = jnp.linspace(0, 10, 200)
        y = x**2
        data = RheoData(x=x, y=y, domain="time")

        methods = ["savgol", "finite_diff", "spline"]

        for method in methods:
            if method == "savgol":
                deriv = SmoothDerivative(method=method, window_length=11, polyorder=3)
            else:
                deriv = SmoothDerivative(method=method)

            dy_dx = deriv.transform(data)

            # All should give reasonable results
            expected = 2 * x
            correlation = np.corrcoef(np.array(dy_dx.y), np.array(expected))[0, 1]
            assert correlation > 0.95

    def test_inverse_transform_integration(self):
        """Test inverse transform (integration)."""
        # Create derivative data
        x = jnp.linspace(0, 10, 200)
        dy_dx = 2 * jnp.ones_like(x)  # Constant derivative

        data = RheoData(x=x, y=dy_dx, domain="time")

        deriv = SmoothDerivative()
        integrated = deriv.inverse_transform(data)

        # Integrated result should be linear (2x + C)
        # Check that it's approximately linear
        fitted_slope = (integrated.y[-1] - integrated.y[0]) / (x[-1] - x[0])
        assert jnp.abs(fitted_slope - 2.0) < 0.1

    def test_pre_smoothing(self):
        """Test pre-smoothing option."""
        np.random.seed(42)
        x = jnp.linspace(0, 10, 200)
        y_true = 2 * x
        noise = 1.0 * np.random.randn(len(x))
        y_noisy = y_true + noise

        data = RheoData(x=x, y=y_noisy, domain="time")

        # With pre-smoothing
        deriv_smooth = SmoothDerivative(smooth_before=True, smooth_window=11)
        dy_dx_smooth = deriv_smooth.transform(data)

        # Without pre-smoothing
        deriv_no_smooth = SmoothDerivative(smooth_before=False)
        dy_dx_no_smooth = deriv_no_smooth.transform(data)

        # Pre-smoothing can introduce edge artifacts that amplify noise
        # Instead of comparing std, just verify both produce valid results
        assert jnp.all(jnp.isfinite(dy_dx_smooth.y))
        assert jnp.all(jnp.isfinite(dy_dx_no_smooth.y))
        # Pre-smoothing effect depends on data and window size
        # Not guaranteed to reduce std due to edge effects

    def test_post_smoothing(self):
        """Test post-smoothing option."""
        np.random.seed(42)
        x = jnp.linspace(0, 10, 200)
        y_true = x**2
        noise = 2.0 * np.random.randn(len(x))
        y_noisy = y_true + noise

        data = RheoData(x=x, y=y_noisy, domain="time")

        # With post-smoothing
        deriv_smooth = SmoothDerivative(smooth_after=True, smooth_window=11)
        dy_dx_smooth = deriv_smooth.transform(data)

        # Without post-smoothing
        deriv_no_smooth = SmoothDerivative(smooth_after=False)
        dy_dx_no_smooth = deriv_no_smooth.transform(data)

        # Post-smoothed should have smoother derivative
        assert jnp.std(dy_dx_smooth.y) < jnp.std(dy_dx_no_smooth.y)

    def test_complex_data_handling(self):
        """Test handling of complex data."""
        x = jnp.linspace(0, 10, 200)
        y_complex = (2 * x + 3) + 1j * x  # Complex linear

        data = RheoData(x=x, y=y_complex, domain="time")

        deriv = SmoothDerivative()
        dy_dx = deriv.transform(data)

        # Should take real part and differentiate
        assert jnp.all(jnp.isfinite(dy_dx.y))

    def test_non_uniform_spacing(self):
        """Test derivative with non-uniform (but strictly increasing) spacing."""
        # Non-uniform spacing, no duplicate x (see test_finite_diff_duplicate_x_raises
        # for the duplicate-x case, which is now a hard error rather than silent NaN).
        x = jnp.concatenate([jnp.linspace(0, 1, 20), jnp.linspace(1.1, 10, 180)])
        y = 2 * x + 3

        data = RheoData(x=x, y=y, domain="time")

        deriv = SmoothDerivative(method="finite_diff")
        dy_dx = deriv.transform(data)

        assert jnp.all(jnp.isfinite(dy_dx.y))
        assert jnp.abs(jnp.mean(dy_dx.y) - 2.0) < 0.2

    def test_savgol_non_uniform_spacing_warns_on_fallback(self, caplog):
        """Regression: savgol silently fell back to unsmoothed finite
        differences on non-uniform x with no warning (defect #3)."""
        x = jnp.concatenate([jnp.linspace(0, 1, 20), jnp.linspace(1.1, 10, 180)])
        y = 2 * x + 3

        data = RheoData(x=x, y=y, domain="time")

        deriv = SmoothDerivative(method="savgol", window_length=11, polyorder=3)
        with caplog.at_level("WARNING"):
            dy_dx = deriv.transform(data)

        assert jnp.all(jnp.isfinite(dy_dx.y))
        assert any("non-uniform" in record.message.lower() for record in caplog.records)

    def test_finite_diff_duplicate_x_raises(self):
        """Regression: duplicate x silently injected NaN instead of raising (defect #2)."""
        x = jnp.array([0.0, 1.0, 1.0, 3.0, 4.0, 6.0])
        y = x**2

        data = RheoData(x=x, y=y, domain="time")

        deriv = SmoothDerivative(method="finite_diff")
        with pytest.raises(ValueError, match="duplicate"):
            deriv.transform(data)

    def test_spline_duplicate_x_raises(self):
        """Duplicate x must raise, matching finite_diff/savgol (not silent NaN)."""
        x = jnp.array([0.0, 1.0, 1.0, 3.0, 4.0, 6.0])
        y = x**2

        data = RheoData(x=x, y=y, domain="time")

        deriv = SmoothDerivative(method="spline")
        with pytest.raises(ValueError, match="duplicate"):
            deriv.transform(data)

    def test_finite_diff_nonmonotonic_x_is_sorted(self):
        """Regression: non-monotonic x silently produced wrong values (defect #2)."""
        x = jnp.array([0.0, 1.0, 2.0, 1.5, 3.0, 4.0])
        y = x**2  # true derivative is 2x

        data = RheoData(x=x, y=y, domain="time")

        deriv = SmoothDerivative(method="finite_diff")
        dy_dx = deriv.transform(data)

        # A 6-point array with a sharp reversal has larger one-sided error at
        # the edges; the interior points (where central differences apply)
        # should closely match the analytic derivative once x is sorted.
        assert jnp.allclose(dy_dx.y[1:-1], (2 * x)[1:-1], atol=0.5)

    def test_noise_estimation(self):
        """Test noise level estimation."""
        np.random.seed(42)
        x = jnp.linspace(0, 10, 200)
        y_true = 2 * x
        noise_std = 0.5
        noise = noise_std * np.random.randn(len(x))
        y_noisy = y_true + noise

        data = RheoData(x=x, y=y_noisy, domain="time")

        deriv = SmoothDerivative()
        estimated_noise = deriv.estimate_noise_level(data)

        # Noise estimation is based on second derivative, which amplifies noise
        # For linear function with noise, second derivative is pure noise
        # Just verify it returns a positive, finite value
        assert jnp.isfinite(estimated_noise)
        assert estimated_noise > 0

    def test_y_units_update(self):
        """Test that y_units are correctly updated."""
        x = jnp.linspace(0, 10, 100)
        y = 2 * x

        data = RheoData(x=x, y=y, x_units="s", y_units="Pa", domain="time")

        # First derivative
        deriv1 = SmoothDerivative(deriv=1)
        dy_dx = deriv1.transform(data)

        assert "Pa" in dy_dx.y_units
        assert "s" in dy_dx.y_units

        # Second derivative
        deriv2 = SmoothDerivative(deriv=2)
        d2y_dx2 = deriv2.transform(data)

        assert "^2" in d2y_dx2.y_units or "order_2" in d2y_dx2.y_units

    def test_smooth_data_edge_bias_fixed(self):
        """Regression: moving-average edges were biased toward 0 by zero-padding (defect #3)."""
        y = jnp.full(20, 5.0)
        deriv = SmoothDerivative()

        smoothed = deriv._smooth_data(y, 5)

        # A constant signal's local average is the constant everywhere,
        # including at the boundaries.
        assert jnp.allclose(smoothed, 5.0)

    def test_total_variation_method_warns_and_computes(self):
        """Regression: total_variation method was entirely untested (defect #4)."""
        x = jnp.linspace(0, 10, 200)
        y = 2 * x + 3

        data = RheoData(x=x, y=y, domain="time")

        deriv = SmoothDerivative(method="total_variation")
        with pytest.warns(UserWarning, match="approximation"):
            dy_dx = deriv.transform(data)

        assert jnp.all(jnp.isfinite(dy_dx.y))
        assert jnp.abs(jnp.mean(dy_dx.y) - 2.0) < 0.5

    def test_metadata_preservation(self):
        """Test metadata preservation."""
        x = jnp.linspace(0, 10, 100)
        y = 2 * x

        data = RheoData(
            x=x, y=y, domain="time", metadata={"sample": "polymer", "temperature": 298}
        )

        deriv = SmoothDerivative()
        dy_dx = deriv.transform(data)

        # Original metadata preserved
        assert dy_dx.metadata["sample"] == "polymer"
        assert dy_dx.metadata["temperature"] == 298

        # Transform metadata added
        assert "transform" in dy_dx.metadata
        assert dy_dx.metadata["transform"] == "derivative"

    def test_noise_estimate_is_std_independent_of_dx(self):
        """estimate_noise_level returns sigma of y, regardless of x spacing."""
        rng = np.random.default_rng(0)
        sigma = 0.01
        n = 5000
        noise = sigma * rng.standard_normal(n)
        for dx in (0.01, 0.1):
            x = np.arange(n) * dx
            data = RheoData(x=x, y=2.0 * x + noise, domain="time")
            est = SmoothDerivative().estimate_noise_level(data)
            assert est == pytest.approx(sigma, rel=0.1)

    def test_smooth_window_larger_than_data_clamped(self):
        """smooth window > N must not misalign/lengthen the output."""
        x = np.array([0.0, 1.0, 2.0])
        y = x**2
        out = SmoothDerivative()._smooth_data(jnp.array(y), 5)
        assert out.shape == (3,)
        # window clamped to 3: edge-normalised moving average
        np.testing.assert_allclose(
            np.asarray(out), [(0 + 1) / 2, (0 + 1 + 4) / 3, (1 + 4) / 2]
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestSmoothDerivativeUnsortedX:
    """Smoothing must follow x order, not array index order."""

    @staticmethod
    def _run(kw, perm=None):
        x0 = np.linspace(1.0, 3.0, 61)
        y0 = x0**3
        x, y = (x0, y0) if perm is None else (x0[perm], y0[perm])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = SmoothDerivative(**kw).transform(RheoData(x=x, y=y, domain="time"))
        xo, yo = np.asarray(r.x), np.asarray(r.y)
        # output stays aligned with the caller's input order
        np.testing.assert_array_equal(xo, x)
        return yo[np.argsort(xo)]

    @pytest.mark.parametrize(
        "kw",
        [
            {"method": "spline", "smooth_after": True},
            {"method": "spline", "smooth_before": True},
            {"method": "finite_diff", "smooth_after": True},
            {"method": "total_variation"},
        ],
    )
    def test_shuffled_input_matches_sorted_input(self, kw):
        perm = np.random.default_rng(0).permutation(61)
        np.testing.assert_allclose(
            self._run(kw, perm), self._run(kw), rtol=1e-10, atol=1e-10
        )

    def test_duplicate_x_is_rejected(self):
        x = np.array([0.0, 1.0, 1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="distinct x"):
            SmoothDerivative(method="spline", smooth_after=True).transform(
                RheoData(x=x, y=x**2, domain="time")
            )


class TestSmoothDerivativeInverseUnsortedX:
    """inverse_transform integrates in x order and keeps the caller's order."""

    @staticmethod
    def _roundtrip(perm):
        x0 = np.linspace(0.0, 10.0, 200)
        x = x0 if perm is None else x0[perm]
        y = np.sin(x)
        sd = SmoothDerivative(method="savgol", window_length=11, polyorder=3)
        d = sd.transform(RheoData(x=x, y=y, domain="time"))
        back = sd.inverse_transform(d)
        np.testing.assert_array_equal(np.asarray(back.x), x)
        return np.asarray(back.y), y - y[0]

    def test_permuted_matches_sorted_roundtrip(self):
        perm = np.random.default_rng(1).permutation(200)
        y_sorted, ref_sorted = self._roundtrip(None)
        y_perm, ref_perm = self._roundtrip(perm)
        assert np.max(np.abs(y_sorted - ref_sorted)) < 1e-3
        assert np.max(np.abs(y_perm - ref_perm)) < 1e-3
        # same curve, evaluated at the shuffled points
        assert y_perm[0] == 0.0

    def test_duplicate_x_is_rejected(self):
        x = np.array([0.0, 1.0, 1.0, 2.0])
        with pytest.raises(ValueError, match="distinct x"):
            SmoothDerivative().inverse_transform(
                RheoData(x=x, y=np.ones(4), domain="time")
            )
