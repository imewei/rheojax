"""Tests for rheojax.utils.mct_kernels (MCT memory kernel utilities)."""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax

jax, jnp = safe_import_jax()

from rheojax.utils.mct_kernels import f12_memory_kernel


@pytest.mark.smoke
class TestF12MemoryKernel:
    """Tests for the F12 schematic model memory kernel."""

    def test_basic_computation(self):
        phi = jnp.array([0.5, 0.8, 1.0])
        v1 = 0.0
        v2 = 4.0
        result = f12_memory_kernel(phi, v1, v2)
        assert result.shape == (3,)
        assert np.all(np.isfinite(np.asarray(result)))

    def test_zero_phi(self):
        """m(0) = 0 for any v1, v2."""
        phi = jnp.array([0.0])
        result = f12_memory_kernel(phi, v1=1.0, v2=4.0)
        assert abs(float(result[0])) < 1e-10

    def test_quadratic_form(self):
        """m(Phi) = v1*Phi + v2*Phi^2."""
        phi = jnp.array([0.5])
        v1 = 2.0
        v2 = 3.0
        result = f12_memory_kernel(phi, v1, v2)
        expected = v1 * 0.5 + v2 * 0.5**2
        np.testing.assert_allclose(float(result[0]), expected, rtol=1e-10)

    def test_glass_transition_value(self):
        """At v2=4, phi=1: m(1) = v2 = 4."""
        phi = jnp.array([1.0])
        result = f12_memory_kernel(phi, v1=0.0, v2=4.0)
        np.testing.assert_allclose(float(result[0]), 4.0, rtol=1e-10)

    def test_array_input(self):
        phi = jnp.linspace(0, 1, 50)
        result = f12_memory_kernel(phi, v1=0.0, v2=4.0)
        assert result.shape == (50,)
        # Should be monotonically increasing for v1=0, v2>0
        diffs = np.diff(np.asarray(result))
        assert np.all(diffs >= -1e-10)


class TestGlassTransitionCriterionF12:
    """f_neq is the larger root of 1 = (1 - f)(v1 + v2 f) on the glass side."""

    @staticmethod
    def _largest_root(v1, v2):
        return max(np.roots([v2, v1 - v2, 1.0 - v1]).real)

    @pytest.mark.parametrize("v1", [0.0, 0.2, 0.5, 0.9, 0.99])
    @pytest.mark.parametrize("eps", [1e-9, 1e-6, 1e-3, 0.01, 0.1, 1.0])
    def test_f_neq_matches_quadratic_root(self, v1, eps):
        from rheojax.utils.mct_kernels import glass_transition_criterion

        s = np.sqrt(1.0 - v1)
        v2 = (1.0 + s) ** 2 * (1.0 + eps)
        info = glass_transition_criterion(v1, v2)
        assert info["is_glass"]
        f_c = s / (1.0 + s)
        # Square-root cusp: f - f_c ~ sqrt(eps) near the transition.
        np.testing.assert_allclose(
            info["f_neq"], self._largest_root(v1, v2), rtol=1e-12, atol=1e-7
        )
        assert info["f_neq"] >= f_c * (1.0 - 1e-12)
        f = info["f_neq"]
        np.testing.assert_allclose(
            f / (1.0 - f), v1 * f + v2 * f * f, rtol=1e-6, atol=1e-6
        )

    def test_reported_repro_cases(self):
        from rheojax.utils.mct_kernels import glass_transition_criterion

        for v2, expected in [(2.95, 0.469518), (2.92, 0.436312), (3.2, 0.5693)]:
            info = glass_transition_criterion(0.5, v2)
            assert info["is_glass"]
            assert info["f_neq"] == pytest.approx(expected, abs=1e-4)

    @pytest.mark.parametrize("v1", [0.0, 0.5, 0.9])
    def test_critical_line_is_arrested_with_f_c(self, v1):
        """Type-B transition: f jumps 0 → f_c at v2_c, and the critical point
        itself is arrested (Φ(∞) = f_c), so ε = 0 gives is_glass with f = f_c."""
        from rheojax.utils.mct_kernels import glass_transition_criterion

        s = np.sqrt(1.0 - v1)
        v2_c = (1.0 + s) ** 2
        f_c = s / (1.0 + s)

        at = glass_transition_criterion(v1, v2_c)
        assert at["epsilon"] == 0.0
        assert at["is_glass"]
        assert at["f_neq"] == pytest.approx(f_c, rel=1e-14)

        below = glass_transition_criterion(v1, np.nextafter(v2_c, 0.0))
        assert not below["is_glass"]
        assert below["f_neq"] == 0.0

        # Right limit: f - f_c ~ sqrt(eps), so one ulp above gives ~1e-8 offset.
        above = glass_transition_criterion(v1, np.nextafter(v2_c, np.inf))
        assert above["is_glass"]
        assert above["f_neq"] == pytest.approx(f_c, abs=1e-7)

    def test_linear_vertex_above_one(self):
        """v1 >= 1 arrests for any v2 > 0; f_neq stays inside [0, 1)."""
        from rheojax.utils.mct_kernels import glass_transition_criterion

        for v1, v2 in [(1.0, 0.5), (1.5, 0.5), (3.0, 2.0)]:
            info = glass_transition_criterion(v1, v2)
            assert info["is_glass"]
            np.testing.assert_allclose(
                info["f_neq"], self._largest_root(v1, v2), rtol=1e-12, atol=1e-15
            )
            assert 0.0 <= info["f_neq"] < 1.0

    @pytest.mark.parametrize(
        ("v1", "expected"),
        [(2.0, 0.5), (5.0, 0.8), (1.0 + 1e-12, 1e-12), (1.0, 0.0), (0.5, 0.0)],
    )
    def test_f1_endpoint_v2_zero(self, v1, expected):
        """v2 = 0 is the F1 model f/(1-f) = v1 f: arrest for v1 > 1 with
        f = 1 - 1/v1 (continuous, type-A), fluid with f = 0 for v1 <= 1."""
        from rheojax.utils.mct_kernels import glass_transition_criterion

        info = glass_transition_criterion(v1, 0.0)
        assert info["is_glass"] == (v1 > 1.0)
        f_exact = (v1 - 1.0) / v1 if v1 > 1.0 else 0.0
        assert info["f_neq"] == pytest.approx(f_exact, rel=1e-12, abs=0.0)
        assert info["f_neq"] == pytest.approx(expected, rel=1e-3, abs=1e-15)

    @pytest.mark.parametrize("v1", [0.0, 0.3, 0.5, 0.9])
    def test_lambda_exponent_exact(self, v1):
        """F12 exponent parameter λ = (1 - f_c)³ m''(f_c)/2 = 1/(1 + √(1 - v1))."""
        from rheojax.utils.mct_kernels import glass_transition_criterion

        s = np.sqrt(1.0 - v1)
        v2_c = (1.0 + s) ** 2
        f_c = s / (1.0 + s)
        info = glass_transition_criterion(v1, 3.0 * v2_c)
        np.testing.assert_allclose(
            info["lambda_exponent"], (1.0 - f_c) ** 3 * v2_c, rtol=1e-12
        )


class TestEquilibriumCorrelatorF12LongTime:
    """Φ(t→∞) of the quiescent F12 correlator: the largest root of
    Φ/(1-Φ) = m(Φ) in the glass, 0 in the liquid."""

    @pytest.mark.parametrize(("v1", "v2"), [(0.0, 6.0), (0.0, 4.5), (0.5, 3.2)])
    def test_glass_plateau_persists(self, v1, v2):
        from rheojax.utils.mct_kernels import (
            glass_transition_criterion,
            solve_equilibrium_correlator_f12,
        )

        f = glass_transition_criterion(v1, v2)["f_neq"]
        assert f > 0.0
        t = jnp.logspace(-2, 3, 50)
        phi = np.asarray(solve_equilibrium_correlator_f12(t, v1, v2, 1.0, 20000))
        # Monotone decay from Φ(0) = 1 onto the plateau, which then persists.
        assert np.all(np.diff(phi) <= 1e-12)
        np.testing.assert_allclose(phi[-10:], f, rtol=1e-9)

    @pytest.mark.parametrize(("v1", "v2"), [(0.0, 3.0), (0.5, 2.5)])
    def test_liquid_decays_to_zero(self, v1, v2):
        from rheojax.utils.mct_kernels import solve_equilibrium_correlator_f12

        t = jnp.logspace(-2, 3, 50)
        phi = np.asarray(solve_equilibrium_correlator_f12(t, v1, v2, 1.0, 20000))
        assert phi[0] > 0.9
        assert abs(phi[-1]) < 1e-12
