"""
Tests for SGR (Soft Glassy Rheology) kernel functions.

These tests validate correctness of SGR kernel implementations following Sollich 1998:
1. Trap distribution normalization
2. G0(x) equilibrium modulus values and phase transitions
3. Gp(x, z) power-law scaling in viscoelastic regime
4. Z(x, omega) partition function
5. JAX compatibility (jit, vmap)
6. Numerical stability near glass transition (x=1)

Test Philosophy
--------------
- Focus on physical accuracy (±1% of analytical values)
- Verify power-law scaling exponents match theory
- Test phase transitions at x=1 (glass) and x=2 (Newtonian)
- Ensure GPU acceleration via JIT compilation
- Validate vectorization for frequency sweeps
"""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.utils.sgr_kernels import G0, Gp, Z, power_law_exponent, rho_trap

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()


class TestTrapDistribution:
    """Test exponential trap distribution rho(E)."""

    def test_rho_trap_normalization(self):
        """Test that rho(E) = exp(-E) is properly normalized."""
        # Integrate rho(E) from 0 to large E
        E_grid = jnp.linspace(0, 20, 1000)
        rho_vals = rho_trap(E_grid)
        integral = jnp.trapezoid(rho_vals, E_grid)

        # Should equal 1 (normalized probability distribution)
        np.testing.assert_allclose(integral, 1.0, rtol=1e-3)

    def test_rho_trap_values(self):
        """Test rho(E) values match exp(-E)."""
        E_test = jnp.array([0.0, 1.0, 2.0, 5.0])
        expected = jnp.exp(-E_test)
        result = rho_trap(E_test)

        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_rho_trap_negative_energies(self):
        """Test that rho(E) = 0 for E < 0 (unphysical)."""
        E_negative = jnp.array([-1.0, -0.5, -0.1])
        result = rho_trap(E_negative)

        np.testing.assert_allclose(result, 0.0, atol=1e-10)

    def test_rho_trap_scalar_input(self):
        """Test scalar input returns scalar output."""
        result = rho_trap(1.0)
        assert isinstance(result, (float, jnp.ndarray))
        if isinstance(result, jnp.ndarray):
            assert result.shape == ()


class TestEquilibriumModulus:
    """Test G0(x) equilibrium modulus."""

    def test_G0_numerical_integration(self):
        """Test G0(x) values via numerical integration."""
        x_vals = jnp.array([1.0, 1.2, 1.5, 1.8, 2.0])

        result = G0(x_vals)

        # Should be positive and finite
        assert jnp.all(result > 0)
        assert jnp.all(jnp.isfinite(result))

        # Spot check some values (computed numerically)
        # G0 decreases with increasing x (more fluid-like)
        assert 0.6 < result[0] < 0.8  # x=1.0: ~0.75
        assert 0.6 < result[1] < 0.75  # x=1.2: ~0.70
        assert 0.5 < result[2] < 0.7  # x=1.5: ~0.64

    def test_G0_matches_closed_form(self):
        """G0(x) = 1 - (x/(1+x))^2 exactly, including large x."""
        x_vals = np.array([1e-3, 0.1, 0.5, 1.0, 1.5, 2.0, 10.0, 1e3, 1e8])
        expected = (1.0 + 2.0 * x_vals) / (1.0 + x_vals) ** 2
        np.testing.assert_allclose(np.asarray(G0(x_vals)), expected, rtol=1e-12)
        assert float(G0(1.0)) == pytest.approx(0.75, rel=1e-14)

    def test_G0_glass_transition_range(self):
        """Test G0(x) in glass-Newtonian transition range."""
        # Test specific values from spec
        x_test = jnp.array([1.2, 1.5, 1.8, 2.0])
        result = G0(x_test)

        # Should all be positive and finite
        assert jnp.all(result > 0)
        assert jnp.all(jnp.isfinite(result))

        # G0 should DECREASE monotonically with x (becomes more fluid-like)
        assert result[0] > result[1] > result[2] > result[3]

    def test_G0_limits(self):
        """Test G0(x) asymptotic limits."""
        # x → 0 limit: G0 → 1 (deeply glassy, all particles stuck)
        # The integrand has (1 - exp(-E/x)) which → 1 as x → 0
        assert G0(0.01) > 0.95

        # For increasing x, G0 should DECREASE (becomes more fluid-like)
        # as thermal energy allows trap hopping
        assert G0(0.5) > G0(1.0) > G0(2.0)

    def test_G0_non_negative(self):
        """Test that G0(x) >= 0 for all x > 0."""
        x_vals = jnp.logspace(-2, 1, 50)  # 0.01 to 10
        result = G0(x_vals)

        assert jnp.all(result >= 0)

    def test_G0_scalar_input(self):
        """Test scalar input returns scalar output."""
        result = G0(1.5)
        assert isinstance(result, (float, jnp.ndarray))
        if isinstance(result, jnp.ndarray):
            assert result.shape == ()

    def test_G0_array_input(self):
        """Test array input returns array output."""
        x_vals = jnp.array([1.0, 1.5, 2.0])
        result = G0(x_vals)
        assert result.shape == x_vals.shape


class TestFrequencyDependentModulus:
    """Test Gp(x, z) frequency-dependent complex modulus."""

    def test_Gp_power_law_scaling(self):
        """Test SGR Gp physical behavior for 1 < x < 2.

        With the corrected Sollich 1998 formula (tau_E = tau0 * exp(E/x)):
        - G'(omega) increases monotonically toward the elastic plateau G0(x).
        - G''(omega) has a peak at an intermediate frequency and is NOT
          monotonically increasing across a wide frequency sweep. The power-law
          G' ~ G'' ~ omega^(x-1) applies only in the low-frequency sub-plateau
          regime (omega*tau0 << 1).
        """
        x = 1.5  # Power-law regime: x in (1, 2)

        # Low-frequency sweep (omega*tau0 << 1) where power-law applies
        omega_tau0_low = jnp.logspace(-3, -1, 20)
        G_prime_low, G_double_prime_low = jax.vmap(lambda w: Gp(x, w))(omega_tau0_low)

        # Fit G' power-law slope in low-frequency log-log space
        log_omega = jnp.log10(omega_tau0_low[3:-3])
        alpha_prime = jnp.polyfit(log_omega, jnp.log10(G_prime_low[3:-3]), 1)[0]

        # G' slope should be positive (increasing toward plateau) in low-freq regime
        assert 0 < alpha_prime < 2, f"G' slope {alpha_prime} not in (0, 2)"

        # Full sweep: G'' must always be positive (physical constraint)
        omega_tau0_full = jnp.logspace(-2, 2, 50)
        G_prime_full, G_double_prime_full = jax.vmap(lambda w: Gp(x, w))(
            omega_tau0_full
        )
        assert jnp.all(G_prime_full > 0), "G' must be positive at all frequencies"
        assert jnp.all(G_double_prime_full > 0), (
            "G'' must be positive at all frequencies"
        )

        # G' approaches plateau at high frequency (elastic limit)
        assert float(G_prime_full[-1]) > float(G_prime_full[0]), (
            "G' should increase with omega"
        )

        # G'' has a peak at intermediate frequency (not monotone over full range)
        # This is the physically correct SGR behavior (Sollich 1998)
        gpp_peak = jnp.max(G_double_prime_full)
        assert float(gpp_peak) > float(G_double_prime_full[0]), (
            "G'' should peak above low-freq value"
        )

    def test_Gp_multiple_x_values(self):
        """Test power-law scaling for different x values."""
        x_vals = jnp.array([1.2, 1.5, 1.8])
        omega_tau0 = 1.0

        # Compute moduli for each x
        results = jax.vmap(lambda x_val: Gp(x_val, omega_tau0))(x_vals)
        G_prime, G_double_prime = results

        # All should be positive
        assert jnp.all(G_prime > 0)
        assert jnp.all(G_double_prime > 0)

        # G'' should be larger than G' at low-to-moderate frequencies for viscoelastic fluids
        # (viscous response dominates)
        # Actually this depends on frequency relative to relaxation time
        # At omega*tau0 = 1, we're in the transition region

    def test_Gp_low_frequency_limit(self):
        """Low-frequency SGR scaling (Sollich 1998, 1 < x < 2).

        G' ~ G'' ~ omega^(x-1) and G''/G' -> tan(pi (x-1)/2) as omega -> 0.
        (Previously asserted G'' > G' at x=1.5; the exact limit ratio there is 1
        and the old inflated ratio came from the incorrect extra-E weight.)
        """
        for x in (1.3, 1.5, 1.8):
            w = np.array([1e-9, 1e-8])
            gp, gpp = (np.array([float(Gp(x, v)[i]) for v in w]) for i in (0, 1))
            slope_p = np.diff(np.log10(gp))[0]
            slope_pp = np.diff(np.log10(gpp))[0]
            np.testing.assert_allclose(slope_p, x - 1.0, atol=1e-2)
            np.testing.assert_allclose(slope_pp, x - 1.0, atol=1e-2)
            np.testing.assert_allclose(
                gpp[0] / gp[0], np.tan(np.pi * (x - 1.0) / 2.0), rtol=2e-2
            )

    @pytest.mark.parametrize("x", [1.05, 1.3, 1.5, 1.8, 2.5])
    @pytest.mark.parametrize("z", [1e-8, 1e-4, 1e-1, 1.0, 1e2, 1e6])
    def test_Gp_matches_adaptive_quadrature(self, x, z):
        """Gp equals direct quadrature of a*exp(-a l) i z e^l/(1+i z e^l) dl."""
        from scipy.integrate import quad

        a = x - 1.0
        L = max(-np.log(z), 0.0)
        pts = [0.0, L, L + 30.0, L + 80.0]

        def part(p):
            def f(l):
                y = z * np.exp(l)
                return a * np.exp(-a * l) * (y * y if p == 0 else y) / (1 + y * y)

            return sum(
                quad(f, pts[i], pts[i + 1], limit=1000, epsabs=0, epsrel=1e-13)[0]
                for i in range(3)
            )

        ex_p = part(0) + np.exp(-a * (L + 80.0))
        ex_pp = part(1)
        gp, gpp = Gp(x, z)
        np.testing.assert_allclose(float(gp), ex_p, rtol=1e-9)
        np.testing.assert_allclose(float(gpp), ex_pp, rtol=1e-9)

    def test_Gp_high_frequency_limit(self):
        """G'(omega -> inf) -> 1 (unit modulus scale), G'' -> 0; x-independent."""
        for x in (1.2, 1.5, 2.5):
            G_prime, G_double_prime = Gp(x, 1e8)
            np.testing.assert_allclose(float(G_prime), 1.0, rtol=1e-8)
            assert float(G_double_prime) < 1e-6

    def test_Gp_glass_limit_is_elastic(self):
        """x <= 1 (no equilibrium distribution): continuous elastic limit."""
        for x in (0.7, 1.0):
            G_prime, G_double_prime = Gp(x, 1.0)
            np.testing.assert_allclose(float(G_prime), 1.0, atol=1e-5)
            assert float(G_double_prime) < 1e-5


class TestTimeDomainKernels:
    """G_relax(x, s) and J_creep(x, s) consistency with the Gp spectrum."""

    @pytest.mark.parametrize("x", [1.2, 1.5, 1.8, 2.5])
    def test_G_relax_matches_quadrature(self, x):
        from scipy.integrate import quad

        from rheojax.utils.sgr_kernels import G_relax

        a = x - 1.0
        for s in (1e-4, 1e-1, 1.0, 1e2, 1e5):
            ex = quad(
                lambda l: a * np.exp(-a * l) * np.exp(-s * np.exp(-l)),
                0,
                400,
                points=[np.log(s) if s > 1 else 1.0],
                limit=1000,
                epsabs=0,
                epsrel=1e-12,
            )[0]
            np.testing.assert_allclose(float(G_relax(x, s)), ex, rtol=1e-9)

    def test_G_relax_is_fourier_pair_of_Gp(self):
        """G*(omega) = i omega * int G(t) exp(-i omega t) dt at x=1.5."""
        from scipy.integrate import quad

        from rheojax.utils.sgr_kernels import G_relax

        x, w = 1.5, 0.3
        sin_t = quad(
            lambda s: float(G_relax(x, s)), 0, np.inf, weight="sin", wvar=w, limit=500
        )[0]
        cos_t = quad(
            lambda s: float(G_relax(x, s)), 0, np.inf, weight="cos", wvar=w, limit=500
        )[0]
        gp, gpp = Gp(x, w)
        np.testing.assert_allclose(w * sin_t, float(gp), rtol=2e-3)
        np.testing.assert_allclose(w * cos_t, float(gpp), rtol=2e-3)

    @pytest.mark.parametrize("x", [0.8, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0])
    def test_G_relax_integral_matches_quadrature(self, x):
        """Closed-form int_0^s G ds equals numerical quadrature of G_relax."""
        from scipy.integrate import quad

        from rheojax.utils.sgr_kernels import G_relax, G_relax_integral

        for s in (1e-3, 1.0, 1e2, 1e4):
            # integrate in log-time to resolve the s -> 0 end
            ex = quad(
                lambda u: float(G_relax(x, np.exp(u))) * np.exp(u),
                -40.0,
                np.log(s),
                limit=500,
                epsabs=0,
                epsrel=1e-12,
            )[0]
            np.testing.assert_allclose(float(G_relax_integral(x, s)), ex, rtol=1e-6)

    def test_G_relax_integral_limits(self):
        from rheojax.utils.sgr_kernels import G_relax_integral

        np.testing.assert_allclose(float(G_relax_integral(1.5, 1e-8)), 1e-8, rtol=1e-6)
        assert float(G_relax_integral(1.5, 0.0)) == 0.0
        # x > 2 plateau: int_0^inf G = (x-1)/(x-2)
        for x in (2.5, 3.0):
            np.testing.assert_allclose(
                float(G_relax_integral(x, 1e12)), (x - 1) / (x - 2), rtol=1e-5
            )
        # x <= 2: no plateau
        assert float(G_relax_integral(1.5, 1e8)) > 10 * float(
            G_relax_integral(1.5, 1e4)
        )

    @pytest.mark.parametrize("x", [1.05, 1.2, 1.5, 1.8, 2.0, 2.5])
    def test_J_creep_convolution_identity(self, x):
        """int_0^T G(T-s) J(s) ds = T (to ~2e-3) over T/tau0 = 1e-2..1e8."""
        from rheojax.utils.sgr_kernels import G_relax, J_creep

        for T in (1e-2, 1.0, 1e2, 1e4, 1e6, 1e8):
            u = np.concatenate([[0.0], np.logspace(-9, np.log10(T), 20000)])
            G = np.asarray(G_relax(x, u))
            J = np.asarray(J_creep(x, np.maximum(T - u, 1e-15)))
            np.testing.assert_allclose(np.trapezoid(G * J, u) / T, 1.0, atol=2e-3)

    # x = 2 (a = 1) is a removable singularity of the closed-form integral
    # a/(a-1) * [...]; the kernels must be smooth and accurate through it.
    NEAR_X2 = [
        1.999999,
        2.0 - 1e-9,
        2.0 - 1e-6 + 1e-14,
        2.0,
        2.0 + 1e-9,
        2.000001,
        2.0009,
        1.9991,
    ]

    @pytest.mark.parametrize("x", NEAR_X2)
    def test_G_relax_integral_through_a_equals_1(self, x):
        from scipy.integrate import quad

        from rheojax.utils.sgr_kernels import G_relax, G_relax_integral

        for s in (1e-3, 1.0, 50.0, 1e3):
            ex = quad(
                lambda u: float(G_relax(x, np.exp(u))) * np.exp(u),
                -40.0,
                np.log(s),
                limit=500,
                epsabs=0,
                epsrel=1e-12,
            )[0]
            np.testing.assert_allclose(float(G_relax_integral(x, s)), ex, rtol=1e-8)

    def test_G_relax_unbiased_at_x2(self):
        """G(2, s) = (1 - e^-s)/s exactly (no additive shift of a)."""
        from rheojax.utils.sgr_kernels import G_relax

        s = np.logspace(-6, 4, 11)
        np.testing.assert_allclose(
            np.asarray(G_relax(2.0, s)), -np.expm1(-s) / s, rtol=1e-13
        )

    def test_Ein_matches_quadrature(self):
        """Phi(a=1, T) = Ein(T): series (T<=8) and E1 continued fraction (T>8)."""
        from scipy.integrate import quad

        from rheojax.utils.sgr_kernels import _Ein

        T = np.array([1e-9, 1e-3, 0.5, 3.0, 7.999, 8.001, 20.0, 1e3, 1e9])
        ex = [
            quad(
                lambda u: -np.expm1(-np.exp(u)), -60, np.log(t), limit=500, epsrel=1e-13
            )[0]
            for t in T
        ]
        np.testing.assert_allclose(np.asarray(_Ein(jnp.asarray(T))), ex, rtol=1e-11)

    @pytest.mark.parametrize("x", NEAR_X2)
    def test_J_creep_continuous_and_finite_near_x2(self, x):
        from rheojax.utils.sgr_kernels import J_creep

        s = np.logspace(-3, 10, 14)
        J = np.asarray(J_creep(x, s))
        J2 = np.asarray(J_creep(2.0, s))
        assert np.all(np.isfinite(J))
        # J depends smoothly on x: |dlnJ/dx| <~ ln(s) <= 25 over this range
        np.testing.assert_allclose(J, J2, rtol=30.0 * abs(x - 2.0) + 1e-9, atol=0)

    @pytest.mark.parametrize("x", [1.5, 1.9991, 2.0, 2.0009, 2.5])
    def test_kernel_grads_finite_and_match_fd(self, x):
        from rheojax.utils.sgr_kernels import G_relax_integral, J_creep

        h = 1e-5
        for f in (J_creep, G_relax_integral):
            g = float(jax.grad(lambda x_, f=f: f(x_, 30.0))(x))
            fd = (float(f(x + h, 30.0)) - float(f(x - h, 30.0))) / (2 * h)
            assert np.isfinite(g)
            np.testing.assert_allclose(g, fd, rtol=1e-5)

    @pytest.mark.parametrize("x", [1.05, 1.3, 1.7, 2.0, 2.5])
    def test_J_creep_matches_fine_grid_reference(self, x):
        """Self-consistency against a 4x denser solve (same scheme)."""
        import rheojax.utils.sgr_kernels as K

        n = 4
        lo, hi = K._J_LOG10_MIN, K._J_LOG10_MAX
        fine = np.concatenate(
            [
                [0.0],
                10.0
                ** np.linspace(lo, hi, int(round((hi - lo) * K._J_PER_DECADE)) * n + 1),
            ]
        )
        a = K._a_exponent(x)
        ds = fine[1:] - fine[:-1]
        mids = fine[:-1] + K._J_COLLOC * ds
        ii, jj = np.tril_indices(mids.size)
        Phi = (
            jnp.zeros((mids.size, fine.size))
            .at[ii, jj]
            .set(K._Phi_relax(a, jnp.asarray(mids[ii] - fine[jj])))
        )
        q = jax.scipy.linalg.solve_triangular(
            Phi[:, :-1] - Phi[:, 1:], 1.0 - K.G_relax(x, mids), lower=True
        )
        J_fine = 1.0 + np.cumsum(np.asarray(q) * ds)
        sq = np.logspace(-2, 9, 80)
        ref = np.exp(np.interp(np.log(sq), np.log(fine[1:]), np.log(J_fine)))
        np.testing.assert_allclose(np.asarray(K.J_creep(x, sq)), ref, rtol=2e-3)

    def test_J_creep_limits_and_grad(self):
        from rheojax.utils.sgr_kernels import J_creep

        np.testing.assert_allclose(float(J_creep(1.5, 1e-10)), 1.0, atol=1e-6)
        # glass phase: non-relaxing plateau
        np.testing.assert_allclose(np.asarray(J_creep(0.8, [1.0, 1e4])), 1.0, atol=1e-3)
        # long-time x>2: linear growth (finite viscosity)
        j = np.asarray(J_creep(2.5, [1e10, 1e11]))
        np.testing.assert_allclose(j[1] / j[0], 10.0, rtol=2e-2)
        g = jax.grad(lambda x: J_creep(x, 10.0))(1.5)
        assert np.isfinite(float(g)) and float(g) > 0


class TestFrequencyDependentModulusShape:
    """Vectorization and positivity of Gp."""

    def test_Gp_vectorization(self):
        """Test vectorized evaluation over frequency array."""
        x = 1.5
        omega_vals = jnp.logspace(-2, 2, 50)

        # Should work with vmap
        G_prime, G_double_prime = jax.vmap(lambda w: Gp(x, w))(omega_vals)

        assert G_prime.shape == omega_vals.shape
        assert G_double_prime.shape == omega_vals.shape

    def test_Gp_positive_definite(self):
        """Test that G' >= 0 and G'' >= 0 for all frequencies."""
        x_vals = jnp.array([1.2, 1.5, 1.8, 2.0])
        omega_vals = jnp.logspace(-2, 2, 20)

        for x in x_vals:
            G_prime, G_double_prime = jax.vmap(lambda w: Gp(x, w))(omega_vals)

            assert jnp.all(G_prime >= 0), f"G' negative for x={x}"
            assert jnp.all(G_double_prime >= 0), f"G'' negative for x={x}"


class TestPartitionFunction:
    """Test Z(x, omega) partition function."""

    def test_Z_analytical_formula(self):
        """Test Z(x) matches analytical formula: Z = x / (x + 1)."""
        x_vals = jnp.array([0.5, 1.0, 1.5, 2.0, 5.0])
        expected = x_vals / (x_vals + 1.0)

        result = Z(x_vals, omega_tau0=1.0)

        np.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_Z_frequency_independent(self):
        """Test that Z is independent of frequency for equilibrium SGR."""
        x = 1.5
        omega_vals = jnp.logspace(-2, 2, 20)

        Z_vals = Z(x, omega_vals)

        # All values should be the same
        assert jnp.allclose(Z_vals, Z_vals[0])

    def test_Z_limits(self):
        """Test Z(x) asymptotic limits."""
        # x → 0: Z → 0 (deeply glassy, all traps occupied)
        assert Z(0.01, 1.0) < 0.02

        # x → ∞: Z → 1 (high temperature, traps unoccupied)
        assert Z(100.0, 1.0) > 0.99

    def test_Z_range(self):
        """Test that 0 <= Z(x) <= 1 for all x > 0."""
        x_vals = jnp.logspace(-2, 2, 50)
        Z_vals = Z(x_vals, omega_tau0=1.0)

        assert jnp.all(Z_vals >= 0)
        assert jnp.all(Z_vals <= 1)


class TestNumericalStability:
    """Test numerical stability near glass transition and edge cases."""

    def test_G0_near_glass_transition(self):
        """Test G0(x) stability near x=1 (glass transition)."""
        # Test values very close to x=1
        x_vals = jnp.array([0.95, 0.99, 1.0, 1.01, 1.05])
        result = G0(x_vals)

        # Should be smooth and monotonic
        assert jnp.all(jnp.isfinite(result))
        assert jnp.all(result >= 0)

        # G0 should be continuous at x=1
        G0_below = G0(0.999)
        G0_at = G0(1.0)
        G0_above = G0(1.001)

        # Continuity check (within numerical precision)
        assert abs(G0_at - G0_below) < 0.01
        assert abs(G0_above - G0_at) < 0.01

    def test_Gp_near_glass_transition(self):
        """Test Gp(x, z) stability near x=1."""
        x_vals = jnp.array([0.95, 1.0, 1.05])
        omega_tau0 = 1.0

        results = jax.vmap(lambda x_val: Gp(x_val, omega_tau0))(x_vals)
        G_prime, G_double_prime = results

        # Should be finite and non-negative
        assert jnp.all(jnp.isfinite(G_prime))
        assert jnp.all(jnp.isfinite(G_double_prime))
        assert jnp.all(G_prime >= 0)
        assert jnp.all(G_double_prime >= 0)

    def test_Gp_extreme_frequencies(self):
        """Test Gp at very low and very high frequencies."""
        x = 1.5

        # Very low frequency
        omega_low = 1e-6
        G_prime_low, G_double_prime_low = Gp(x, omega_low)
        assert jnp.isfinite(G_prime_low)
        assert jnp.isfinite(G_double_prime_low)

        # Very high frequency
        omega_high = 1e6
        G_prime_high, G_double_prime_high = Gp(x, omega_high)
        assert jnp.isfinite(G_prime_high)
        assert jnp.isfinite(G_double_prime_high)


class TestJAXCompatibility:
    """Test JAX transformations (jit, vmap, grad)."""

    def test_G0_jit_compilation(self):
        """Test that G0 JIT compiles successfully."""

        @jax.jit
        def compute_G0(x):
            return G0(x)

        x_test = 1.5
        result = compute_G0(x_test)

        assert jnp.isfinite(result)

    def test_Gp_jit_compilation(self):
        """Test that Gp JIT compiles successfully."""

        @jax.jit
        def compute_Gp(x, omega):
            return Gp(x, omega)

        result = compute_Gp(1.5, 1.0)
        G_prime, G_double_prime = result

        assert jnp.isfinite(G_prime)
        assert jnp.isfinite(G_double_prime)

    def test_G0_vmap(self):
        """Test G0 vectorization with vmap."""
        x_vals = jnp.array([1.0, 1.5, 2.0])

        # Vmap over x values
        result = jax.vmap(G0)(x_vals)

        assert result.shape == x_vals.shape
        assert jnp.all(jnp.isfinite(result))

    def test_Gp_vmap_over_frequencies(self):
        """Test Gp vectorization over frequency array."""
        x = 1.5
        omega_vals = jnp.logspace(-1, 1, 10)

        # Vmap over omega
        results = jax.vmap(lambda w: Gp(x, w))(omega_vals)
        G_prime, G_double_prime = results

        assert G_prime.shape == omega_vals.shape
        assert G_double_prime.shape == omega_vals.shape


class TestPhysicalBehavior:
    """Test physical phase regimes from SGR theory."""

    def test_power_law_exponent_values(self):
        """Test theoretical power-law exponent = x - 1."""
        x_vals = jnp.array([1.2, 1.5, 1.8])
        expected = x_vals - 1.0

        result = jax.vmap(power_law_exponent)(x_vals)

        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_glass_regime_x_less_than_1(self):
        """Test solid-like behavior for x < 1 (glass phase)."""
        x_glass = 0.8
        omega_tau0 = 1.0

        G_prime, G_double_prime = Gp(x_glass, omega_tau0)

        # In glass phase, elastic response (G') should be significant
        # Both should be positive
        assert G_prime > 0
        assert G_double_prime > 0

    def test_power_law_regime_1_less_x_less_2(self):
        """Test power-law viscoelastic behavior for 1 < x < 2."""
        x_power_law = 1.5
        omega_tau0 = 1.0

        G_prime, G_double_prime = Gp(x_power_law, omega_tau0)

        # In power-law regime, both moduli should be comparable
        assert G_prime > 0
        assert G_double_prime > 0

        # Ratio should be within reasonable range (not extremely different)
        ratio = G_prime / G_double_prime
        assert 0.1 < ratio < 10.0  # Within one order of magnitude

    def test_newtonian_regime_x_greater_equal_2(self):
        """Test Newtonian behavior for x >= 2."""
        x_newtonian = 2.5
        omega_tau0 = 1.0

        G_prime, G_double_prime = Gp(x_newtonian, omega_tau0)

        # For x >= 2, material approaches Newtonian behavior
        # At moderate frequencies, G'' should dominate (viscous)
        assert G_double_prime > 0

        # For Newtonian fluid, G' ~ omega^2, G'' ~ omega
        # So at omega=1, G'' should be larger than G'
        # (This is approximate - full Newtonian behavior requires x >> 2)


def _gp_reference(x, z):
    """Independent adaptive quadrature of the Gp integral in l = ln(tau/tau0)."""
    from scipy import integrate

    a = x - 1.0
    f1 = lambda l: (
        a * np.exp(-a * l) * (z * np.exp(l)) ** 2 / (1 + (z * np.exp(l)) ** 2)
    )  # noqa: E731
    f2 = lambda l: a * np.exp(-a * l) * (z * np.exp(l)) / (1 + (z * np.exp(l)) ** 2)  # noqa: E731
    lc = max(-np.log(z), 0.0)
    pts = sorted({0.0, max(lc - 10.0, 0.0), lc, lc + 10.0, lc + 60.0})
    g1 = sum(
        integrate.quad(f1, pts[i], pts[i + 1], limit=200, epsrel=1e-13)[0]
        for i in range(len(pts) - 1)
    ) + np.exp(-a * (lc + 60.0))
    g2 = sum(
        integrate.quad(f2, pts[i], pts[i + 1], limit=200, epsrel=1e-13)[0]
        for i in range(len(pts) - 1)
    )
    return g1, g2


class TestGpLowFrequency:
    """Gp has no floor on omega*tau0 inside the physical range."""

    @pytest.mark.parametrize("x", [1.01, 1.05, 1.5, 2.0, 2.5, 3.5, 5.0])
    @pytest.mark.parametrize("z", [1e-14, 1e-12, 1e-8, 1e-3, 1.0, 1e3, 1e6])
    def test_matches_independent_quadrature(self, x, z):
        g1, g2 = (float(v) for v in Gp(x, z))
        r1, r2 = _gp_reference(x, z)
        np.testing.assert_allclose([g1, g2], [r1, r2], rtol=1e-8)

    @pytest.mark.parametrize("x", [2.5, 3.5])
    def test_extreme_low_frequency_viscous_limit(self, x):
        """z -> 0 for x > 2: G'' -> z a/(a-1) (finite zero-shear viscosity)."""
        a = x - 1.0
        z = 1e-200
        g1, g2 = (float(v) for v in Gp(x, z))
        np.testing.assert_allclose(g2, z * a / (a - 1.0), rtol=1e-10)
        assert np.isfinite(g1) and g1 >= 0.0

    def test_gradients_follow_frequency_below_old_floor(self):
        z = 1e-12
        for x in (1.05, 1.5, 2.5):
            d_z = jax.grad(lambda zz, xx=x: Gp(xx, zz)[1])(z)
            fd = (float(Gp(x, z * 1.001)[1]) - float(Gp(x, z / 1.001)[1])) / (
                z * 1.001 - z / 1.001
            )
            np.testing.assert_allclose(float(d_z), fd, rtol=1e-5)
            d_x = jax.grad(lambda xx: Gp(xx, z)[0])(x)
            assert np.isfinite(float(d_x))


class TestGpZeroFrequencyAndLogCases:
    """omega*tau0 -> 0 limit and derivatives at the logarithmic cases x = 2, 3."""

    @pytest.mark.parametrize(
        "x,gp0", [(1.001, 0.0), (1.5, 0.0), (2.5, 0.0), (0.8, 1.0)]
    )
    def test_zero_frequency_limit(self, x, gp0):
        g1, g2 = (float(v) for v in Gp(x, 0.0))
        assert (g1, g2) == (gp0, 0.0)

    @pytest.mark.parametrize("z", [1e-297, 1e-307, 5e-324])
    def test_tiny_positive_frequency_is_finite(self, z):
        for x in (1.05, 1.5, 2.0, 2.5, 3.0, 3.5):
            g1, g2 = (float(v) for v in Gp(x, z))
            assert np.isfinite(g1) and np.isfinite(g2) and g1 >= 0 and g2 >= 0

    @pytest.mark.parametrize("x,idx", [(2.0, 1), (3.0, 0), (1.999, 1), (3.001, 0)])
    def test_gradient_in_x_matches_finite_difference(self, x, idx):
        z, h = 1e-30, 1e-5
        g = float(jax.grad(lambda xx: Gp(xx, z)[idx])(x))
        fd = (float(Gp(x + h, z)[idx]) - float(Gp(x - h, z)[idx])) / (2 * h)
        np.testing.assert_allclose(g, fd, rtol=1e-5)

    def test_gradient_at_zero_frequency_is_finite(self):
        for idx in (0, 1):
            g = jax.grad(lambda zz, i=idx: Gp(1.5, zz)[i])(0.0)
            assert np.isfinite(float(g))
