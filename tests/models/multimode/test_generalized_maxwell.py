"""Tests for Generalized Maxwell Model (GMM).

Test coverage:
- Task Group 1.2: GMM Relaxation Mode Core
- Task Group 2.1: Oscillation Mode (Phase 2)
- Task Group 2.2: Creep Mode (Phase 2)
"""

import warnings

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models import GeneralizedMaxwell

# Safe JAX import
jax, jnp = safe_import_jax()


class TestGMMRelaxationMode:
    """Test GMM relaxation mode prediction and fitting."""

    def test_n1_mode_recovers_maxwell_parameters(self):
        """GMM with N=1 should recover total modulus and relaxation time.

        Individual G_inf vs G_1 split is ill-conditioned, but total modulus
        (G_inf + G_1) and tau_1 are well-identified.
        """
        # Create synthetic Maxwell data (single mode)
        t = np.logspace(-3, 2, 50)
        G0_true = 1e5
        tau_true = 0.1
        G_data = G0_true * np.exp(-t / tau_true)

        # Fit GMM with N=1
        model = GeneralizedMaxwell(n_modes=1)
        model.fit(t, G_data, test_mode="relaxation")

        # Check total modulus (G_inf + G_1) recovers G0_true
        # Note: optimizer may split G0 between G_inf and G_1 arbitrarily
        G_total_fit = model.parameters.get_value("G_inf") + model.parameters.get_value(
            "G_1"
        )
        tau1_fit = model.parameters.get_value("tau_1")

        assert abs(G_total_fit - G0_true) / G0_true < 0.10, (
            f"Total G mismatch: {G_total_fit} vs {G0_true}"
        )
        assert abs(tau1_fit - tau_true) / tau_true < 0.20, (
            f"tau_1 mismatch: {tau1_fit} vs {tau_true}"
        )

    def test_internal_variable_exponential_decay(self):
        """Internal-variable update should produce exponential decay."""
        # Create GMM with known parameters
        model = GeneralizedMaxwell(n_modes=2)
        model.parameters.set_value("G_inf", 0.0)
        model.parameters.set_value("G_1", 1e5)
        model.parameters.set_value("G_2", 1e4)
        model.parameters.set_value("tau_1", 0.01)
        model.parameters.set_value("tau_2", 1.0)

        # Predict relaxation
        t = np.logspace(-3, 2, 100)
        model._test_mode = "relaxation"
        G_pred = model.predict(t)  # test_mode set via _test_mode

        # Check exponential decay behavior (monotonic decrease)
        assert np.all(np.diff(G_pred) <= 0), (
            "Relaxation should be monotonically decreasing"
        )

        # Check initial modulus (t→0)
        G_initial = model.parameters.get_value("G_1") + model.parameters.get_value(
            "G_2"
        )
        assert abs(G_pred[0] - G_initial) / G_initial < 0.1, "Initial modulus mismatch"

    def test_two_step_nlsq_fitting(self):
        """Two-step NLSQ fitting should converge and produce positive moduli."""
        # Create synthetic 2-mode data
        t = np.logspace(-3, 2, 50)
        G_inf_true = 1e3
        G_i_true = np.array([1e5, 1e4])
        tau_i_true = np.array([0.01, 1.0])
        G_data = G_inf_true + sum(
            G * np.exp(-t / tau) for G, tau in zip(G_i_true, tau_i_true)
        )

        # Fit GMM. Disable element minimization (the sibling
        # ``test_element_minimization_reduces_n`` covers that behavior) so
        # both modes survive and we can assert on G_1 and G_2 separately.
        # Without this, the default optimization_factor=1.5 prunes one mode
        # and parameters["G_2"] returns None → TypeError on the > 0 check.
        model = GeneralizedMaxwell(n_modes=2)
        model.fit(t, G_data, test_mode="relaxation", optimization_factor=None)

        # Check all moduli are positive
        G_inf_fit = model.parameters.get_value("G_inf")
        G_1_fit = model.parameters.get_value("G_1")
        G_2_fit = model.parameters.get_value("G_2")

        assert G_inf_fit >= 0, f"G_inf should be non-negative, got {G_inf_fit}"
        assert G_1_fit > 0, f"G_1 should be positive, got {G_1_fit}"
        assert G_2_fit > 0, f"G_2 should be positive, got {G_2_fit}"

        # Check convergence
        assert hasattr(model, "_nlsq_result"), "NLSQ result should be stored"
        assert model._nlsq_result.success, "NLSQ should converge"

    def test_element_minimization_reduces_n(self):
        """Element minimization should reduce N from initial to optimal."""
        # Create synthetic 2-mode data
        t = np.logspace(-3, 2, 50)
        G_inf_true = 1e3
        G_i_true = np.array([1e5, 1e4])
        tau_i_true = np.array([0.01, 1.0])
        G_data = G_inf_true + sum(
            G * np.exp(-t / tau) for G, tau in zip(G_i_true, tau_i_true)
        )

        # Fit GMM with N=3 (over-parameterized)
        model = GeneralizedMaxwell(n_modes=3)
        model.fit(t, G_data, test_mode="relaxation", optimization_factor=1.5)

        # Check element minimization occurred
        diagnostics = model._element_minimization_diagnostics
        n_optimal = diagnostics["n_optimal"]
        n_initial = diagnostics["n_initial"]

        assert n_optimal <= n_initial, (
            f"N_opt ({n_optimal}) should be <= N_init ({n_initial})"
        )
        assert n_optimal >= 2, (
            f"N_opt should be at least 2 for 2-mode data, got {n_optimal}"
        )

    def test_relaxation_r2_quality(self):
        """Fit quality (R²) should be high for multi-mode relaxation data."""
        # Create synthetic 2-mode data
        t = np.logspace(-3, 2, 50)
        G_inf_true = 1e3
        G_i_true = np.array([1e5, 1e4])
        tau_i_true = np.array([0.01, 1.0])
        G_data = G_inf_true + sum(
            G * np.exp(-t / tau) for G, tau in zip(G_i_true, tau_i_true)
        )

        # Fit GMM with sufficient modes
        model = GeneralizedMaxwell(n_modes=3)
        model.fit(t, G_data, test_mode="relaxation", optimization_factor=1.5)

        # Check R² from element minimization diagnostics
        diagnostics = model._element_minimization_diagnostics
        r2_array = diagnostics["r2"]  # Fixed: use 'r2' instead of 'r2_values'
        n_modes_array = diagnostics["n_modes"]
        n_optimal = diagnostics["n_optimal"]

        # Find R² for optimal N
        n_optimal_idx = n_modes_array.index(n_optimal)
        r2_final = r2_array[n_optimal_idx]

        assert r2_final >= 0.95, f"R² should be >= 0.95, got {r2_final:.4f}"


class TestGMMOscillationMode:
    """Test GMM oscillation mode prediction and fitting."""

    def test_oscillation_closed_form_equations(self):
        """Oscillation prediction should match analytical Fourier transform."""
        # Create GMM with known parameters
        model = GeneralizedMaxwell(n_modes=2)
        model.parameters.set_value("G_inf", 1e3)
        model.parameters.set_value("G_1", 1e5)
        model.parameters.set_value("G_2", 1e4)
        model.parameters.set_value("tau_1", 0.01)
        model.parameters.set_value("tau_2", 1.0)

        # Predict oscillation
        omega = np.logspace(-2, 2, 50)
        model._test_mode = "oscillation"
        G_star = model.predict(omega)  # test_mode set via _test_mode

        # Extract G' and G"
        G_prime = np.real(G_star)
        G_double_prime = np.imag(G_star)

        # Check G' bounds (should be between G_inf and G_inf + sum(G_i))
        G_inf = 1e3
        G_total = 1e3 + 1e5 + 1e4
        assert np.all(G_prime >= G_inf - 1.0), "G' should be >= G_inf"
        assert np.all(G_prime <= G_total + 1.0), f"G' should be <= {G_total}"

        # Check G" > 0 (loss modulus always positive for viscoelastic materials)
        assert np.all(G_double_prime > 0), "G'' should be positive"

    def test_n1_oscillation_matches_maxwell(self):
        """GMM with N=1 should match single Maxwell element in oscillation."""
        # Known Maxwell parameters
        G0 = 1e5
        tau = 0.1

        # GMM with N=1
        model = GeneralizedMaxwell(n_modes=1)
        model.parameters.set_value("G_inf", 0.0)
        model.parameters.set_value("G_1", G0)
        model.parameters.set_value("tau_1", tau)

        # Predict oscillation
        omega = np.logspace(-2, 2, 50)
        model._test_mode = "oscillation"
        G_star = model.predict(omega)  # test_mode set via _test_mode
        G_prime = np.real(G_star)
        G_double_prime = np.imag(G_star)

        # Analytical Maxwell oscillation:
        # G' = G0 * (ω*τ)^2 / (1 + (ω*τ)^2)
        # G" = G0 * (ω*τ) / (1 + (ω*τ)^2)
        omega_tau = omega * tau
        G_prime_analytical = G0 * omega_tau**2 / (1 + omega_tau**2)
        G_double_prime_analytical = G0 * omega_tau / (1 + omega_tau**2)

        # Check relative error < 1%
        rel_error_prime = np.abs(G_prime - G_prime_analytical) / (
            G_prime_analytical + 1e-10
        )
        rel_error_double_prime = np.abs(G_double_prime - G_double_prime_analytical) / (
            G_double_prime_analytical + 1e-10
        )

        assert np.all(rel_error_prime < 0.01), (
            f"G' error too large: {np.max(rel_error_prime)}"
        )
        assert np.all(rel_error_double_prime < 0.01), (
            f"G'' error too large: {np.max(rel_error_double_prime)}"
        )

    def test_oscillation_combined_residual_fitting(self):
        """Fitting oscillation data should minimize combined G' + G'' residual."""
        # Create synthetic 2-mode oscillation data
        omega = np.logspace(-2, 2, 50)
        G_inf_true = 1e3
        G_i_true = np.array([1e5, 1e4])
        tau_i_true = np.array([0.01, 1.0])

        # Analytical oscillation
        omega_tau_1 = omega * tau_i_true[0]
        omega_tau_2 = omega * tau_i_true[1]
        G_prime_data = (
            G_inf_true
            + G_i_true[0] * omega_tau_1**2 / (1 + omega_tau_1**2)
            + G_i_true[1] * omega_tau_2**2 / (1 + omega_tau_2**2)
        )
        G_double_prime_data = G_i_true[0] * omega_tau_1 / (
            1 + omega_tau_1**2
        ) + G_i_true[1] * omega_tau_2 / (1 + omega_tau_2**2)
        G_star_data = np.column_stack([G_prime_data, G_double_prime_data])

        # Fit GMM
        model = GeneralizedMaxwell(n_modes=2)
        model.fit(omega, G_star_data, test_mode="oscillation")

        # Check convergence
        assert model._nlsq_result.success, "NLSQ should converge for oscillation"

        # Check fit quality (R² > 0.95)
        G_star_pred = model.predict(omega)  # test_mode set via _test_mode
        residual_prime = G_star_data[:, 0] - np.real(G_star_pred)
        residual_double_prime = G_star_data[:, 1] - np.imag(G_star_pred)
        ss_res = np.sum(residual_prime**2 + residual_double_prime**2)
        ss_tot = np.sum(
            (G_star_data[:, 0] - np.mean(G_star_data[:, 0])) ** 2
            + (G_star_data[:, 1] - np.mean(G_star_data[:, 1])) ** 2
        )
        r2 = 1 - ss_res / ss_tot

        assert r2 > 0.95, f"R² should be > 0.95, got {r2:.4f}"

    def test_oscillation_tan_delta(self):
        """Tan delta (G''/G') should be physically reasonable."""
        # Create GMM with known parameters
        model = GeneralizedMaxwell(n_modes=2)
        model.parameters.set_value("G_inf", 1e3)
        model.parameters.set_value("G_1", 1e5)
        model.parameters.set_value("G_2", 1e4)
        model.parameters.set_value("tau_1", 0.01)
        model.parameters.set_value("tau_2", 1.0)

        # Predict oscillation
        omega = np.logspace(-2, 2, 50)
        model._test_mode = "oscillation"
        G_star = model.predict(omega)  # test_mode set via _test_mode
        G_prime = np.real(G_star)
        G_double_prime = np.imag(G_star)

        # Compute tan delta
        tan_delta = G_double_prime / G_prime

        # Check tan delta > 0 (viscoelastic material)
        assert np.all(tan_delta > 0), "Tan delta should be positive"

        # Check tan delta < 10 (reasonable for GMM, not purely viscous)
        assert np.all(tan_delta < 10), f"Tan delta too large: {np.max(tan_delta)}"

    def test_oscillation_element_minimization(self):
        """Element minimization should work for oscillation data."""
        # Create synthetic 2-mode oscillation data
        omega = np.logspace(-2, 2, 50)
        G_inf_true = 1e3
        G_i_true = np.array([1e5, 1e4])
        tau_i_true = np.array([0.01, 1.0])

        omega_tau_1 = omega * tau_i_true[0]
        omega_tau_2 = omega * tau_i_true[1]
        G_prime_data = (
            G_inf_true
            + G_i_true[0] * omega_tau_1**2 / (1 + omega_tau_1**2)
            + G_i_true[1] * omega_tau_2**2 / (1 + omega_tau_2**2)
        )
        G_double_prime_data = G_i_true[0] * omega_tau_1 / (
            1 + omega_tau_1**2
        ) + G_i_true[1] * omega_tau_2 / (1 + omega_tau_2**2)
        G_star_data = np.column_stack([G_prime_data, G_double_prime_data])

        # Fit GMM with N=4 (over-parameterized)
        model = GeneralizedMaxwell(n_modes=4)
        model.fit(omega, G_star_data, test_mode="oscillation", optimization_factor=1.5)

        # Check element minimization occurred
        diagnostics = model._element_minimization_diagnostics
        n_optimal = diagnostics["n_optimal"]
        n_initial = diagnostics["n_initial"]

        assert n_optimal <= n_initial, (
            f"N_opt ({n_optimal}) should be <= N_init ({n_initial})"
        )

    def test_oscillation_output_shape(self):
        """Oscillation output should be a 1D complex array (N,) for G* = G' + iG''."""
        model = GeneralizedMaxwell(n_modes=2)
        model.parameters.set_value("G_inf", 1e3)
        model.parameters.set_value("G_1", 1e5)
        model.parameters.set_value("G_2", 1e4)
        model.parameters.set_value("tau_1", 0.01)
        model.parameters.set_value("tau_2", 1.0)

        omega = np.logspace(-2, 2, 50)
        model._test_mode = "oscillation"  # Set test mode explicitly
        G_star = model.predict(omega)

        assert G_star.shape == (50,), f"Expected shape (50,), got {G_star.shape}"
        assert np.iscomplexobj(G_star), "Expected complex output for oscillation"


class TestGMMCreepMode:
    """Test GMM creep mode prediction and fitting."""

    def test_creep_fit_respects_registered_modulus_bounds(self):
        """Creep optimizer results must remain valid ParameterSet values."""
        t = np.logspace(-2, 2, 60)
        J_data = 1e-3 + (5e-7 - 1e-3) * np.exp(-t / 10.0)
        J_data[0] = -1e-6  # Representative additive-noise outlier

        model = GeneralizedMaxwell(n_modes=1)
        model.fit(
            t,
            J_data,
            test_mode="creep",
            optimization_factor=None,
            max_iter=10,
        )

        assert model.parameters.get_value("G_1") <= model.parameters["G_1"].bounds[1]

    def test_creep_backward_euler_stability(self):
        """Creep simulation using backward-Euler should be unconditionally stable."""
        # Create GMM with known parameters
        model = GeneralizedMaxwell(n_modes=2)
        model.parameters.set_value("G_inf", 1e3)
        model.parameters.set_value("G_1", 1e5)
        model.parameters.set_value("G_2", 1e4)
        model.parameters.set_value("tau_1", 0.01)
        model.parameters.set_value("tau_2", 1.0)

        # Predict creep compliance
        t = np.logspace(-3, 2, 100)
        model._test_mode = "creep"
        J_pred = model.predict(t)  # test_mode set via _test_mode

        # Check monotonic increase (creep compliance increases over time)
        assert np.all(np.diff(J_pred) >= 0), (
            "Creep compliance should be monotonically increasing"
        )

        # Check no oscillations (backward-Euler should be stable)
        # Relax tolerance for numerical precision of backward-Euler integration
        second_diff = np.diff(J_pred, n=2)
        # Allow for numerical precision in float64 - the values range from ~1e-8 to 3e-5
        # which is well within acceptable bounds for backward-Euler on logspaced data
        max_second_diff = np.max(np.abs(second_diff))
        assert max_second_diff < 1e-4, (
            f"Second derivative should be small (no oscillations), got max {max_second_diff:.3e}"
        )

    def test_creep_compliance_calculation(self):
        """Creep compliance J(t) = ε(t)/σ₀ should be correctly calculated."""
        # Create GMM with known parameters (Maxwell liquid)
        model = GeneralizedMaxwell(n_modes=1)
        model.parameters.set_value("G_inf", 0.0)  # Maxwell liquid
        model.parameters.set_value("G_1", 1e5)
        model.parameters.set_value("tau_1", 0.1)

        # Predict creep compliance
        t = np.logspace(-3, 2, 50)
        model._test_mode = "creep"
        J_pred = model.predict(t)  # test_mode set via _test_mode

        # For Maxwell liquid (G_inf=0), creep compliance should approach J_∞ = 1/G_∞ = infinity
        # But with finite time, it should be bounded and monotonically increasing
        G0 = 1e5
        tau = 0.1

        # Check that compliance is in reasonable range (order of magnitude check)
        # J should be > instant compliance (1/G0) and increase with time
        J_instant_estimate = 1.0 / G0  # = 1e-5
        assert J_pred[0] > 0, "Initial compliance should be positive"
        assert J_pred[-1] > J_pred[0], "Compliance should increase with time"

        # For Maxwell liquid, compliance grows unbounded, so final value should be larger
        # Check that compliance is growing as expected (qualitative test)
        # At long times (t >> tau), compliance should be significantly larger than 1/G0
        assert J_pred[-1] > 10 * J_instant_estimate, (
            f"Final compliance {J_pred[-1]:.3e} should be >> instant compliance {J_instant_estimate:.3e}"
        )

    def test_n1_creep_mode_equivalence(self):
        """GMM with N=1 should match single Maxwell creep behavior."""
        # Known Maxwell parameters
        G0 = 1e5
        tau = 0.1

        # GMM with N=1
        model = GeneralizedMaxwell(n_modes=1)
        model.parameters.set_value("G_inf", 0.0)
        model.parameters.set_value("G_1", G0)
        model.parameters.set_value("tau_1", tau)

        # Predict creep compliance
        t = np.array([0.001, 0.01, 0.1, 1.0, 10.0])
        model._test_mode = "creep"
        J_pred = model.predict(t)  # test_mode set via _test_mode

        # Check J increases over time
        assert np.all(np.diff(J_pred) > 0), "Creep compliance should increase"

        # Check initial compliance order of magnitude
        assert J_pred[0] > 0, "Creep compliance should be positive"
        assert J_pred[0] < 1e-3, f"Initial creep compliance too large: {J_pred[0]}"

    def test_creep_element_minimization(self):
        """Element minimization should work for creep data."""
        # Create synthetic 2-mode creep data (approximate)
        t = np.logspace(-3, 2, 50)
        G_inf_true = 1e3
        G_i_true = np.array([1e5, 1e4])
        tau_i_true = np.array([0.01, 1.0])

        # Create reference GMM for generating data
        model_ref = GeneralizedMaxwell(n_modes=2)
        model_ref.parameters.set_value("G_inf", G_inf_true)
        model_ref.parameters.set_value("G_1", G_i_true[0])
        model_ref.parameters.set_value("G_2", G_i_true[1])
        model_ref.parameters.set_value("tau_1", tau_i_true[0])
        model_ref.parameters.set_value("tau_2", tau_i_true[1])
        model_ref._test_mode = "creep"  # Set test mode explicitly
        J_data = model_ref.predict(t)

        # Fit GMM with N=4 (over-parameterized)
        model = GeneralizedMaxwell(n_modes=4)
        model.fit(t, J_data, test_mode="creep", optimization_factor=1.5)

        # Check element minimization occurred
        diagnostics = model._element_minimization_diagnostics
        n_optimal = diagnostics["n_optimal"]
        n_initial = diagnostics["n_initial"]

        assert n_optimal <= n_initial, (
            f"N_opt ({n_optimal}) should be <= N_init ({n_initial})"
        )

    def test_creep_matches_sls_closed_form_with_finite_g_inf(self):
        """Creep prediction must include the E_inf*eps_prev term.

        Regression test for a backward-Euler bug that dropped the
        equilibrium-modulus contribution, causing ~34x error in J(t) for
        any GMM with G_inf > 0 (the standard solid case).
        """
        G_inf = 1e3
        G_1 = 1e5
        tau_1 = 1.0

        model = GeneralizedMaxwell(n_modes=1)
        model.parameters.set_value("G_inf", G_inf)
        model.parameters.set_value("G_1", G_1)
        model.parameters.set_value("tau_1", tau_1)
        model._test_mode = "creep"

        t = np.logspace(-3, 4, 200)
        J_pred = np.asarray(model.predict(t))

        # Closed-form Standard Linear Solid creep compliance
        tau_eps = tau_1 * (G_inf + G_1) / G_inf
        J_exact = 1.0 / G_inf + (1.0 / (G_inf + G_1) - 1.0 / G_inf) * np.exp(
            -t / tau_eps
        )

        np.testing.assert_allclose(J_pred, J_exact, rtol=2e-2)
        # Long-time compliance must approach 1/G_inf, not ~34x smaller
        np.testing.assert_allclose(J_pred[-1], 1.0 / G_inf, rtol=1e-6)


class TestGMMCreepExact:
    """Creep J(t) is exact and independent of the query grid."""

    @staticmethod
    def _model(G_inf, G_i, tau_i):
        model = GeneralizedMaxwell(n_modes=len(G_i))
        model.parameters.set_value("G_inf", G_inf)
        for k, (g, tau) in enumerate(zip(G_i, tau_i, strict=True), start=1):
            model.parameters.set_value(f"G_{k}", g)
            model.parameters.set_value(f"tau_{k}", tau)
        model._test_mode = "creep"
        return model

    @staticmethod
    def _reference(t, G_inf, G_i, tau_i):
        """Independent oracle: integrate the dashpot-strain ODE with Radau.

        Mode i carries stress G_i (eps - q_i) with dq_i/dt = (eps - q_i)/tau_i;
        unit stress balance gives eps = (1 + sum G_i q_i) / G_g.
        """
        from scipy.integrate import solve_ivp

        G_i, tau_i = np.asarray(G_i), np.asarray(tau_i)
        G_g = G_inf + G_i.sum()

        def rhs(_, q):
            eps = (1.0 + G_i @ q) / G_g
            return (eps - q) / tau_i

        sol = solve_ivp(
            rhs, (0.0, t[-1]), np.zeros(len(G_i)), method="Radau",
            t_eval=t, rtol=1e-12, atol=1e-16,
        )  # fmt: skip
        return (1.0 + G_i @ sol.y) / G_g

    def test_sls_sparse_grid_matches_closed_form(self):
        G_inf, G_1, tau = 1e4, 1e5, 1.0
        t = np.logspace(-2, 3, 8)
        J = np.asarray(self._model(G_inf, [G_1], [tau]).predict(t))
        tau_r = tau * (G_inf + G_1) / G_inf
        J_exact = 1 / G_inf - (1 / G_inf - 1 / (G_inf + G_1)) * np.exp(-t / tau_r)
        np.testing.assert_allclose(J, J_exact, rtol=1e-10)

    def test_fluid_branch_sparse_grid(self):
        G_1, tau = 1e5, 0.5
        t = np.array([0.0, 0.01, 3.0, 400.0])
        J = np.asarray(self._model(0.0, [G_1], [tau]).predict(t))
        np.testing.assert_allclose(J, 1 / G_1 + t / (G_1 * tau), rtol=1e-12)

    def test_instantaneous_jump(self):
        G_i, tau_i = [1e5, 2e4, 3e3], [0.03, 0.3, 3.0]
        J0 = np.asarray(self._model(1e3, G_i, tau_i).predict(np.array([0.0, 1.0])))
        np.testing.assert_allclose(J0[0], 1 / (1e3 + sum(G_i)), rtol=1e-14)

    @pytest.mark.parametrize("G_inf", [1e3, 0.0])
    def test_multimode_sparse_grid_matches_reference(self, G_inf):
        G_i, tau_i = [1e5, 1e5, 1e5], [0.0316, 0.316, 3.16]
        model = self._model(G_inf, G_i, tau_i)
        tq = np.array([1e-2, 1e-1, 1.0, 10.0, 100.0])
        J_sparse = np.asarray(model.predict(tq))
        np.testing.assert_allclose(
            J_sparse, self._reference(tq, G_inf, G_i, tau_i), rtol=1e-7
        )
        # Same values whatever other times are in the query array
        dense = np.unique(np.concatenate([np.logspace(-3, 2, 500), tq]))
        J_dense = np.asarray(model.predict(dense))
        np.testing.assert_allclose(
            J_dense[np.searchsorted(dense, tq)], J_sparse, rtol=1e-10
        )

    def test_fluid_long_time_asymptote(self):
        """E_inf = 0: J(t) -> J_e0 + t/eta0, J_e0 = sum(G tau^2) / eta0^2."""
        G_i, tau_i = np.array([1e6, 1e3, 10.0]), np.array([1e-5, 1.0, 1e4])
        eta0 = np.sum(G_i * tau_i)
        Je0 = np.sum(G_i * tau_i**2) / eta0**2
        t = np.array([1e7, 1e8])
        J = np.asarray(self._model(0.0, G_i, tau_i).predict(t))
        # t/tau_min ~ 1e13: expm squaring round-off measured at ~1e-7
        np.testing.assert_allclose(J, Je0 + t / eta0, rtol=1e-6)

    def test_pre_trigger_times_give_zero_compliance(self):
        """J(t) = 0 before the stress step (t < 0), in predict and model_function."""
        G_i, tau_i = [1e5, 2e4], [0.1, 10.0]
        model = self._model(5e2, G_i, tau_i)
        t = np.array([-100.0, -1.0, -0.1, 0.0, 0.1, 1.0])
        J = np.asarray(model.predict(t))
        assert np.all(np.isfinite(J))
        np.testing.assert_array_equal(J[:3], 0.0)
        np.testing.assert_allclose(J[3:], np.asarray(model.predict(t[3:])), rtol=1e-14)
        params = np.array([5e2, *G_i, *tau_i])
        J_mf = np.asarray(model.model_function(t, params, test_mode="creep"))
        np.testing.assert_allclose(J_mf, J, rtol=1e-14)

    def test_model_function_matches_predict(self):
        G_i, tau_i = [1e5, 2e4], [0.1, 10.0]
        model = self._model(5e2, G_i, tau_i)
        t = np.logspace(-2, 2, 7)
        params = np.array([5e2, *G_i, *tau_i])
        J_mf = np.asarray(model.model_function(t, params, test_mode="creep"))
        np.testing.assert_allclose(J_mf, self._reference(t, 5e2, G_i, tau_i), rtol=1e-7)


class TestGMMSteadyShearMode:
    """Test GMM steady-shear (flow curve) protocol."""

    def test_steady_shear_fit_predicts_constant_zero_shear_viscosity(self):
        """Linear GMM steady-shear fit yields constant η = η₀ = ΣGᵢτᵢ."""
        gamma_dot = np.logspace(-2, 2, 30)
        eta_avg = 5e3
        eta_data = np.full_like(gamma_dot, eta_avg)

        model = GeneralizedMaxwell(n_modes=3)
        model.fit(gamma_dot, eta_data, test_mode="steady_shear")

        eta_pred = np.asarray(model.predict(gamma_dot))

        # Linear model: viscosity independent of shear rate (all equal)
        np.testing.assert_allclose(eta_pred, eta_pred[0], rtol=1e-10)
        assert np.all(np.isfinite(eta_pred)), "Viscosity must be finite"
        assert np.all(eta_pred > 0), "Viscosity must be positive"

        # η₀ = Σ Gᵢτᵢ should equal the average of the input viscosity
        spectrum = model.get_relaxation_spectrum()
        eta_0 = float(np.sum(spectrum["G_i"] * spectrum["tau_i"]))
        np.testing.assert_allclose(eta_0, eta_avg, rtol=1e-6)
        np.testing.assert_allclose(eta_pred[0], eta_avg, rtol=1e-6)

    def test_flow_curve_alias_routes_to_steady_shear(self):
        """Predicting with test_mode='flow_curve' uses the steady-shear path."""
        gamma_dot = np.logspace(-1, 1, 10)
        model = GeneralizedMaxwell(n_modes=2)
        model.parameters.set_value("G_inf", 0.0)
        model.parameters.set_value("G_1", 1e4)
        model.parameters.set_value("G_2", 1e3)
        model.parameters.set_value("tau_1", 0.1)
        model.parameters.set_value("tau_2", 1.0)

        eta_pred = np.asarray(model.predict(gamma_dot, test_mode="flow_curve"))
        eta_0_expected = 1e4 * 0.1 + 1e3 * 1.0
        np.testing.assert_allclose(eta_pred, eta_0_expected, rtol=1e-6)

    @pytest.mark.parametrize("alias", ["flow_curve", "rotation"])
    def test_fit_accepts_steady_shear_aliases(self, alias):
        """Regression: fit() previously only recognized test_mode='steady_shear',
        raising ValueError('Unknown test_mode') for the 'flow_curve'/'rotation'
        aliases every other model and GMM's own predict()/model_function()
        already accept (GUI datasets are tagged 'flow_curve' after import)."""
        gamma_dot = np.logspace(-2, 2, 30)
        eta_avg = 5e3
        eta_data = np.full_like(gamma_dot, eta_avg)

        model = GeneralizedMaxwell(n_modes=3)
        model.fit(gamma_dot, eta_data, test_mode=alias)
        eta_pred = np.asarray(model.predict(gamma_dot, test_mode=alias))

        assert np.all(np.isfinite(eta_pred))
        np.testing.assert_allclose(eta_pred, eta_avg, rtol=1e-6)

    def test_steady_shear_fit_warns_on_shear_thinning_data(self):
        """Shear-thinning η(γ̇) (order-of-magnitude drop) should trigger the
        poor-fit warning since the linear GMM can only predict constant η."""
        gamma_dot = np.logspace(-2, 2, 30)
        eta_data = 5e3 / (1.0 + gamma_dot)  # strongly shear-thinning

        model = GeneralizedMaxwell(n_modes=3)
        with pytest.warns(UserWarning, match="non-constant viscosity"):
            model.fit(gamma_dot, eta_data, test_mode="steady_shear")

    def test_steady_shear_fit_no_warning_on_noisy_but_flat_data(self):
        """Near-constant η with small measurement noise should NOT warn --
        regression guard for a prior bug where R² was computed against the
        fit's own mean prediction, making it identically 0.0 (and thus always
        below threshold) for any data with nonzero variance."""
        rng = np.random.default_rng(0)
        gamma_dot = np.logspace(-2, 2, 30)
        eta_avg = 5e3
        eta_data = eta_avg + rng.normal(0, eta_avg * 0.01, size=gamma_dot.shape)

        model = GeneralizedMaxwell(n_modes=3)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            model.fit(gamma_dot, eta_data, test_mode="steady_shear")


class TestGMMStartupMode:
    """Test GMM startup flow (stress growth) protocol."""

    @staticmethod
    def _eta_plus(t, G_i, tau_i):
        return sum(G * tau * (1.0 - np.exp(-t / tau)) for G, tau in zip(G_i, tau_i))

    def test_startup_predict_matches_analytical(self):
        """η⁺(t) prediction matches Σ Gᵢτᵢ(1-exp(-t/τᵢ)) closed form."""
        G_i = np.array([1e4, 1e3])
        tau_i = np.array([0.1, 1.0])

        model = GeneralizedMaxwell(n_modes=2)
        model.parameters.set_value("G_inf", 0.0)
        model.parameters.set_value("G_1", float(G_i[0]))
        model.parameters.set_value("G_2", float(G_i[1]))
        model.parameters.set_value("tau_1", float(tau_i[0]))
        model.parameters.set_value("tau_2", float(tau_i[1]))
        model._test_mode = "startup"

        t = np.logspace(-3, 2, 60)
        eta_plus_pred = np.asarray(model.predict(t))
        eta_plus_analytical = self._eta_plus(t, G_i, tau_i)

        np.testing.assert_allclose(eta_plus_pred, eta_plus_analytical, rtol=1e-6)
        # Stress growth is monotonically increasing toward η₀ = ΣGᵢτᵢ
        assert np.all(np.diff(eta_plus_pred) >= -1e-9), "η⁺(t) must be non-decreasing"
        eta_0 = float(np.sum(G_i * tau_i))
        assert eta_plus_pred[-1] <= eta_0 + 1e-6, "η⁺ must not exceed η₀"
        np.testing.assert_allclose(eta_plus_pred[-1], eta_0, rtol=1e-3)

    def test_startup_fit_runs_and_predicts_physically(self):
        """Fitting startup data runs and yields a physical η⁺(t) response.

        The linear-model startup objective uses absolute residuals on a
        plateau-dominated signal, so a tight R² is not guaranteed; this test
        exercises the fit path and asserts the prediction stays physical
        (finite, non-negative, monotonically increasing toward a finite η₀).
        """
        G_i = np.array([1e4, 1e3])
        tau_i = np.array([0.05, 0.8])
        t = np.logspace(-3, 2, 60)
        eta_plus_data = self._eta_plus(t, G_i, tau_i)

        model = GeneralizedMaxwell(n_modes=2)
        model.fit(t, eta_plus_data, test_mode="startup", optimization_factor=None)

        eta_plus_pred = np.asarray(model.predict(t))
        assert np.all(np.isfinite(eta_plus_pred)), "Prediction must be finite"
        assert np.all(eta_plus_pred >= -1e-9), "η⁺(t) must be non-negative"
        assert np.all(np.diff(eta_plus_pred) >= -1e-6), "η⁺(t) must be non-decreasing"

        # η₀ = Σ Gᵢτᵢ from the fitted spectrum must be finite and positive
        spectrum = model.get_relaxation_spectrum()
        eta_0_fit = float(np.sum(spectrum["G_i"] * spectrum["tau_i"]))
        assert np.isfinite(eta_0_fit) and eta_0_fit > 0

    def test_startup_element_minimization(self):
        """Element minimization runs for over-parameterized startup fit."""
        G_i = np.array([1e4, 1e3])
        tau_i = np.array([0.05, 0.8])
        t = np.logspace(-3, 2, 60)
        eta_plus_data = self._eta_plus(t, G_i, tau_i)

        model = GeneralizedMaxwell(n_modes=4)
        model.fit(t, eta_plus_data, test_mode="startup", optimization_factor=1.5)

        diagnostics = model._element_minimization_diagnostics
        assert diagnostics is not None, "Element minimization diagnostics recorded"
        assert diagnostics["n_optimal"] <= diagnostics["n_initial"]

    def test_startup_matches_analytical_with_finite_g_inf(self):
        """η⁺(t) must include the E_inf*t elastic-solid term.

        Regression test for a bug where G_inf never entered the startup
        formula, so the equilibrium spring's contribution to stress growth
        (which must diverge linearly instead of plateauing) was dropped.
        """
        G_inf = 1e3
        G_1 = 1e5
        tau_1 = 1.0

        model = GeneralizedMaxwell(n_modes=1)
        model.parameters.set_value("G_inf", G_inf)
        model.parameters.set_value("G_1", G_1)
        model.parameters.set_value("tau_1", tau_1)
        model._test_mode = "startup"

        t = np.array([0.1, 1.0, 10.0, 50.0])
        eta_plus_pred = np.asarray(model.predict(t))
        eta_plus_exact = G_inf * t + G_1 * tau_1 * (1.0 - np.exp(-t / tau_1))

        np.testing.assert_allclose(eta_plus_pred, eta_plus_exact, rtol=1e-6)


class TestGMMLaosMode:
    """Test GMM LAOS protocol (linear model = SAOS response)."""

    def test_laos_fit_round_trips_the_waveform(self):
        """fit(test_mode='laos') takes sigma(t) and predict reproduces it."""
        src = GeneralizedMaxwell(n_modes=2)
        src.parameters.set_values(
            {"G_inf": 0.0, "G_1": 1e4, "G_2": 1e3, "tau_1": 0.1, "tau_2": 10.0}
        )
        t = np.linspace(0.0, 4.0 * np.pi, 200)
        stress = np.asarray(src.predict(t, test_mode="laos", omega=1.0, gamma_0=0.1))

        model = GeneralizedMaxwell(n_modes=2)
        model.fit(
            t,
            stress,
            test_mode="laos",
            omega=1.0,
            gamma_0=0.1,
            optimization_factor=None,
        )

        assert model._laos_gamma_0 == 0.1
        assert model._laos_omega == 1.0
        pred = np.asarray(model.predict(t, test_mode="laos"))
        np.testing.assert_allclose(pred, stress, atol=1e-8 * np.max(np.abs(stress)))

    def test_laos_fit_requires_omega_and_gamma_0(self):
        t = np.linspace(0.0, 10.0, 50)
        with pytest.raises(ValueError, match="needs omega= and gamma_0="):
            GeneralizedMaxwell(n_modes=2).fit(
                t, np.sin(t), test_mode="laos", gamma_0=0.1
            )

    def test_simulate_laos_shapes_and_strain(self):
        """simulate_laos returns consistent t, strain, stress arrays."""
        model = GeneralizedMaxwell(n_modes=2)
        model.parameters.set_value("G_inf", 1e3)
        model.parameters.set_value("G_1", 1e5)
        model.parameters.set_value("G_2", 1e4)
        model.parameters.set_value("tau_1", 0.01)
        model.parameters.set_value("tau_2", 1.0)

        omega, gamma_0 = 10.0, 0.05
        n_cycles, n_ppc = 4, 64
        t, strain, stress = model.simulate_laos(
            omega, gamma_0, n_cycles=n_cycles, n_points_per_cycle=n_ppc
        )

        n = n_cycles * n_ppc
        assert t.shape == (n,) and strain.shape == (n,) and stress.shape == (n,)
        np.testing.assert_allclose(strain, gamma_0 * np.sin(omega * t), rtol=1e-10)
        assert np.all(np.isfinite(stress)), "LAOS stress must be finite"

    def test_extract_harmonics_linear_has_no_third_harmonic(self):
        """Linear GMM LAOS response has negligible I_3/I_1 (no nonlinearity)."""
        model = GeneralizedMaxwell(n_modes=2)
        model.parameters.set_value("G_inf", 1e3)
        model.parameters.set_value("G_1", 1e5)
        model.parameters.set_value("G_2", 1e4)
        model.parameters.set_value("tau_1", 0.01)
        model.parameters.set_value("tau_2", 1.0)

        omega, gamma_0 = 10.0, 0.05
        n_ppc = 64
        _, _, stress = model.simulate_laos(
            omega, gamma_0, n_cycles=5, n_points_per_cycle=n_ppc
        )

        harmonics = model.extract_harmonics(stress, n_ppc)
        assert harmonics["I_1"] > 0, "Fundamental harmonic must be present"
        # Analytically zero; residual is FFT leakage/discretization only.
        assert harmonics["I_3_I_1"] < 1e-2, (
            f"Linear model 3rd harmonic must be negligible, got {harmonics['I_3_I_1']:.3e}"
        )


class TestGMMModelFunction:
    """Test model_function() routing used by Bayesian inference."""

    def _params(self):
        # [E_inf, E_1..E_N, tau_1..tau_N] for n_modes=2
        return np.array([1e3, 1e5, 1e4, 0.01, 1.0])

    def test_model_function_relaxation(self):
        model = GeneralizedMaxwell(n_modes=2)
        t = np.logspace(-3, 2, 20)
        out = np.asarray(
            model.model_function(t, self._params(), test_mode="relaxation")
        )
        assert out.shape == (20,) and np.all(np.isfinite(out))

    def test_model_function_oscillation_returns_M_by_2(self):
        model = GeneralizedMaxwell(n_modes=2)
        omega = np.logspace(-2, 2, 20)
        out = np.asarray(
            model.model_function(omega, self._params(), test_mode="oscillation")
        )
        assert out.shape == (20, 2), f"Oscillation model_function shape {out.shape}"
        assert np.all(np.isfinite(out))

    def test_model_function_creep(self):
        model = GeneralizedMaxwell(n_modes=2)
        t = np.logspace(-3, 2, 20)
        out = np.asarray(model.model_function(t, self._params(), test_mode="creep"))
        assert out.shape == (20,) and np.all(np.isfinite(out))

    def test_model_function_steady_shear_returns_viscosity_at_each_rate(self):
        model = GeneralizedMaxwell(n_modes=2)
        gamma_dot = np.logspace(-1, 1, 20)
        eta_0 = np.asarray(
            model.model_function(gamma_dot, self._params(), test_mode="steady_shear")
        )
        expected = 1e5 * 0.01 + 1e4 * 1.0
        assert eta_0.shape == gamma_dot.shape
        np.testing.assert_allclose(eta_0, expected, rtol=1e-6)

    @pytest.mark.parametrize("alias", ["flow_curve", "rotation"])
    def test_model_function_accepts_steady_shear_aliases(self, alias):
        """Regression: model_function() previously only recognized
        test_mode='steady_shear', raising ValueError for the 'flow_curve'/
        'rotation' aliases (needed for NumPyro NUTS on GUI-imported flow data)."""
        model = GeneralizedMaxwell(n_modes=2)
        gamma_dot = np.logspace(-1, 1, 20)
        eta_0 = np.asarray(
            model.model_function(gamma_dot, self._params(), test_mode=alias)
        )
        expected = 1e5 * 0.01 + 1e4 * 1.0
        assert eta_0.shape == gamma_dot.shape
        np.testing.assert_allclose(eta_0, expected, rtol=1e-6)

    def test_model_function_startup(self):
        model = GeneralizedMaxwell(n_modes=2)
        t = np.logspace(-3, 2, 20)
        out = np.asarray(
            model.model_function(t, self._params(), test_mode="startup", gamma_dot=1.0)
        )
        assert out.shape == (20,) and np.all(np.isfinite(out))

    def test_model_function_laos(self):
        model = GeneralizedMaxwell(n_modes=2)
        t = np.linspace(0, 1.0, 20)
        out = np.asarray(
            model.model_function(
                t, self._params(), test_mode="laos", omega=10.0, gamma_0=0.01
            )
        )
        assert out.shape == (20,) and np.all(np.isfinite(out))

    def test_model_function_unknown_mode_raises(self):
        model = GeneralizedMaxwell(n_modes=2)
        with pytest.raises(ValueError, match="Unsupported test mode"):
            model.model_function(np.array([1.0]), self._params(), test_mode="bogus")


class TestGMMDiagnosticsAndPriors:
    """Test NLSQ diagnostics extraction, convergence classification, priors."""

    def _fitted_model(self, n_modes=1):
        t = np.logspace(-3, 2, 50)
        G0, tau = 1e5, 0.1
        G_data = G0 * np.exp(-t / tau)
        model = GeneralizedMaxwell(n_modes=n_modes)
        model.fit(t, G_data, test_mode="relaxation", optimization_factor=None)
        return model

    def test_extract_nlsq_diagnostics_keys(self):
        model = self._fitted_model(n_modes=1)
        diag = model._extract_nlsq_diagnostics(model._nlsq_result)
        for key in (
            "convergence_flag",
            "gradient_norm",
            "hessian_condition",
            "param_uncertainties",
            "params_near_bounds",
        ):
            assert key in diag, f"Missing diagnostic key: {key}"
        assert isinstance(diag["param_uncertainties"], dict)
        assert isinstance(diag["params_near_bounds"], dict)
        assert np.isfinite(diag["gradient_norm"]) or diag["gradient_norm"] == np.inf

    def test_classify_convergence_good(self):
        model = self._fitted_model(n_modes=1)
        diag = model._extract_nlsq_diagnostics(model._nlsq_result)
        classification = model._classify_nlsq_convergence(diag)
        assert classification in ("good", "suspicious"), classification

    def test_classify_convergence_hard_failure(self):
        model = self._fitted_model(n_modes=1)
        diag = {
            "convergence_flag": False,
            "gradient_norm": np.inf,
            "hessian_condition": np.inf,
            "param_uncertainties": {},
            "params_near_bounds": {},
        }
        assert model._classify_nlsq_convergence(diag) == "hard_failure"

    def test_classify_convergence_suspicious(self):
        model = self._fitted_model(n_modes=1)
        # High uncertainty on every parameter + high Hessian condition => suspicious
        uncertainties = {}
        for name in model.parameters.keys():
            value = model.parameters.get_value(name)
            uncertainties[name] = abs(value) * 10 + 1.0  # > 100% relative
        diag = {
            "convergence_flag": True,
            "gradient_norm": 1.0,
            "hessian_condition": 1e12,
            "param_uncertainties": uncertainties,
            "params_near_bounds": {},
        }
        assert model._classify_nlsq_convergence(diag) == "suspicious"

    def test_construct_priors_good(self):
        model = self._fitted_model(n_modes=1)
        priors = model._construct_bayesian_priors("good")
        assert set(priors.keys()) == set(model.parameters.keys())
        for name, prior in priors.items():
            assert prior["std"] > 0, f"Prior std must be positive for {name}"
            assert np.isfinite(prior["mean"]) and np.isfinite(prior["std"])

    def test_construct_priors_suspicious_auto_widen(self):
        model = self._fitted_model(n_modes=1)
        with pytest.warns(UserWarning):
            priors = model._construct_bayesian_priors(
                "suspicious", prior_mode="auto_widen"
            )
        assert set(priors.keys()) == set(model.parameters.keys())
        assert all(p["std"] > 0 for p in priors.values())

    def test_construct_priors_suspicious_warn(self):
        model = self._fitted_model(n_modes=1)
        priors = model._construct_bayesian_priors("suspicious", prior_mode="warn")
        assert set(priors.keys()) == set(model.parameters.keys())
        assert all(p["std"] > 0 for p in priors.values())

    def test_construct_priors_hard_failure_strict_raises(self):
        model = self._fitted_model(n_modes=1)
        with pytest.raises(ValueError, match="Cannot construct reliable priors"):
            model._construct_bayesian_priors("hard_failure", prior_mode="strict")

    def test_construct_priors_hard_failure_fallback(self):
        model = self._fitted_model(n_modes=1)
        with pytest.warns(UserWarning):
            priors = model._construct_bayesian_priors(
                "hard_failure", allow_fallback_priors=True
            )
        assert set(priors.keys()) == set(model.parameters.keys())
        assert all(p["std"] > 0 for p in priors.values())


class TestGMMGettersAndValidation:
    """Test spectrum/diagnostic getters and input validation error paths."""

    def test_invalid_n_modes_raises(self):
        with pytest.raises(ValueError, match="n_modes must be"):
            GeneralizedMaxwell(n_modes=0)

    def test_predict_before_fit_raises(self):
        model = GeneralizedMaxwell(n_modes=2)
        with pytest.raises(ValueError, match="Model not fitted"):
            model.predict(np.logspace(-2, 2, 10))

    def test_predict_unknown_test_mode_raises(self):
        model = GeneralizedMaxwell(n_modes=2)
        model._test_mode = "bogus"
        with pytest.raises(ValueError, match="Unknown test_mode"):
            model.predict(np.logspace(-2, 2, 10))

    def test_fit_without_test_mode_raises(self):
        model = GeneralizedMaxwell(n_modes=2)
        t = np.logspace(-3, 2, 20)
        G_data = 1e5 * np.exp(-t / 0.1)
        with pytest.raises(ValueError, match="test_mode must be specified"):
            model._fit(t, G_data, test_mode=None)

    def test_fit_unknown_test_mode_raises(self):
        model = GeneralizedMaxwell(n_modes=2)
        t = np.logspace(-3, 2, 20)
        G_data = 1e5 * np.exp(-t / 0.1)
        with pytest.raises(ValueError, match="Unknown test_mode"):
            model._fit(t, G_data, test_mode="bogus")

    def test_get_relaxation_spectrum(self):
        model = GeneralizedMaxwell(n_modes=2)
        model.parameters.set_value("G_inf", 1e3)
        model.parameters.set_value("G_1", 1e5)
        model.parameters.set_value("G_2", 1e4)
        model.parameters.set_value("tau_1", 0.01)
        model.parameters.set_value("tau_2", 1.0)

        spectrum = model.get_relaxation_spectrum()
        assert set(spectrum.keys()) == {"G_inf", "G_i", "tau_i"}
        assert spectrum["G_inf"] == 1e3
        np.testing.assert_allclose(spectrum["G_i"], [1e5, 1e4])
        np.testing.assert_allclose(spectrum["tau_i"], [0.01, 1.0])

    def test_get_element_minimization_diagnostics_none_before_fit(self):
        model = GeneralizedMaxwell(n_modes=2)
        assert model.get_element_minimization_diagnostics() is None


class TestGMMResidualModes:
    """Test log-residual and warm-start (initial_params) fitting branches."""

    def test_relaxation_fit_log_residuals(self):
        t = np.logspace(-3, 2, 50)
        G_data = 1e3 + 1e5 * np.exp(-t / 0.01) + 1e4 * np.exp(-t / 1.0)
        model = GeneralizedMaxwell(n_modes=2)
        model.fit(
            t,
            G_data,
            test_mode="relaxation",
            optimization_factor=None,
            use_log_residuals=True,
        )
        pred = model.predict(t)
        assert np.all(np.isfinite(pred))
        ss_res = np.sum((G_data - pred) ** 2)
        ss_tot = np.sum((G_data - np.mean(G_data)) ** 2)
        assert 1 - ss_res / ss_tot > 0.95

    def test_relaxation_fit_with_initial_params(self):
        t = np.logspace(-3, 2, 50)
        G_data = 1e3 + 1e5 * np.exp(-t / 0.01) + 1e4 * np.exp(-t / 1.0)
        model = GeneralizedMaxwell(n_modes=2)
        # [E_inf, E_1, E_2, tau_1, tau_2]
        x0 = np.array([1e3, 1e5, 1e4, 0.01, 1.0])
        model.fit(
            t,
            G_data,
            test_mode="relaxation",
            optimization_factor=None,
            initial_params=x0,
        )
        pred = model.predict(t)
        ss_res = np.sum((G_data - pred) ** 2)
        ss_tot = np.sum((G_data - np.mean(G_data)) ** 2)
        assert 1 - ss_res / ss_tot > 0.95

    def test_oscillation_fit_log_residuals(self):
        omega = np.logspace(-2, 2, 50)
        wt1, wt2 = omega * 0.01, omega * 1.0
        G_prime = 1e3 + 1e5 * wt1**2 / (1 + wt1**2) + 1e4 * wt2**2 / (1 + wt2**2)
        G_dprime = 1e5 * wt1 / (1 + wt1**2) + 1e4 * wt2 / (1 + wt2**2)
        G_star = np.column_stack([G_prime, G_dprime])

        model = GeneralizedMaxwell(n_modes=2)
        model.fit(
            omega,
            G_star,
            test_mode="oscillation",
            optimization_factor=None,
            use_log_residuals=True,
        )
        pred = model.predict(omega)
        assert np.all(np.isfinite(pred))


class TestCreepElasticJump:
    """Regression: creep must include the t=0 instantaneous elastic response.

    The scan integrates [0, t[0]] as a single step. Starting from eps=0 spread
    the step-stress strain jump across that interval as a linear ramp, so on a
    log-spaced grid (where t[0] never shrinks with N) the error was frozen and
    did not vanish under refinement.
    """

    def test_single_mode_creep_matches_maxwell_closed_form(self):
        G0, eta = 1000.0, 500.0
        tau = eta / G0
        model = GeneralizedMaxwell(1)
        model.parameters.set_value("G_inf", 0.0)
        model.parameters.set_value("G_1", G0)
        model.parameters.set_value("tau_1", tau)

        t = np.logspace(-2, 2, 30)
        J = np.asarray(model._predict_creep(t), dtype=float)

        # Maxwell fluid: J(t) = 1/G0 + t/eta  (exact for a 1-mode Prony creep)
        np.testing.assert_allclose(J, 1.0 / G0 + t / eta, rtol=1e-10)

    def test_creep_glassy_limit_is_inverse_instantaneous_modulus(self):
        E_inf, Es, taus = 200.0, [1000.0, 500.0], [0.01, 0.1]
        model = GeneralizedMaxwell(2)
        model.parameters.set_value("G_inf", E_inf)
        for i, (E, tt) in enumerate(zip(Es, taus), start=1):
            model.parameters.set_value(f"G_{i}", E)
            model.parameters.set_value(f"tau_{i}", tt)

        J = np.asarray(model._predict_creep(np.array([1e-12])), dtype=float)
        assert J[0] == pytest.approx(1.0 / (E_inf + sum(Es)), rel=1e-6)


class TestGMMPenaltyNotInResiduals:
    def test_softmax_penalty_not_in_residuals(self):
        """The step-1 penalty entry must not leak into stored residuals/jac/n_data."""
        t = np.logspace(-2, 2, 25)
        G = 500.0 * np.exp(-t / 0.5) + 100.0
        m = GeneralizedMaxwell(n_modes=2)
        m.fit(t, G, test_mode="relaxation", optimization_factor=None)
        res = m._nlsq_result
        assert len(res.residuals) == len(t)
        assert res.n_data == len(t)
        assert res.jac is None or res.jac.shape[0] == len(t)
