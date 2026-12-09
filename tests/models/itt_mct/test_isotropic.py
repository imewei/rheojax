"""Tests for ITTMCTIsotropic (ISM) model.

Tests cover:
- Percus-Yevick S(k) computation
- User-provided S(k) interface
- k-resolved correlator basics
- Protocol predictions
"""

import warnings

import numpy as np
import pytest

from rheojax.models.itt_mct import ITTMCTIsotropic
from rheojax.utils.structure_factor import hard_sphere_properties, percus_yevick_sk


class TestISMInitialization:
    """Tests for ISM model initialization."""

    @pytest.mark.smoke
    def test_default_initialization(self):
        """Test default initialization."""
        model = ITTMCTIsotropic()

        assert model.parameters.get_value("phi") == 0.55
        assert model.parameters.get_value("sigma_d") == 1e-6
        assert model.parameters.get_value("D0") == 1e-12
        assert hasattr(model, "k_grid")
        assert hasattr(model, "S_k")

    @pytest.mark.smoke
    def test_initialization_with_phi(self):
        """Test initialization with volume fraction."""
        model = ITTMCTIsotropic(phi=0.52)

        assert model.parameters.get_value("phi") == 0.52
        info = model.get_glass_transition_info()
        assert info["phi"] == 0.52

    def test_initialization_with_n_k(self):
        """Test initialization with custom k-grid size."""
        model = ITTMCTIsotropic(n_k=50)

        assert len(model.k_grid) == 50
        assert len(model.S_k) == 50

    def test_glass_transition_detection(self):
        """Test glass transition detection based on phi."""
        # Below MCT transition
        model_fluid = ITTMCTIsotropic(phi=0.50)
        assert not model_fluid.get_glass_transition_info()["is_glass"]

        # Above MCT transition
        model_glass = ITTMCTIsotropic(phi=0.55)
        assert model_glass.get_glass_transition_info()["is_glass"]


class TestPercusYevickSk:
    """Tests for Percus-Yevick S(k) computation."""

    @pytest.mark.smoke
    def test_sk_positive(self):
        """Test S(k) is always positive."""
        model = ITTMCTIsotropic(phi=0.55)
        assert np.all(model.S_k > 0)

    @pytest.mark.smoke
    def test_sk_peak(self):
        """Test S(k) has characteristic peak."""
        model = ITTMCTIsotropic(phi=0.55)

        # Peak should be around k*σ ≈ 7
        k_peak = model.k_grid[model.S_k.argmax()]
        sigma_d = model.parameters.get_value("sigma_d")
        k_peak_scaled = k_peak * sigma_d

        # Peak position should be in reasonable range
        assert 5.0 < k_peak_scaled < 10.0

    def test_sk_increases_with_phi(self):
        """Test S(k) peak increases with volume fraction."""
        model_low = ITTMCTIsotropic(phi=0.40)
        model_high = ITTMCTIsotropic(phi=0.55)

        assert model_high.S_k.max() > model_low.S_k.max()

    def test_sk_properties_function(self):
        """Test hard_sphere_properties utility."""
        props = hard_sphere_properties(0.55)

        assert "phi" in props
        assert "S_max" in props
        assert "k_max_position" in props
        assert "is_glassy" in props
        assert props["is_glassy"]  # φ=0.55 > φ_MCT


class TestUserProvidedSk:
    """Tests for user-provided S(k) interface."""

    @pytest.mark.smoke
    def test_user_provided_sk(self):
        """Test initialization with user-provided S(k)."""
        # Create synthetic S(k) data
        k_data = np.linspace(0.1, 50, 100)
        sk_data = 1.0 + 2.0 * np.exp(-((k_data - 7.0) ** 2) / 2)

        model = ITTMCTIsotropic(
            sk_source="user_provided",
            k_data=k_data,
            sk_data=sk_data,
            n_k=50,
        )

        assert model._sk_source == "user_provided"
        assert len(model.S_k) == 50

    def test_user_provided_sk_missing_data_raises(self):
        """Test that missing S(k) data raises error."""
        with pytest.raises(ValueError, match="Must provide k_data and sk_data"):
            ITTMCTIsotropic(sk_source="user_provided")

    def test_update_structure_factor(self):
        """Test updating S(k) after initialization."""
        model = ITTMCTIsotropic(phi=0.50)
        original_sk_max = model.S_k.max()

        # Update to higher phi
        model.update_structure_factor(phi=0.55)

        assert model.S_k.max() > original_sk_max


class TestSkInfo:
    """Tests for S(k) information methods."""

    def test_get_sk_info(self):
        """Test get_sk_info method."""
        model = ITTMCTIsotropic(phi=0.55, n_k=100)
        info = model.get_sk_info()

        assert info["source"] == "percus_yevick"
        assert info["n_k"] == 100
        assert "k_range" in info
        assert "S_max" in info
        assert "S_max_position" in info


class TestISMProtocols:
    """Tests for ISM protocol predictions."""

    @pytest.mark.smoke
    def test_flow_curve(self):
        """Test ISM flow curve prediction."""
        model = ITTMCTIsotropic(phi=0.55)
        gamma_dot = np.logspace(-2, 2, 10)

        sigma = model.predict(gamma_dot, test_mode="flow_curve")

        assert sigma.shape == gamma_dot.shape
        assert np.all(sigma >= 0)

    @pytest.mark.smoke
    def test_oscillation(self):
        """Test ISM oscillation prediction."""
        model = ITTMCTIsotropic(phi=0.55)
        omega = np.logspace(-1, 2, 10)

        G_star = model.predict(omega, test_mode="oscillation")

        assert G_star.shape == omega.shape
        assert np.all(G_star >= 0)

    def test_oscillation_components(self):
        """Test ISM oscillation with components."""
        model = ITTMCTIsotropic(phi=0.55)
        omega = np.logspace(-1, 2, 10)

        G_components = model.predict(
            omega, test_mode="oscillation", return_components=True
        )

        assert G_components.shape == (len(omega), 2)
        G_prime = G_components[:, 0]
        G_double_prime = G_components[:, 1]

        # Both should be positive
        assert np.all(G_prime >= 0)
        assert np.all(G_double_prime >= 0)

    @pytest.mark.smoke
    def test_startup(self):
        """Test ISM startup prediction."""
        model = ITTMCTIsotropic(phi=0.55)
        t = np.linspace(0, 10, 50)

        sigma = model.predict(t, test_mode="startup", gamma_dot=1.0)

        assert sigma.shape == t.shape
        assert np.all(sigma >= 0)

    @pytest.mark.smoke
    def test_creep(self):
        """Test ISM creep prediction."""
        model = ITTMCTIsotropic(phi=0.55)
        t = np.linspace(0.1, 100, 50)

        J = model.predict(t, test_mode="creep", sigma_applied=100.0)

        assert J.shape == t.shape
        assert np.all(J >= 0)

    @pytest.mark.smoke
    def test_relaxation(self):
        """Test ISM relaxation prediction."""
        model = ITTMCTIsotropic(phi=0.55)
        t = np.linspace(0, 50, 50)

        sigma = model.predict(t, test_mode="relaxation", gamma_pre=0.05)

        assert sigma.shape == t.shape
        assert np.all(sigma >= 0)

    @pytest.mark.smoke
    def test_laos(self):
        """Test ISM LAOS prediction."""
        model = ITTMCTIsotropic(phi=0.55)
        t = np.linspace(0, 10, 100)

        sigma = model.predict(t, test_mode="laos", gamma_0=0.1, omega=1.0)

        assert sigma.shape == t.shape


class TestISMLAOSIntegralForm:
    """LAOS uses strain accumulated since t' (not instantaneous strain)."""

    def test_small_amplitude_matches_linear_modulus(self):
        model = ITTMCTIsotropic(phi=0.55)
        t = np.linspace(0, 20, 400)
        gamma_0 = 1e-3
        sigma = model.predict(t, test_mode="laos", gamma_0=gamma_0, omega=1.0)
        G_star = model.predict(np.array([1.0]), test_mode="oscillation")
        assert np.max(np.abs(sigma[-100:])) / gamma_0 == pytest.approx(
            abs(G_star[0]), rel=0.05
        )

    def test_large_strain_stress_not_annihilated(self):
        """Old form damped stress by h(gamma(t)) -> ~1e-31 at gamma_0=1."""
        model = ITTMCTIsotropic(phi=0.55)
        t = np.linspace(0, 20, 400)
        sigma = model.predict(t, test_mode="laos", gamma_0=1.0, omega=1.0)
        assert np.all(np.isfinite(sigma))
        assert np.max(np.abs(sigma)) > 1e-3


class TestISMCreepVolterra:
    """Physics checks for the Volterra (history-integral) creep solver."""

    @pytest.mark.smoke
    def test_creep_monotone_and_instantaneous(self):
        """J(t) is monotone non-decreasing and J(t->0) -> 1/G(0)."""
        model = ITTMCTIsotropic(phi=0.55, n_k=40)
        g, _tau, G_inf = model._relaxation_modulus_prony_modes()
        G0 = G_inf + g.sum()

        t = np.logspace(-9, 2, 80)
        J = model._predict_creep(t)

        assert np.all(np.isfinite(J))
        assert np.min(np.diff(J)) >= -1e-6 * (J.max() - J.min())
        # Earliest time is far below the fastest relaxation -> elastic limit.
        assert J[0] == pytest.approx(1.0 / G0, rel=1e-3)

    def test_creep_glass_plateau(self):
        """Glass: long-time compliance reaches the inverse plateau 1/G_inf."""
        model = ITTMCTIsotropic(phi=0.60, n_k=40)
        _, _, G_inf = model._relaxation_modulus_prony_modes()
        assert model.get_glass_transition_info()["is_glass"]
        assert G_inf > 0.0

        t = np.logspace(-3, 5, 120)
        J = model._predict_creep(t)
        assert J[-1] * G_inf == pytest.approx(1.0, rel=2e-2)

    def test_creep_fluid_viscous_limit(self):
        """Fluid: late-time J(t) -> t/eta with eta = sum(g_i tau_i) = int G dt."""
        model = ITTMCTIsotropic(phi=0.45, n_k=40)
        g, tau, G_inf = model._relaxation_modulus_prony_modes()
        assert not model.get_glass_transition_info()["is_glass"]
        assert G_inf == pytest.approx(0.0, abs=1e-12)

        eta = float(np.sum(g * tau))
        t = np.logspace(-3, 3, 120)
        J = model._predict_creep(t)

        late = t > 100 * tau.max()
        assert np.any(late)
        rel = np.abs(J[late] - t[late] / eta) / (t[late] / eta)
        assert np.max(rel) < 5e-2

    def test_creep_modes_reconstruct_modulus(self):
        """G(t) from Prony modes matches the direct MCT k-integral proxy."""
        model = ITTMCTIsotropic(phi=0.58, n_k=40)
        g, tau, G_inf = model._relaxation_modulus_prony_modes()

        # Direct proxy G(t) = G_pref * int dq q^4 S^2 Phi^2 (same as oscillation).
        D0 = model.parameters.get_value("D0")
        kBT = model.parameters.get_value("kBT")
        sigma_d = model.parameters.get_value("sigma_d")
        assert D0 is not None and kBT is not None and sigma_d is not None
        Gamma_k = model.k_grid**2 * D0 / model.S_k
        tau_k = 1.0 / np.maximum(Gamma_k, 1e-30)
        q_grid = model.k_grid * sigma_d
        G_pref = kBT / (60.0 * np.pi**2 * sigma_d**3)
        f_k = np.array(
            [model._compute_nonergodicity_parameter(k) for k in model.k_grid]
        )
        weights = q_grid**4 * model.S_k**2

        t_chk = np.array([1e-4, 1e-3, 1e-2, 1e-1])
        phi_kt = f_k[None, :] + (1.0 - f_k[None, :]) * np.exp(
            -t_chk[:, None] / tau_k[None, :]
        )
        G_direct = G_pref * np.trapezoid(weights[None, :] * phi_kt**2, q_grid, axis=-1)
        G_modes = G_inf + (g[None, :] * np.exp(-t_chk[:, None] / tau[None, :])).sum(
            axis=1
        )
        np.testing.assert_allclose(G_modes, G_direct, rtol=1e-10)

    @pytest.mark.smoke
    def test_creep_stress_independent(self):
        """Linear-regime compliance does not depend on applied stress."""
        model = ITTMCTIsotropic(phi=0.55, n_k=40)
        t = np.logspace(-2, 2, 40)
        J1 = model.predict(t, test_mode="creep", sigma_applied=1.0)
        J100 = model.predict(t, test_mode="creep", sigma_applied=100.0)
        # sigma_applied is unused, so this only bounds run-to-run solver noise,
        # which is set by the ODE tolerance (rtol=1e-8), not by float epsilon.
        np.testing.assert_allclose(J1, J100, rtol=1e-7)


class TestISMOscillationAnalytic:
    """SAOS limits and consistency with the creep Volterra solver."""

    @pytest.mark.smoke
    def test_glass_low_frequency_plateau(self):
        """Glass: G'(omega -> 0) -> G_inf, G''(omega -> 0) -> 0."""
        model = ITTMCTIsotropic(phi=0.60, n_k=40)
        _, _, G_inf = model._relaxation_modulus_prony_modes()
        assert G_inf > 0.0

        omega = np.logspace(-6, -3, 12)
        G_star = model.predict(omega, test_mode="oscillation")
        G_prime = np.real(G_star)
        G_double = np.imag(G_star)
        assert np.allclose(G_prime, G_inf, rtol=1e-3)
        assert np.all(np.abs(G_double) < 1e-2 * G_inf)

    def test_high_frequency_instantaneous_modulus(self):
        """G'(omega -> inf) -> G(0) = G_inf + sum(g_i)."""
        model = ITTMCTIsotropic(phi=0.55, n_k=40)
        g, tau, G_inf = model._relaxation_modulus_prony_modes()
        G0 = G_inf + float(g.sum())

        # Pick omega well above 1/tau_min so every mode is past its corner.
        omega_floor = 1e3 / float(tau.min())
        omega = np.logspace(np.log10(omega_floor), np.log10(omega_floor) + 3, 8)
        G_prime = np.real(model.predict(omega, test_mode="oscillation"))
        assert np.allclose(G_prime, G0, rtol=5e-3)

    def test_low_frequency_loss_gives_viscosity(self):
        """Fluid: G''(omega)/omega -> eta_0 = sum(g_i * tau_i) at low omega."""
        model = ITTMCTIsotropic(phi=0.45, n_k=40)
        g, tau, G_inf = model._relaxation_modulus_prony_modes()
        assert G_inf == pytest.approx(0.0, abs=1e-12)
        eta = float(np.sum(g * tau))

        omega = np.array([1e-3 / tau.max()])  # well below 1/tau_max
        G_double = float(np.imag(model.predict(omega, test_mode="oscillation"))[0])
        assert G_double / float(omega[0]) == pytest.approx(eta, rel=1e-3)

    @pytest.mark.smoke
    def test_no_dropouts_across_decades(self):
        """Across many decades the analytic G*(omega) has no spurious zeros."""
        model = ITTMCTIsotropic(phi=0.58, n_k=40)
        omega = np.logspace(-3, 3, 100)
        G_star = model.predict(omega, test_mode="oscillation")
        assert np.all(np.real(G_star) > 0)
        assert np.all(np.imag(G_star) >= 0)

    def test_kramers_kronig_static_consistency(self):
        """Same Prony modes drive both J(t) and G*(omega): J(inf)*G_inf == 1."""
        model = ITTMCTIsotropic(phi=0.60, n_k=40)
        _, _, G_inf = model._relaxation_modulus_prony_modes()
        assert G_inf > 0.0

        # Static limits from the two protocols must agree (1/G_inf == J_inf).
        J_inf = float(model._predict_creep(np.array([1e6]))[0])
        G_prime_zero = float(
            np.real(model.predict(np.array([1e-6]), test_mode="oscillation"))[0]
        )
        assert J_inf * G_prime_zero == pytest.approx(1.0, rel=5e-3)


class TestISMFluidVsGlass:
    """Tests comparing fluid and glass behavior in ISM."""

    def test_fluid_no_yield_stress(self):
        """Test fluid state has no yield stress."""
        model = ITTMCTIsotropic(phi=0.40)  # Well below MCT
        gamma_dot = np.array([1e-4, 1e-3, 1e-2])

        sigma = model.predict(gamma_dot, test_mode="flow_curve")

        # Fluid: σ → 0 as γ̇ → 0
        assert sigma[0] < sigma[-1]

    def test_glass_yield_stress(self):
        """Test glass state has yield stress."""
        model = ITTMCTIsotropic(phi=0.58)  # Above MCT
        gamma_dot = np.array([1e-4, 1e-3, 1e-2])

        sigma = model.predict(gamma_dot, test_mode="flow_curve")

        # Glass: σ > 0 even at low γ̇
        assert sigma[0] > 0

    def test_signed_glass_yield_limits(self):
        model = ITTMCTIsotropic(phi=0.55)
        rates = np.array([1e-16, 1e-12, 1.0])
        positive = model.predict(rates, test_mode="flow_curve")
        negative = model.predict(-rates, test_mode="flow_curve")
        np.testing.assert_allclose(negative, -positive)
        np.testing.assert_allclose(positive[0], positive[1], rtol=1e-7)
        assert positive[0] > 0
        assert model.predict(np.array([0.0]), test_mode="flow_curve")[0] == 0

    @pytest.mark.parametrize("phi", [0.4, 0.55])
    def test_steady_flow_matches_direct_memory_integral(self, phi):
        """Integrate the transient modes numerically and the plateau analytically."""
        from scipy.integrate import quad

        model = ITTMCTIsotropic(phi=phi)
        g, tau, plateau = model._relaxation_modulus_prony_modes()
        gamma_c = model.parameters.get_value("gamma_c")
        rates = np.array([1e-6, 0.3, 50.0])
        reference = []
        for rate in rates:
            transient = 0.0
            for amplitude, time_constant in zip(g, tau, strict=True):
                scale = min(time_constant, gamma_c / rate)
                integral, _ = quad(
                    lambda u: np.exp(
                        -u * scale / time_constant - (rate * scale * u / gamma_c) ** 2
                    ),
                    0,
                    np.inf,
                )
                transient += amplitude * scale * integral
            reference.append(rate * transient + plateau * gamma_c * np.sqrt(np.pi) / 2)
        np.testing.assert_allclose(
            model.predict(rates, test_mode="flow_curve"), reference, rtol=1e-8
        )


class TestRepr:
    """Tests for string representation."""

    def test_repr(self):
        """Test repr method."""
        model = ITTMCTIsotropic(phi=0.55, n_k=100)
        repr_str = repr(model)

        assert "ITTMCTIsotropic" in repr_str
        assert "φ=" in repr_str
        assert "n_k=" in repr_str
        assert "glass" in repr_str  # φ=0.55 is glass


class TestISMLAOSResolutionWarning:
    def test_warns_when_strain_decorrelation_under_resolved(self):
        model = ITTMCTIsotropic(phi=0.55)
        model.parameters.set_value("gamma_c", 0.1)
        omega = 1.0
        t = np.linspace(0, 3 * 2 * np.pi / omega, 400)
        with pytest.warns(RuntimeWarning, match="strain increment"):
            model.predict(t, test_mode="laos", gamma_0=50.0, omega=omega)

    def test_no_resolution_warning_for_small_amplitude(self):
        import warnings

        model = ITTMCTIsotropic(phi=0.55)
        t = np.linspace(0, 20, 400)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            model.predict(t, test_mode="laos", gamma_0=1e-2, omega=1.0)


class TestISMStartupExactIntegration:
    """Startup σ(t) = γ̇ ∫₀ᵗ G(s) h(γ̇s) ds against independent quadratures of
    the Prony modulus from ``_relaxation_modulus_prony_modes``."""

    @staticmethod
    def _modes(model):
        g, tau, G_inf = model._relaxation_modulus_prony_modes()
        return g, tau, G_inf

    @pytest.mark.parametrize("phi", [0.45, 0.55])
    def test_linear_response_limit_matches_prony_primitive(self, phi):
        """γ̇ → 0 (h ≈ 1): σ/γ̇ = G_∞ t + Σ g τ (1 - e^{-t/τ})."""
        model = ITTMCTIsotropic(phi=phi)
        g, tau, G_inf = self._modes(model)
        t = np.logspace(-6, 2, 17)
        gamma_dot = 1e-9
        sigma = model.predict(t, test_mode="startup", gamma_dot=gamma_dot)
        expected = G_inf * t + (g * tau * -np.expm1(-t[:, None] / tau)).sum(axis=1)
        np.testing.assert_allclose(sigma / gamma_dot, expected, rtol=1e-6)

    def test_finite_rate_matches_adaptive_quadrature(self):
        from scipy.integrate import quad

        model = ITTMCTIsotropic(phi=0.55)
        gamma_c = model.parameters.get_value("gamma_c")
        g, tau, G_inf = self._modes(model)
        gamma_dot = 2.0
        t = np.array([1e-5, 1e-3, 1e-2, 0.03, 0.1, 1.0])
        sigma = model.predict(t, test_mode="startup", gamma_dot=gamma_dot)

        def integrand(s):
            G = G_inf + np.sum(g * np.exp(-s / tau))
            return G * np.exp(-((gamma_dot * s / gamma_c) ** 2))

        for t_i, s_i in zip(t, sigma, strict=True):
            pts = [p for p in np.sort(tau) if p < t_i]
            val, _ = quad(
                integrand,
                0.0,
                t_i,
                points=pts or None,
                limit=1000,
                epsabs=0.0,
                epsrel=1e-11,
            )
            np.testing.assert_allclose(s_i, gamma_dot * val, rtol=1e-7)

    @pytest.mark.parametrize("phi", [0.45, 0.55])
    def test_long_time_startup_equals_flow_curve(self, phi):
        model = ITTMCTIsotropic(phi=phi)
        gamma_dot = 1.0
        sigma_ss = model.predict(np.array([gamma_dot]), test_mode="flow_curve")[0]
        sigma = model.predict(
            np.array([0.0, 1e3]), test_mode="startup", gamma_dot=gamma_dot
        )
        assert sigma[0] == 0.0
        np.testing.assert_allclose(sigma[1], sigma_ss, rtol=1e-10)

    def test_tiny_time_low_rate_keeps_linear_limit(self):
        """t ≪ τ and γ̇ → 0: no cancellation, σ/γ̇ → G(0) t."""
        model = ITTMCTIsotropic(phi=0.45)
        g, tau, G_inf = self._modes(model)
        t = np.array([1e-20, 1e-15, 1e-10, 1e-7])
        gamma_dot = 1e-9
        sigma = model.predict(t, test_mode="startup", gamma_dot=gamma_dot)
        expected = G_inf * t + (g * tau * -np.expm1(-t[:, None] / tau)).sum(axis=1)
        np.testing.assert_allclose(sigma / gamma_dot, expected, rtol=1e-12)

    def test_subnormal_rate_is_finite(self):
        model = ITTMCTIsotropic(phi=0.45)
        g, tau, G_inf = self._modes(model)
        t = np.logspace(-8, 2, 11)
        gamma_dot = 1e-310
        sigma = model.predict(t, test_mode="startup", gamma_dot=gamma_dot)
        assert np.all(np.isfinite(sigma))
        expected = G_inf * t + (g * tau * -np.expm1(-t[:, None] / tau)).sum(axis=1)
        np.testing.assert_allclose(sigma, gamma_dot * expected, rtol=1e-6)

    def test_odd_in_shear_rate(self):
        model = ITTMCTIsotropic(phi=0.55)
        t = np.logspace(-4, 1, 6)
        pos = model.predict(t, test_mode="startup", gamma_dot=0.5)
        neg = model.predict(t, test_mode="startup", gamma_dot=-0.5)
        np.testing.assert_allclose(neg, -pos, rtol=1e-14)


class TestISMPronyModes:
    """Public microscopic-correlator entry points of the isotropic model."""

    @staticmethod
    def _model():
        return ITTMCTIsotropic(phi=0.58, n_k=10, n_prony_modes=2)

    def test_nonsquare_real_solver_warns_once_and_caches(self):
        model = self._model()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.initialize_prony_modes(t_max=0.01, n_points=7)
            g, tau = model.get_prony_modes()
        hits = [w for w in caught if "not quantitative" in str(w.message)]
        assert len(hits) == 1
        assert g.shape == tau.shape == (2,)
        assert model.get_prony_modes()[0] is g

    def test_cold_get_warns_once(self, monkeypatch):
        model = self._model()
        monkeypatch.setattr(
            model,
            "_compute_equilibrium_correlator",
            lambda t, use_diffrax=None: np.exp(-np.outer(t, np.arange(1, 11))),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.get_prony_modes()
            model.get_prony_modes()
        hits = [w for w in caught if "not quantitative" in str(w.message)]
        assert len(hits) == 1

    def test_square_input_reduces_over_q_at_the_sk_peak(self, monkeypatch):
        """n_t == n_k must not silently contract over time."""
        model = self._model()
        phi = np.random.default_rng(0).uniform(0.1, 1.0, size=(10, 10))
        monkeypatch.setattr(
            model,
            "_compute_equilibrium_correlator",
            lambda t, use_diffrax=None: phi,
        )
        seen = {}

        def fake_decompose(t, m_t, n_modes, **kwargs):
            seen["m_t"] = m_t
            return np.ones(n_modes), np.ones(n_modes)

        monkeypatch.setattr(
            "rheojax.utils.mct_kernels.prony_decompose_memory", fake_decompose
        )
        with pytest.warns(UserWarning, match="not quantitative"):
            model.initialize_prony_modes(n_points=10)
        peak = int(np.argmax(model.S_k))
        expected = (phi**2) @ np.asarray(model.vertex)[peak]
        np.testing.assert_allclose(seen["m_t"], expected, rtol=1e-12)
