"""Coverage-focused tests for the ML-IKH model (rheojax/models/ikh/ml_ikh.py).

These tests target code paths not exercised by the existing IKH-family suites:
  - weighted-sum ODE transients (creep/relaxation) and their arg-building
  - the startup branch of ``_simulate_transient`` (only reachable directly)
  - ``model_function`` protocol dispatch (NumPyro entry point)
  - frequency-domain SAOS fitting (``_fit_saos_frequency_domain``)
  - the MIKH warm-start and amplitude-fallback initialisation branches
  - ``_fit`` dispatch for oscillation and the default (else) protocol

Conventions follow the sibling IKH tests: synthetic noiseless data, small
arrays, tight iteration caps, ``numpy.testing.assert_allclose`` with explicit
tolerances, and finite/physicality checks.
"""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.ikh.ml_ikh import MLIKH

jax, jnp = safe_import_jax()


def _param_dict(model):
    """Return the model's current parameters as a name->value dict."""
    return dict(
        zip(model.parameters.keys(), model.parameters.get_values(), strict=True)
    )


# ============================================================================
# weighted-sum ODE transients (covers _build_ode_args weighted_sum branch,
# _simulate_transient weighted_sum creep/relaxation, weighted_sum stress extract)
# ============================================================================


class TestMLIKHCreepRegressions:
    """Creep regressions (stiffness NaN, eta_inf topology)."""

    def test_per_mode_creep_above_yield_default_mu_p_finite(self):
        """Stiff per_mode creep (default mu_p=1e-3) used to be all-NaN."""
        model = MLIKH(n_modes=2, yield_mode="per_mode")
        t = np.linspace(0.01, 10.0, 6)
        strain = np.asarray(model.predict_creep(t, sigma_applied=600.0))
        assert np.all(np.isfinite(strain))
        assert strain[-1] > strain[0]

    def test_weighted_sum_creep_below_yield_does_not_flow(self):
        """eta_inf is parallel: sigma=1 << yield must not flow at sigma/eta_inf."""
        model = MLIKH(n_modes=2, yield_mode="weighted_sum")
        t = np.linspace(0.01, 10.0, 6)
        strain = np.asarray(model.predict_creep(t, sigma_applied=1.0))
        assert np.all(np.isfinite(strain))
        # Elastic jump sigma/G (G default 1e3 -> 1e-3) only; viscous flow at
        # sigma/eta_inf would give ~0.2 over this window.
        assert strain[-1] < 1.5e-3


class TestMLIKHWeightedSumTransients:
    """ODE transients for the weighted-sum yield formulation."""

    def _make_model(self):
        model = MLIKH(n_modes=2, yield_mode="weighted_sum")
        model.parameters.set_value("G", 500.0)
        model.parameters.set_value("C", 100.0)
        model.parameters.set_value("gamma_dyn", 0.5)
        model.parameters.set_value("sigma_y0", 20.0)
        model.parameters.set_value("k3", 30.0)
        model.parameters.set_value("tau_thix_1", 0.5)
        model.parameters.set_value("tau_thix_2", 5.0)
        model.parameters.set_value("eta_inf", 5.0)
        return model

    def test_weighted_sum_creep(self):
        """Weighted-sum creep returns finite, non-decreasing strain."""
        model = self._make_model()
        t = jnp.linspace(0.01, 5.0, 30)
        strain = model.predict_creep(t, sigma_applied=60.0)

        strain_arr = np.asarray(strain)
        assert strain_arr.shape == (30,)
        assert np.all(np.isfinite(strain_arr))
        # Creep strain should grow monotonically under sustained overstress.
        assert strain_arr[-1] >= strain_arr[0]

    def test_weighted_sum_relaxation(self):
        """Weighted-sum relaxation returns finite, bounded stress."""
        model = self._make_model()
        t = jnp.linspace(0.01, 10.0, 30)
        sigma = model.predict_relaxation(t, sigma_0=80.0)

        sigma_arr = np.asarray(sigma)
        assert sigma_arr.shape == (30,)
        assert np.all(np.isfinite(sigma_arr))
        # Relaxing stress must not exceed the initial value (no runaway growth).
        assert sigma_arr[0] <= 80.0 + 1e-6
        assert np.max(sigma_arr) <= 80.0 + 1e-6


# ============================================================================
# startup branch of _simulate_transient (only reachable via direct call;
# predict_startup routes through the return-mapping scan kernel instead)
# ============================================================================


class TestSimulateTransientStartup:
    """Directly exercise the ODE startup branch and viscous add-on."""

    def test_startup_per_mode_direct(self):
        model = MLIKH(n_modes=2, yield_mode="per_mode")
        for i in (1, 2):
            model.parameters.set_value(f"G_{i}", 100.0)
            model.parameters.set_value(f"sigma_y0_{i}", 5.0)
            model.parameters.set_value(f"delta_sigma_y_{i}", 10.0)
        model.parameters.set_value("eta_inf", 2.0)  # triggers viscous contribution

        t = jnp.linspace(0.01, 3.0, 25)
        params = _param_dict(model)
        sigma = model._simulate_transient(t, params, "startup", gamma_dot=1.0)

        sigma_arr = np.asarray(sigma)
        assert sigma_arr.shape == (25,)
        assert np.all(np.isfinite(sigma_arr))
        # eta_inf * gamma_dot = 2.0 viscous floor is added to every point.
        assert np.all(sigma_arr >= 0.0)

    def test_startup_weighted_sum_direct(self):
        model = MLIKH(n_modes=2, yield_mode="weighted_sum")
        model.parameters.set_value("G", 200.0)
        model.parameters.set_value("sigma_y0", 5.0)
        model.parameters.set_value("k3", 10.0)
        model.parameters.set_value("eta_inf", 1.0)

        t = jnp.linspace(0.01, 3.0, 25)
        params = _param_dict(model)
        sigma = model._simulate_transient(t, params, "startup", gamma_dot=1.0)

        sigma_arr = np.asarray(sigma)
        assert sigma_arr.shape == (25,)
        assert np.all(np.isfinite(sigma_arr))


# ============================================================================
# model_function (NumPyro entry point) protocol dispatch
# ============================================================================


class TestMLIKHModelFunction:
    """Exercise every dispatch branch of model_function."""

    def test_flow_curve_array_params(self):
        """Array params + explicit flow_curve mode."""
        model = MLIKH(n_modes=2, yield_mode="per_mode")
        gamma_dot = jnp.logspace(-2, 2, 15)
        params = model.parameters.get_values()  # ndarray path (isinstance branch)

        out = model.model_function(gamma_dot, params, test_mode="flow_curve")
        out_arr = np.asarray(out)
        assert out_arr.shape == (15,)
        assert np.all(np.isfinite(out_arr))

    def test_default_mode_falls_back_to_startup(self):
        """test_mode=None with a fresh model falls through to startup."""
        model = MLIKH(n_modes=2, yield_mode="per_mode")
        t = np.linspace(0.0, 2.0, 20)
        strain = 1.0 * t
        X = np.stack([t, strain])
        params = model.parameters.get_values()

        out = model.model_function(X, params, test_mode=None)
        out_arr = np.asarray(out)
        assert out_arr.shape == (20,)
        assert np.all(np.isfinite(out_arr))

    def test_oscillation_per_mode_dict_params(self):
        """Oscillation dispatch (per_mode) with a dict params argument."""
        model = MLIKH(n_modes=2, yield_mode="per_mode")
        omega = jnp.logspace(-1, 1, 12)
        params = _param_dict(model)  # dict path (else branch)

        out = model.model_function(omega, params, test_mode="oscillation")
        out_arr = np.asarray(out)
        # Returns column_stack([G', G'']).
        assert out_arr.shape == (12, 2)
        assert np.all(np.isfinite(out_arr))
        # High-viscosity approximation => Maxwell term of G'' ~ 0, leaving
        # only the eta_inf*omega solvent contribution.
        eta_inf = float(model.parameters.get_value("eta_inf"))
        np.testing.assert_allclose(
            out_arr[:, 1], eta_inf * np.asarray(omega), atol=1e-3
        )

    def test_oscillation_weighted_sum(self):
        """Oscillation dispatch for the weighted-sum global-G branch."""
        model = MLIKH(n_modes=2, yield_mode="weighted_sum")
        omega = jnp.logspace(-1, 1, 12)
        params = model.parameters.get_values()

        out = model.model_function(omega, params, test_mode="oscillation")
        out_arr = np.asarray(out)
        assert out_arr.shape == (12, 2)
        assert np.all(np.isfinite(out_arr))
        G_val = float(model.parameters.get_value("G"))
        # G' should recover the global elastic modulus at these frequencies.
        np.testing.assert_allclose(out_arr[:, 0], G_val, rtol=1e-3)

    def test_creep_dispatch(self):
        """Creep dispatch through model_function (ODE path)."""
        model = MLIKH(n_modes=2, yield_mode="per_mode")
        for i in (1, 2):
            model.parameters.set_value(f"G_{i}", 100.0)
            model.parameters.set_value(f"sigma_y0_{i}", 5.0)
        model.parameters.set_value("eta_inf", 5.0)

        t = jnp.linspace(0.01, 2.0, 15)
        params = model.parameters.get_values()
        out = model.model_function(t, params, test_mode="creep", sigma_applied=40.0)
        out_arr = np.asarray(out)
        assert out_arr.shape == (15,)
        assert np.all(np.isfinite(out_arr))


# ============================================================================
# frequency-domain SAOS fitting (_fit_oscillation -> _fit_saos_frequency_domain)
# ============================================================================


class TestMLIKHSAOSFrequencyFit:
    """Cover the three y-format branches of frequency-domain SAOS fitting."""

    def test_saos_per_mode_components(self):
        """(N, 2) target => component-wise fit, per_mode objective."""
        model = MLIKH(n_modes=1, yield_mode="per_mode")
        omega = jnp.logspace(-1, 1, 12)
        target = np.column_stack([np.full(12, 500.0), np.zeros(12)])  # [G', G'']

        model.fit(omega, target, test_mode="oscillation", max_iter=20)
        assert model.fitted_
        # G' target is flat 500; the single-mode modulus should track it.
        assert np.isfinite(float(model.parameters.get_value("G_1")))

    def test_saos_weighted_sum_complex(self):
        """Complex target => component-wise fit, weighted_sum objective."""
        model = MLIKH(n_modes=1, yield_mode="weighted_sum")
        omega = jnp.logspace(-1, 1, 12)
        target = np.full(12, 400.0) + 0.0j  # complex G* = G' + iG''

        model.fit(omega, target, test_mode="oscillation", max_iter=20)
        assert model.fitted_
        assert np.isfinite(float(model.parameters.get_value("G")))

    def test_saos_magnitude_fallback(self):
        """Real 1-D target => magnitude-only fallback branch."""
        model = MLIKH(n_modes=1, yield_mode="weighted_sum")
        omega = jnp.logspace(-1, 1, 12)
        target = np.full(12, 350.0)  # |G*|

        model.fit(omega, target, test_mode="saos", max_iter=20)
        assert model.fitted_
        assert np.isfinite(float(model.parameters.get_value("G")))


# ============================================================================
# time-domain oscillation dispatch (len(X) > 100 -> return mapping)
# ============================================================================


def test_oscillation_time_domain_dispatch():
    """Long 1-D time input routes oscillation fitting to return mapping."""
    model = MLIKH(n_modes=2, yield_mode="per_mode")
    t = np.linspace(0.0, 10.0, 120)
    strain = 0.5 * np.sin(1.0 * t)
    # Build a self-consistent target so residuals are finite at init.
    y = np.asarray(model.predict(np.stack([t, strain]), test_mode="startup"))

    model.fit(t, y, test_mode="oscillation", strain=strain, max_iter=5)
    assert model.fitted_


# ============================================================================
# MIKH warm-start and amplitude-fallback initialisation
# ============================================================================


class TestMLIKHInitialisation:
    """Cover the smart-init branches inside _fit_return_mapping."""

    def _startup_data(self):
        true_model = MLIKH(n_modes=2, yield_mode="per_mode")
        for i in (1, 2):
            true_model.parameters.set_value(f"G_{i}", 80.0)
            true_model.parameters.set_value(f"sigma_y0_{i}", 10.0)
            true_model.parameters.set_value(f"delta_sigma_y_{i}", 15.0)
        t = np.linspace(0.0, 4.0, 60)
        gamma_dot = 2.0
        gamma = gamma_dot * t
        X = np.stack([t, gamma])
        y = np.asarray(true_model.predict(X, test_mode="startup"))
        return X, y

    def test_mikh_warmstart_path(self):
        """mikh_warmstart=True runs the single-mode warm-start distribution."""
        X, y = self._startup_data()
        model = MLIKH(n_modes=2, yield_mode="per_mode")
        model.fit(X, y, test_mode="startup", mikh_warmstart=True, max_iter=20)
        assert model.fitted_
        y_pred = np.asarray(model.predict(X, test_mode="startup"))
        assert np.all(np.isfinite(y_pred))

    def test_amplitude_fallback_per_mode(self):
        """Tiny initial G_i / sigma_y0_i triggers amplitude-based rescaling."""
        X, y = self._startup_data()
        # Force the initial moduli far below the stress amplitude so the
        # rescaling guards (cur_G < amp*0.1, cur_sy < amp*0.01) fire.
        model = MLIKH(n_modes=2, yield_mode="per_mode")
        for i in (1, 2):
            model.parameters.set_value(f"G_{i}", 1.0)
            model.parameters.set_value(f"sigma_y0_{i}", 0.05)
        model.fit(X, y, test_mode="startup", max_iter=5)
        assert model.fitted_

    def test_amplitude_fallback_weighted_sum(self):
        """Weighted-sum branch of the amplitude fallback."""
        X, y = self._startup_data()
        model = MLIKH(n_modes=2, yield_mode="weighted_sum")
        model.parameters.set_value("G", 1.0)
        model.parameters.set_value("sigma_y0", 0.05)
        model.fit(X, y, test_mode="startup", max_iter=5)
        assert model.fitted_


# ============================================================================
# _fit dispatch: creep/relaxation and the default (else) protocol branch
# ============================================================================


def test_fit_unrecognised_protocol_is_rejected():
    """An undeclared test_mode is rejected rather than silently routed to the
    return-mapping fitter."""
    model = MLIKH(n_modes=2, yield_mode="per_mode")
    t = np.linspace(0.0, 2.0, 40)
    X = np.stack([t, 1.0 * t])
    y = np.asarray(model.predict(X, test_mode="startup"))

    with pytest.raises(ValueError, match="strain_controlled"):
        model.fit(X, y, test_mode="strain_controlled", max_iter=5)
    assert not model.fitted_


class TestWeightedSumCreepElasticJump:
    """weighted_sum creep must include the instantaneous elastic strain."""

    def test_matches_mikh_for_single_mode(self):
        from rheojax.models.ikh.mikh import MIKH
        from rheojax.models.ikh.ml_ikh import MLIKH

        common = {
            "G": 1e3,
            "C": 50.0,
            "gamma_dyn": 1.0,
            "m": 1.0,
            "sigma_y0": 20.0,
            "tau_thix": 1.0,
            "Gamma": 0.5,
            "eta_inf": 5.0,
            "mu_p": 0.1,
            "k3": 10.0,
            "delta_sigma_y": 10.0,
            "eta": 1e12,
        }
        mk = MIKH()
        for k, v in common.items():
            if k in mk.parameters.keys():
                mk.parameters.set_value(k, v)
        mw = MLIKH(n_modes=1, yield_mode="weighted_sum")
        for k in mw.parameters.keys():
            base = k.rsplit("_", 1)[0] if k.endswith("_1") else k
            if k == "w_1":
                mw.parameters.set_value(k, 1.0)
            elif base in common:
                mw.parameters.set_value(k, common[base])

        t = np.linspace(0, 5, 51)
        for sigma in (10.0, 100.0):
            ref = np.asarray(mk.predict(t, test_mode="creep", sigma_applied=sigma))
            got = np.asarray(mw.predict(t, test_mode="creep", sigma_applied=sigma))
            assert got[0] > 0.0
            np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-9)
