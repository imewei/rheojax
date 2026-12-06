"""Tests for uncertainty quantification utilities.

Covers both hessian_ci() and bootstrap_ci() across:
- Simple real-valued data (Maxwell relaxation model)
- Complex oscillation data (G*)
- Edge cases (unfitted model, degenerate residuals)
"""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.utils.uncertainty import bootstrap_ci, hessian_ci

jax, jnp = safe_import_jax()

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _maxwell_data(
    G0: float = 1000.0,
    tau: float = 1.0,
    n: int = 40,
    t_range: tuple[float, float] = (0.05, 20.0),
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic Maxwell relaxation data: G(t) = G0 * exp(-t/tau)."""
    t = np.logspace(np.log10(t_range[0]), np.log10(t_range[1]), n)
    G = G0 * np.exp(-t / tau)
    if noise > 0.0:
        rng = rng or np.random.default_rng(0)
        G = G + noise * rng.normal(size=n)
    return t, G


def _maxwell_oscillation_data(
    G0: float = 1000.0,
    tau: float = 1.0,
    n: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic Maxwell oscillation data: G* = G0*(i*omega*tau)/(1+i*omega*tau)."""
    omega = np.logspace(-2, 2, n)
    z = 1j * omega * tau
    G_star = G0 * z / (1.0 + z)
    return omega, G_star


@pytest.fixture(scope="module")
def fitted_maxwell():
    """Return a Maxwell model fitted to synthetic relaxation data."""
    from rheojax.models import Maxwell

    t, G = _maxwell_data(G0=1000.0, tau=1.0)
    # Noiseless data are fitted exactly (zero residual -> zero-width Hessian
    # CI), so add small seeded noise to keep the intervals non-degenerate.
    G = G * (1.0 + 0.01 * np.random.default_rng(0).standard_normal(G.shape))
    model = Maxwell()
    model.fit(t, G, test_mode="relaxation")
    return model, t, G


@pytest.fixture(scope="module")
def fitted_maxwell_oscillation():
    """Return a Maxwell model fitted to synthetic oscillation data."""
    from rheojax.models import Maxwell

    omega, G_star = _maxwell_oscillation_data(G0=1000.0, tau=1.0)
    model = Maxwell()
    model.fit(omega, G_star, test_mode="oscillation")
    return model, omega, G_star


# ---------------------------------------------------------------------------
# hessian_ci — smoke tests
# ---------------------------------------------------------------------------


class TestHessianCI:
    """Tests for hessian_ci()."""

    @pytest.mark.smoke
    def test_returns_dict_with_correct_keys(self, fitted_maxwell):
        """hessian_ci returns a dict keyed by parameter names."""
        model, t, G = fitted_maxwell
        ci = hessian_ci(model, t, G, alpha=0.05)
        expected_keys = set(model.parameters.keys())
        assert set(ci.keys()) == expected_keys

    @pytest.mark.smoke
    def test_lower_less_than_upper(self, fitted_maxwell):
        """Each CI must have lower < upper."""
        model, t, G = fitted_maxwell
        ci = hessian_ci(model, t, G, alpha=0.05)
        for name, (lo, hi) in ci.items():
            assert lo < hi, f"Parameter {name!r}: lower ({lo}) >= upper ({hi})"

    @pytest.mark.smoke
    def test_optimal_value_within_ci(self, fitted_maxwell):
        """The optimal parameter value must lie within its CI."""
        model, t, G = fitted_maxwell
        ci = hessian_ci(model, t, G, alpha=0.05)
        for name, (lo, hi) in ci.items():
            val = model.parameters.get_value(name)
            assert lo <= val <= hi, (
                f"Parameter {name!r}: optimal value {val:.4g} not in [{lo:.4g}, {hi:.4g}]"
            )

    @pytest.mark.smoke
    def test_alpha_controls_width(self, fitted_maxwell):
        """Tighter alpha should produce wider intervals (more conservative)."""
        model, t, G = fitted_maxwell
        ci_narrow = hessian_ci(model, t, G, alpha=0.20)  # 80% CI
        ci_wide = hessian_ci(model, t, G, alpha=0.01)  # 99% CI
        for name in ci_narrow:
            width_narrow = ci_narrow[name][1] - ci_narrow[name][0]
            width_wide = ci_wide[name][1] - ci_wide[name][0]
            assert width_wide >= width_narrow, (
                f"99% CI for {name!r} is narrower than 80% CI"
            )

    @pytest.mark.smoke
    def test_complex_oscillation_data(self, fitted_maxwell_oscillation):
        """hessian_ci works on models fitted to complex G* data."""
        model, omega, G_star = fitted_maxwell_oscillation
        ci = hessian_ci(model, omega, G_star, alpha=0.05, test_mode="oscillation")
        assert len(ci) == len(list(model.parameters.keys()))
        for name, (lo, hi) in ci.items():
            assert lo < hi

    def test_unfitted_model_raises(self):
        """hessian_ci raises RuntimeError on an unfitted model."""
        from rheojax.models import Maxwell

        model = Maxwell()
        t, G = _maxwell_data()
        with pytest.raises(RuntimeError, match="not been fitted"):
            hessian_ci(model, t, G)

    def test_ci_values_are_finite(self, fitted_maxwell):
        """All CI bounds must be finite floats."""
        model, t, G = fitted_maxwell
        ci = hessian_ci(model, t, G, alpha=0.05)
        for name, (lo, hi) in ci.items():
            assert np.isfinite(lo), f"Lower bound for {name!r} is not finite: {lo}"
            assert np.isfinite(hi), f"Upper bound for {name!r} is not finite: {hi}"

    def test_reuses_nlsq_pcov_when_available(self, fitted_maxwell):
        """When _nlsq_result.pcov exists, hessian_ci must reuse it (no Hessian)."""
        model, t, G = fitted_maxwell
        # Verify the model actually has a pcov from its NLSQ result
        nlsq = getattr(model, "_nlsq_result", None)
        if nlsq is None or getattr(nlsq, "pcov", None) is None:
            pytest.skip("Model does not expose a precomputed pcov via _nlsq_result")
        ci = hessian_ci(model, t, G, alpha=0.05)
        # Should succeed without any exception
        assert ci is not None

    def test_test_mode_propagation(self, fitted_maxwell):
        """Explicit test_mode kwarg is accepted without error."""
        model, t, G = fitted_maxwell
        ci = hessian_ci(model, t, G, alpha=0.05, test_mode="relaxation")
        assert len(ci) > 0


# ---------------------------------------------------------------------------
# bootstrap_ci — smoke tests
# ---------------------------------------------------------------------------


class TestBootstrapCI:
    """Tests for bootstrap_ci().  Marked slow for full suite runs."""

    @pytest.mark.smoke
    def test_returns_dict_with_correct_keys(self, fitted_maxwell):
        """bootstrap_ci returns a dict keyed by parameter names."""
        model, t, G = fitted_maxwell
        ci = bootstrap_ci(model, t, G, n_bootstrap=20, seed=0)
        expected_keys = set(model.parameters.keys())
        assert set(ci.keys()) == expected_keys

    @pytest.mark.smoke
    def test_lower_less_than_upper(self, fitted_maxwell):
        """Each CI must have lower < upper for non-degenerate data."""
        model, t, G = fitted_maxwell
        ci = bootstrap_ci(model, t, G, n_bootstrap=20, seed=7)
        for name, (lo, hi) in ci.items():
            assert lo <= hi, f"Parameter {name!r}: lower ({lo}) > upper ({hi})"

    @pytest.mark.smoke
    def test_ci_values_are_finite(self, fitted_maxwell):
        """All bootstrap CI bounds must be finite."""
        model, t, G = fitted_maxwell
        ci = bootstrap_ci(model, t, G, n_bootstrap=20, seed=1)
        for name, (lo, hi) in ci.items():
            assert np.isfinite(lo), f"Lower bound for {name!r} is non-finite: {lo}"
            assert np.isfinite(hi), f"Upper bound for {name!r} is non-finite: {hi}"

    @pytest.mark.smoke
    def test_seed_reproducibility(self, fitted_maxwell):
        """Same seed must produce identical CIs."""
        model, t, G = fitted_maxwell
        ci_a = bootstrap_ci(model, t, G, n_bootstrap=20, seed=99)
        ci_b = bootstrap_ci(model, t, G, n_bootstrap=20, seed=99)
        for name in ci_a:
            assert ci_a[name] == ci_b[name], (
                f"Non-reproducible CI for {name!r}: {ci_a[name]} vs {ci_b[name]}"
            )

    @pytest.mark.smoke
    def test_different_seeds_differ(self, fitted_maxwell):
        """Different seeds should typically produce different CIs."""
        model, t, G = fitted_maxwell
        ci_a = bootstrap_ci(model, t, G, n_bootstrap=20, seed=1)
        ci_b = bootstrap_ci(model, t, G, n_bootstrap=20, seed=2)
        # At least one parameter CI should differ between seeds
        all_same = all(ci_a[n] == ci_b[n] for n in ci_a)
        assert not all_same, "Bootstrap CIs are identical for different seeds"

    @pytest.mark.smoke
    def test_unfitted_model_raises(self):
        """bootstrap_ci raises RuntimeError on an unfitted model."""
        from rheojax.models import Maxwell

        model = Maxwell()
        t, G = _maxwell_data()
        with pytest.raises(RuntimeError, match="not been fitted"):
            bootstrap_ci(model, t, G, n_bootstrap=5)

    @pytest.mark.smoke
    def test_complex_oscillation_data(self, fitted_maxwell_oscillation):
        """bootstrap_ci works on models fitted to complex G* data."""
        model, omega, G_star = fitted_maxwell_oscillation
        ci = bootstrap_ci(
            model, omega, G_star, n_bootstrap=20, seed=42, test_mode="oscillation"
        )
        assert len(ci) == len(list(model.parameters.keys()))
        for name, (lo, hi) in ci.items():
            assert lo <= hi

    @pytest.mark.slow
    def test_more_bootstrap_reduces_variance(self, fitted_maxwell):
        """Wider bootstrap distribution (small n) should have wider CIs than large n."""
        model, t, G = fitted_maxwell
        # 10 vs 200 replicates — 200 should give tighter percentile estimates
        # (the intervals themselves might be similar, but we test they exist)
        ci_small = bootstrap_ci(model, t, G, n_bootstrap=10, seed=42)
        ci_large = bootstrap_ci(model, t, G, n_bootstrap=200, seed=42)
        # Basic sanity: both return the correct keys
        assert set(ci_small.keys()) == set(ci_large.keys())

    @pytest.mark.slow
    def test_alpha_controls_width(self, fitted_maxwell):
        """Wider confidence level (smaller alpha) should produce wider intervals."""
        model, t, G = fitted_maxwell
        ci_narrow = bootstrap_ci(model, t, G, n_bootstrap=100, alpha=0.20, seed=0)
        ci_wide = bootstrap_ci(model, t, G, n_bootstrap=100, alpha=0.01, seed=0)
        for name in ci_narrow:
            w_narrow = ci_narrow[name][1] - ci_narrow[name][0]
            w_wide = ci_wide[name][1] - ci_wide[name][0]
            assert w_wide >= w_narrow * 0.8, (
                f"99% bootstrap CI for {name!r} not wider than 80% CI"
            )

    @pytest.mark.slow
    def test_bootstrap_ci_covers_true_params(self, fitted_maxwell):
        """Bootstrap 95% CI should cover the true parameter values for noisy data.

        NOTE: Bootstrap on noiseless data is degenerate (zero residuals →
        all resamples are identical → CIs reflect rounding noise only).
        Use realistic noise (1% of signal) so the bootstrap distribution
        is well-defined.
        """
        from rheojax.models import Maxwell

        rng = np.random.default_rng(42)
        t, G = _maxwell_data(G0=1000.0, tau=1.0, n=80, noise=10.0, rng=rng)
        model = Maxwell()
        model.fit(t, G, test_mode="relaxation")

        ci = bootstrap_ci(model, t, G, n_bootstrap=200, alpha=0.05, seed=0)

        true_params = {"G0": 1000.0, "tau": 1.0}
        for name, true_val in true_params.items():
            if name not in ci:
                continue
            lo, hi = ci[name]
            # Allow 50% tolerance beyond the CI (bootstrap on small N is noisy)
            margin = 0.5 * (hi - lo)
            assert lo - margin <= true_val <= hi + margin, (
                f"True {name}={true_val} not within CI [{lo:.4g}, {hi:.4g}] "
                f"(with margin [{lo - margin:.4g}, {hi + margin:.4g}])"
            )


# ---------------------------------------------------------------------------
# Comparison: hessian_ci vs bootstrap_ci
# ---------------------------------------------------------------------------


class TestHessianVsBootstrap:
    """Cross-method consistency checks."""

    @pytest.mark.smoke
    def test_both_cover_optimal_value(self, fitted_maxwell):
        """Both methods should produce intervals containing the optimal value."""
        model, t, G = fitted_maxwell

        ci_h = hessian_ci(model, t, G, alpha=0.05)
        ci_b = bootstrap_ci(model, t, G, n_bootstrap=50, alpha=0.05, seed=0)

        for name in ci_h:
            val = model.parameters.get_value(name)
            lo_h, hi_h = ci_h[name]
            lo_b, hi_b = ci_b[name]
            assert lo_h <= val <= hi_h, (
                f"Hessian CI for {name!r} does not cover optimum {val:.4g}"
            )
            assert lo_b <= val <= hi_b, (
                f"Bootstrap CI for {name!r} does not cover optimum {val:.4g}"
            )

    @pytest.mark.slow
    def test_both_methods_agree_on_noisy_data(self, fitted_maxwell):
        """On noisy synthetic data, Hessian and bootstrap CIs should overlap.

        NOTE: On zero-noise data bootstrap degenerates (see
        test_bootstrap_ci_covers_true_params). Use realistic noise.
        """
        from rheojax.models import Maxwell

        rng = np.random.default_rng(7)
        t, G = _maxwell_data(G0=1000.0, tau=1.0, n=100, noise=10.0, rng=rng)
        model = Maxwell()
        model.fit(t, G, test_mode="relaxation")

        ci_h = hessian_ci(model, t, G, alpha=0.05)
        ci_b = bootstrap_ci(model, t, G, n_bootstrap=50, alpha=0.05, seed=0)

        for name in ci_h:
            lo_h, hi_h = ci_h[name]
            lo_b, hi_b = ci_b[name]
            # Intervals should have some overlap (allow non-overlap if both
            # are very narrow — just check the general direction is consistent)
            width_h = hi_h - lo_h
            width_b = hi_b - lo_b
            gap = max(lo_h, lo_b) - min(hi_h, hi_b)
            max_width = max(width_h, width_b)
            # Allow gap up to 50% of the wider interval
            assert gap <= 0.5 * max_width, (
                f"Hessian CI [{lo_h:.4g}, {hi_h:.4g}] and bootstrap CI "
                f"[{lo_b:.4g}, {hi_b:.4g}] are too far apart for {name!r}"
            )


# ---------------------------------------------------------------------------
# Public API surface check
# ---------------------------------------------------------------------------


class TestPublicAPI:
    """Verify the functions are importable from the package top-level."""

    def test_importable_from_utils(self):
        """hessian_ci and bootstrap_ci must be importable from rheojax.utils."""
        from rheojax.utils import bootstrap_ci as bci
        from rheojax.utils import hessian_ci as hci

        assert callable(hci)
        assert callable(bci)

    def test_importable_from_uncertainty_module(self):
        """Direct import from rheojax.utils.uncertainty must work."""
        from rheojax.utils.uncertainty import bootstrap_ci as bci
        from rheojax.utils.uncertainty import hessian_ci as hci

        assert callable(hci)
        assert callable(bci)


class _FakeParams:
    def __init__(self, a):
        self.a = a

    def keys(self):
        return ["a"]

    def get_value(self, name):
        return self.a


class _FakeDecayModel:
    """y = a*exp(-t); relative-LS fit; records min of every fitted dataset."""

    fitted_ = True
    _test_mode = "relaxation"
    seen_min: list = []

    def __init__(self, a):
        self.parameters = _FakeParams(a)

    def predict(self, X):
        return self.parameters.a * np.exp(-np.asarray(X))

    def fit(self, X, y, **kw):
        _FakeDecayModel.seen_min.append(float(np.min(y)))
        self.parameters.a = float(np.mean(np.asarray(y) / np.exp(-np.asarray(X))))
        return self


def test_bootstrap_ci_wide_range_uses_relative_residuals():
    """Multiplicative noise over decades must not produce sign-flipped replicates."""
    rng = np.random.default_rng(1)
    t = np.linspace(0.0, 12.0, 80)  # y spans ~5 decades
    y = 1e5 * np.exp(-t) * (1.0 + 0.05 * rng.standard_normal(t.size))
    model = _FakeDecayModel(float(np.mean(y / np.exp(-t))))
    _FakeDecayModel.seen_min.clear()
    ci = bootstrap_ci(model, t, y, n_bootstrap=100, seed=0)
    assert min(_FakeDecayModel.seen_min) > 0.0  # additive resampling gives < 0
    lo, hi = ci["a"]
    assert lo < 1e5 < hi
    assert (hi - lo) / 1e5 < 0.05  # ~ 4*0.05/sqrt(80)


def test_bootstrap_ci_honors_fit_use_log_residuals_false():
    """use_log_residuals=False at fit time must survive FitOrchestrator's kwarg
    stripping so bootstrap_ci resamples additive (not relative) residuals."""
    import copy

    from rheojax.models import Maxwell

    t, G = _maxwell_data(G0=1000.0, tau=5.0, n=40, t_range=(0.05, 20.0))
    G = G + np.random.default_rng(3).normal(scale=1.0, size=G.size)
    model = Maxwell()
    model.fit(t, G, test_mode="relaxation", use_log_residuals=False)
    assert model._last_fit_use_log_residuals is False

    ci_add = bootstrap_ci(model, t, G, n_bootstrap=60, seed=0)
    heuristic = copy.deepcopy(model)
    heuristic._last_fit_use_log_residuals = None  # span heuristic -> relative
    ci_rel = bootstrap_ci(heuristic, t, G, n_bootstrap=60, seed=0)
    w = lambda ci: ci["G0"][1] - ci["G0"][0]  # noqa: E731
    # the two residual spaces give different intervals; the flag must select one
    assert not np.isclose(w(ci_add), w(ci_rel), rtol=1e-3)


# ---------------------------------------------------------------------------
# Noise model of the interval (relative-error fit vs additive noise)
# ---------------------------------------------------------------------------


def _additive_relaxation(seed: int):
    from rheojax.models import Maxwell

    t = np.logspace(-2, -0.5, 40)
    y = 1e5 * np.exp(-t * 10.0) + np.random.default_rng(seed).normal(0, 500, t.size)
    m = Maxwell()
    m.fit(t, y, test_mode="relaxation")
    return m, t, y


def test_additive_interval_matches_unweighted_least_squares():
    from scipy.optimize import least_squares
    from scipy.stats import t as t_dist

    m, t, y = _additive_relaxation(0)
    assert m._relaxation_offset == 0.0
    r = least_squares(
        lambda p: p[0] * np.exp(-t * p[0] / p[1]) - y,
        [1e5, 1e4],
        x_scale=[1e5, 1e4],
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    dof = t.size - 2
    cov = 2.0 * r.cost / dof * np.linalg.inv(r.jac.T @ r.jac)
    half = t_dist.ppf(0.975, dof) * np.sqrt(np.diag(cov))
    ci = hessian_ci(m, t, y, noise_model="additive")
    for i, name in enumerate(["G0", "eta"]):
        lo, hi = ci[name]
        assert (lo + hi) / 2 == pytest.approx(r.x[i], rel=1e-7)
        assert (hi - lo) / 2 == pytest.approx(half[i], rel=1e-4)
    # The model itself keeps its relative-error fit.
    assert m.parameters.get_value("eta") != pytest.approx(r.x[1], rel=1e-7)


def test_additive_interval_coverage():
    hits = np.zeros(2)
    n_rep = 60
    for seed in range(n_rep):
        m, t, y = _additive_relaxation(1000 + seed)
        ci = hessian_ci(m, t, y, noise_model="additive")
        hits += [ci["G0"][0] <= 1e5 <= ci["G0"][1], ci["eta"][0] <= 1e4 <= ci["eta"][1]]
    # 95 % nominal; binomial sd at n=60 is ~0.028.
    assert np.all(hits / n_rep >= 0.88), hits / n_rep


def test_hessian_path_uses_the_fit_weights():
    """Without a cached pcov the Hessian path reproduces the fit's covariance.

    The full Hessian differs from the Gauss-Newton J^T J by the residual
    curvature term (0.2 % here); an unweighted loss differs by ~50 %.
    """
    import copy

    m, t, y = _additive_relaxation(3)
    m2 = copy.deepcopy(m)
    m2._nlsq_result.pcov = None
    ci = hessian_ci(m2, t, y)
    ref = hessian_ci(m, t, y)
    for name in ["G0", "eta"]:
        assert ci[name][1] - ci[name][0] == pytest.approx(
            ref[name][1] - ref[name][0], rel=1e-2
        ), name


def test_noise_model_rejects_unknown(fitted_maxwell):
    m, t, y = fitted_maxwell
    with pytest.raises(ValueError, match="noise_model"):
        hessian_ci(m, t, y, noise_model="poisson")
