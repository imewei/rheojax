"""Tests for model selection and comparison utilities."""

import numpy as np
import pytest

from rheojax.core.fit_result import ModelComparison
from rheojax.utils.model_selection import build_fit_result, compare_models


@pytest.mark.smoke
class TestCompareModels:
    """Tests for compare_models function."""

    def test_works_off_main_thread(self):
        """SIGALRM cannot be armed off the main thread; models must still fit."""
        import threading

        t = np.logspace(-2, 2, 30)
        G_t = 1000.0 * np.exp(-t / 1.0)
        out: dict = {}

        def run():
            out["n"] = len(
                compare_models(
                    t, G_t, models=["maxwell"], test_mode="relaxation"
                ).results
            )

        th = threading.Thread(target=run)
        th.start()
        th.join()
        assert out.get("n") == 1

    def test_basic_comparison(self):
        """Compare 2 classical models on relaxation data."""
        t = np.logspace(-2, 2, 100)
        G_t = 1000.0 * np.exp(-t / 1.0)

        comparison = compare_models(
            t,
            G_t,
            models=["maxwell", "zener"],
            test_mode="relaxation",
            criterion="aic",
        )

        assert isinstance(comparison, ModelComparison)
        assert len(comparison.results) >= 1
        assert comparison.best_model != ""

    def test_akaike_weights(self):
        """Akaike weights should sum to 1."""
        t = np.logspace(-2, 2, 100)
        G_t = 1000.0 * np.exp(-t / 1.0)

        comparison = compare_models(
            t,
            G_t,
            models=["maxwell", "zener"],
            test_mode="relaxation",
        )

        if comparison.weights:
            total = sum(comparison.weights.values())
            assert abs(total - 1.0) < 1e-10

    def test_invalid_criterion(self):
        """Invalid criterion should raise ValueError."""
        with pytest.raises(ValueError, match="criterion"):
            compare_models(
                np.array([1.0]),
                np.array([1.0]),
                models=["maxwell"],
                criterion="invalid",
            )

    def test_nonexistent_model_skipped(self):
        """Nonexistent models should be skipped, not crash."""
        t = np.logspace(-2, 2, 50)
        G_t = 1000.0 * np.exp(-t)

        comparison = compare_models(
            t,
            G_t,
            models=["maxwell", "definitely_not_a_real_model"],
            test_mode="relaxation",
        )
        # Should have at least maxwell
        assert len(comparison.results) >= 1


@pytest.mark.smoke
class TestBuildFitResult:
    """Tests for build_fit_result helper."""

    def test_basic(self):
        """build_fit_result should produce a valid FitResult."""
        from rheojax.models.classical import Maxwell

        model = Maxwell()
        t = np.logspace(-2, 2, 50)
        G_t = 1000.0 * np.exp(-t)
        model.fit(t, G_t, test_mode="relaxation")

        result = build_fit_result(model, t, G_t, test_mode="relaxation")
        assert result.model_name == "maxwell"
        assert result.n_params == 2
        assert result.r_squared is not None
        assert result.fitted_curve is not None

    def test_unfitted_model(self):
        """build_fit_result on unfitted model should still work."""
        from rheojax.models.classical import Maxwell

        model = Maxwell()
        result = build_fit_result(model, np.array([1.0]), np.array([1.0]))
        assert result.model_name == "maxwell"
        assert result.fitted_curve is None


class TestComplexDataConvention:
    """AIC/BIC must use one convention (n = 2N real residuals) on every model path."""

    def test_complex_aic_bic_match_independent_computation(self):
        from rheojax.core.registry import ModelRegistry

        w = np.logspace(-2, 2, 30)
        rng = np.random.default_rng(0)
        G = np.asarray(
            ModelRegistry.create("maxwell").predict(w, test_mode="oscillation")
        )
        y = G * (
            1 + 0.02 * rng.standard_normal(30)
        ) + 0.02j * G.imag * rng.standard_normal(30)

        cmp = compare_models(
            w,
            y,
            models=["maxwell", "fractional_maxwell_model", "generalized_maxwell"],
            test_mode="oscillation",
        )
        assert len(cmp.results) == 3
        for fr in cmp.results:
            pred = np.asarray(fr._fitted_model.predict(w))
            r = np.concatenate([(y - pred).real, (y - pred).imag])
            n, k, rss = r.size, fr.n_params, float(np.sum(r**2))
            assert fr.n_data == 2 * len(y) == n
            assert fr.aic == pytest.approx(2 * k + n * np.log(rss / n), rel=1e-9)
            assert fr.bic == pytest.approx(
                k * np.log(n) + n * np.log(rss / n), rel=1e-9
            )
            assert len(fr.residuals) == n  # no penalty entry in RSS

    def test_build_fit_result_does_not_mutate_model_result(self):
        from rheojax.core.registry import ModelRegistry

        w = np.logspace(-2, 2, 20)
        y = np.asarray(
            ModelRegistry.create("maxwell").predict(w, test_mode="oscillation")
        )
        m = ModelRegistry.create("generalized_maxwell")
        m.fit(w, y, test_mode="oscillation")
        before = (m._nlsq_result.n_data, len(m._nlsq_result.residuals))
        build_fit_result(m, w, y, test_mode="oscillation")
        assert (m._nlsq_result.n_data, len(m._nlsq_result.residuals)) == before
