"""Noise-aware denominator floor for relative (normalize=True) residuals.

Dividing residuals by |y| gives points that decay into the additive noise
floor an unbounded weight and biases the fit (e.g. Maxwell relaxation tau).
``create_least_squares_objective`` therefore raises the denominator floor to
30 estimated noise sigmas when additive noise is detected, while noiseless and
multiplicatively noisy data keep the pure relative weighting.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

import rheojax.utils.optimization as opt
from rheojax.utils.optimization import (
    _NOISE_FLOOR_SIGMAS,
    _noise_floor,
    create_least_squares_objective,
)

jax.config.update("jax_enable_x64", True)


def _line(x, p):
    return p[0] * x + p[1]


class TestNoiseFloorEstimator:
    def test_noiseless_smooth_data_keeps_base_floor(self):
        t = np.linspace(0.0, 10.0, 400)
        y = 1000.0 * np.exp(-t)
        # Cubic stencil reproduces smooth, adequately sampled data.
        assert _noise_floor(t, y, 1e-7) < 1e-6 * y.max()

    def test_additive_noise_is_estimated(self):
        t = np.logspace(-2, 1, 40)
        sigma = 2.0
        k = _NOISE_FLOOR_SIGMAS
        floors = [
            _noise_floor(
                t,
                1000.0 * np.exp(-t)
                + sigma * np.random.default_rng(s).standard_normal(40),
                0.0,
            )
            for s in range(10)
        ]
        # floor = k * sigma_hat; MAD of 40 points is good to ~50%.
        assert 0.5 * k * sigma < np.median(floors) < 2.0 * k * sigma

    def test_multiplicative_noise_does_not_inflate_floor(self):
        w = np.logspace(-3, 3, 60)
        y = w**0.5 * (1.0 + 0.02 * np.random.default_rng(0).standard_normal(60))
        # sigma ~ 2% of |y| at the smallest values, so the floor stays far below
        # the median |y| and the informative small-y points keep relative weight.
        assert _noise_floor(w, y, 0.0) < 0.1 * np.median(np.abs(y))

    @pytest.mark.parametrize("n", [20, 30])
    def test_noiseless_log_spaced_curves_keep_base_floor(self, n):
        # Log-spaced sampling must not turn curvature into "noise" (the stencil is
        # built in log10 x): noiseless curves at ~3-5 points/decade keep the base.
        g = np.logspace(-3, 3, n)
        w = g
        curves = {
            "carreau": 100.0 * (1.0 + (g * 10.0) ** 2) ** -0.4,
            "maxwell_Gpp": 1e3 * w / (1.0 + w**2),
            "maxwell_Gp": 1e3 * w**2 / (1.0 + w**2),
            "fml_Gpp": (1e3 * (1j * w) ** 0.5 / (1.0 + (1j * w) ** 0.5)).imag,
        }
        for name, y in curves.items():
            base = 1e-10 * y.max()
            if name == "maxwell_Gp" and n < 30:
                continue  # 3 pts/decade of a slope-2 power law is under-resolved
            assert _noise_floor(g, y, base) == base, name

    def test_multiplicative_noise_rarely_engages_floor(self):
        g = np.logspace(-3, 3, 20)
        yt = 100.0 * (1.0 + (g * 10.0) ** 2) ** -0.4
        base = 1e-10 * yt.max()
        hits = sum(
            _noise_floor(
                g, yt * (1 + 0.03 * np.random.default_rng(s).standard_normal(20)), base
            )
            > base
            for s in range(20)
        )
        assert hits <= 2

    @pytest.mark.parametrize(
        "x,y",
        [
            (np.arange(5.0), np.arange(5.0)),  # too few points
            (np.arange(10.0), np.r_[np.arange(9.0), np.nan]),  # non-finite
            (np.zeros((10, 2)), np.ones(10)),  # non-1D x
        ],
    )
    def test_unavailable_estimate_returns_base(self, x, y):
        assert _noise_floor(x, y, 1e-7) == 1e-7

    def test_unsorted_and_duplicate_x_are_safe(self):
        rng = np.random.default_rng(1)
        x = np.r_[np.logspace(-2, 1, 30), np.logspace(-2, 1, 30)]
        y = 10.0 * np.exp(-x) + 0.1 * rng.standard_normal(60)
        f = _noise_floor(x, y, 1e-9)
        assert np.isfinite(f) and f >= 1e-9


class TestObjectiveFloor:
    def test_weights_match_residual_denominator(self):
        rng = np.random.default_rng(3)
        x = np.logspace(-2, 1, 40)
        y = 1000.0 * np.exp(-x) + 2.0 * rng.standard_normal(40)
        p = np.array([900.0, 0.0])
        fn = create_least_squares_objective(_line, x, y, normalize=True)
        w = fn._normalization_weights
        assert w is not None and w.shape == y.shape
        # Un-normalising reproduces the raw residual (R2/AIC/BIC consistency).
        np.testing.assert_allclose(
            np.asarray(fn(p)) * w, _line(x, p) - y, rtol=1e-12, atol=1e-12
        )
        # The floor is a real floor: 30 sigma_hat (sigma = 2) bounds every weight.
        assert w.min() > 20.0

    def test_noisy_data_crossing_zero_has_finite_value_and_grad(self):
        rng = np.random.default_rng(4)
        x = np.logspace(-2, 1, 40)
        y = 1000.0 * np.exp(-x) + 2.0 * rng.standard_normal(40)
        y[-1] = 0.0  # exact zero in the tail
        fn = create_least_squares_objective(
            lambda xx, p: p[0] * jax.numpy.exp(-xx / p[1]), x, y, normalize=True
        )
        p = jax.numpy.array([1000.0, 1.0])
        assert np.all(np.isfinite(np.asarray(fn(p))))
        jac = jax.jacfwd(lambda q: fn(q))(p)
        assert np.all(np.isfinite(np.asarray(jac)))

    def test_noiseless_weights_are_pure_relative(self):
        x = np.logspace(-3, 3, 60)
        y = 1e5 * x**0.5
        fn = create_least_squares_objective(_line, x, y, normalize=True)
        # Noiseless 6-decade data: floor sits below min|y|, so every point keeps
        # its own relative weight.
        np.testing.assert_allclose(fn._normalization_weights, np.abs(y))

    def test_complex_and_stacked_paths_consistent(self):
        rng = np.random.default_rng(5)
        x = np.logspace(-2, 2, 50)
        gp = 1e4 * x**2 / (1 + x**2) + 5.0 * rng.standard_normal(50)
        gpp = 1e4 * x / (1 + x**2) + 5.0 * rng.standard_normal(50)

        def model(xx, p):
            return jax.numpy.stack(
                [p[0] * xx**2 / (1 + xx**2), p[0] * xx / (1 + xx**2)], -1
            )

        p = np.array([9000.0])
        f_stack = create_least_squares_objective(model, x, np.stack([gp, gpp], -1))
        f_cplx = create_least_squares_objective(model, x, gp + 1j * gpp)
        np.testing.assert_allclose(f_stack(p), f_cplx(p), rtol=1e-12)
        np.testing.assert_allclose(
            f_stack._normalization_weights, f_cplx._normalization_weights
        )
        # Each channel is floored from its own noise estimate.
        n = x.size
        assert f_stack._normalization_weights[:n].min() > 1.0
        assert f_stack._normalization_weights[n:].min() > 1.0

    def test_normalize_false_and_log_unchanged(self):
        x = np.logspace(-2, 1, 20)
        y = 1000.0 * np.exp(-x)
        assert (
            create_least_squares_objective(
                _line, x, y, normalize=False
            )._normalization_weights
            is None
        )
        assert (
            create_least_squares_objective(
                _line, x, y, normalize=True, use_log_residuals=True
            )._normalization_weights
            is None
        )


class TestMaxwellNoiseFloorRecovery:
    """Maxwell relaxation decaying into additive noise (G0=1000, tau=1, 0.2%)."""

    def test_relaxation_tau_recovered_across_seeds(self):
        from rheojax.models import Maxwell

        t = np.logspace(-2, 1, 40)
        taus = []
        for s in range(20):
            y = 1000.0 * np.exp(-t) + 2.0 * np.random.default_rng(s).standard_normal(40)
            m = Maxwell()
            m.fit(t, y, test_mode="relaxation")
            taus.append(m.parameters.get_value("eta") / m.parameters.get_value("G0"))
        taus = np.asarray(taus)
        # Shipped behaviour before the floor: median 0.81, 92% of seeds >5% off,
        # worst 2.8e7.
        assert abs(np.median(taus) - 1.0) < 0.03
        assert np.mean(np.abs(taus - 1.0) > 0.05) <= 0.05
        assert np.all(np.abs(taus - 1.0) < 0.15)


class TestNoiselessWideRangeRecovery:
    """Noiseless multi-decade data keep full relative weighting and recover exactly."""

    def test_maxwell_relaxation_13_decades(self):
        from rheojax.models import Maxwell

        t = np.logspace(-3, 2, 50)
        y = 1e5 * np.exp(-t / 2.0)
        m = Maxwell()
        m.fit(t, y, test_mode="relaxation")
        g0 = m.parameters.get_value("G0")
        tau = m.parameters.get_value("eta") / g0
        assert g0 == pytest.approx(1e5, rel=1e-6)
        assert tau == pytest.approx(2.0, rel=1e-6)

    def test_fractional_maxwell_liquid_oscillation_6_decades(self):
        from rheojax.models import FractionalMaxwellLiquid

        w = np.logspace(-3, 3, 50)
        true = {"Gm": 1e6, "alpha": 0.6, "tau_alpha": 2.0}
        gen = FractionalMaxwellLiquid()
        for k, v in true.items():
            gen.parameters.set_value(k, v)
        y = np.asarray(gen.predict(w, test_mode="oscillation"))
        m = FractionalMaxwellLiquid()
        m.fit(w, y, test_mode="oscillation")
        for k, v in true.items():
            assert m.parameters.get_value(k) == pytest.approx(v, rel=1e-4)

    def test_zener_relaxation_wide_range(self):
        from rheojax.models import Zener

        t = np.logspace(-3, 2, 50)
        true = {"Ge": 1e4, "Gm": 1e5, "eta": 3e4}
        gen = Zener()
        for k, v in true.items():
            gen.parameters.set_value(k, v)
        y = np.asarray(gen.predict(t, test_mode="relaxation"))
        m = Zener()
        m.fit(t, y, test_mode="relaxation")
        for k, v in true.items():
            assert m.parameters.get_value(k) == pytest.approx(v, rel=1e-5)


class TestMultiplicativeNoiseRecovery:
    """3% multiplicative noise on a log-spaced curve must not be degraded by the floor."""

    @staticmethod
    def _rms_log_n(n_pts, floor_enabled, monkeypatch):
        from rheojax.models import Carreau

        if not floor_enabled:
            monkeypatch.setattr(opt, "_noise_floor", lambda x, y, base: base)
        g = np.logspace(-3, 3, n_pts)
        yt = 100.0 * (1.0 + (g * 10.0) ** 2) ** -0.4
        errs = []
        for s in range(12):
            y = yt * (1 + 0.03 * np.random.default_rng(100 + s).standard_normal(n_pts))
            m = Carreau()
            m.fit(g, y, test_mode="flow_curve")
            errs.append(np.log(m.parameters.get_value("n") / 0.2))
        return float(np.sqrt(np.mean(np.square(errs))))

    @pytest.mark.parametrize("n_pts", [20, 25])
    def test_carreau_n_recovery_not_worse_than_base_floor(self, n_pts, monkeypatch):
        with_floor = self._rms_log_n(n_pts, True, monkeypatch)
        without = self._rms_log_n(n_pts, False, monkeypatch)
        assert with_floor <= 1.25 * without


class TestAdditiveNoiseFewPoints:
    def test_maxwell_relaxation_15_points_g0(self):
        from rheojax.models import Maxwell

        t = np.logspace(-2, 1.5, 15)
        errs = []
        for s in range(20):
            y = 1000.0 * np.exp(-t) + 2.0 * np.random.default_rng(
                100 + s
            ).standard_normal(15)
            m = Maxwell()
            m.fit(t, y, test_mode="relaxation")
            errs.append(np.log(m.parameters.get_value("G0") / 1000.0))
        # Without the floor the RMS log-error is 0.11.
        assert np.sqrt(np.mean(np.square(errs))) < 0.02
