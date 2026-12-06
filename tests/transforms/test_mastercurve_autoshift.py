"""Tests for automatic shift factor calculation via power-law intersection method.

This module tests the power-law intersection algorithm for automatic shift factor
calculation in time-temperature superposition, following the pyvisco algorithm.
"""

import warnings

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.transforms.mastercurve import Mastercurve


class TestPowerLawFitting:
    """Test power-law fitting with NLSQ (no scipy)."""

    def test_power_law_fit_basic(self):
        """Test basic power-law fitting: y = a*x^b + e."""
        # Create synthetic power-law data
        x = np.logspace(-2, 2, 50)
        a_true, b_true, e_true = 1.5, -0.7, 0.1
        y_true = a_true * x**b_true + e_true

        # Add small noise
        np.random.seed(42)
        y_data = y_true + 0.01 * np.random.randn(len(x))

        # Fit power-law
        mc = Mastercurve(reference_temp=298.15, method="wlf")
        popt, perr = mc._fit_power_law(x, y_data)

        # Check parameters recovered within tolerance
        assert len(popt) == 3
        assert np.abs(popt[0] - a_true) < 0.1  # a
        assert np.abs(popt[1] - b_true) < 0.1  # b
        assert np.abs(popt[2] - e_true) < 0.1  # e

        # Check uncertainties are positive
        assert len(perr) == 3
        assert all(perr > 0)

    def test_perr_scales_with_residual_magnitude(self):
        """Parameter uncertainties must be scaled by residual variance
        (RSS/dof), not just the Jacobian geometry. An unscaled inv(J^T J)
        estimate is invariant to noise level; the correctly-scaled estimate
        must grow with it, which this test exercises directly."""
        x = np.logspace(-2, 2, 50)
        a_true, b_true, e_true = 1.5, -0.7, 0.1
        y_clean = a_true * x**b_true + e_true

        mc = Mastercurve(reference_temp=298.15, method="wlf")

        np.random.seed(0)
        noise = np.random.randn(len(x))

        _, perr_small = mc._fit_power_law(x, y_clean + 0.001 * noise)
        _, perr_large = mc._fit_power_law(x, y_clean + 0.5 * noise)

        # Much noisier fit must report substantially larger uncertainty on
        # the exponent (b) parameter.
        assert perr_large[1] > 10 * perr_small[1]

    def test_power_law_outlier_detection_logic(self):
        """Test that outlier detection logic works correctly."""
        # Create clean data (no outliers)
        x = np.logspace(-2, 2, 50)
        a_true, b_true = 2.0, -0.5
        y_data = a_true * x**b_true

        mc = Mastercurve(reference_temp=298.15, method="wlf")

        # Fit full data
        popt_full, perr_full = mc._fit_power_law(x, y_data)

        # Detect outliers (should keep all points since data is clean)
        x_clean, y_clean, popt_clean, perr_clean = mc._detect_outliers(
            x, y_data, popt_full, perr_full
        )

        # For clean data, should keep all points or remove if it helps
        # Just verify the method returns valid results
        assert len(x_clean) > 0
        assert len(y_clean) == len(x_clean)
        assert len(popt_clean) == 3
        assert len(perr_clean) == 3


class TestShiftCalculation:
    """Test intersection-based shift factor calculation."""

    def test_overlap_case(self):
        """Test shift calculation for overlapping curves."""
        # Create two overlapping power-law curves
        x1 = np.logspace(-1, 1, 30)
        x2 = np.logspace(0, 2, 30)  # Overlaps in [1, 10]

        a1, b1 = 1.0, -0.6
        a2, b2 = 1.5, -0.6  # Same exponent, different amplitude

        y1 = a1 * x1**b1
        y2 = a2 * x2**b2

        curve_top = np.column_stack([x1, y1])
        curve_bot = np.column_stack([x2, y2])

        mc = Mastercurve(reference_temp=298.15, method="wlf")

        # Power-law parameters for each curve
        popt_top = np.array([a1, b1, 0.0])
        popt_bot = np.array([a2, b2, 0.0])

        # Compute shift
        log_aT = mc._compute_pairwise_shift(curve_top, curve_bot, popt_top, popt_bot)

        # Check shift is finite and reasonable
        assert np.isfinite(log_aT)
        assert -2.0 < log_aT < 2.0

    def test_gap_case(self):
        """Test shift calculation for non-overlapping curves (gap)."""
        # Create two curves with gap between them
        x1 = np.logspace(-2, 0, 30)  # [0.01, 1]
        x2 = np.logspace(1, 3, 30)  # [10, 1000] - gap from 1 to 10

        a1, b1 = 1.0, -0.5
        a2, b2 = 1.0, -0.5  # Same power-law

        y1 = a1 * x1**b1
        y2 = a2 * x2**b2

        curve_top = np.column_stack([x1, y1])
        curve_bot = np.column_stack([x2, y2])

        mc = Mastercurve(reference_temp=298.15, method="wlf")

        popt_top = np.array([a1, b1, 0.0])
        popt_bot = np.array([a2, b2, 0.0])

        # Compute shift
        log_aT = mc._compute_pairwise_shift(curve_top, curve_bot, popt_top, popt_bot)

        # Check shift is finite
        assert np.isfinite(log_aT)
        assert -3.0 < log_aT < 3.0

    def test_zero_exponent_does_not_divide_by_zero(self):
        """b_top == 0.0 must not defeat the near-zero floor (np.sign(0.0) == 0.0)."""
        x1 = np.logspace(-1, 1, 30)
        x2 = np.logspace(0, 2, 30)

        a1, b1 = 1.0, -0.6
        a2, b2 = 1.5, -0.6

        y1 = a1 * x1**b1
        y2 = a2 * x2**b2

        curve_top = np.column_stack([x1, y1])
        curve_bot = np.column_stack([x2, y2])

        mc = Mastercurve(reference_temp=298.15, method="wlf")

        # Degenerate zero exponent for the top curve's fit.
        popt_top = np.array([a1, 0.0, 0.0])
        popt_bot = np.array([a2, b2, 0.0])

        # The floor on b_top_safe must fire (np.sign(0.0) == 0.0 previously
        # defeated it), so 1.0 / b_top_safe must never divide by an exact zero.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            mc._compute_pairwise_shift(curve_top, curve_bot, popt_top, popt_bot)

        assert not any("scalar divide" in str(w.message) for w in caught)


class TestSequentialShifting:
    """Test sequential cumulative shift factor calculation."""

    def test_sequential_cumulative_shifts(self):
        """Test sequential pairwise cumulative shifting."""
        # Create synthetic multi-temperature data with known shifts
        temps = [273.15, 298.15, 323.15]  # 3 temperatures
        ref_idx = 1  # Reference at 298.15 K

        # Create power-law curves with known amplitude shifts
        datasets = []
        for i, T in enumerate(temps):
            # Use amplitude shift instead of x-shift for easier verification
            # Higher temp -> lower amplitude (simulating mastercurve behavior)
            amplitude = 1e5 * (1.5 ** -(i - ref_idx))  # Known amplitude pattern

            x = np.logspace(-1, 1, 30)
            y = amplitude * x ** (-0.6)

            data = RheoData(x=x, y=y, domain="frequency", metadata={"temperature": T})
            datasets.append(data)

        mc = Mastercurve(reference_temp=298.15, method="wlf")

        # Compute auto shifts
        log_aT_array = mc._compute_auto_shift_factors(datasets, ref_idx)

        # Check output shape
        assert len(log_aT_array) == len(temps)

        # Check reference temperature has near-zero shift
        assert np.abs(log_aT_array[ref_idx]) < 1e-10


class TestAutoShiftIntegration:
    """Test integration of auto_shift with Mastercurve API."""

    def test_auto_shift_parameter(self):
        """Test auto_shift parameter initialization."""
        # Default should be False
        mc_default = Mastercurve(reference_temp=298.15)
        assert hasattr(mc_default, "_auto_shift")
        assert mc_default._auto_shift is False

        # Explicit True
        mc_auto = Mastercurve(reference_temp=298.15, auto_shift=True)
        assert mc_auto._auto_shift is True

    def test_backward_compatibility(self):
        """Test auto_shift=False preserves existing behavior."""
        # Create multi-temperature datasets
        temps = [273.15, 298.15, 323.15]
        datasets = []

        for T in temps:
            x = np.logspace(-1, 1, 30)
            y = 1e5 * x ** (-0.5)
            data = RheoData(x=x, y=y, domain="frequency", metadata={"temperature": T})
            datasets.append(data)

        # Test with auto_shift=False (default, WLF)
        mc_wlf = Mastercurve(
            reference_temp=298.15, method="wlf", auto_shift=False, C1=17.44, C2=51.6
        )
        mastercurve_wlf, shifts_wlf = mc_wlf.transform(datasets)

        # Should use WLF calculation
        assert len(shifts_wlf) == len(temps)
        assert all(isinstance(v, float) for v in shifts_wlf.values())

        # Check reference temperature has shift factor = 1.0
        assert np.abs(shifts_wlf[298.15] - 1.0) < 1e-10


_C1, _C2, _TR = 8.86, 101.6, 373.15
_TEMPS = [363.15, 368.15, 373.15, 378.15, 383.15]


def _true_log_aT(T):
    return -_C1 * (T - _TR) / (_C2 + T - _TR)


def _oscillation_sets(fn, w):
    return [
        RheoData(
            x=w,
            y=fn(w * 10 ** _true_log_aT(T)),
            domain="frequency",
            initial_test_mode="oscillation",
            metadata={"temperature": T},
        )
        for T in _TEMPS
    ]


class TestAutoShiftSmallMagnitudeAndCurved:
    """Auto-shift must not return absurd factors for small-magnitude data."""

    @pytest.mark.parametrize(
        "name,fn,w",
        [
            ("pure_power_law", lambda w: 1e3 * w**0.5, np.logspace(-1, 2, 30)),
            (
                "terminal_slope",
                lambda w: 1e5 * w**2 / (1 + w**2),
                np.logspace(-4, -2, 20),
            ),
            (
                "maxwell_full",
                lambda w: 1e5 * w**2 / (1 + w**2),
                np.logspace(-2, 2, 40),
            ),
        ],
    )
    def test_recovers_known_wlf_shifts(self, name, fn, w):
        mc = Mastercurve(reference_temp=_TR, auto_shift=True)
        mc.transform(_oscillation_sets(fn, w))
        temps, log_aT = mc.get_auto_shift_factors()
        true = np.array([_true_log_aT(T) for T in temps])
        np.testing.assert_allclose(log_aT, true, atol=0.02, err_msg=name)

    def test_get_shift_factor_returns_applied_auto_shift(self):
        w = np.logspace(-1, 2, 30)
        mc = Mastercurve(reference_temp=_TR, auto_shift=True)
        _, shifts = mc.transform(_oscillation_sets(lambda w: 1e3 * w**0.5, w))
        for T, aT in shifts.items():
            assert mc.get_shift_factor(T) == pytest.approx(aT)

    def test_get_shift_factor_before_auto_shift_raises(self):
        mc = Mastercurve(reference_temp=_TR, auto_shift=True)
        with pytest.raises(ValueError):
            mc.get_shift_factor(343.15)


class TestShiftDirectionFromTestMode:
    """Oscillation data is frequency-like even if domain defaults to 'time'."""

    @pytest.mark.parametrize("domain", ["time", "frequency"])
    def test_oscillation_collapses_regardless_of_domain(self, domain):
        w = np.logspace(-1, 2, 30)

        def fn(wv):
            return 1e3 * wv**0.5

        sets = [
            RheoData(
                x=w,
                y=fn(w * 10 ** _true_log_aT(T)),
                domain=domain,
                initial_test_mode="oscillation",
                metadata={"temperature": T},
            )
            for T in _TEMPS
        ]
        mc = Mastercurve(reference_temp=_TR, method="wlf", C1=_C1, C2=_C2)
        shifted = mc.create_mastercurve(sets, merge=False)
        for s in shifted:
            # collapsed curves must coincide with the reference law at s.x
            np.testing.assert_allclose(1e3 * np.asarray(s.x) ** 0.5, s.y, rtol=1e-6)


class TestAutoShiftTimeDomainConvention:
    """auto_shift reports the same physical a_T as WLF on a time axis."""

    @staticmethod
    def _aT(T):
        return 10 ** (-8.86 * (T - 298.15) / (101.6 + T - 298.15))

    def _datasets(self):
        t = np.logspace(-1, 1, 20)
        return [
            RheoData(
                x=t,
                y=1e3 * (t / self._aT(T)) ** -0.5,
                domain="time",
                metadata={"temperature": T, "test_mode": "relaxation"},
            )
            for T in (290.0, 298.15, 306.0)
        ]

    @staticmethod
    def _spread(mc):
        x, y = np.log10(np.asarray(mc.x)), np.log10(np.asarray(mc.y))
        return float(np.std(y - np.polyval(np.polyfit(x, y, 1), x)))

    def test_matches_wlf_and_round_trips_through_manual(self):
        ds = self._datasets()
        auto = Mastercurve(auto_shift=True)
        mc_auto, sf = auto.transform(ds)
        for T, a in sf.items():
            assert np.log10(a) == pytest.approx(np.log10(self._aT(T)), abs=0.02)
            assert auto.get_shift_factor(T) == pytest.approx(a)
        temps, log_aT = auto.get_auto_shift_factors()
        np.testing.assert_allclose(10.0**log_aT, [sf[T] for T in temps], rtol=1e-12)
        assert self._spread(mc_auto) < 1e-6

        manual = Mastercurve(method="manual")
        manual.set_manual_shifts(dict(sf))
        mc_manual, _ = manual.transform(ds)
        np.testing.assert_allclose(
            np.asarray(mc_manual.x), np.asarray(mc_auto.x), rtol=1e-12
        )
        assert self._spread(mc_manual) < 1e-6
