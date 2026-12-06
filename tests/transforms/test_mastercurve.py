"""Tests for Mastercurve transform (Time-Temperature Superposition)."""

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.core.jax_config import safe_import_jax
from rheojax.transforms.mastercurve import Mastercurve

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()


class TestMastercurve:
    """Test suite for Mastercurve transform."""

    @pytest.mark.smoke
    def test_basic_initialization(self):
        """Test basic mastercurve initialization."""
        mc = Mastercurve()
        assert mc.T_ref == 298.15
        assert mc.method == "wlf"
        # No universal WLF constants are assumed (see test_wlf_not_hardcoded.py)
        assert mc.C1 is None
        assert mc.C2 is None

    @pytest.mark.smoke
    def test_custom_initialization(self):
        """Test mastercurve with custom parameters."""
        mc = Mastercurve(reference_temp=273.15, method="arrhenius", E_a=50000)
        assert mc.T_ref == 273.15
        assert mc.method == "arrhenius"
        assert mc.E_a == 50000

    @pytest.mark.smoke
    def test_wlf_shift_factor(self):
        """Test WLF shift factor calculation."""
        mc = Mastercurve(reference_temp=298.15, C1=17.44, C2=51.6)

        # At reference temperature, shift should be 1.0
        a_T = mc.get_shift_factor(298.15)
        assert np.abs(a_T - 1.0) < 1e-6

        # At higher temperature, shift should be < 1 (faster relaxation)
        a_T_high = mc.get_shift_factor(323.15)
        assert a_T_high < 1.0

        # At lower temperature, shift should be > 1 (slower relaxation)
        a_T_low = mc.get_shift_factor(273.15)
        assert a_T_low > 1.0

    def test_wlf_shift_factor_raises_at_singularity(self):
        """get_shift_factor must not silently return 1.0 at the WLF pole T = T_ref - C2."""
        mc = Mastercurve(reference_temp=300, C1=17.44, C2=50, method="wlf")

        with pytest.raises(ValueError, match="undefined"):
            mc.get_shift_factor(250)

    @pytest.mark.smoke
    def test_arrhenius_shift_factor(self):
        """Test Arrhenius shift factor calculation."""
        mc = Mastercurve(reference_temp=298.15, method="arrhenius", E_a=50000)  # J/mol

        # At reference temperature
        a_T = mc.get_shift_factor(298.15)
        assert np.abs(a_T - 1.0) < 1e-6

        # At higher temperature (faster)
        a_T_high = mc.get_shift_factor(323.15)
        assert a_T_high < 1.0

        # At lower temperature (slower)
        a_T_low = mc.get_shift_factor(273.15)
        assert a_T_low > 1.0

    @pytest.mark.smoke
    def test_single_dataset_shift(self):
        """Test shifting a single dataset."""
        # Create frequency sweep at elevated temperature
        freq = jnp.logspace(-2, 2, 50)
        G_prime = 1000 * freq  # Simplified modulus

        data = RheoData(
            x=freq, y=G_prime, domain="frequency", metadata={"temperature": 323.15}
        )

        # Shift to reference temperature
        mc = Mastercurve(reference_temp=298.15, C1=17.44, C2=51.6)
        shifted = mc.transform(data)

        # Frequency should be shifted
        assert not np.array_equal(shifted.x, data.x)

        # Shift factor should be in metadata
        assert "horizontal_shift" in shifted.metadata

    def test_multi_temperature_mastercurve(self):
        """Test creating mastercurve from multiple temperatures."""
        # Create synthetic multi-temperature data
        temps = [273.15, 298.15, 323.15]
        freq = jnp.logspace(-2, 2, 30)

        datasets = []
        for T in temps:
            # Simplified temperature-dependent modulus
            G_prime = 1000 * freq * (T / 298.15)

            data = RheoData(
                x=freq, y=G_prime, domain="frequency", metadata={"temperature": T}
            )
            datasets.append(data)

        # Create mastercurve
        mc = Mastercurve(reference_temp=298.15, C1=17.44, C2=51.6)
        mastercurve = mc.create_mastercurve(datasets, merge=True)

        # Should have more points than individual datasets
        assert len(mastercurve.x) == len(datasets) * len(freq)

        # Should be sorted
        assert np.all(np.diff(mastercurve.x) >= 0)

        # Metadata should track temperatures
        assert "temperatures" in mastercurve.metadata
        assert len(mastercurve.metadata["temperatures"]) == len(temps)

    def test_mastercurve_no_merge(self):
        """Test creating mastercurve without merging."""
        temps = [273.15, 298.15, 323.15]
        freq = jnp.logspace(-2, 2, 30)

        datasets = []
        for T in temps:
            G_prime = 1000 * freq
            data = RheoData(
                x=freq, y=G_prime, domain="frequency", metadata={"temperature": T}
            )
            datasets.append(data)

        # Create without merging
        mc = Mastercurve(reference_temp=298.15, C1=17.44, C2=51.6)
        shifted_datasets = mc.create_mastercurve(datasets, merge=False)

        # Should return list
        assert isinstance(shifted_datasets, list)
        assert len(shifted_datasets) == len(temps)

        # Each should be RheoData
        for data in shifted_datasets:
            assert isinstance(data, RheoData)

    def test_vertical_shifting(self):
        """Test vertical shifting for modulus."""
        freq = jnp.logspace(-2, 2, 30)
        G_prime = 1000 * freq

        data = RheoData(
            x=freq, y=G_prime, domain="frequency", metadata={"temperature": 323.15}
        )

        # With vertical shift
        mc_vert = Mastercurve(
            reference_temp=298.15, vertical_shift=True, C1=17.44, C2=51.6
        )
        shifted_vert = mc_vert.transform(data)

        # Without vertical shift
        mc_horiz = Mastercurve(
            reference_temp=298.15, vertical_shift=False, C1=17.44, C2=51.6
        )
        shifted_horiz = mc_horiz.transform(data)

        # y-values should differ
        assert not np.array_equal(shifted_vert.y, shifted_horiz.y)

        # Vertical shift should be in metadata
        assert shifted_vert.metadata["vertical_shift"] != 1.0

    def test_manual_shift_factors(self):
        """Test setting manual shift factors."""
        mc = Mastercurve(C1=17.44, C2=51.6)

        # Set manual shifts
        shifts = {273.15: 2.0, 298.15: 1.0, 323.15: 0.5}
        mc.set_manual_shifts(shifts)

        # Should use manual shifts
        assert mc.method == "manual"
        assert mc.get_shift_factor(273.15) == 2.0
        assert mc.get_shift_factor(298.15) == 1.0
        assert mc.get_shift_factor(323.15) == 0.5

    def test_manual_shift_factor_missing_temperature_raises(self):
        """get_shift_factor must not silently fall back to 1.0 for an unknown T."""
        mc = Mastercurve(C1=17.44, C2=51.6)
        mc.set_manual_shifts({273.15: 2.0, 298.15: 1.0, 323.15: 0.5})

        with pytest.raises(ValueError, match="No manual shift factor"):
            mc.get_shift_factor(310.0)

    def test_optimize_shifts_true_raises_not_implemented(self):
        """optimize_shifts=True is documented but unimplemented; must raise."""
        with pytest.raises(NotImplementedError):
            Mastercurve(optimize_shifts=True)

    def test_auto_shift_single_dataset_raises_not_implemented(self):
        """transform() on a single dataset with auto_shift=True must raise,
        not silently fall through to a default-parameter WLF shift.

        auto_shift computes a_T via curve-intersection fitting across
        multiple temperatures; get_shift_factor() has no auto_shift branch,
        so without an explicit guard a single-dataset call silently used
        method='wlf' with whatever C1/C2 happened to be set (defaults if
        unspecified) instead of honoring auto_shift or raising.
        """
        time = jnp.logspace(-2, 2, 20)
        relaxation_modulus = 1e5 * time ** (-0.3)
        data = RheoData(
            x=time,
            y=relaxation_modulus,
            domain="time",
            metadata={"temperature": 320.0},
        )

        mc = Mastercurve(reference_temp=298.15, auto_shift=True)
        with pytest.raises(NotImplementedError, match="auto_shift"):
            mc.transform(data)

    def test_transform_single_time_domain_matches_create_mastercurve(self):
        """transform() on a single time-domain dataset must match the
        (correct) domain-aware shift applied by create_mastercurve()."""
        time = jnp.logspace(-2, 2, 20)
        relaxation_modulus = 1e5 * time ** (-0.3)

        data = RheoData(
            x=time,
            y=relaxation_modulus,
            domain="time",
            metadata={"temperature": 273.15},
        )

        mc = Mastercurve(reference_temp=298.15, method="arrhenius", E_a=50000.0)
        a_T = mc.get_shift_factor(273.15)
        assert a_T > 1.0  # sanity: below T_ref should slow down (aT > 1)

        # Single-dataset path (the class docstring's `mc.transform(data)` usage).
        shifted_single = mc.transform(data)
        ratio_single = float(shifted_single.x[0] / data.x[0])

        # Multi-dataset path (merge=False) for the identical dataset.
        [shifted_multi] = mc.create_mastercurve([data], merge=False)
        ratio_multi = float(shifted_multi.x[0] / data.x[0])

        # Both entry points must apply the reciprocal (divide-by-aT) convention
        # for time-domain data, not the multiply-by-aT frequency convention.
        assert ratio_single == pytest.approx(1.0 / a_T, rel=1e-8)
        assert ratio_single == pytest.approx(ratio_multi, rel=1e-8)

    def test_auto_shift_time_domain_reports_physical_aT(self):
        """auto_shift on time-domain data reports the physical a_T (reduced
        time = t / a_T), the same meaning as the WLF/Arrhenius/manual methods."""
        x_ref = np.logspace(-1, 1, 30)
        true_shift = 3.0
        x_i = x_ref / true_shift  # so that x_ref = x_i * true_shift = x_i / a_T

        y = 1e4 * x_ref ** (-0.5)

        data_ref = RheoData(
            x=x_ref, y=y, domain="time", metadata={"temperature": 298.15}
        )
        data_i = RheoData(x=x_i, y=y, domain="time", metadata={"temperature": 273.15})

        mc = Mastercurve(reference_temp=298.15, auto_shift=True)
        shifted = mc.create_mastercurve([data_i, data_ref], merge=False)

        shifted_i = next(d for d in shifted if d.metadata["temperature"] == 273.15)
        aT_i = shifted_i.metadata["horizontal_shift"]
        ratio = float(np.asarray(shifted_i.x)[0] / np.asarray(data_i.x)[0])

        assert aT_i == pytest.approx(1.0 / true_shift, rel=1e-6)
        assert ratio == pytest.approx(1.0 / aT_i, rel=1e-6)
        assert mc.get_shift_factor(273.15) == pytest.approx(aT_i)
        _, log_aT = mc.get_auto_shift_factors()
        assert 10.0 ** log_aT[0] == pytest.approx(aT_i)

    def test_missing_temperature_error(self):
        """Test error when temperature is missing."""
        freq = jnp.logspace(-2, 2, 30)
        G_prime = 1000 * freq

        # No temperature in metadata
        data = RheoData(x=freq, y=G_prime, domain="frequency")

        mc = Mastercurve(C1=17.44, C2=51.6)
        with pytest.raises(ValueError, match="Temperature"):
            mc.transform(data)

    def test_overlap_error_calculation(self):
        """Test overlap error computation."""
        # Create overlapping datasets with wider frequency range
        temps = [273.15, 298.15, 323.15]
        datasets = []

        for T in temps:
            # Use wider frequency range to ensure overlap after shifting
            freq = jnp.logspace(-3, 3, 50)  # Wider range for better overlap
            # Use WLF to pre-shift (simulate real data)
            mc_temp = Mastercurve(reference_temp=298.15, C1=17.44, C2=51.6)
            a_T = mc_temp.get_shift_factor(T)

            freq_shifted = freq * a_T
            G_prime = 1000 * freq_shifted**0.5  # Power law

            data = RheoData(
                x=freq, y=G_prime, domain="frequency", metadata={"temperature": T}
            )
            datasets.append(data)

        # Compute overlap error
        mc = Mastercurve(reference_temp=298.15, C1=17.44, C2=51.6)
        error = mc.compute_overlap_error(datasets)

        # Should return finite value (if there's overlap) or inf (if no overlap)
        # Both are valid outcomes depending on the shift factors
        assert isinstance(error, (float, np.floating))
        if np.isfinite(error):
            assert error >= 0

    @staticmethod
    def _power_law_curves(temps, C1=15.0, C2=60.0, T_ref=298.15):
        datasets = []
        for T in temps:
            freq = jnp.logspace(-1, 1, 20)  # two decades per temperature
            a_T = Mastercurve(reference_temp=T_ref, C1=C1, C2=C2).get_shift_factor(T)
            datasets.append(
                RheoData(
                    x=freq,
                    y=1000 * (freq * a_T) ** 0.5,
                    domain="frequency",
                    metadata={"temperature": T},
                )
            )
        return datasets

    def test_wlf_optimization(self):
        """3 K spacing: adjacent curves overlap at the true constants (15, 60)."""
        T_ref = 298.15
        temps = [292.15, 295.15, 298.15, 301.15, 304.15]
        datasets = self._power_law_curves(temps)

        mc = Mastercurve(reference_temp=T_ref)
        C1_opt, C2_opt = mc.optimize_wlf_parameters(
            datasets, initial_C1=17.0, initial_C2=50.0
        )

        # Shifts are what the overlap observes: recover them to 0.01 decade.
        for T in temps:
            dT = T - T_ref
            assert -C1_opt * dT / (C2_opt + dT) == pytest.approx(
                -15.0 * dT / (60.0 + dT), abs=0.01
            )
        # Over +/-6 K the WLF curvature is weak, so (C1, C2) are correlated;
        # 10% is the stated tolerance on the constants themselves.
        assert C1_opt == pytest.approx(15.0, rel=0.10)
        assert C2_opt == pytest.approx(60.0, rel=0.10)

    def test_wlf_optimization_without_overlap_raises(self):
        """Original 25 K fixture: at (15, 60) adjacent shifts (>4 decades) exceed
        the two-decade window, so the curves cannot overlap at the true
        constants. A fit must be refused, not reported at wrong shifts."""
        T_ref = 298.15
        datasets = self._power_law_curves([273.15, 298.15, 323.15, 348.15])
        mc = Mastercurve(reference_temp=T_ref)
        with pytest.raises(ValueError, match="poor fit"):
            mc.optimize_wlf_parameters(datasets, initial_C1=17.0, initial_C2=50.0)
        assert mc.C1 is None and mc.C2 is None

    def test_metadata_preservation(self):
        """Test metadata preservation in transforms."""
        freq = jnp.logspace(-2, 2, 30)
        G_prime = 1000 * freq

        data = RheoData(
            x=freq,
            y=G_prime,
            domain="frequency",
            metadata={"temperature": 323.15, "sample": "polymer_A", "strain": 0.01},
        )

        mc = Mastercurve(reference_temp=298.15, C1=17.44, C2=51.6)
        shifted = mc.transform(data)

        # Original metadata preserved
        assert shifted.metadata["sample"] == "polymer_A"
        assert shifted.metadata["strain"] == 0.01

        # Transform metadata added
        assert "transform" in shifted.metadata
        assert shifted.metadata["transform"] == "mastercurve"

    def test_transform_with_list_returns_shifts(self):
        """Test that transform() with a list returns mastercurve and shift factors."""
        # Create multi-temperature datasets
        temps = [273.15, 298.15, 323.15]
        freq = jnp.logspace(-2, 2, 30)

        datasets = []
        for T in temps:
            G_prime = 1000 * freq
            data = RheoData(
                x=freq, y=G_prime, domain="frequency", metadata={"temperature": T}
            )
            datasets.append(data)

        # Call transform with list (should return tuple)
        mc = Mastercurve(reference_temp=298.15, C1=17.44, C2=51.6)
        result = mc.transform(datasets)

        # Should return tuple of (mastercurve, shift_factors)
        assert isinstance(result, tuple)
        assert len(result) == 2

        mastercurve, shift_factors = result

        # Verify mastercurve
        assert isinstance(mastercurve, RheoData)
        assert len(mastercurve.x) == len(datasets) * len(freq)

        # Verify shift factors
        assert isinstance(shift_factors, dict)
        assert len(shift_factors) == len(temps)
        for T in temps:
            assert T in shift_factors
            assert isinstance(shift_factors[T], float)

        # Reference temperature should have shift factor ~1.0
        assert np.abs(shift_factors[298.15] - 1.0) < 1e-6

    def test_create_mastercurve_with_return_shifts(self):
        """Test create_mastercurve with return_shifts=True."""
        temps = [273.15, 298.15, 323.15]
        freq = jnp.logspace(-2, 2, 30)

        datasets = []
        for T in temps:
            G_prime = 1000 * freq
            data = RheoData(
                x=freq, y=G_prime, domain="frequency", metadata={"temperature": T}
            )
            datasets.append(data)

        mc = Mastercurve(reference_temp=298.15, C1=17.44, C2=51.6)

        # Test with return_shifts=True
        mastercurve, shift_factors = mc.create_mastercurve(datasets, return_shifts=True)

        assert isinstance(mastercurve, RheoData)
        assert isinstance(shift_factors, dict)
        assert len(shift_factors) == len(temps)

        # Shift factors should also be in metadata
        assert "shift_factors" in mastercurve.metadata
        assert mastercurve.metadata["shift_factors"] == shift_factors

    def test_get_wlf_parameters(self):
        """Test getting WLF parameters."""
        mc = Mastercurve(reference_temp=298.15, method="wlf", C1=15.0, C2=60.0)

        params = mc.get_wlf_parameters()

        assert isinstance(params, dict)
        assert params["C1"] == 15.0
        assert params["C2"] == 60.0
        assert params["T_ref"] == 298.15

    def test_get_wlf_parameters_wrong_method(self):
        """Test error when getting WLF parameters for non-WLF method."""
        mc = Mastercurve(reference_temp=298.15, method="arrhenius", E_a=50000)

        with pytest.raises(ValueError, match="WLF parameters not available"):
            mc.get_wlf_parameters()

    def test_get_arrhenius_parameters(self):
        """Test getting Arrhenius parameters."""
        mc = Mastercurve(reference_temp=298.15, method="arrhenius", E_a=50000)

        params = mc.get_arrhenius_parameters()

        assert isinstance(params, dict)
        assert params["E_a"] == 50000
        assert params["T_ref"] == 298.15

    def test_get_arrhenius_parameters_wrong_method(self):
        """Test error when getting Arrhenius parameters for non-Arrhenius method."""
        mc = Mastercurve(reference_temp=298.15, method="wlf", C1=17.44, C2=51.6)

        with pytest.raises(ValueError, match="Arrhenius parameters not available"):
            mc.get_arrhenius_parameters()

    def test_get_shift_factors_array_with_temps(self):
        """Test getting shift factors as arrays with provided temperatures."""
        mc = Mastercurve(reference_temp=298.15, method="wlf", C1=17.44, C2=51.6)

        # Provide temperatures
        temps_input = [273.15, 298.15, 323.15]
        temps_array, shifts_array = mc.get_shift_factors_array(temps_input)

        # Should return numpy arrays
        assert isinstance(temps_array, np.ndarray)
        assert isinstance(shifts_array, np.ndarray)

        # Should have same length
        assert len(temps_array) == len(shifts_array)
        assert len(temps_array) == 3

        # Should be sorted
        assert np.all(np.diff(temps_array) >= 0)

        # Reference temperature should have shift factor ~1.0
        ref_idx = np.where(np.abs(temps_array - 298.15) < 0.01)[0][0]
        assert np.abs(shifts_array[ref_idx] - 1.0) < 1e-6

    def test_get_shift_factors_array_after_mastercurve(self):
        """Test getting shift factors as arrays after creating mastercurve."""
        # Create datasets
        temps = [273.15, 298.15, 323.15]
        freq = jnp.logspace(-2, 2, 30)

        datasets = []
        for T in temps:
            G_prime = 1000 * freq
            data = RheoData(
                x=freq, y=G_prime, domain="frequency", metadata={"temperature": T}
            )
            datasets.append(data)

        # Create mastercurve
        mc = Mastercurve(reference_temp=298.15, C1=17.44, C2=51.6)
        mastercurve, shift_factors = mc.transform(datasets)

        # Get shift factors as arrays (without providing temperatures)
        temps_array, shifts_array = mc.get_shift_factors_array()

        # Should match the shift_factors dict
        assert len(temps_array) == len(temps)
        for T, shift in zip(temps_array, shifts_array):
            assert np.abs(shift_factors[T] - shift) < 1e-10

    def test_get_shift_factors_array_no_temps_error(self):
        """Test error when getting shift factors without temps and no mastercurve."""
        mc = Mastercurve(reference_temp=298.15, method="wlf", C1=17.44, C2=51.6)

        # Should raise error if no temperatures provided and no mastercurve created
        with pytest.raises(ValueError, match="No shift factors available"):
            mc.get_shift_factors_array()

    def test_get_shift_factors_array_sorting(self):
        """Test that shift factors are sorted by temperature."""
        mc = Mastercurve(reference_temp=298.15, method="wlf", C1=17.44, C2=51.6)

        # Provide unsorted temperatures
        temps_input = [323.15, 273.15, 298.15, 348.15]
        temps_array, shifts_array = mc.get_shift_factors_array(temps_input)

        # Should be sorted
        assert np.all(np.diff(temps_array) > 0)
        assert len(temps_array) == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
