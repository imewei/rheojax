"""x-axis unit handling shared by the transforms."""

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.transforms import Mastercurve, SpectrumInversion
from rheojax.transforms._units import angular_frequency_rad_s, time_to_seconds
from rheojax.transforms.prony_conversion import PronyConversion

TAU = 10.0  # s, single Maxwell mode


def _crossover(omega, G_star):
    d = np.asarray(G_star.real) - np.asarray(G_star.imag)
    i = int(np.argmin(np.abs(d)))
    return float(np.asarray(omega)[i])


class TestHelpers:
    @pytest.mark.parametrize(
        "units,factor",
        [
            (None, 1.0),
            ("", 1.0),
            ("s", 1.0),
            ("sec", 1.0),
            (" Seconds ", 1.0),
            ("ms", 1e-3),
            ("min", 60.0),
            ("h", 3600.0),
            ("hr", 3600.0),
            ("Hours", 3600.0),
        ],
    )
    def test_time_factors(self, units, factor):
        np.testing.assert_allclose(
            time_to_seconds([1.0, 2.0], units), [factor, 2 * factor]
        )

    @pytest.mark.parametrize("units", ["Hz", "rad/s", "Pa", "1/s", "kHz", "furlong"])
    def test_time_rejects_other_dimensions(self, units):
        with pytest.raises(ValueError, match="time axis"):
            time_to_seconds([1.0], units, "X")

    @pytest.mark.parametrize(
        "units,factor",
        [(None, 1.0), ("rad/s", 1.0), ("Hz", 2 * np.pi), ("hertz", 2 * np.pi)],
    )
    def test_frequency_factors(self, units, factor):
        np.testing.assert_allclose(angular_frequency_rad_s([1.0], units), [factor])

    @pytest.mark.parametrize("units", ["s", "h", "Pa", "kHz"])
    def test_frequency_rejects_other_dimensions(self, units):
        with pytest.raises(ValueError, match="rad/s on the x axis"):
            angular_frequency_rad_s([1.0], units, "X")


class TestPronyAxisUnits:
    @pytest.mark.parametrize(
        "units,scale", [("s", 1.0), ("min", 1 / 60), ("h", 1 / 3600), ("hr", 1 / 3600)]
    )
    def test_time_to_freq_crossover_independent_of_time_unit(self, units, scale):
        t = np.logspace(-2, 2, 80)  # seconds
        G = 1e3 * np.exp(-t / TAU)
        out, _ = PronyConversion(direction="time_to_freq", n_modes=6).transform(
            RheoData(x=t * scale, y=G, x_units=units, y_units="Pa", domain="time")
        )
        assert out.x_units == "rad/s"
        assert _crossover(out.x, np.asarray(out.y)) == pytest.approx(1 / TAU, rel=0.1)

    @pytest.mark.parametrize("units", ["rad/s", "Hz", "Pa", "furlong"])
    def test_time_to_freq_rejects_non_time_axis(self, units):
        t = np.logspace(-2, 2, 40)
        with pytest.raises(ValueError, match="time axis"):
            PronyConversion(direction="time_to_freq").transform(
                RheoData(x=t, y=np.exp(-t), x_units=units, domain="time")
            )

    @pytest.mark.parametrize("units", ["s", "min", "h"])
    def test_freq_to_time_rejects_time_axis(self, units):
        w = np.logspace(-2, 2, 40)
        z = 1j * w * TAU
        with pytest.raises(ValueError, match="rad/s on the x axis"):
            PronyConversion(direction="freq_to_time").transform(
                RheoData(x=w, y=1e3 * z / (1 + z), x_units=units, domain="frequency")
            )

    def test_freq_to_time_hz_equals_rad_s(self):
        w = np.logspace(-2, 2, 40)
        z = 1j * w * TAU
        G = 1e3 * z / (1 + z)
        conv = PronyConversion(direction="freq_to_time", n_modes=6)
        a, _ = conv.transform(RheoData(x=w, y=G, x_units="rad/s", domain="frequency"))
        b, _ = conv.transform(
            RheoData(x=w / (2 * np.pi), y=G, x_units="Hz", domain="frequency")
        )
        np.testing.assert_allclose(np.asarray(a.y), np.asarray(b.y), rtol=1e-8)

    def test_untagged_axis_is_taken_as_si(self):
        t = np.logspace(-2, 2, 80)
        G = 1e3 * np.exp(-t / TAU)
        conv = PronyConversion(direction="time_to_freq", n_modes=6)
        a, _ = conv.transform(RheoData(x=t, y=G, domain="time"))
        b, _ = conv.transform(RheoData(x=t, y=G, x_units="s", domain="time"))
        np.testing.assert_allclose(np.asarray(a.y), np.asarray(b.y))


class TestSpectrumInversionHours:
    def test_hour_axis_equals_second_axis(self):
        t = np.logspace(-2, 2, 60)
        G = 1e3 * np.exp(-t / TAU)
        si = SpectrumInversion(source="relaxation")
        a, _ = si.transform(RheoData(x=t, y=G, x_units="s", y_units="Pa"))
        b, _ = si.transform(RheoData(x=t / 3600, y=G, x_units="h", y_units="Pa"))
        np.testing.assert_allclose(np.asarray(a.y), np.asarray(b.y), rtol=1e-6)


class TestMixedDatasetUnits:
    def test_mastercurve_rejects_mixed_x_units(self):
        w = np.logspace(-1, 1, 10)
        ds = [
            RheoData(
                x=w,
                y=w,
                x_units=u,
                domain="frequency",
                metadata={"temperature": T, "test_mode": "oscillation"},
            )
            for u, T in (("rad/s", 290.0), ("Hz", 300.0))
        ]
        with pytest.raises(ValueError, match="one x-axis unit"):
            Mastercurve(C1=8.86, C2=101.6, reference_temp=300.0).transform(ds)
