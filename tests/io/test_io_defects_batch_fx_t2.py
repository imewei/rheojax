"""Regression: Anton Paar header temperature must be stored in Kelvin."""

from __future__ import annotations

import pandas as pd
import pytest

from rheojax.io.readers.anton_paar import _extract_temperature_metadata


@pytest.mark.parametrize(
    "raw",
    [
        "77 °F",
        "77 F",
        "77 fahrenheit",
        "25 °C",
        "25 C",
        "25 celsius",
        "298.15 K",
        "298.15 kelvin",
    ],
)
def test_header_temperature_inline_unit_is_kelvin(raw):
    meta = _extract_temperature_metadata({"Temperature": raw}, pd.DataFrame())
    assert meta["temperature"] == pytest.approx(298.15)


@pytest.mark.parametrize(
    ("value", "unit"), [(77.0, "°F"), (77.0, "F"), (25.0, "°C"), (298.15, "K")]
)
def test_header_temperature_separate_unit_key_is_kelvin(value, unit):
    meta = _extract_temperature_metadata(
        {"Temperature": value, "temperature_unit": unit}, pd.DataFrame()
    )
    assert meta["temperature"] == pytest.approx(298.15)
