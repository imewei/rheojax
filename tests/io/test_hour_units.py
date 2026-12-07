import numpy as np
import pytest

from rheojax.io.readers._utils import normalize_units


@pytest.mark.parametrize("unit", ["h", "hr", "hrs", "hour", "hours"])
def test_hour_units_convert_to_seconds(unit):
    out, u = normalize_units(np.array([1.0, 2.0]), unit)
    assert u == "s"
    np.testing.assert_allclose(out, [3600.0, 7200.0])
