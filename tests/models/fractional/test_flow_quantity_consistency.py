"""flow_quantity declaration must match what predict(test_mode='flow_curve') returns."""

import numpy as np
import pytest

from rheojax.core.registry import ModelRegistry


@pytest.mark.parametrize("name", ["fractional_jeffreys", "generalized_maxwell"])
def test_flow_curve_matches_flow_quantity(name):
    import rheojax.models as M

    M._ensure_all_registered()
    m = ModelRegistry.create(name)
    gd = np.array([1e-3, 1.0, 1e3])
    y = np.asarray(m.predict(gd, test_mode="flow_curve"))
    if m.flow_quantity == "stress":
        # Newtonian stress: sigma = eta * gdot, so y / gdot is constant.
        assert np.allclose(y / gd, (y / gd)[0])
    else:
        # Viscosity: constant in gdot (linear viscoelastic liquid).
        assert m.flow_quantity == "viscosity"
        assert np.allclose(y, y[0])
    # Previously declared "stress" while returning a constant viscosity.
    assert m.flow_quantity == "viscosity"
