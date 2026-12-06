"""Regression: default-parameter relaxation/LAOS must not be all-NaN (stiff tau0)."""

import numpy as np
import pytest

from rheojax.models.stz.conventional import STZConventional


@pytest.mark.unit
@pytest.mark.parametrize("variant", ["minimal", "standard"])
def test_default_relaxation_and_laos_finite(variant):
    m = STZConventional(variant=variant)
    y = m.predict(np.linspace(0.01, 10, 20), test_mode="relaxation")
    assert np.all(np.isfinite(y))

    _, stress = m.simulate_laos(0.5, 1.0, n_cycles=1, n_points_per_cycle=32)
    assert np.all(np.isfinite(stress))
