"""Data-driven flow seeds must respect the live parameter bounds."""

import numpy as np
import pytest

from rheojax.models import (
    Bingham,
    Carreau,
    CarreauYasuda,
    Cross,
    HerschelBulkley,
    PowerLaw,
)

RATE = np.logspace(-2, 3, 30)
STRESS = 5.0 + 2.0 * RATE**0.5
THINNING = 0.5 + 800.0 / (1.0 + (2.0 * RATE) ** 2) ** 0.3
THICKENING = 100.0 * RATE**0.35
FLAT = np.full_like(RATE, 100.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model_cls", "y", "name", "bounds"),
    [
        (Bingham, STRESS, "sigma_y", (25.0, 40.0)),
        (HerschelBulkley, STRESS, "sigma_y", (12.0, 15.0)),
        (PowerLaw, THICKENING, "n", (0.8, 0.9)),
        (Carreau, THINNING, "eta0", (10.0, 20.0)),
        (CarreauYasuda, THINNING, "eta0", (10.0, 20.0)),
        (Cross, THINNING, "eta0", (10.0, 20.0)),
        # Flat data triggers the eta0 = 10 * eta_inf adjustment.
        (Carreau, FLAT, "eta0", (50.0, 200.0)),
        (CarreauYasuda, FLAT, "eta0", (50.0, 200.0)),
        (Cross, FLAT, "eta0", (50.0, 200.0)),
        # Bounds that preclude eta0 > eta_inf are still honored.
        (Carreau, FLAT, "eta0", (10.0, 20.0)),
    ],
)
def test_fit_stays_inside_tightened_bounds(model_cls, y, name, bounds):
    model = model_cls()
    param = model.parameters[name]
    param.bounds = bounds
    param.value = 0.5 * (bounds[0] + bounds[1])

    model.fit(RATE, y, test_mode="rotation")

    assert bounds[0] <= model.parameters.get_value(name) <= bounds[1]
