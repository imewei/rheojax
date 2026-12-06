"""Public NonlocalFluidity predictions do not depend on xi (uniform fluidity, Neumann walls)."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.models import FluidityNonlocal


@pytest.mark.parametrize(
    "mode,kw",
    [
        ("flow_curve", {}),
        ("startup", {"gamma_dot": 1.0}),
        ("creep", {"sigma_applied": 80.0}),
    ],
)
def test_predictions_do_not_depend_on_cooperativity_length(mode, kw):
    x = np.logspace(-2, 1, 8) if mode == "flow_curve" else np.linspace(0.05, 5.0, 40)
    out = []
    for xi in (1e-6, 1e-3):
        m = FluidityNonlocal(N_y=16)
        m.parameters.set_value("xi", xi)
        out.append(np.asarray(m.predict(x, test_mode=mode, **kw)))
    np.testing.assert_allclose(out[0], out[1], rtol=1e-4, atol=1e-12)
