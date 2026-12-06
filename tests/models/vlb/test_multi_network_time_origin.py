"""VLBMultiNetwork ODE protocols (creep, LAOS) start at t=0, not at t[0]."""

import numpy as np
import pytest

from rheojax.models import VLBMultiNetwork

T_FULL = np.linspace(0.0, 5.0, 101)
T_LATE = T_FULL[10:]  # starts at 0.5


@pytest.mark.parametrize(
    "mode,kw",
    [
        ("creep", {"sigma_applied": 50.0}),
        ("laos", {"gamma_0": 0.5, "omega": 2.0}),
        ("startup", {"gamma_dot": 1.0}),
    ],
)
def test_late_grid_matches_origin_grid(mode, kw):
    m = VLBMultiNetwork(n_modes=2, include_permanent=True)
    m.parameters.set_value("G_0", 500.0)
    m.parameters.set_value("k_d_0", 0.5)
    full = np.asarray(m.predict(T_FULL, test_mode=mode, **kw))
    late = np.asarray(m.predict(T_LATE, test_mode=mode, **kw))
    np.testing.assert_allclose(late, full[10:], rtol=1e-6, atol=1e-9)
    assert np.all(np.isfinite(late))
