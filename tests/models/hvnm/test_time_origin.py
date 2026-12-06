"""Protocol time origin: transient protocols start at t=0, not at t[0]."""

import numpy as np
import pytest

from rheojax.models import HVNMLocal

T_FULL = np.linspace(0.0, 5.0, 101)
T_LATE = T_FULL[10:]  # starts at 0.5


def _model():
    m = HVNMLocal()
    m.parameters.set_value("G_P", 5000.0)
    m.parameters.set_value("G_E", 3000.0)
    m.parameters.set_value("G_D", 1000.0)
    m.parameters.set_value("phi", 0.1)
    m.parameters.set_value("k_d_D", 1.0)
    return m


@pytest.mark.parametrize(
    "call",
    [
        lambda m, t: m.simulate_startup(t, gamma_dot=1.0),
        lambda m, t: m.simulate_relaxation(t, gamma_step=0.1),
        lambda m, t: m.simulate_creep(t, sigma_0=100.0),
        lambda m, t: m.simulate_laos(t, gamma_0=0.1, omega=2.0)["stress"],
    ],
    ids=["startup", "relaxation", "creep", "laos"],
)
def test_late_grid_matches_origin_grid(call):
    m = _model()
    full = np.asarray(call(m, T_FULL))
    late = np.asarray(call(m, T_LATE))
    np.testing.assert_allclose(late, full[10:], rtol=1e-6, atol=1e-9)
    assert np.all(np.isfinite(late))


def test_startup_late_grid_is_not_zero_at_first_sample():
    late = _model().simulate_startup(T_LATE, gamma_dot=1.0)
    assert late[0] > 0.0  # was exactly 0 when t[0] was treated as the origin


def test_unsorted_time_rejected():
    with pytest.raises(ValueError, match="sorted"):
        _model().simulate_startup(np.array([1.0, 0.5, 2.0]), gamma_dot=1.0)
