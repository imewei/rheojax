"""FIKH / FMLIKH protocols start at t = 0, not at the first sample t[0].

A grid starting at 0.5 must give the same values as the same times taken from a
grid starting at 0 (startup previously returned 0 at t[0]; relaxation returned
sigma_0 at t[0] instead of the value decayed over 0 -> t[0]).
"""

import numpy as np
import pytest

from rheojax.models.fikh import FIKH, FMLIKH


def _x(mode, t, kw):
    """(2, N) [time, strain] for strain-driven modes, time array otherwise."""
    if mode == "startup":
        return np.vstack([t, kw["gamma_dot"] * t])
    if mode == "laos":
        return np.vstack([t, kw["gamma_0"] * np.sin(kw["omega"] * t)])
    return t


def _model(name, thermal):
    if name == "fikh":
        return FIKH(include_thermal=thermal)
    return FMLIKH(n_modes=2, include_thermal=thermal)


@pytest.mark.smoke
@pytest.mark.parametrize("thermal", [False, True])
@pytest.mark.parametrize("name", ["fikh", "fmlikh"])
@pytest.mark.parametrize(
    "mode,kw",
    [
        ("startup", {"gamma_dot": 10.0}),
        ("laos", {"gamma_0": 1.0, "omega": 1.0}),
        ("relaxation", {"sigma_0": 50.0}),
        ("creep", {"sigma_applied": 50.0}),
    ],
)
def test_protocol_starts_at_t0_zero(name, thermal, mode, kw):
    if name == "fmlikh" and mode == "creep":
        pytest.skip("FMLIKH has no creep protocol")
    m = _model(name, thermal)
    t = np.array([0.5, 1.0, 1.5, 2.0, 3.0])
    late = np.asarray(m.predict(_x(mode, t, kw), test_mode=mode, **kw)).ravel()
    from0 = np.asarray(
        m.predict(_x(mode, np.r_[0.0, t], kw), test_mode=mode, **kw)
    ).ravel()[1:]
    np.testing.assert_allclose(late, from0, rtol=1e-6, atol=1e-9)
    if mode == "startup":
        assert late[0] > 0.0  # not reset to zero at t[0]
