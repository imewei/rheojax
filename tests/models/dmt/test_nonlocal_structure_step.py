"""DMTNonlocal.simulate_steady_shear: stability of the structure update.

The explicit Euler diffusion step was unstable for D dt / dy^2 > 1/2 (250 at
the defaults), so any non-uniform lambda profile blew up into a clipped 0/1
field and the stress was off by ~500x. The structure step is now backward
Euler (one tridiagonal Neumann solve per step).
"""

import numpy as np
import pytest

from rheojax.models.dmt import DMTNonlocal

pytestmark = pytest.mark.unit


def _cos_profile(model, mean=0.5, amp=0.1):
    y = np.asarray(model.y)
    return mean + amp * np.cos(np.pi * y / model.gap_width)


def test_nonuniform_profile_stable_at_default_dt():
    """Smooth profile at the default dt matches a fine-dt reference."""
    m = DMTNonlocal(closure="exponential")
    lam0 = _cos_profile(m)
    coarse = m.simulate_steady_shear(1.0, t_end=1.0, dt=0.1, lam_init=lam0)
    fine = m.simulate_steady_shear(1.0, t_end=1.0, dt=1e-3, lam_init=lam0)
    lam_c = coarse["lam"][-1]
    # cos mode decays by exp(-D (pi/H)^2 t) ~ 5e-5 over 1 s: lambda -> uniform
    assert lam_c.max() - lam_c.min() < 1e-3
    assert np.all((lam_c > 0.45) & (lam_c < 0.55))
    # same physical time (0.9 s) in both runs
    s_c = coarse["stress"][-1]
    s_f = fine["stress"][900]
    assert np.isfinite(s_c)
    assert abs(s_c - s_f) / abs(s_f) < 1e-3


def test_docstring_grid_bounded_and_monotone_decay():
    """n_points=101 (D dt/dy^2 = 1000 at dt=0.1): no overshoot, decay only."""
    m = DMTNonlocal(closure="exponential", n_points=101)
    lam0 = _cos_profile(m)
    r = m.simulate_steady_shear(1.0, t_end=2.0, dt=0.1, lam_init=lam0)
    spread = r["lam"].max(axis=1) - r["lam"].min(axis=1)
    assert np.all(r["lam"] >= lam0.min() - 1e-12)
    assert np.all(r["lam"] <= lam0.max() + 1e-12)
    assert np.all(np.diff(spread) <= 1e-12)


def test_first_order_convergence_nonuniform():
    """Backward Euler: error at fixed time halves when dt halves."""
    m = DMTNonlocal(closure="exponential")
    # slow the diffusion so the profile is still non-uniform at t = 0.5
    m.parameters.set_value("D_lambda", 1e-7)
    lam0 = _cos_profile(m)
    t_probe = 0.5

    def lam_at(dt):
        r = m.simulate_steady_shear(1.0, t_end=0.6, dt=dt, lam_init=lam0)
        return r["lam"][int(round(t_probe / dt))]

    ref = lam_at(1e-3)
    errs = [np.max(np.abs(lam_at(dt) - ref)) for dt in (0.1, 0.05, 0.025)]
    ratios = [errs[0] / errs[1], errs[1] / errs[2]]
    assert errs[0] < 0.05
    for q in ratios:
        assert 1.7 < q < 2.3, (errs, ratios)


@pytest.mark.parametrize("closure", ["exponential", "herschel_bulkley"])
def test_integer_lam_init_equals_float(closure):
    m = DMTNonlocal(closure=closure)
    r_int = m.simulate_steady_shear(1.0, t_end=0.5, dt=0.1, lam_init=1)
    r_flt = m.simulate_steady_shear(1.0, t_end=0.5, dt=0.1, lam_init=1.0)
    np.testing.assert_array_equal(r_int["lam"], r_flt["lam"])
    np.testing.assert_array_equal(r_int["stress"], r_flt["stress"])


@pytest.mark.parametrize("bad", [np.ones(3), np.ones((51, 1)), np.ones(50)])
def test_malformed_lam_init_rejected(bad):
    m = DMTNonlocal(closure="exponential")
    with pytest.raises(ValueError, match="lam_init"):
        m.simulate_steady_shear(1.0, t_end=0.2, dt=0.1, lam_init=bad)
