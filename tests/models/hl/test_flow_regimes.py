"""HL steady flow regimes of the public ``flow_curve`` (Hebraud-Lequeux 1998).

alpha < 1/2 is jammed (yield-stress plateau), alpha = 1/2 is critical with
sigma ~ gdot^(1/5) at low rate, alpha > 1/2 is a Newtonian fluid at low rate.
"""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.models import HebraudLequeux

GD = np.array([1e-4, 1e-3])


def _low_rate_slope(alpha: float) -> float:
    m = HebraudLequeux()
    m.parameters.set_value("alpha", alpha)
    s = np.asarray(m.predict(GD, test_mode="flow_curve"))
    assert np.all(np.isfinite(s)) and np.all(s > 0)
    return float(np.log(s[1] / s[0]) / np.log(GD[1] / GD[0]))


def test_jammed_phase_has_a_stress_plateau_at_low_rate():
    assert _low_rate_slope(0.3) < 0.03


def test_critical_coupling_scales_as_gdot_to_the_one_fifth():
    assert _low_rate_slope(0.5) == pytest.approx(0.2, abs=0.03)


def test_fluid_phase_is_newtonian_at_low_rate():
    assert _low_rate_slope(0.7) == pytest.approx(1.0, abs=0.02)
