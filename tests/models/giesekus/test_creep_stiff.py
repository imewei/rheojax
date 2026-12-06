"""Giesekus creep with default eta_s = 0 stays finite at long times."""

import numpy as np
import pytest

from rheojax.models.giesekus import GiesekusSingleMode


@pytest.mark.parametrize("T", [30.0, 1000.0])
def test_long_time_creep_is_finite_and_monotone(T):
    m = GiesekusSingleMode()  # lambda_1 = 1, eta_s = 0
    y = np.asarray(m.simulate_creep(np.linspace(0, T, 50), sigma_applied=20.0))
    assert np.isfinite(y).all()
    assert np.all(np.diff(y.ravel()) > 0)


def test_short_time_creep_value_unchanged():
    y = np.asarray(
        GiesekusSingleMode().simulate_creep(np.linspace(0, 10, 50), sigma_applied=20.0)
    ).ravel()
    assert y[-1] == pytest.approx(2.2551213405, rel=1e-5)
