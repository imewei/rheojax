"""Long or fast IKH transients are stiff (mu_p / G ~ 1 us) and must not return NaN."""

import numpy as np
import pytest

from rheojax.models import MIKH, MLIKH

MODELS = [
    pytest.param(lambda: MIKH(), id="mikh"),
    pytest.param(lambda: MLIKH(yield_mode="per_mode"), id="ml_per_mode"),
    pytest.param(lambda: MLIKH(yield_mode="weighted_sum"), id="ml_weighted_sum"),
]


@pytest.mark.parametrize("make", MODELS)
@pytest.mark.parametrize("gamma_dot", [1.0, 10.0])
def test_startup_reaches_steady_flow_curve(make, gamma_dot):
    t = np.linspace(0.0, 100.0, 60)
    stress = np.asarray(make().predict_startup(t, gamma_dot=gamma_dot))
    steady = np.asarray(make().predict(np.array([gamma_dot]), test_mode="flow_curve"))[
        0
    ]

    assert np.isfinite(stress).all()
    np.testing.assert_allclose(stress[-1], steady, rtol=2e-3)


@pytest.mark.parametrize("make", MODELS)
def test_long_relaxation_matches_short_run(make):
    short = np.linspace(0.0, 100.0, 11)
    long = np.concatenate([short, [1000.0]])

    a = np.asarray(make().predict_relaxation(short, sigma_0=500.0))
    b = np.asarray(make().predict_relaxation(long, sigma_0=500.0))

    assert np.isfinite(b).all()
    np.testing.assert_allclose(b[:-1], a, rtol=2e-3)
    assert b[-1] <= b[-2]
