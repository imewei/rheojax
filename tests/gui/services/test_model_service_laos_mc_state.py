"""ModelService must carry the SGR MC-LAOS solver settings in fitted_model_state."""

import json

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.gui.services.model_service import ModelService
from rheojax.utils.sgr_monte_carlo import laos_mc_stress

G0_AMP, OMEGA, N_PART, SEED = 0.5, 2.0, 300, 7
T = np.linspace(0.13, 3.1 * 2 * np.pi / OMEGA, 120)


@pytest.mark.parametrize("name", ["sgr_conventional", "sgr_generic"])
def test_fitted_state_round_trip_reproduces_mc_curve(name):
    y = laos_mc_stress(T, G0_AMP, OMEGA, N_PART, SEED, 40)(1.4, 80.0, 0.3)
    data = RheoData(x=T, y=y, domain="time", metadata={"test_mode": "laos"})
    svc = ModelService()
    res = svc.fit(
        name,
        data,
        {"x": 1.8, "G0": 10.0, "tau0": 1.0},
        test_mode="laos",
        gamma_0=G0_AMP,
        omega=OMEGA,
        n_particles=N_PART,
        seed=SEED,
        max_iter=2,
    )
    state = res.metadata["fitted_model_state"]
    assert state["_laos_mc_cfg"]["n_particles"] == N_PART
    json.dumps(state["_laos_mc_cfg"])  # stays JSON-serialisable
    pred = svc.predict(
        name,
        res.parameters,
        T,
        test_mode="laos",
        model_kwargs={"fitted_model_state": state},
    )
    np.testing.assert_allclose(pred, res.y_fit, rtol=1e-9, atol=1e-9)
