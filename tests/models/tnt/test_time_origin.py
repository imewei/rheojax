"""Time-domain protocols start at t = 0, not at the first sample t[0].

Oracle: predicting on a grid that starts at t > 0 must equal the same times
extracted from a prediction on a grid that starts at 0.
"""

import numpy as np
import pytest

from rheojax.models.tnt import (
    TNTCates,
    TNTLoopBridge,
    TNTMultiSpecies,
    TNTSingleMode,
    TNTStickyRouse,
)

_MODELS = [TNTSingleMode, TNTCates, TNTMultiSpecies, TNTStickyRouse, TNTLoopBridge]
_PROTOCOLS = {
    "startup": {"gamma_dot": 2.0},
    "relaxation": {"gamma_dot": 2.0},
    "creep": {"sigma_applied": 1.0},
    "laos": {"gamma_0": 0.5, "omega": 2.0},
}


@pytest.mark.parametrize("mode", list(_PROTOCOLS))
@pytest.mark.parametrize("model_cls", _MODELS)
def test_grid_starting_after_zero_matches_grid_from_zero(model_cls, mode):
    kw = _PROTOCOLS[mode]
    t_full = np.array([0.0, 0.2, 0.5, 1.0, 2.0, 3.0])
    t_sub = t_full[2:]
    model = model_cls()
    y_full = np.asarray(model.predict(t_full, test_mode=mode, **kw))
    y_sub = np.asarray(model.predict(t_sub, test_mode=mode, **kw))
    np.testing.assert_allclose(y_sub, y_full[2:], rtol=1e-6)


@pytest.mark.parametrize("mode", list(_PROTOCOLS))
@pytest.mark.parametrize("model_cls", _MODELS)
def test_negative_first_sample_is_the_protocol_origin(model_cls, mode):
    """t[0] < 0 must not raise (saveat.ts outside [t0, t1]); extra points agree."""
    kw = _PROTOCOLS[mode]
    t_sub = np.array([-0.5, 0.5, 1.0, 2.0])
    t_full = np.array([-0.5, 0.0, 0.2, 0.5, 1.0, 2.0])
    model = model_cls()
    y_sub = np.asarray(model.predict(t_sub, test_mode=mode, **kw))
    y_full = np.asarray(model.predict(t_full, test_mode=mode, **kw))
    np.testing.assert_allclose(y_sub, y_full[[0, 3, 4, 5]], rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("model_cls", _MODELS)
def test_startup_stress_at_first_sample_is_not_zero(model_cls):
    """Old behaviour: sigma(t[0]) = 0 because the state was reset at t[0]."""
    model = model_cls()
    y = np.asarray(
        model.predict(np.linspace(1.0, 3.0, 5), test_mode="startup", gamma_dot=2.0)
    )
    assert y[0] > 0.0


def test_maxwell_limit_startup_fit_recovers_parameters_from_late_window():
    """Exact Maxwell startup data on [0.5, 5]: G=1000, tau_b=1, eta_s=0."""
    t = np.linspace(0.5, 5.0, 40)
    sigma = 1000.0 * (1.0 - np.exp(-t))  # gamma_dot = 1
    model = TNTSingleMode()
    model.fit(t, sigma, test_mode="startup", gamma_dot=1.0)
    assert model.parameters.get_value("G") == pytest.approx(1000.0, rel=1e-3)
    assert model.parameters.get_value("tau_b") == pytest.approx(1.0, rel=1e-3)
    assert model.parameters.get_value("eta_s") < 1.0
