"""Constructor settings that shape the forward enter the fit reference's key."""

from __future__ import annotations

import numpy as np
import pytest

import rheojax.models as models
from rheojax.core.fit_check import _model_config, reference_key

X = np.linspace(0.5, 5.0, 8)
Y = 1.0 + 0.1 * X

# (class name, constructor kwargs, a setting changed to another valid value)
CASES = [
    ("FluidityNonlocal", {"N_y": 8}, {"N_y": 16}),
    ("FluidityNonlocal", {"N_y": 8}, {"N_y": 8, "gap_width": 2e-3}),
    ("FluiditySaramitoLocal", {}, {"coupling": "full"}),
    ("FluiditySaramitoNonlocal", {"N_y": 11}, {"N_y": 21}),
    ("FluiditySaramitoNonlocal", {"N_y": 11}, {"N_y": 11, "H": 2e-3}),
    ("DMTLocal", {}, {"closure": "herschel_bulkley"}),
    ("DMTNonlocal", {"n_points": 11}, {"n_points": 21}),
    ("DMTNonlocal", {"n_points": 11}, {"n_points": 11, "gap_width": 2e-3}),
    ("FIKH", {}, {"n_history": 50}),
    ("FIKH", {}, {"stable_dt": 0.02}),
    ("FMLIKH", {}, {"n_history": 50}),
    ("HVMLocal", {}, {"kinetics": "stretch"}),
    ("HVNMLocal", {}, {"kinetics": "stretch"}),
    ("ITTMCTSchematic", {}, {"n_prony_modes": 5}),
    ("ITTMCTSchematic", {}, {"memory_form": "full"}),
    ("ITTMCTIsotropic", {}, {"n_k": 50}),
    ("MLIKH", {}, {"yield_mode": "weighted_sum"}),
    ("SGRConventional", {}, {"dynamic_x": True}),
    ("SGRGeneric", {}, {"dynamic_x": True}),
    ("STZConventional", {}, {"variant": "full"}),
    ("TNTSingleMode", {}, {"breakage": "bell"}),
    ("TNTSingleMode", {}, {"stress_type": "fene"}),
    ("VLBNonlocal", {"n_points": 11}, {"n_points": 21}),
    ("VLBVariant", {}, {"breakage": "bell"}),
    ("LatticeEPM", {"L": 8}, {"L": 16}),
    ("TensorialEPM", {"L": 8}, {"L": 8, "yield_criterion": "hill"}),
]


def _key(name, kwargs):
    model = getattr(models, name)(**kwargs)
    return reference_key(X, Y, "relaxation", {}, "linear", model)


@pytest.mark.parametrize(
    "name, base, changed", CASES, ids=[f"{c[0]}-{sorted(c[2])}" for c in CASES]
)
def test_key_differs_across_a_forward_setting(name, base, changed):
    assert _key(name, base) == _key(name, base)
    assert _key(name, base) != _key(name, changed)


@pytest.mark.parametrize("name", ["Maxwell", "Zener", "GeneralizedMaxwell"])
def test_models_without_settings_keep_their_key_input(name):
    model = getattr(models, name)()
    assert model._fit_check_identity() == {}
    assert "settings" not in _model_config(model, X, Y, None)
