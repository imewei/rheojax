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


# Every declared setting, set to a non-default value, appears in the identity.
NON_DEFAULT = {
    "FluidityNonlocal": {"N_y": 8, "gap_width": 2e-3},
    "FluiditySaramitoLocal": {"coupling": "full"},
    "FluiditySaramitoNonlocal": {"coupling": "full", "N_y": 11, "H": 2e-3},
    "DMTLocal": {"closure": "herschel_bulkley", "include_elasticity": False},
    "DMTNonlocal": {
        "closure": "herschel_bulkley",
        "include_elasticity": False,
        "n_points": 11,
        "gap_width": 2e-3,
    },
    "FIKH": {"include_thermal": False, "n_history": 50, "stable_dt": 0.02},
    "FMLIKH": {
        "include_thermal": False,
        "shared_alpha": False,
        "n_history": 50,
        "stable_dt": 0.02,
    },
    "HVMLocal": {
        "kinetics": "stretch",
        "include_damage": True,
        "include_dissociative": False,
    },
    "HVNMLocal": {
        "kinetics": "stretch",
        "include_damage": True,
        "include_dissociative": False,
        "include_interfacial_damage": True,
        "include_diffusion": True,
    },
    "ITTMCTSchematic": {
        "n_prony_modes": 5,
        "decorrelation_form": "lorentzian",
        "memory_form": "full",
        "stress_form": "microscopic",
        "phi_volume": 0.5,
        "k_BT": 2.0,
        "sigma_particle": 0.5,
    },
    "ITTMCTIsotropic": {"n_prony_modes": 5, "n_k": 50},
    "MLIKH": {"yield_mode": "weighted_sum"},
    "SGRConventional": {"dynamic_x": True},
    "SGRGeneric": {"dynamic_x": True},
    "STZConventional": {"variant": "full"},
    "TNTSingleMode": {"breakage": "bell", "stress_type": "fene", "xi": 0.1},
    "VLBNonlocal": {
        "breakage": "bell",
        "stress_type": "fene",
        "n_points": 11,
        "gap_width": 2e-3,
    },
    "VLBVariant": {"breakage": "bell", "stress_type": "fene", "temperature": True},
}


@pytest.mark.parametrize("name", sorted(NON_DEFAULT))
def test_identity_carries_each_declared_setting(name):
    kwargs = NON_DEFAULT[name]
    identity = getattr(models, name)(**kwargs)._fit_check_identity()
    for key, value in kwargs.items():
        assert identity[key] == value, key
    declared = {n.lstrip("_") for n in getattr(models, name)._fit_check_settings}
    assert set(kwargs) <= declared


# --- attributes assigned after construction -----------------------------------

# (class, constructor kwargs, grid attribute, a value to assign afterwards)
GRID_MODELS = [
    ("FluidityNonlocal", {"N_y": 8}, "N_y", 16),
    ("FluiditySaramitoNonlocal", {"N_y": 11}, "N_y", 21),
    ("DMTNonlocal", {"n_points": 11}, "n_points", 21),
    ("VLBNonlocal", {"n_points": 11}, "n_points", 21),
]


@pytest.mark.parametrize(
    "name, base, attr, value", GRID_MODELS, ids=[c[0] for c in GRID_MODELS]
)
def test_identity_reads_the_live_attribute_and_the_clone_carries_it(
    name, base, attr, value
):
    model = getattr(models, name)(**base)
    setattr(model, attr, value)  # direct assignment after __init__
    assert model._fit_check_identity()[attr] == value
    clone = model._fit_check_clone()
    assert clone._fit_check_identity() == model._fit_check_identity()
    assert reference_key(X, Y, "relaxation", {}, "linear", clone) == reference_key(
        X, Y, "relaxation", {}, "linear", model
    )


@pytest.mark.parametrize(
    "name, base, attr, value", GRID_MODELS, ids=[c[0] for c in GRID_MODELS]
)
def test_a_reassigned_grid_is_not_the_reference_of_a_built_one(name, base, attr, value):
    """Assigning the point count leaves the spacing the forward reads (``dy``,
    fixed at construction) behind: that model is not the one built with it."""
    built = getattr(models, name)(**{**base, attr: value})
    reassigned = getattr(models, name)(**base)
    setattr(reassigned, attr, value)
    assert reassigned.dy != built.dy
    key = lambda m: reference_key(X, Y, "relaxation", {}, "linear", m)  # noqa: E731
    assert key(built) != key(reassigned)


def test_structure_factor_update_changes_the_isotropic_itt_mct_key():
    model = models.ITTMCTIsotropic(n_k=20)
    before = reference_key(X, Y, "relaxation", {}, "linear", model)
    k = np.linspace(0.5, 20.0, 15)
    model.update_structure_factor(k_data=k, sk_data=1.0 + 0.1 * np.sin(k))
    assert model._fit_check_identity()["sk_source"] == "user_provided"
    assert reference_key(X, Y, "relaxation", {}, "linear", model) != before


@pytest.mark.parametrize(
    "name, attr",
    [("HVMLocal", "include_damage"), ("HVNMLocal", "include_diffusion")],
)
def test_construction_only_settings_cannot_be_reassigned(name, attr):
    with pytest.raises(AttributeError, match="immutable"):
        setattr(getattr(models, name)(), attr, True)


# --- every declared setting is a real attribute -------------------------------


def _models_with_settings():
    from rheojax.core.registry import ModelRegistry, Registry

    models._ensure_all_registered()
    found = {}
    for name in ModelRegistry.list_models():
        cls = Registry.get_instance().get(name, "model")
        if getattr(cls, "_fit_check_settings", ()):
            found[cls.__name__] = cls
    return found


_WITH_SETTINGS = _models_with_settings()


def test_some_registered_models_declare_settings():
    assert len(_WITH_SETTINGS) >= 10


@pytest.mark.parametrize("name", sorted(_WITH_SETTINGS))
def test_declared_settings_exist_and_do_not_collide(name):
    cls = _WITH_SETTINGS[name]
    declared = cls._fit_check_settings
    keys = [n.lstrip("_") for n in declared]
    assert len(set(keys)) == len(keys), f"{name}: {declared} collide after lstrip"
    model = cls()
    missing = [n for n in declared if not hasattr(model, n)]
    assert not missing, f"{name} declares settings that are not attributes: {missing}"
    assert set(model._fit_check_identity()) == set(keys)


def test_epm_identity_is_the_declared_settings():
    assert models.LatticeEPM()._fit_check_identity() == {
        "L": 64,
        "dt": 0.01,
        "n_bayesian_steps": 200,
        "fluidity_form": "overstress",
    }
    assert models.TensorialEPM(L=8, yield_criterion="hill")._fit_check_identity() == {
        "L": 8,
        "dt": 0.01,
        "n_bayesian_steps": 200,
        "fluidity_form": "overstress",
        "yield_criterion": "hill",
    }
