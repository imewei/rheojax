"""Imposed-load validation and the creep elastic jump for the fluidity models.

L1: startup without gamma_dot and creep without sigma_applied must raise (after
the fit-state lookup) instead of silently simulating zero load; an explicit
zero is a valid load.
L2: a step stress gives the instantaneous elastic strain sigma/G, from the
models' own stress equation d sigma/dt = G (gamma_dot - sigma f).
"""

import numpy as np
import pytest

from rheojax.models.fluidity import FluidityLocal, FluidityNonlocal
from rheojax.models.fluidity.saramito import FluiditySaramitoLocal

_FACTORIES = {
    "local": FluidityLocal,
    "nonlocal": lambda: FluidityNonlocal(N_y=8),
    "saramito_local": FluiditySaramitoLocal,
}
_T = np.array([0.1, 1.0, 5.0])


def _params(model):
    return [model.parameters.get_value(k) for k in model.parameters.keys()]


@pytest.mark.parametrize("name", sorted(_FACTORIES))
@pytest.mark.parametrize(
    ("mode", "load"), [("startup", "gamma_dot"), ("creep", "sigma_applied")]
)
def test_missing_load_raises(name, mode, load):
    model = _FACTORIES[name]()
    with pytest.raises(ValueError, match=load):
        model.predict(_T, test_mode=mode)
    with pytest.raises(ValueError, match=load):
        model.model_function(_T, _params(model), test_mode=mode)


@pytest.mark.parametrize("name", sorted(_FACTORIES))
def test_load_cleared_by_relaxation_fit_state_raises(name):
    model = _FACTORIES[name]()
    # State a relaxation fit leaves behind: no startup/creep load cached
    model._gamma_dot_applied = None
    model._sigma_applied = None
    with pytest.raises(ValueError, match="gamma_dot"):
        model.predict(_T, test_mode="startup")


@pytest.mark.parametrize("name", sorted(_FACTORIES))
def test_cached_load_is_used(name):
    model = _FACTORIES[name]()
    model._gamma_dot_applied = 1.0
    cached = np.asarray(model.predict(_T, test_mode="startup"))
    explicit = np.asarray(model.predict(_T, test_mode="startup", gamma_dot=1.0))
    np.testing.assert_array_equal(cached, explicit)


@pytest.mark.parametrize("name", sorted(_FACTORIES))
def test_explicit_zero_load_is_valid(name):
    model = _FACTORIES[name]()
    stress = np.asarray(model.predict(_T, test_mode="startup", gamma_dot=0.0))
    np.testing.assert_array_equal(stress, 0.0)
    strain = np.asarray(model.predict(_T, test_mode="creep", sigma_applied=0.0))
    np.testing.assert_array_equal(strain, 0.0)


@pytest.mark.parametrize("name", sorted(_FACTORIES))
def test_creep_starts_with_elastic_strain(name):
    model = _FACTORIES[name]()
    sigma = 5.0
    G = model.parameters.get_value("G")
    t = np.array([1e-9, 1e-3])
    strain = np.asarray(model.predict(t, test_mode="creep", sigma_applied=sigma))
    assert strain[0] == pytest.approx(sigma / G, rel=1e-6)
    assert strain[1] >= strain[0]
