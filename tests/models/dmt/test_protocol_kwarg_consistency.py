"""DMTLocal protocol-kwarg consistency (predict / fit / model_function)."""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.dmt import DMTLocal

jax, jnp = safe_import_jax()


def _params(m):
    return jnp.asarray(m.parameters.get_values())


@pytest.mark.smoke
def test_startup_negative_first_sample_has_zero_initial_step():
    """Samples before t=0 are the initial state (zero step), not a negative step."""
    m = DMTLocal()
    t = np.linspace(-1.0, 5.0, 7)
    s = np.asarray(m.predict(t, test_mode="startup", gamma_dot=2.0)).ravel()
    assert s[0] == 0.0
    assert np.all(s[1:] > 0.0)
    assert np.all(np.diff(s) > 0.0)


@pytest.mark.smoke
def test_startup_nonneg_grid_unchanged_by_origin():
    m = DMTLocal()
    t = np.linspace(0.0, 5.0, 6)
    s0 = np.asarray(m.predict(t, test_mode="startup", gamma_dot=2.0)).ravel()
    assert s0[0] == 0.0 and np.all(np.diff(s0) > 0.0)


@pytest.mark.smoke
def test_relaxation_without_elasticity_raises_clear_error():
    m = DMTLocal(include_elasticity=False)
    t = np.array([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="include_elasticity=True"):
        m.predict(t, test_mode="relaxation", sigma_init=50.0)
    with pytest.raises(ValueError, match="include_elasticity=True"):
        m.model_function(jnp.asarray(t), _params(m), "relaxation", sigma_init=50.0)
    with pytest.raises(ValueError, match="include_elasticity=True"):
        m._fit_relaxation(t, np.array([50.0, 30.0, 20.0]))


@pytest.mark.smoke
@pytest.mark.parametrize("elastic", [True, False])
@pytest.mark.parametrize(
    "kw",
    [{}, {"sigma_0": 20.0}, {"sigma_applied": 20.0}, {"stress_target": 20.0}],
)
def test_creep_predict_matches_model_function(elastic, kw):
    m = DMTLocal(include_elasticity=elastic)
    t = np.array([0.0, 1.0, 2.0, 5.0])
    y = np.asarray(m.predict(t, test_mode="creep", **kw)).ravel()
    mf = np.asarray(m.model_function(jnp.asarray(t), _params(m), "creep", **kw))
    np.testing.assert_allclose(y, mf.ravel(), rtol=1e-10)


@pytest.mark.smoke
def test_creep_aliases_equivalent_and_canonical_wins():
    m = DMTLocal()
    t = np.array([0.0, 1.0, 2.0])
    a = np.asarray(m.predict(t, test_mode="creep", sigma_0=20.0))
    b = np.asarray(m.predict(t, test_mode="creep", sigma_applied=20.0))
    c = np.asarray(m.predict(t, test_mode="creep", sigma_0=20.0, sigma_applied=99.0))
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a, c)
    d = np.asarray(m.predict(t, test_mode="creep"))
    assert not np.allclose(a, d)  # default stress (10) differs from 20


@pytest.mark.smoke
def test_fit_creep_accepts_sigma_applied_alias():
    m = DMTLocal(include_elasticity=False)
    t = np.linspace(0.0, 5.0, 20)
    _, gamma, _, _ = m.simulate_creep(sigma_0=20.0, t_end=5.0, dt=0.25)
    m._fit_creep(t[: len(gamma)], np.asarray(gamma), sigma_applied=20.0, max_iter=1)
    assert m._sigma_applied == 20.0
