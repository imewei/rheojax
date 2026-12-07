"""TNTStickyRouse transient protocols under jit / grad / NUTS.

The trajectory dict is only stored on the concrete predict() path; the
model_function path must stay traceable.
"""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.tnt import TNTStickyRouse

jax, jnp = safe_import_jax()

T = np.linspace(0.05, 2.0, 8)
PROTOCOLS = {
    "creep": {"sigma_applied": 50.0},
    "startup": {"gamma_dot": 1.0},
    "laos": {"gamma_0": 0.5, "omega": 1.0},
}


def _params(model):
    return jnp.array([model.parameters.get_value(n) for n in model.parameters.keys()])


@pytest.mark.parametrize("mode", list(PROTOCOLS))
def test_grad_matches_finite_difference(mode):
    model = TNTStickyRouse(n_modes=1)
    p0 = _params(model)
    kw = PROTOCOLS[mode]

    def loss(p):
        return jnp.sum(model.model_function(T, p, test_mode=mode, **kw))

    g = np.asarray(jax.grad(loss)(p0))
    assert np.all(np.isfinite(g))
    # central difference on the first modulus
    h = 1e-6 * float(p0[0])
    e = jnp.zeros_like(p0).at[0].set(h)
    fd = (float(loss(p0 + e)) - float(loss(p0 - e))) / (2 * h)
    assert g[0] == pytest.approx(fd, rel=1e-4)


def test_predict_still_stores_trajectory():
    model = TNTStickyRouse(n_modes=1)
    y = np.asarray(model.predict(T, test_mode="creep", sigma_applied=50.0))
    traj = model.get_trajectory()
    assert isinstance(traj["strain"], np.ndarray)
    np.testing.assert_array_equal(traj["strain"], y)


def test_creep_nuts_runs():
    model = TNTStickyRouse(n_modes=1)
    t = np.logspace(-2, 1, 12)
    y = np.asarray(
        model.model_function(t, _params(model), test_mode="creep", sigma_applied=50.0)
    )
    result = model.fit_bayesian(
        t,
        y * (1 + 0.01 * np.random.default_rng(0).standard_normal(len(y))),
        test_mode="creep",
        sigma_applied=50.0,
        num_warmup=3,
        num_samples=3,
        num_chains=1,
        seed=0,
    )
    assert result is not None
