"""Creep gradients must be finite (Bell breakage, eta_s = 0 default)."""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.tnt import (
    TNTCates,
    TNTLoopBridge,
    TNTMultiSpecies,
    TNTSingleMode,
)

jax, jnp = safe_import_jax()


@pytest.mark.parametrize(
    "make",
    [
        lambda: TNTSingleMode(breakage="bell"),
        lambda: TNTSingleMode(stress_type="fene"),
        lambda: TNTCates(),
        lambda: TNTLoopBridge(),
        lambda: TNTMultiSpecies(),
    ],
)
def test_creep_grad_finite_at_default_parameters(make):
    m = make()
    t = jnp.asarray(np.logspace(-2, 2, 30))
    p = jnp.asarray(m.parameters.get_values())

    def f(p):
        return jnp.sum(m.model_function(t, p, test_mode="creep", sigma_applied=1.0))

    g = np.asarray(jax.jit(jax.grad(f))(p))
    assert np.isfinite(g).all()
