"""Regression: reverse-mode gradients through the implicit (Kvaerno5) STZ solve.

Rejected trial steps used to overflow exp(|sigma|/sigma_y) / Lambda / m, giving
a non-finite cotangent that made lineax raise instead of returning a gradient.
"""

import jax
import jax.numpy as jnp
import pytest

from rheojax.models.stz.conventional import STZConventional


@pytest.mark.unit
@pytest.mark.parametrize(
    "variant,mode,kw",
    [
        ("minimal", "relaxation", {"sigma_0": 1e6}),
        ("standard", "startup", {"gamma_dot": 1.0}),
        ("full", "creep", {"sigma_applied": 5e6}),
    ],
)
def test_grad_through_implicit_solve_is_finite(variant, mode, kw):
    m = STZConventional(variant=variant)
    p0 = jnp.array([m.parameters.get_value(n) for n in m.parameters.keys()])
    t = jnp.linspace(0.0, 10.0, 40)

    def loss(p):
        return jnp.sum(m.model_function(t, p, test_mode=mode, **kw))

    g = jax.grad(loss)(p0)
    assert bool(jnp.all(jnp.isfinite(g)))
