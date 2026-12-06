"""Fixed-Talbot Laplace inversion against transforms with known inverses."""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.utils.laplace_inversion import talbot_invert

jax, jnp = safe_import_jax()
T = jnp.array([1e-6, 1e-3, 1.0, 1e2, 1e5])


@pytest.mark.smoke
def test_inverts_exponential_and_ramp():
    np.testing.assert_allclose(
        talbot_invert(lambda s: 1.0 / (s + 2.0), T),
        np.exp(-2.0 * np.asarray(T)),
        rtol=1e-9,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        talbot_invert(lambda s: 1.0 / s**2, T), np.asarray(T), rtol=1e-10
    )


@pytest.mark.smoke
def test_inverts_a_branch_cut_transform():
    # L^{-1}{ 1/(sqrt(s) + a) } = 1/sqrt(pi t) - a*exp(a^2 t)*erfc(a sqrt(t))
    from scipy.special import erfcx

    a, t = 0.7, np.array([1e-3, 0.1, 1.0, 50.0])
    got = np.asarray(talbot_invert(lambda s: 1.0 / (jnp.sqrt(s) + a), jnp.array(t)))
    exact = 1.0 / np.sqrt(np.pi * t) - a * erfcx(a * np.sqrt(t))
    np.testing.assert_allclose(got, exact, rtol=1e-8)


@pytest.mark.smoke
def test_is_differentiable():
    g = jax.grad(lambda c: talbot_invert(lambda s: c / s**2, jnp.array([2.0]))[0])(3.0)
    np.testing.assert_allclose(float(g), 2.0, rtol=1e-9)
