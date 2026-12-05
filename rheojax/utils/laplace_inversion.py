"""Numerical Laplace inversion on a fixed Talbot contour (JAX, jit-safe).

Abate & Valko (2004), "Multi-precision Laplace transform inversion", fixed
Talbot method. The contour scales with t, so one call covers many decades of
time, and the node count is static, so the function is jit- and grad-safe.
Round-off grows roughly like eps*exp(0.4*n_nodes), so more nodes are worse in
double precision: for the power-law creep transform used here 24 nodes agree
with 16 to 40 nodes to 1e-11 over t = 1e-6..1e6 and reproduce J = t exactly to
1e-13, while 64 nodes lose about 1e-7.
"""

from __future__ import annotations

from collections.abc import Callable

from rheojax.core.jax_config import safe_import_jax

jax, jnp = safe_import_jax()


def talbot_invert(
    F: Callable[[jnp.ndarray], jnp.ndarray], t: jnp.ndarray, n_nodes: int = 24
) -> jnp.ndarray:
    """Invert ``F(s)`` at times ``t > 0``.

    Args:
        F: Laplace-domain function, vectorized over complex ``s`` of any shape.
        t: Positive times, 1-D.
        n_nodes: Number of contour nodes (static).

    Returns:
        Real array ``f(t)`` with the shape of ``t``.
    """
    t = jnp.asarray(t, dtype=jnp.float64)
    theta = jnp.arange(1, n_nodes) * jnp.pi / n_nodes
    cot = 1.0 / jnp.tan(theta)
    sigma = theta + (theta * cot - 1.0) * cot
    r = 2.0 * n_nodes / (5.0 * t)  # (n_t,)
    s = r[:, None] * theta[None, :] * (cot[None, :] + 1j)
    head = 0.5 * F(r.astype(jnp.complex128)) * jnp.exp(r * t)
    body = jnp.sum(
        jnp.real(jnp.exp(t[:, None] * s) * F(s) * (1.0 + 1j * sigma[None, :])),
        axis=1,
    )
    return (r / n_nodes) * (jnp.real(head) + body)
