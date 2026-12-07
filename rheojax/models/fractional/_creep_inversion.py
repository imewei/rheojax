"""Creep J(t) = L^{-1}[1/(s Q(s))] and relaxation G(t) = L^{-1}[Q(s)/s].

Q(s) = s G~(s) is the closed-form modulus (G*(w) with i w -> s). Shared by the
fractional models whose J(t) or G(t) has no elementary form.
"""

from __future__ import annotations

from collections.abc import Callable

from rheojax.core.jax_config import safe_import_jax
from rheojax.utils.laplace_inversion import talbot_invert

jax, jnp = safe_import_jax()

# Smallest time inverted directly. Each t is inverted at unit time on the
# rescaled transform 1/(u Q(u/t)) (Talbot nodes |u| <~ 230), so s = u/t stays
# below ~2e282 and Q (c <= 1e9, orders <= 1, tau <= 1e6) stays finite.
CREEP_T_LO = 1e-280


def pow_t(t: jnp.ndarray, p) -> jnp.ndarray:
    """``t**p`` for ``t >= 0`` with its exact limit at ``t = 0``, gradient-safe.

    The limit is 0 for p > 0 and 1 for p == 0 (a constant term), so closed-form
    creep laws give the true J(0) instead of J at a clamped floor time, which
    at small orders is far from J(0) (1e-12**0.001 ~ 0.97). For p < 0 (a
    non-passive t -> 0 divergence) t = 0 is evaluated at t = 1e-12 so values
    and gradients stay finite.
    """
    t = jnp.asarray(t, dtype=jnp.float64)
    pos = t > 0.0
    t_pos = jnp.where(pos, t, 1.0)  # double-where: no 0**p / log(0) in the grad
    divergent = jnp.power(1e-12, jnp.minimum(p, 0.0))
    at_zero = jnp.where(p == 0.0, 1.0, jnp.where(p > 0.0, 0.0, divergent))
    return jnp.where(pos, jnp.power(t_pos, p), at_zero)


def creep_from_modulus(
    Q: Callable[[jnp.ndarray], jnp.ndarray], t: jnp.ndarray
) -> jnp.ndarray:
    """J(t) for any-shaped ``t``; J = 0 for t <= 0 (no instantaneous spring).

    For 0 < t < CREEP_T_LO the inverted J(CREEP_T_LO) is continued with its
    local power-law slope (J ~ t^m as t -> 0), so J -> 0 instead of flooring.
    """
    t = jnp.asarray(t, dtype=jnp.float64)
    tf = t.ravel()

    def invert_one(tt):
        return talbot_invert(lambda u: 1.0 / (u * Q(u / tt)), jnp.ones(1))[0]

    t_eval = jnp.maximum(tf, CREEP_T_LO)
    probes = jnp.array([CREEP_T_LO, 10.0 * CREEP_T_LO])
    J_all = jax.vmap(invert_one)(jnp.concatenate([t_eval, probes]))
    J_direct, J_lo, J_hi = J_all[:-2], J_all[-2], J_all[-1]

    slope = jnp.log(J_hi / J_lo) / jnp.log(10.0)
    t_small = jnp.where(tf > 0.0, tf, CREEP_T_LO)  # safe for the dead branches
    J_tail = J_lo * jnp.power(jnp.minimum(t_small / CREEP_T_LO, 1.0), slope)

    J = jnp.where(tf >= CREEP_T_LO, J_direct, jnp.where(tf > 0.0, J_tail, 0.0))
    return J.reshape(t.shape)


def relaxation_from_modulus(
    Q: Callable[[jnp.ndarray], jnp.ndarray], t: jnp.ndarray, G0
) -> jnp.ndarray:
    """G(t) for any-shaped ``t``; G = ``G0`` (the instantaneous modulus) at t <= 0.

    Each t is inverted at unit time on the rescaled transform Q(u/t)/u.
    shortcut: 0 < t < CREEP_T_LO uses G(CREEP_T_LO); exact unless the
    approach to G0 is slower than any power of t (orders ~0).
    """
    t = jnp.asarray(t, dtype=jnp.float64)
    tf = t.ravel()

    def invert_one(tt):
        return talbot_invert(lambda u: Q(u / tt) / u, jnp.ones(1))[0]

    G = jax.vmap(invert_one)(jnp.maximum(tf, CREEP_T_LO))
    # G(t) of a passive model is completely monotone (>= 0); Talbot's round-off
    # floor (~1e-20 G0) can dip below 0 where G is exponentially small.
    G = jnp.maximum(G, 0.0)
    return jnp.where(tf > 0.0, G, G0).reshape(t.shape)
