r"""
JAX-compatible Mittag-Leffler function implementations.

This module provides efficient, JAX-compatible implementations of the Mittag-Leffler
function using a hybrid strategy:

1. Taylor series for small arguments (\|z\| < 8)
2. Asymptotic expansions for large arguments (\|z\| > 8)

   - Exponential expansion for positive z (Creep mode growth)
   - Inverse power law expansion for negative z (Relaxation mode decay)

This approach avoids the numerical instability of Padé approximations near alpha=beta
and correctly models the exponential growth for positive arguments.

References
----------
- R. Garrappa, Numerical evaluation of two and three parameter Mittag-Leffler
  functions, SIAM Journal of Numerical Analysis, 2015, 53(3), 1350-1369
- Haubold, H. J., Mathai, A. M., & Saxena, R. K. (2011). Mittag-Leffler functions
  and their applications. Journal of applied mathematics, 2011.
"""

import numpy as np

from rheojax.core.jax_config import safe_import_jax
from rheojax.logging import get_logger

logger = get_logger(__name__)

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()
jax_gamma = jax.scipy.special.gamma

# ML-CONST: Module-level constant for Taylor iteration indices.
# Hoisted out of _ml_taylor to avoid re-materializing the array on every call
# (which happens once per vmapped element when using vmap over z).
# NOTE: safe_import_jax() on line 30 ensures float64 is enabled before this
# array is created.  Do not reorder imports above this line.
_ML_TAYLOR_K = jnp.arange(300, dtype=jnp.float64)


def mittag_leffler_e(z: float | jnp.ndarray, alpha: float) -> float | jnp.ndarray:
    """
    One-parameter Mittag-Leffler function E_α(z).

    E_α(z) = E_{α,1}(z)

    Parameters
    ----------
    z : float or jnp.ndarray
        Argument(s) of the Mittag-Leffler function.
    alpha : float
        Order parameter, must be real and positive (0 < alpha <= 2).

    Returns
    -------
    float or jnp.ndarray
        Value(s) of E_α(z).
    """
    # Validate alpha when not traced (static values only)
    if not isinstance(alpha, (jax.core.Tracer, jnp.ndarray)):
        if not np.all((np.asarray(alpha) > 0) & (np.asarray(alpha) <= 2)):
            logger.error(
                "Invalid alpha parameter for Mittag-Leffler function",
                alpha=alpha,
                valid_range="(0, 2]",
            )
            raise ValueError(f"alpha must satisfy 0 < alpha <= 2, got alpha={alpha}")

    return mittag_leffler_e2(z, alpha, beta=1.0)


def mittag_leffler_e2(
    z: float | jnp.ndarray, alpha: float, beta: float
) -> float | jnp.ndarray:
    r"""
    Two-parameter Mittag-Leffler function E_{α,β}(z).

    Uses a hybrid evaluation strategy:

    - \|z\| <= 8: Taylor Series (Kahan summation)
    - z > 8: Positive Asymptotic Expansion (Exponential growth)
    - z < -8: Negative Asymptotic Expansion (Algebraic decay)
    - Smooth blending at boundaries for gradient stability.

    Parameters
    ----------
    z : float or jnp.ndarray
        Argument(s) of the Mittag-Leffler function.
    alpha : float
        First parameter (0 < alpha <= 2).
    beta : float
        Second parameter.

    Returns
    -------
    float or jnp.ndarray
        Value(s) of E_{α,β}(z).
    """
    # Validate alpha when not traced (static values only).  This wrapper is
    # deliberately NOT jitted: under @jax.jit alpha is always a tracer, which
    # silently skipped the check.  Tracers/arrays pass through to the kernel.
    if not isinstance(alpha, (jax.core.Tracer, jnp.ndarray)):
        if not np.all((np.asarray(alpha) > 0) & (np.asarray(alpha) <= 2)):
            logger.error(
                "Invalid alpha parameter for Mittag-Leffler function",
                alpha=alpha,
                beta=beta,
                valid_range="(0, 2]",
            )
            raise ValueError(f"alpha must satisfy 0 < alpha <= 2, got alpha={alpha}")

    return _mittag_leffler_e2_jit(z, alpha, beta)


@jax.jit
def _mittag_leffler_e2_jit(
    z: float | jnp.ndarray, alpha: float, beta: float
) -> float | jnp.ndarray:
    """Jitted kernel behind :func:`mittag_leffler_e2` (no argument validation)."""
    # Convert scalar to array for consistency
    z_arr = jnp.asarray(z)
    # Array alpha/beta broadcast against z (shapes are static under jit).
    if jnp.ndim(alpha) > 0 or jnp.ndim(beta) > 0:
        z_arr, alpha, beta = jnp.broadcast_arrays(
            z_arr, jnp.asarray(alpha), jnp.asarray(beta)
        )
    is_scalar = z_arr.ndim == 0
    z_shape = z_arr.shape
    # The vectorised kernel is 1-D; flatten N-d input and restore the shape.
    z_arr = jnp.atleast_1d(z_arr).ravel()
    if jnp.ndim(alpha) > 0:
        alpha = jnp.asarray(alpha).ravel()
    if jnp.ndim(beta) > 0:
        beta = jnp.asarray(beta).ravel()

    # Use float64 for precision
    z_f64 = (
        z_arr.astype(jnp.float64)
        if jnp.isrealobj(z_arr)
        else z_arr.astype(jnp.complex128)
    )

    # Vectorized computation
    result = _mittag_leffler_hybrid(z_f64, alpha, beta)

    # Cast back to original dtype if needed (e.g. if input was float32)
    if jnp.issubdtype(z_arr.dtype, jnp.floating):
        result = result.astype(z_arr.dtype)

    if is_scalar:
        return result[0]
    return result.reshape(z_shape)


def _ml_taylor(z, alpha, beta, n_iter=300):
    r"""Taylor series: E_{a,b}(z) = \sum_{k=0}^{N} z^k / \Gamma(a k + b).

    For real z, uses vectorized log-space computation via ``gammaln`` to ensure
    clean JAX gradients (the ``fori_loop`` overflow clamp produced inf in the
    unused ``jnp.where`` branch, corrupting the backward pass — see KRN-011).

    For complex z, falls back to iterative Kahan summation with overflow clamp
    (gradient w.r.t. complex z is not required by current use cases).
    """
    if jnp.iscomplexobj(z):
        return _ml_taylor_complex(z, alpha, beta, n_iter)

    # --- Real z: vectorized log-space computation ---
    # ML-CONST: reuse the module-level arange; slice to n_iter if caller passes
    # a value smaller than 300 (rare, but preserves the original API contract).
    k = _ML_TAYLOR_K if n_iter == 300 else jnp.arange(n_iter, dtype=jnp.float64)

    # ML-02: Fuse intermediate allocations.
    # Compute log|z^k| directly without a separate safe_abs_z variable.
    abs_z = jnp.abs(z)
    log_abs_z = jnp.log(jnp.maximum(abs_z, 1e-300))

    # log|term_k| = k*log|z| - gammaln(a*k + b), k=0 → log_zpow=0
    # Fused into a single expression: avoids separate log_zpow and log_gamma arrays.
    log_abs_terms = jnp.where(k == 0, 0.0, k * log_abs_z) - jax.scipy.special.gammaln(
        alpha * k + beta
    )

    # Clamp to avoid exp overflow, then exponentiate once.
    abs_terms = jnp.exp(jnp.minimum(log_abs_terms, 700.0))

    # Zero out when z ≈ 0 and k > 0 (z^k → 0, but log-space gives artefacts)
    abs_terms = jnp.where((k > 0) & (abs_z < 1e-300), 0.0, abs_terms)

    # R11-ML-001: Zero out negligible terms to avoid unnecessary computation
    max_term = jnp.max(abs_terms)
    threshold = jnp.maximum(1e-30 * max_term, 1e-300)
    abs_terms = jnp.where(abs_terms < threshold, 0.0, abs_terms)

    # Sign: z^k = |z|^k for z >= 0,  (-1)^k |z|^k for z < 0.
    # Fused sign computation — no separate neg_sign variable.
    sign = jnp.where(z >= 0, 1.0, jnp.where(k % 2 == 0, 1.0, -1.0))

    return jnp.sum(sign * abs_terms)


def _ml_taylor_complex(z, alpha, beta, n_iter=300):
    """Iterative Taylor series for complex z (Kahan summation + overflow clamp)."""

    def body(k, state):
        sum_val, c_val, z_pow = state

        term = z_pow / jax_gamma(alpha * k + beta)

        # Kahan summation step
        y = term - c_val
        t = sum_val + y
        c_new = (t - sum_val) - y
        sum_new = t

        # Update z_power with overflow clamp (KRN-011)
        z_pow_raw = z_pow * z
        abs_val = jnp.abs(z_pow_raw)
        scale = jnp.where(abs_val > 1e300, 1e300 / jnp.maximum(abs_val, 1e-300), 1.0)
        z_pow_new = z_pow_raw * scale

        return sum_new, c_new, z_pow_new

    init_state = (jnp.zeros_like(z), jnp.zeros_like(z), jnp.ones_like(z))
    total, _, _ = jax.lax.fori_loop(0, n_iter, body, init_state)
    return total


def _ml_asymptotic_pos(z, alpha, beta):
    """
    Asymptotic expansion for large positive z (Creep mode).
    E_{a,b}(z) ~ (1/a) * z^((1-b)/a) * exp(z^(1/a))

    KRN-005: Uses log-space evaluation with overflow cap to prevent inf
    for small alpha (< 0.5) at moderate z values.
    """
    inv_alpha = 1.0 / alpha
    log_z = jnp.log(jnp.maximum(z, 1e-30))
    # z_root = z^(1/alpha) is the argument of the exp() term itself (not its
    # log) — the previous code added log(z^(1/alpha)) = log(z)/alpha into
    # log_result, which computes z^((2-beta)/alpha) instead of
    # z^((1-beta)/alpha) * exp(z^(1/alpha)), silently dropping the dominant
    # exponential growth term.
    z_root = jnp.exp(inv_alpha * log_z)
    # Clip before the final exp() below to avoid overflow (float64 max
    # exponent ~709), matching the original overflow-avoidance intent.
    z_root_clipped = jnp.minimum(z_root, 700.0)
    log_power = (1.0 - beta) * inv_alpha * log_z
    log_prefactor = jnp.log(inv_alpha) + log_power
    log_result = log_prefactor + z_root_clipped
    log_result = jnp.minimum(log_result, 709.0)
    return jnp.exp(log_result)


def _safe_rgamma(x):
    """Compute 1/Gamma(x) safely, returning 0 at poles (negative integers).

    Uses "safe-where" pattern (guarded inputs, no lax.cond) so that JAX
    auto-diff produces finite gradients in BOTH branches even though only
    one branch's value is selected.  Ref: DLMF 5.2 — 1/Γ(z).

    For x < 0.5  (reflection):  1/Γ(z) = sin(πz) · Γ(1−z) / π
        Since z < 0.5 ⟹ 1−z > 0.5, Γ(1−z) has no poles.
    For x ≥ 0.5 (standard):  1/Γ(z) directly, no poles for z > 0.
    """
    is_reflection = x < 0.5

    # --- Standard branch: 1/Gamma(x) for x >= 0.5 ---
    # Guard: when reflection is active, use x=1.0 (safe) to avoid NaN grads
    x_std = jnp.where(is_reflection, 1.0, x)
    x_std = jnp.clip(x_std, 1e-10, 170.0)
    g_std = jax_gamma(x_std)
    val_std = 1.0 / jnp.maximum(g_std, 1e-300)

    # --- Reflection branch: sin(πz) * Gamma(1-z) / π for x < 0.5 ---
    # Guard: when standard is active, use refl_arg=1.0 (safe) to avoid NaN grads
    refl_arg = jnp.where(is_reflection, 1.0 - x, 1.0)
    refl_arg = jnp.clip(refl_arg, 0.5, 170.0)  # 1-x > 0.5 when x < 0.5
    g_refl = jax_gamma(refl_arg)
    sin_val = jnp.sin(jnp.pi * jnp.where(is_reflection, x, 0.0))
    val_refl = sin_val * g_refl / jnp.pi

    return jnp.where(is_reflection, val_refl, val_std)


def _ml_asymptotic_neg(z, alpha, beta, n_terms=200):
    """
    Asymptotic expansion for large negative z (Relaxation mode).
    E_{a,b}(z) ~ - sum_{k=1}^N z^(-k) / Gamma(beta - alpha*k)

    ML-03: Precompute all gamma_args as a vector, then apply vmap(_safe_rgamma)
    once and do a single vectorized dot product.  Eliminates the fori_loop and
    reduces the number of sequential kernel dispatches from n_terms to 1.
    """
    inv_z = 1.0 / z
    # k = 1 .. n_terms as a static vector (shape (n_terms,))
    ks = jnp.arange(1, n_terms + 1, dtype=jnp.float64)

    # Precompute all gamma arguments in one shot
    gamma_args = beta - alpha * ks  # shape (n_terms,)

    # Vectorised reciprocal-gamma over all 20 arguments at once
    rgamma_vals = jax.vmap(_safe_rgamma)(gamma_args)  # shape (n_terms,)

    # inv_z^k = exp(k * log(inv_z)) — more numerically stable than pow iteration
    # inv_z is a scalar (negative, so take absolute value first then restore sign)
    # Note: z < 0 and k is integer → sign of inv_z^k follows (-1)^k
    abs_inv_z = jnp.abs(inv_z)
    pow_abs = jnp.exp(ks * jnp.log(jnp.maximum(abs_inv_z, 1e-300)))
    inv_z_pow = jnp.where(ks % 2 == 0, pow_abs, -pow_abs)  # restores sign of inv_z^k

    # Signed terms and sum; series is -sum(...)
    terms = inv_z_pow * rgamma_vals
    # The expansion is asymptotic: terms shrink while (alpha*k)^alpha < |z| and
    # then grow factorially.  Truncate at the smallest term, k_opt = |z|^(1/a)/a
    # (error ~ exp(-|z|^(1/a))); summing past it corrupts small-alpha results.
    k_opt = jnp.minimum(
        jnp.exp(jnp.minimum(inv_alpha_log(alpha, abs_inv_z), 30.0)), 1e6
    )
    terms = jnp.where(ks <= jnp.maximum(k_opt, 1.0), terms, 0.0)
    return -jnp.sum(terms)


def inv_alpha_log(alpha, abs_inv_z):
    """log(|z|^(1/alpha) / alpha) for the optimal truncation index."""
    return -jnp.log(jnp.maximum(abs_inv_z, 1e-300)) / alpha - jnp.log(alpha)


# Crossover between Taylor and asymptotic series on the negative axis, in terms
# of x = |z|^(1/alpha).  Taylor loses ~exp(x) of relative precision to
# cancellation while the optimally truncated asymptotic series has error
# ~exp(-x); measured against an mpmath reference the two cross at x ~ 17-19
# for 0.6 <= alpha < 1 (errors ~1e-7..1e-5).  A narrow window keeps the
# blend from mixing in the less accurate branch.
# Between x=17 and x=19 the two are blended with a compactly supported
# smoothstep, so each branch has exactly zero weight outside its valid range.
_ML_CROSSOVER_X = 17.0
_ML_CUTOFF_RATIO = 19.0 / 17.0
# The 300-term Taylor series peaks near k = x/alpha and needs ~2x that many
# terms, so for alpha < ~0.2 the crossover x must shrink (x <= 80*alpha) or
# the series is truncated before convergence.  Accuracy then degrades to
# ~exp(-x) for tiny alpha, but results stay bounded and finite.
_ML_MAX_X_PER_ALPHA = 80.0


def _neg_thresholds(alpha):
    """(thresh_neg, cutoff_neg): Taylor weight is 1 above thresh, 0 below cutoff."""
    x_c = jnp.minimum(_ML_CROSSOVER_X, _ML_MAX_X_PER_ALPHA * alpha)
    return -(x_c**alpha), -((x_c * _ML_CUTOFF_RATIO) ** alpha)


def _clamp_re(z, lo):
    """max(Re z, lo) while keeping Im z (identity on z for real input)."""
    zr = jnp.real(z)
    return z + (jnp.maximum(zr, lo) - zr)


def _taylor_weight(z, thresh_neg, cutoff_neg):
    """C1 smoothstep: 0 for z <= cutoff_neg, 1 for z >= thresh_neg."""
    t = jnp.clip((jnp.real(z) - cutoff_neg) / (thresh_neg - cutoff_neg), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sigmoid_blend(x, transition, width=1.0):
    """Smooth sigmoid transition from 0 to 1 around transition point."""
    return jax.nn.sigmoid((x - transition) / width)


def _smooth_blend(val1, val2, z, threshold, width=0.5):
    """
    Smoothly blend between val1 (z < threshold) and val2 (z > threshold).

    Parameters
    ----------
    val1 : scalar
        Value for z < threshold.
    val2 : scalar
        Value for z > threshold.
    z : scalar
        Control variable.
    threshold : float
        Transition point.
    width : float
        Width of the transition region.

    Returns
    -------
    scalar
        Blended value.
    """
    weight = jax.nn.sigmoid((z - threshold) / width)
    return (1.0 - weight) * val1 + weight * val2


def _mittag_leffler_hybrid(z, alpha, beta):
    """Vectorised hybrid: replaces lax.cond-inside-vmap with jnp.where.

    ML-04: ``jax.lax.cond`` placed inside ``jax.vmap`` forces XLA to
    evaluate *both* branches for every element sequentially (it cannot
    parallelise the predicate-dependent dispatch).  For N=50 points the
    original scalar-kernel/vmap approach took ~150-900 ms on CPU.

    The fix: hoist all branch computations to array-level (one pass each)
    and select results with ``jnp.where``.  XLA can then vectorise all
    three branch evaluations simultaneously, reducing wall time by ~75x.

    The mathematical result is identical to the original implementation:
    same thresholds, same blend weights, same Taylor/asymptotic kernels.

    Thresholds & Widths
    -------------------
    WIDTH_POS=0.2  → sigmoid leakage at z=0 < 1e-17 (positive branch)
    thresh_neg     → |z|^(1/alpha) = 17 (Taylor weight 1 above it)
    cutoff_neg     → |z|^(1/alpha) = 19 (pure asymptotic below this)
    """
    THRESH_POS = 8.0
    WIDTH_POS = 0.2
    CUTOFF_POS = 10.0

    # Prepare arrays (broadcast alpha/beta for the array-alpha/array-beta path)
    z_arr = jnp.asarray(z)
    a_arr = jnp.asarray(alpha)
    b_arr = jnp.asarray(beta)
    z_b, a_b, b_b = jnp.broadcast_arrays(z_arr, a_arr, b_arr)

    # When alpha/beta are uniform scalars (99% of calls), extract the scalar
    # to let XLA hoist the per-k gammaln computation out of the z-loop.
    # When they are arrays, fall back to the per-element vmap path.
    # Decide from the ORIGINAL alpha/beta: after broadcast_arrays they always
    # take z's shape, which previously sent every array-z call down the slow path.
    alpha_is_scalar = a_arr.size == 1
    beta_is_scalar = b_arr.size == 1

    if alpha_is_scalar and beta_is_scalar:
        # --- Fast path: vectorised over z, scalar alpha/beta ---
        a_s = a_arr.ravel()[0]
        b_s = b_arr.ravel()[0]

        thresh_neg, cutoff_neg = _neg_thresholds(a_s)

        # Taylor — computed once for all z (gammaln is hoisted by XLA).  For
        # alpha < 1 clamp the input to the blend window: beyond cutoff_neg the
        # series is cancellation garbage that the blend weight cannot suppress.
        z_tay = jnp.where(a_s < 1.0, _clamp_re(z_b, cutoff_neg), z_b)
        val_taylor = jax.vmap(lambda zi: _ml_taylor(zi, a_s, b_s))(z_tay)

        # Asymptotic branches with guarded inputs
        z_pos_safe = jnp.maximum(z_b, 1.0)
        z_neg_safe = jnp.minimum(z_b, thresh_neg)
        val_pos = jax.vmap(lambda zi: _ml_asymptotic_pos(zi, a_s, b_s))(z_pos_safe)
        val_neg_raw = jax.vmap(lambda zi: _ml_asymptotic_neg(zi, a_s, b_s))(z_neg_safe)
        # For alpha >= 1 the neg asymptotic diverges; fall back to Taylor
        val_neg = jnp.where(a_s < 1.0, val_neg_raw, val_taylor)

        # Blend neg <-> taylor (left transition)
        w_neg = _taylor_weight(z_b, thresh_neg, cutoff_neg)
        blended = (1.0 - w_neg) * val_neg + w_neg * val_taylor

        # Blend blended <-> pos (right transition)
        w_pos = jax.nn.sigmoid((z_b - THRESH_POS) / WIDTH_POS)
        result = (1.0 - w_pos) * blended + w_pos * val_pos

        # Override with pure branches outside blend regions
        result = jnp.where(z_b > CUTOFF_POS, val_pos, result)
        result = jnp.where(z_b < cutoff_neg, val_neg, result)
        # E_{1,1}(z) = exp(z) exactly; the Taylor series cancels catastrophically
        # for large negative z (E_1(-50) was 3.6e7).  Real z only.
        if jnp.isrealobj(z_b):
            # Below z=-8 the Taylor series is already worse than ~1e-9 and decays
            # to garbage; above it keep the series so d/d(alpha) is not zeroed
            # (shortcut: d/d(alpha) is 0 at exactly alpha=1 for z<-8, true value
            # is algebraically small there; use alpha<1 if it matters).
            result = jnp.where(
                (a_s == 1.0) & (b_s == 1.0) & (z_b < -8.0), jnp.exp(z_b), result
            )
        return result

    # --- Slow path: array alpha/beta — retain original per-element kernel ---
    # This path is rarely exercised (only when alpha/beta are data arrays).
    def _kernel(z_val, a_val, b_val):
        thresh_neg, cutoff_neg = _neg_thresholds(a_val)
        z_tay = jnp.where(a_val < 1.0, _clamp_re(z_val, cutoff_neg), z_val)

        def _pure_pos(_):
            return _ml_asymptotic_pos(z_val, a_val, b_val)

        def _pure_neg(_):
            val = _ml_asymptotic_neg(jnp.minimum(z_val, thresh_neg), a_val, b_val)
            val_taylor = _ml_taylor(z_tay, a_val, b_val, n_iter=300)
            return jnp.where(a_val < 1.0, val, val_taylor)

        def _blended_region(_):
            val_taylor = _ml_taylor(z_tay, a_val, b_val, n_iter=300)
            z_pos_safe = jnp.maximum(z_val, 1.0)
            val_pos = _ml_asymptotic_pos(z_pos_safe, a_val, b_val)
            z_neg_safe = jnp.minimum(z_val, thresh_neg)
            val_neg_raw = _ml_asymptotic_neg(z_neg_safe, a_val, b_val)
            val_neg = jnp.where(a_val < 1.0, val_neg_raw, val_taylor)
            w_neg = _taylor_weight(z_val, thresh_neg, cutoff_neg)
            res = (1.0 - w_neg) * val_neg + w_neg * val_taylor
            res = _smooth_blend(res, val_pos, z_val, THRESH_POS, WIDTH_POS)
            return res

        return jax.lax.cond(
            z_val > CUTOFF_POS,
            _pure_pos,
            lambda _: jax.lax.cond(
                z_val < cutoff_neg, _pure_neg, _blended_region, operand=None
            ),
            operand=None,
        )

    result = jax.vmap(_kernel)(z_b, a_b, b_b)
    # E_{1,1}(z) = exp(z) exactly (see the fast path): the Taylor series is
    # garbage for large negative z.  Real z only.
    if jnp.isrealobj(z_b):
        result = jnp.where(
            (a_b == 1.0) & (b_b == 1.0) & (z_b < -8.0), jnp.exp(z_b), result
        )
    return result


# Convenience aliases
ml_e = mittag_leffler_e
ml_e2 = mittag_leffler_e2

__all__ = [
    "mittag_leffler_e",
    "mittag_leffler_e2",
    "ml_e",
    "ml_e2",
]
