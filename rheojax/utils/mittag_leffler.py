r"""
JAX-compatible Mittag-Leffler function implementations.

This module provides efficient, JAX-compatible implementations of the Mittag-Leffler
function using a hybrid strategy (real z; see ``_ml_real`` for the regimes):

1. Taylor series where its 300 terms converge without cancellation
2. Fixed-Talbot inversion of s^(a-b)/(s^a + x) on the negative axis
   (0 < alpha <= 1.2) between the Taylor and asymptotic regimes
3. Asymptotic expansions for large arguments

   - Exponential expansion for positive z (Creep mode growth)
   - Inverse power law expansion plus pole terms for negative z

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

    Uses a hybrid evaluation strategy (Taylor series, fixed-Talbot Laplace
    inversion, asymptotic expansions) dispatched on x = \|z\|^(1/alpha),
    with smooth blending at the boundaries for gradient stability.
    Complex z uses the Taylor / asymptotic blend only.

    Validated envelope (real z <= 0, against 60+ digit mpmath references):
    0.001 <= alpha <= 2 and -2 <= beta <= 3, with x = \|z\|^(1/alpha) up to
    200 for alpha < 1 and up to 60 for alpha >= 1.  The error is absolute,
    <= ~1e-9 (<= ~1e-11 for beta >= 0); where E itself is exponentially small
    (alpha near 1, beta <= 1, x > 20) the relative error can reach 1e-3.

    Real z > 0 with alpha < 1 (validated for alpha in [0.001, 0.9],
    beta in {alpha, 0.5 + alpha, 1, 1 + alpha}, x in [1e-4, 650]): relative
    error <= ~1e-9.  For x > ~709 E exceeds the float64 range and the result
    saturates at e^709 ~ 8.2e307.  Complex z is not covered by this validation.
    Concrete (non-traced) alpha or beta outside the envelope, or concrete
    positive z where E saturates, log a warning.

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
        if np.any(np.asarray(alpha) < 1e-3):
            logger.warning(
                "Mittag-Leffler alpha below the validated range [0.001, 2]",
                alpha=alpha,
            )
    if not isinstance(beta, (jax.core.Tracer, jnp.ndarray)):
        b_np = np.asarray(beta)
        if np.any((b_np < -2.0) | (b_np > 3.0)):
            logger.warning(
                "Mittag-Leffler beta outside the validated range [-2, 3]",
                beta=beta,
            )
    if not isinstance(z, (jax.core.Tracer, jnp.ndarray)) and not isinstance(
        alpha, (jax.core.Tracer, jnp.ndarray)
    ):
        z_np = np.asarray(z)
        if np.isrealobj(z_np) and not isinstance(beta, (jax.core.Tracer, jnp.ndarray)):
            a_np, b_np = np.asarray(alpha, float), np.asarray(beta, float)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                x = np.exp(np.log(np.where(z_np > 0, z_np, 1.0)) / a_np)
                # log of the dominant term (1/a) x^(1-b) e^x, capped at 709.
                log_e = x + (1.0 - b_np) * np.log(x) - np.log(a_np)
            # x < 1 underflows log(x) to -inf, which must not read as overflow.
            if np.any((z_np > 0) & (x > 1.0) & (log_e > 709.0)):
                logger.warning(
                    "Mittag-Leffler positive z: E exceeds the float64 range "
                    "and is saturated",
                    alpha=alpha,
                    beta=beta,
                )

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


@jax.custom_jvp
def _rgamma_pole_slope(g):
    """Zero, with the derivative of 1/Gamma(g) at its poles.

    The Taylor terms use gammaln, which has no finite value or slope at
    g = -n; there 1/Gamma(g) = 0 but d/dg 1/Gamma(g) = (-1)^n n!.  Adding
    z^k * _rgamma_pole_slope(a*k + b) restores the d/da and d/db terms
    without changing the value.
    """
    return jnp.zeros_like(g)


@_rgamma_pole_slope.defjvp
def _rgamma_pole_slope_jvp(primals, tangents):
    (g,), (g_dot,) = primals, tangents
    pole = (g <= 0.0) & (g == jnp.round(g))
    n = jnp.where(pole, -jnp.round(g), 0.0)
    slope = jnp.where(n % 2 == 0, 1.0, -1.0) * jnp.exp(
        jax.scipy.special.gammaln(n + 1.0)
    )
    return jnp.zeros_like(g), jnp.where(pole, slope, 0.0) * g_dot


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
    # 1/Gamma vanishes at the poles a*k + b = 0, -1, ...; evaluate gammaln at a
    # safe point there so its derivative stays finite, and zero the term below.
    g_raw = alpha * k + beta
    at_pole = (g_raw <= 0.0) & (g_raw == jnp.round(g_raw))
    g_arg = jnp.where(at_pole, 1.0, g_raw)
    log_abs_terms = jnp.where(k == 0, 0.0, k * log_abs_z) - jax.scipy.special.gammaln(
        g_arg
    )

    # Clamp to avoid exp overflow, then exponentiate once.
    abs_terms = jnp.exp(jnp.minimum(log_abs_terms, 700.0))

    # Zero out when z ≈ 0 and k > 0 (z^k → 0, but log-space gives artefacts)
    abs_terms = jnp.where((k > 0) & (abs_z < 1e-300), 0.0, abs_terms)
    # gammaln(g_arg = 1) = 0, so at the poles abs_terms is |z|^k (used below).
    abs_zpow_pole = abs_terms
    abs_terms = jnp.where(at_pole, 0.0, abs_terms)

    # R11-ML-001: Zero out negligible terms to avoid unnecessary computation
    max_term = jnp.max(abs_terms)
    threshold = jnp.maximum(1e-30 * max_term, 1e-300)
    abs_terms = jnp.where(abs_terms < threshold, 0.0, abs_terms)

    # Sign: z^k = |z|^k for z >= 0,  (-1)^k |z|^k for z < 0.
    # Fused sign computation — no separate neg_sign variable.
    sign = jnp.where(z >= 0, 1.0, jnp.where(k % 2 == 0, 1.0, -1.0))
    # gammaln drops the sign of Gamma for negative non-integer a*k + b.
    pole_part = jnp.sum(sign * abs_zpow_pole * _rgamma_pole_slope(g_raw))
    sign = sign * jax.scipy.special.gammasgn(g_arg)

    # At z = 0 the log-space terms carry no z-derivative; supply the k = 1 term
    # dE/dz(0) = 1/Gamma(a + b) without changing the value.
    g1 = alpha + beta
    g1_pole = (g1 <= 0.0) & (g1 == jnp.round(g1))
    g1_safe = jnp.where(g1_pole, 1.0, g1)
    rg1 = jnp.where(
        g1_pole,
        0.0,
        jax.scipy.special.gammasgn(g1_safe)
        * jnp.exp(-jax.scipy.special.gammaln(g1_safe)),
    )
    origin = jnp.where(abs_z < 1e-300, (z - jax.lax.stop_gradient(z)) * rg1, 0.0)
    return jnp.sum(sign * abs_terms) + pole_part + origin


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
    # Clip z^(1/alpha) at 700 in log space: the final exp() overflows beyond
    # it, and an inf z_root would make the gradient NaN.
    z_root_clipped = jnp.exp(jnp.minimum(inv_alpha * log_z, np.log(700.0)))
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
    # Reduce the argument first so sin(pi x) is exactly 0 at the poles
    # (non-positive integers); sin(pi * x) itself leaves ~1e-16 * x there.
    x_r = jnp.where(is_reflection, x, 0.0)
    n = jnp.round(x_r)
    sin_val = jnp.sin(jnp.pi * (x_r - n)) * jnp.where(n % 2 == 0, 1.0, -1.0)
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


# Fixed Talbot contour (Abate & Valko 2004) for t = 1, see laplace_inversion.py.
# Nodes are static, so s^alpha is computed once per (alpha, beta) and shared by
# every z.  Measured against mpmath: absolute error <= ~6e-12 for
# 0.001 <= alpha < 1 and x = |z|^(1/alpha) up to 200, <= ~2e-12 for
# 1 <= alpha <= 1.2 and x up to 32.
_TAL_N = 24
_tal_theta = np.arange(1, _TAL_N) * np.pi / _TAL_N
_tal_cot = 1.0 / np.tan(_tal_theta)
_TAL_R = 2.0 * _TAL_N / 5.0
_tal_s = _TAL_R * _tal_theta * (_tal_cot + 1j)
_TAL_LOG_S = jnp.asarray(np.log(_tal_s))
_TAL_W = jnp.asarray(
    np.exp(_tal_s)
    * (1.0 + 1j * (_tal_theta + (_tal_theta * _tal_cot - 1.0) * _tal_cot))
)


def _ml_talbot(z, alpha, beta):
    """E_{a,b}(z), real z, 0 < a <= 2: invert s^(a-b)/(s^a - z) at t = 1.

    Besides the branch cut on the negative real axis, which the contour
    avoids, the transform has poles with residue p^(1-b)/a: for z < 0 and
    a > 1 at p = |z|^(1/a) e^{+-i pi/a}, for z > 0 (any a < 2) at the real
    p = z^(1/a).  They are subtracted before the inversion and their exact
    inverse, (1/a) p^(1-b) e^p each, is added back, so poles close to the
    contour cost no accuracy.  For z < 0 the subtraction is phased in over
    1.02 < a < 1.05: at a = 1 the poles sit on the branch cut, and up to
    a = 1.2 the plain inversion is already accurate.
    """
    a = jnp.minimum(alpha, 2.0)
    pos = z > 0.0
    x = jnp.abs(z)
    s_a = jnp.exp(a * _TAL_LOG_S)
    s_ab = jnp.exp((a - beta) * _TAL_LOG_S)
    body_f = _TAL_W * s_ab / (s_a - z)

    # Near the origin (|z| < 1) the poles are far inside the contour and the
    # residue p^(1-b) can overflow, so the subtraction is phased out there.
    log_x = jnp.log(jnp.maximum(x, 1e-300))
    # For z > 0 the phase-out is on the pole p = z^(1/a) itself, which for
    # small a is exponentially close to 0 although z is not.
    w_sub = jnp.where(
        pos,
        _step(log_x / a, np.log(0.5), 0.0),
        _step(a, 1.02, 1.05) * _step(log_x, np.log(0.5), 0.0),
    )
    # guard: no poles on the principal sheet for z < 0 and a < 1
    a_p = jnp.where(pos, a, jnp.maximum(a, 1.02))
    log_p = jnp.where(
        pos,
        jnp.maximum(log_x / a_p, np.log(0.5)),
        jnp.log(jnp.maximum(x, 0.5)) / a_p + 1j * jnp.pi / a_p,
    )
    p = jnp.exp(log_p)
    # The real pole is written as a conjugate pair of half residues.
    log_res = (1.0 - beta) * log_p - jnp.log(a_p) - jnp.where(pos, np.log(2.0), 0.0)
    res = w_sub * jnp.exp(log_res)

    def g(s):  # transform minus the subtracted poles
        log_s = jnp.log(s)
        f = jnp.exp((a - beta) * log_s) / (jnp.exp(a * log_s) - z)
        return f - res / (s - p) - jnp.conj(res) / (s - jnp.conj(p))

    # Head term g(R).  When the real pole lies within 0.025 of R, g(R) is
    # the mean over a circle of radius 0.05 (g is real on the real axis, so
    # 3 points give the 4-point rule; error ~(0.05/R)^4).
    near_r = pos & (jnp.abs(jnp.real(p) - _TAL_R) < 0.025)
    rho = jnp.where(near_r, 0.05, 0.0)
    head = 0.25 * jnp.real(g(_TAL_R + rho) + g(_TAL_R - rho)) + 0.5 * jnp.real(
        g(_TAL_R + 1j * rho)
    )
    s_nodes = jnp.exp(_TAL_LOG_S)
    body = jnp.sum(
        jnp.real(
            body_f
            - _TAL_W * (res / (s_nodes - p) + jnp.conj(res) / (s_nodes - jnp.conj(p)))
        )
    )
    head = 0.5 * np.exp(_TAL_R) * head
    # 2 res e^p in log space (Re p reaches z^(1/a) on the positive axis),
    # capped below overflow so neither the value nor its gradient is inf.
    log_back = log_res + p + np.log(2.0)
    back = jnp.exp(jnp.minimum(jnp.real(log_back), 709.0) + 1j * jnp.imag(log_back))
    return (_TAL_R / _TAL_N) * (head + body) + w_sub * jnp.real(back)


def _ml_neg_poles(x, alpha, beta):
    r"""Pole contribution to E_{a,b}(-x) for 0.9 <= a <= 2.

    The poles of s^(a-b)/(s^a + x) at s = x^(1/a) e^{\pm i\pi/a} lie on the
    principal sheet for a > 1 and add (1/a) s^(1-b) e^s each.  At a = 1 they
    sit on the Stokes line of the algebraic series and count half; the
    transition (to zero for a < 1) uses Berry's error-function multiplier,
    which gives exact
    endpoints: e^{-x} (a=b=1), (1-e^{-x})/x (a=1, b=2), cos sqrt(x) (a=2, b=1).
    """
    a = jnp.clip(alpha, 0.9, 2.0)  # guard: Re s > 0 (overflow) for a < 2/3
    # Beyond r = e^700 the term is e^(r cos(pi/a)) = 0 (|z| < 1.8e308 keeps
    # r < e^355 at a = 2, where cos(pi/a) = 0); the cap keeps r finite.
    log_r = jnp.minimum(jnp.log(jnp.maximum(x, 1e-300)) / a, 700.0)
    r = jnp.exp(log_r)
    log_s = log_r + 1j * (jnp.pi / a)
    s = jnp.exp(log_s)
    term = jnp.exp((1.0 - beta) * log_s + s)
    th = jnp.pi * (1.0 - 1.0 / a)
    sig = jnp.sqrt(r / 2.0) * jnp.sin(th) / jnp.sqrt(jnp.maximum(jnp.cos(th), 1e-30))
    mult = 0.5 * jax.scipy.special.erfc(-sig)
    return (2.0 / a) * mult * jnp.real(term)


def _step(t, lo, hi):
    """C1 smoothstep: 0 for t <= lo, 1 for t >= hi."""
    u = jnp.clip((t - lo) / (hi - lo), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


# Real-axis regime boundaries in x = |z|^(1/alpha) (natural logs).
_LN_TAY_HI = (np.log(4.0), np.log(5.0))  # negative z: Taylor -> Talbot
_LN_ASY = (np.log(26.0), np.log(30.0))  # negative z: Talbot -> asymptotic
_LN_TAL_MAX = np.log(40.0)  # Talbot input cap for a > 1 (asymptotic beyond 30)
_LN_POS_GE1 = (np.log(20.0), np.log(22.0))  # alpha >= 1, z > 0
_LN_POS_MAX = np.log(800.0)  # z > 0 Talbot input cap: E overflows beyond x ~ 710
# Last series term exp(L): blend away from the series while L in (-45, -35).
_TAY_TAIL = (35.0, 45.0)


def _ml_real(z, alpha, beta):
    """E_{a,b}(z) for scalar real z.

    Negative axis: Taylor where its 300 terms converge and x <= 4, the
    asymptotic series (plus the pole terms for a >= 0.9) for x >= 30 once it
    reaches its optimal truncation, Talbot inversion everywhere else.
    Positive axis: a >= 1 keeps Taylor up to x = 20 (all terms positive),
    then the exponential asymptote; a < 1 uses the negative-axis Taylor
    criterion and Talbot (with the real pole subtracted) elsewhere.
    Blends are C1 smoothsteps over windows where both sides are accurate.
    """
    lt1 = alpha < 1.0
    neg = z < 0.0
    log_az = jnp.log(jnp.maximum(jnp.abs(z), 1e-300))
    ln_x = log_az / alpha

    # Taylor, input clamped to the region where its weight can be non-zero.
    z_pos_hi = jnp.exp(alpha * jnp.where(lt1, _LN_TAY_HI[1], _LN_POS_GE1[1]))
    z_tay = jnp.where(
        neg,
        jnp.maximum(z, -jnp.exp(alpha * _LN_TAY_HI[1])),
        jnp.minimum(z, z_pos_hi),
    )
    val_tay = _ml_taylor(z_tay, alpha, beta)
    log_tail = 299.0 * jnp.log(jnp.maximum(jnp.abs(z_tay), 1e-300)) - (
        jax.scipy.special.gammaln(jnp.maximum(299.0 * alpha + beta, 0.5))
    )
    w_conv = _step(-log_tail, *_TAY_TAIL)

    # Negative-axis asymptotic series (input clamped into its region).
    x_asy = jnp.maximum(jnp.abs(z), jnp.exp(alpha * _LN_ASY[0]))
    val_asy = _ml_asymptotic_neg(-x_asy, alpha, beta) + jnp.where(
        alpha >= 0.9, _ml_neg_poles(x_asy, alpha, beta), 0.0
    )

    # The 200-term asymptotic series is usable once it reaches its optimal
    # truncation index x/a, or once its last term is negligible (small a,
    # |z| well above 1); otherwise Talbot covers every x.
    x_tal_max = jnp.where(alpha > 1.0, jnp.exp(alpha * _LN_TAL_MAX), 1e100)
    z_tal = jnp.where(
        neg,
        -jnp.minimum(jnp.abs(z), x_tal_max),
        jnp.minimum(z, jnp.exp(alpha * _LN_POS_MAX)),
    )
    val_tal = _ml_talbot(z_tal, alpha, beta)
    log_last = jax.scipy.special.gammaln(
        jnp.maximum(1.0 + 200.0 * alpha - beta, 0.5)
    ) - 200.0 * (jnp.log(x_asy))
    w_asy_ok = 1.0 - (1.0 - _step(-log_last, *_TAY_TAIL)) * _step(
        ln_x - jnp.log(alpha), np.log(150.0), np.log(200.0)
    )
    w_tay_t = w_conv * (1.0 - _step(ln_x, *_LN_TAY_HI))
    w_asy_t = _step(ln_x, *_LN_ASY) * w_asy_ok
    val_neg = w_asy_t * val_asy + (1.0 - w_asy_t) * (
        w_tay_t * val_tay + (1.0 - w_tay_t) * val_tal
    )

    # Positive axis.  a < 1: same Taylor/Talbot split as the negative axis
    # (the Talbot inversion carries the exponential pole term exactly).
    pos_lt1 = w_tay_t * val_tay + (1.0 - w_tay_t) * val_tal
    val_apos = _ml_asymptotic_pos(jnp.maximum(z, 1.0), alpha, beta)
    w_pos_ge1 = _step(ln_x, *_LN_POS_GE1)
    pos_ge1 = (1.0 - w_pos_ge1) * val_tay + w_pos_ge1 * val_apos
    val_pos = jnp.where(lt1, pos_lt1, pos_ge1)

    result = jnp.where(neg, val_neg, val_pos)
    # E_{1,1}(z) = exp(z): below x = 30 Taylor/Talbot are only accurate to an
    # absolute ~1e-12, i.e. not relative to exp(z); beyond it the pole term
    # gives exp(z) exactly.  The value is replaced, the derivatives (notably
    # d/d(alpha)) still come from the general evaluation.
    exact = jax.lax.stop_gradient(jnp.exp(z) - result) + result
    return jnp.where(
        (alpha == 1.0) & (beta == 1.0) & (z < -8.0) & (z > -30.0), exact, result
    )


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

    if jnp.isrealobj(z_b):
        if alpha_is_scalar and beta_is_scalar:
            return jax.vmap(_ml_real, in_axes=(0, None, None))(
                z_b, a_arr.ravel()[0], b_arr.ravel()[0]
            )
        return jax.vmap(_ml_real)(z_b, a_b, b_b)

    # Complex z: original Taylor / asymptotic blend.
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

    return jax.vmap(_kernel)(z_b, a_b, b_b)


# Convenience aliases
ml_e = mittag_leffler_e
ml_e2 = mittag_leffler_e2

__all__ = [
    "mittag_leffler_e",
    "mittag_leffler_e2",
    "ml_e",
    "ml_e2",
]
