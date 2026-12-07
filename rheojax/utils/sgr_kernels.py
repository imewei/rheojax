"""
JAX-compatible SGR (Soft Glassy Rheology) kernel functions.

This module provides efficient, JAX-compatible implementations of the SGR model
kernel functions from Sollich 1998, enabling GPU-accelerated rheological modeling
of soft glassy materials including foams, emulsions, pastes, and colloidal suspensions.

The SGR model describes materials with an exponential distribution of energy traps
rho(E) ~ exp(-E), leading to characteristic power-law rheological responses that
depend on the effective noise temperature x.

Key Functions
-------------
- rho_trap(E): Exponential trap distribution (normalized probability density)
- G0(x): Equilibrium modulus integral (glass transition at x=1)
- Gp(x, z): Frequency-dependent complex modulus for oscillatory response
- Z(x, omega): Partition function for proper normalization

Physical Interpretation
----------------------
x < 1: Glass phase with yield stress (solid-like)
1 < x < 2: Power-law viscoelastic fluid with G' ~ G'' ~ omega^(x-1) (reproduced by
    the Gp kernel as omega -> 0; see Gp Notes)
x >= 2: Newtonian viscous liquid with constant viscosity

References
----------
- P. Sollich, Rheological constitutive equation for a model of soft glassy materials,
  Physical Review E, 1998, 58(1), 738-759
- P. Sollich et al., Rheology of Soft Glassy Materials, Physical Review Letters,
  1997, 78(10), 2020-2023
"""

import math
from typing import TYPE_CHECKING

import numpy as np

from rheojax.core.jax_config import safe_import_jax
from rheojax.logging import get_logger

# Safe JAX import (enforces float64)
# Float64 precision is critical for accurate numerical integration
jax, jnp = safe_import_jax()

logger = get_logger(__name__)

if TYPE_CHECKING:
    from jax import Array  # noqa: vulture

from jax.scipy.special import gammainc, gammaln  # noqa: E402

# ============================================================================
# Trap Distribution
# ============================================================================


@jax.jit
def rho_trap(E: "float | Array") -> "float | Array":
    """
    Exponential trap distribution for SGR model.

    The trap energy distribution is given by:
        rho(E) = exp(-E)  for E >= 0

    This is the canonical choice in Sollich 1998, leading to analytical
    simplifications and characteristic power-law scaling.

    Parameters
    ----------
    E : float or jnp.ndarray
        Trap energy (dimensionless). Must be non-negative.

    Returns
    -------
    float or jnp.ndarray
        Probability density rho(E). Normalized such that integral_0^inf rho(E) dE = 1.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from rheojax.utils.sgr_kernels import rho_trap
    >>>
    >>> # Single energy value
    >>> rho_trap(1.0)  # exp(-1) ≈ 0.368
    >>>
    >>> # Array of energies
    >>> E = jnp.linspace(0, 5, 50)
    >>> rho_E = rho_trap(E)

    Notes
    -----
    - Normalized: integral_0^inf exp(-E) dE = 1
    - This distribution leads to power-law rheology for 1 < x < 2
    - For E < 0, returns 0 (unphysical)
    """
    E_arr = jnp.asarray(E, dtype=jnp.float64)
    # JIT-safe: no Python-level branch on ndim; let callers handle shape
    # Ref: Sollich 1998, Eq. (3): rho(E) = exp(-E) for E >= 0
    # R8-SGR-003: clamp E for safe exp to avoid inf in jnp.where VJP
    E_safe = jnp.where(E_arr >= 0, E_arr, 0.0)
    return jnp.where(E_arr >= 0, jnp.exp(-E_safe), 0.0)


# ============================================================================
# Equilibrium Modulus G0(x)
# ============================================================================


def G0(x: "float | Array") -> "float | Array":
    """
    Equilibrium modulus for SGR model.

    Computes the dimensionless equilibrium modulus:
        G0(x) = integral_0^inf rho(E) * E * (1 - exp(-E/x)) dE

    With rho(E) = exp(-E), the integral has the closed form
        G0(x) = 1 - (x/(1+x))^2 = (1 + 2x) / (1 + x)^2,
    evaluated in the second form to avoid cancellation at large x.

    Parameters
    ----------
    x : float or jnp.ndarray
        Effective noise temperature. Must be positive.

    Returns
    -------
    float or jnp.ndarray
        Equilibrium modulus G0(x) (dimensionless)

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from rheojax.utils.sgr_kernels import G0
    >>>
    >>> # Glass transition region (x ≈ 1)
    >>> G0(1.0)  # Returns equilibrium modulus at glass transition
    >>>
    >>> # Power-law fluid (1 < x < 2)
    >>> G0(1.5)  # Power-law fluid region
    >>>
    >>> # Newtonian limit (x >= 2)
    >>> G0(2.0)  # Near Newtonian limit
    >>>
    >>> # Array evaluation
    >>> x_vals = jnp.array([1.2, 1.5, 1.8, 2.0])
    >>> G0_vals = G0(x_vals)

    Notes
    -----
    - Glass transition at x=1: Below this, material behaves as yield-stress solid
    - For x << 1: G0 → 1 (deeply glassy, all particles stuck in traps)
    - For x >> 1: G0 decreases (more fluid-like, easier trap hopping)
    - G0 decreases monotonically with increasing x
    - Closed form, exact to float64 rounding
    - Float64 precision critical for stability near x=1

    Physical Interpretation
    -----------------------
    G0(x) represents the fraction of elastic energy stored in the material.
    At low noise temperature (x << 1), particles are stuck in deep traps,
    giving maximum elasticity (G0 → 1). As x increases, thermal fluctuations
    enable trap hopping, reducing the elastic response (G0 decreases). The
    transition at x=1 marks the glass transition where the material changes
    from solid-like (x<1) to fluid-like (x>1) behavior.
    """
    x_arr = jnp.atleast_1d(jnp.asarray(x, dtype=jnp.float64))
    x_safe = jnp.maximum(x_arr, 1e-10)
    result = (1.0 + 2.0 * x_safe) / (1.0 + x_safe) ** 2
    # R5-JAX-001: Replace Python `if jnp.ndim(x) == 0` with unconditional
    # jnp.squeeze().  When x is scalar, atleast_1d wraps it to shape (1,) so
    # result has shape (1,); squeeze removes that dimension to restore scalar
    # output.  When x is already an array of shape (N,), result is (N,) and
    # squeeze is a no-op.  This removes the Python branch entirely, making G0()
    # safe to call inside JIT regardless of whether x is a concrete or traced value.
    return jnp.squeeze(result)


# ============================================================================
# Frequency-Dependent Modulus Gp(x, z)
# ============================================================================


# Sollich (1998) weight: with l = ln(tau/tau0) = E/x the equilibrium trap
# distribution P_eq(E) dE = (1 - 1/x) exp(-(1 - 1/x) E) dE becomes
# a*exp(-a*l) dl with a = x - 1 (normalised, NO extra factor E).  For x <= 1
# P_eq is not normalisable (glass; no equilibrium) -- a is floored at _A_MIN,
# which gives the continuous x -> 1+ limit G' -> 1, G'' -> 0 (pure elastic).
_A_MIN = 1e-6

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(16)
# Panel edges (in units of ln tau) above/below the crossover l_c = -ln(omega*tau0),
# geometrically graded so the poles of 1/(1+z^2) at l_c +- i*pi/2 are resolved.
_UP_EDGES = np.array([0.0, 2.0, 4.0, 8.0, 16.0, 32.0])


def _gauss_panels(edges: "Array") -> "tuple[Array, Array]":
    """Composite 16-point Gauss-Legendre nodes/weights for (traced) panel edges."""
    lo, hi = edges[:-1, None], edges[1:, None]
    nodes = 0.5 * (hi - lo) * _GL_NODES[None, :] + 0.5 * (hi + lo)
    weights = 0.5 * (hi - lo) * _GL_WEIGHTS[None, :]
    return nodes.ravel(), weights.ravel()


@jax.jit
def _Gp_quadrature(x: float, omega_tau0: float) -> tuple[float, float]:
    """
    G'(omega), G''(omega) in units of the modulus scale, by quadrature in ln tau.

    G*(omega) = integral_0^inf a exp(-a l) [i z e^l / (1 + i z e^l)] dl,
    a = x - 1, z = omega*tau0, tau = tau0 e^l (= tau0 exp(E/x)).

    The l-range follows the crossover l_c = max(-ln z, 0) (traced), so
    omega*tau >> 1 is always reached; the remaining tail beyond l_c + 32 is
    added analytically (G': exp(-a L); G'': O(e^-32), dropped). Below the
    quadrature, on [0, L] with L = max(l_c - 32, 0), z e^l <= e^-32 so
    1/(1 + z^2 e^2l) = 1 to O(e^-64) and the panel is integrated in closed
    form. That panel dominates G'' for x > 2 and G' for x > 3 as z -> 0.
    The local argument z e^l is formed as exp(ln z + l), so it stays finite
    down to the smallest subnormal z.

    z = 0 returns the zero-frequency limit explicitly: G'' = 0, and G' = 0
    for x > 1 (fluid) or 1 for x <= 1 (the floored glass, purely elastic).
    """
    a = jnp.maximum(x - 1.0, _A_MIN)
    is_zero = omega_tau0 <= 0.0
    z0 = jnp.where(is_zero, 1.0, omega_tau0)  # keeps both branches NaN-free
    log_z0 = jnp.log(z0)
    l_c = jnp.maximum(-log_z0, 0.0)
    L_low = jnp.maximum(l_c - _UP_EDGES[-1], 0.0)
    lower = jnp.maximum(l_c - _UP_EDGES[::-1], 0.0)  # 0 ... l_c  (5 panels)
    upper = l_c + _UP_EDGES  # l_c ... l_c + 32
    lg, w = _gauss_panels(jnp.concatenate([lower, upper[1:]]))
    z = jnp.exp(log_z0 + lg)
    weight = w * a * jnp.exp(-a * lg)
    denom = 1.0 + z * z
    G_prime = jnp.sum(weight * z * z / denom) + jnp.exp(-a * (l_c + _UP_EDGES[-1]))
    G_double_prime = jnp.sum(weight * z / denom)
    # Closed-form low-l panel: a * int_0^L z^p e^{(p - a) l} dl, p = 1 (G''), 2 (G')
    G_prime = G_prime + a * _exp_integral(2.0 * log_z0, 2.0 - a, L_low)
    G_double_prime = G_double_prime + a * _exp_integral(log_z0, 1.0 - a, L_low)
    G_prime = jnp.where(is_zero, jnp.where(x > 1.0, 0.0, 1.0), G_prime)
    G_double_prime = jnp.where(is_zero, 0.0, G_double_prime)
    return G_prime, G_double_prime


def _exp_integral(log_c: "Array", b: "Array", L: "Array") -> "Array":
    """int_0^L exp(log_c + b l) dl = c (e^{bL} - 1)/b without overflow.

    With m = max(bL, 0): e^{bL} - 1 = e^m (expm1(bL - m) - expm1(-m)), so the
    only exponential of a large argument is exp(log_c + m), which callers keep
    bounded. For |bL| < 1e-3 (the logarithmic cases x = 2, 3) the Taylor
    series L (1 + u/2 + u^2/6 + u^3/24 + u^4/120), u = bL, is used, which keeps
    the value and its b-derivative accurate (truncation < 1e-18 relative).
    """
    u = b * L
    small = jnp.abs(u) < 1e-3
    series = (
        jnp.exp(log_c) * L * (1.0 + u * (1 / 2 + u * (1 / 6 + u * (1 / 24 + u / 120))))
    )
    b_big = jnp.where(small, 1.0, b)
    m = jnp.maximum(b_big * L, 0.0)
    direct = jnp.exp(log_c + m) * (jnp.expm1(b_big * L - m) - jnp.expm1(-m)) / b_big
    return jnp.where(small, series, direct)


def Gp(x: "float | Array", omega_tau0: "float | Array") -> "tuple[Array, Array]":
    """
    Frequency-dependent complex modulus for SGR model.

    Computes the dimensionless complex modulus G*(omega) = G'(omega) + i*G''(omega):

        G'(omega)  = integral_0^inf P_eq(E) * (z*exp(E/x))^2 / (1 + (z*exp(E/x))^2) dE
        G''(omega) = integral_0^inf P_eq(E) * (z*exp(E/x))   / (1 + (z*exp(E/x))^2) dE

    where z = omega * tau0 is the dimensionless frequency, tau_E = tau0 * exp(E/x)
    is the trap-energy-dependent relaxation time, and
    P_eq(E) = (1 - 1/x) * exp(-(1 - 1/x) * E) is the normalised equilibrium
    trap distribution (Sollich 1998; rho(E)*tau_E normalised, no extra factor E).
    Evaluated in l = E/x = ln(tau/tau0) by composite Gauss-Legendre quadrature
    whose range follows the crossover l = -ln(z) (accurate to ~1e-14 against
    adaptive quadrature for x in [1.05, 2.5], z in [1e-8, 1e6]; to ~1e-8 for
    z down to 1e-14 and x up to 5, with no floor on z).

    Parameters
    ----------
    x : float or jnp.ndarray
        Effective noise temperature. Must be positive.
    omega_tau0 : float or jnp.ndarray
        Dimensionless frequency omega * tau0. Must be positive.

    Returns
    -------
    tuple[jnp.ndarray, jnp.ndarray]
        (G_prime, G_double_prime) where:
        - G_prime: Storage modulus G'(omega) (dimensionless)
        - G_double_prime: Loss modulus G''(omega) (dimensionless)

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from rheojax.utils.sgr_kernels import Gp
    >>>
    >>> # Single frequency
    >>> x = 1.5
    >>> omega_tau0 = 1.0
    >>> G_prime, G_double_prime = Gp(x, omega_tau0)
    >>>
    >>> # Frequency sweep (vectorized)
    >>> omega_tau0_vals = jnp.logspace(-2, 2, 50)
    >>> G_prime, G_double_prime = jax.vmap(lambda w: Gp(x, w))(omega_tau0_vals)
    >>>
    >>> # Multiple x values
    >>> x_vals = jnp.array([1.2, 1.5, 1.8, 2.0])
    >>> omega_tau0 = 1.0
    >>> results = jax.vmap(lambda x_val: Gp(x_val, omega_tau0))(x_vals)

    Notes
    -----
    - Power-law scaling for 1 < x < 2: G' ~ G'' ~ omega^(x-1) with
      G''/G' = tan(pi*(x-1)/2) as omega -> 0 (Sollich 1998)
    - At low frequencies (omega -> 0): G' ~ omega^min(x-1, 2), G'' ~ omega^min(x-1, 1)
    - At high frequencies (omega -> inf): G' -> 1 (unit modulus scale), G'' -> 0
    - x <= 1 (glass, no equilibrium distribution): the exponent a = x - 1 is
      floored at 1e-6, giving the continuous limit G' = 1, G'' = 0 (purely
      elastic). This is a modelling choice, not Sollich's aging solution.
    - For x > 2: finite zero-shear viscosity, G'' ~ omega and
      G' ~ omega^min(x-1, 2) (logarithmic corrections at x = 2 and x = 3)
    - G0(x) (equilibrium modulus integral above) is a different quantity and
      is NOT the high-frequency limit of G'.

    Physical Interpretation
    -----------------------
    The frequency-dependent modulus captures the transition from elastic (high freq)
    to viscous (low freq) response. Equilibrium SGR theory gives omega^(x-1) scaling
    from the broad distribution of relaxation times of the exponential trap
    distribution; this kernel differs from it as stated in the Notes.
    """
    # Ensure arrays
    x_arr = jnp.atleast_1d(jnp.asarray(x, dtype=jnp.float64))
    omega_arr = jnp.atleast_1d(jnp.asarray(omega_tau0, dtype=jnp.float64))

    # R8-OPT-004: validate shapes before JIT-traced dispatch
    if (
        not (jnp.ndim(x) == 0 or jnp.ndim(omega_tau0) == 0)
        and x_arr.shape != omega_arr.shape
    ):
        raise ValueError(f"Shape mismatch: x {x_arr.shape} vs omega {omega_arr.shape}")

    # Validate inputs
    x_safe = jnp.maximum(x_arr, 1e-10)
    # Non-positive frequencies map to the explicit zero-frequency limit.
    omega_safe = jnp.maximum(omega_arr, 0.0)

    # R5-JAX-001: Replace Python if/elif on jnp.ndim() with a single unified
    # vmap path.  Python-if on ndim() freezes the branch at trace time, so
    # calling Gp() inside a JIT function with a scalar-vs-array input depending
    # on a traced value would silently produce wrong output shapes.
    #
    # Unified strategy: always vmap over omega_safe (length >= 1).
    # • If x is scalar: broadcast to length-1 and let vmap walk omega.
    # • If x and omega are arrays: must be the same length (existing contract).
    # • Scalar squeeze is deferred to the caller via jnp.squeeze on 0-d inputs.
    # R11-SGR-KRN-001: jnp.ndim() returns a Python int (not a tracer),
    # so this Python if is resolved at call time. Safe inside and outside JIT.
    is_x_scalar = jnp.ndim(x) == 0
    is_omega_scalar = jnp.ndim(omega_tau0) == 0

    if is_x_scalar:
        # x scalar — broadcast x across all omega values
        results = jax.vmap(lambda w: _Gp_quadrature(x_safe[0], w))(omega_safe)
    elif is_omega_scalar:
        # omega scalar, x array — vectorize over x
        results = jax.vmap(lambda x_val: _Gp_quadrature(x_val, omega_safe[0]))(x_safe)
    else:
        # x array and omega array — shape already validated above
        results = jax.vmap(_Gp_quadrature)(x_safe, omega_safe)

    # Squeeze the length-1 axis when both inputs were scalars so callers
    # that pass scalar (x, omega) get a scalar back, matching prior behaviour.
    if is_x_scalar and is_omega_scalar:
        return results[0][0], results[1][0]
    return results[0], results[1]


# ============================================================================
# Time-domain kernels: relaxation modulus G(t), its integral, creep J(t)
# ============================================================================

_S_FLOOR = 1e-12


def _a_exponent(x: "float | Array") -> "Array":
    """a = x - 1 floored at _A_MIN (x <= 1: non-relaxing glass limit)."""
    return jnp.maximum(jnp.asarray(x, dtype=jnp.float64) - 1.0, _A_MIN)


def G_relax(x: "float | Array", s: "float | Array") -> "Array":
    """
    Dimensionless SGR relaxation modulus G(t)/G_scale, s = t/tau0.

    G(s) = integral_0^inf a exp(-a l) exp(-s e^-l) dl  (a = x - 1, tau = tau0 e^l)
         = Gamma(a+1) s^-a P(a, s),

    with P the regularised lower incomplete gamma function. This is the same
    spectrum as :func:`Gp` (G* = i*omega * FT[G]); G(0) = 1 = G'(omega -> inf)
    and G ~ Gamma(a+1) s^-a for s >> 1. For x <= 1 (no equilibrium) a is
    floored at 1e-6, i.e. G = 1 (non-relaxing glass).
    """
    a = _a_exponent(x)
    s = jnp.maximum(jnp.asarray(s, dtype=jnp.float64), _S_FLOOR)
    return jnp.exp(gammaln(a + 1.0) - a * jnp.log(s)) * gammainc(a, s)


# Phi(a, T) = a/(a-1) * inner has a removable singularity at a = 1 where
# Phi(1, T) = Ein(T) = int_0^T (1 - e^-t)/t dt.  Within |a - 1| < _A_SING the
# direct form loses ~1e-16/|a-1| to cancellation, so Phi is replaced by the
# quadratic through a = 1 (exact, Ein) and a = 1 +- _A_SING (direct form).
_A_SING = 1e-3
_EULER_GAMMA = 0.5772156649015329
# Ein(T) = sum_k (-1)^(k+1) T^k / (k k!), Horner coefficients (constant term first)
_EIN_COEF = np.array(
    [0.0] + [(-1.0) ** (k + 1) / (k * math.factorial(k)) for k in range(1, 46)]
)
_EIN_SWITCH = 8.0
_E1_CF_DEPTH = 30


def _Ein(T: "Array") -> "Array":
    """
    Ein(T) = int_0^T (1 - e^-t)/t dt for T > 0.

    Power series (Horner) for T <= 8; ln T + gamma + E1(T) above, with E1 from
    its continued fraction. (jax.scipy.special.exp1 is ~10x the cost of the
    gammainc this correction sits next to.)
    """
    small = T <= _EIN_SWITCH
    Ts = jnp.where(small, T, 0.0)
    series = jnp.zeros_like(T)
    for c in _EIN_COEF[::-1]:
        series = series * Ts + c
    Tl = jnp.where(small, _EIN_SWITCH, T)
    f = Tl + 2.0 * _E1_CF_DEPTH + 1.0
    for n in range(_E1_CF_DEPTH - 1, -1, -1):
        f = Tl + 2.0 * n + 1.0 - (n + 1.0) ** 2 / f
    e1 = jnp.exp(-Tl) / f
    return jnp.where(small, series, jnp.log(Tl) + _EULER_GAMMA + e1)


def _Phi_direct(a: "Array", T: "Array") -> "Array":
    """Closed form of int_0^T G_relax ds for a away from 1 (T > 0 assumed)."""
    inner = -jnp.expm1(-T) - jnp.exp(gammaln(a) + (1.0 - a) * jnp.log(T)) * gammainc(
        a, T
    )
    return a / (a - 1.0) * inner


def _Phi_near(a: "Array", T: "Array") -> "Array":
    """Smooth continuation of Phi through a = 1 (|a - 1| <= _A_SING)."""
    d = _A_SING
    p_lo = _Phi_direct(1.0 - d, T)
    p_hi = _Phi_direct(1.0 + d, T)
    e = a - 1.0
    return (
        _Ein(T)
        + (p_hi - p_lo) / (2 * d) * e
        + (p_hi + p_lo - 2 * _Ein(T)) / (2 * d * d) * e * e
    )


def _Phi_relax(a: "Array", T: "Array") -> "Array":
    """Phi(T) = integral_0^T G_relax ds (closed form), zero for T <= 0."""
    a = jnp.asarray(a, dtype=jnp.float64)
    T = jnp.asarray(T, dtype=jnp.float64)
    Tp = jnp.maximum(T, _S_FLOOR)
    near = jnp.abs(a - 1.0) < _A_SING
    # each branch always receives a valid argument (no 0/0 in the unselected one)
    a_far = jnp.where(near, 2.0, a)
    a_near = jnp.where(near, a, 1.0)
    if a.ndim == 0:  # cond runs only the needed branch (select under vmap)
        val = jax.lax.cond(
            near,
            lambda: _Phi_near(a_near, Tp),
            lambda: _Phi_direct(a_far, Tp),
        )
    else:
        val = jnp.where(near, _Phi_near(a_near, Tp), _Phi_direct(a_far, Tp))
    return jnp.where(T > 0.0, val, 0.0)


def G_relax_integral(x: "float | Array", s: "float | Array") -> "Array":
    """
    Cumulative integral of :func:`G_relax`: int_0^s G(u) du, s = t/tau0.

    This is the linear-regime startup stress-growth coefficient
    eta+(t)/(G_scale*tau0). For x > 2 it saturates at (x-1)/(x-2)
    (= int_0^inf G); for x <= 2 it grows without bound (~ s^(2-x), ln s at
    x = 2, ~ s for the x <= 1 glass), so there is no zero-shear plateau.
    """
    a = _a_exponent(x)
    return _Phi_relax(a, jnp.asarray(s, dtype=jnp.float64))


# Fixed internal log grid (units of tau0) for the Volterra inversion. J is
# piecewise linear in s on [0, 10^_J_LOG10_MAX]; below the first node J is the
# linear first-cell segment from J(0) = 1, above the last node J follows the
# last log-log slope (error < 2% to s = 1e12 even at the x = 2 log crossover).
_J_LOG10_MIN, _J_LOG10_MAX, _J_PER_DECADE = -3.0, 10.0, 16
# collocation point inside each cell (fraction of the cell width, >= 0.5 for stability)
_J_COLLOC = 0.6
_J_S = np.concatenate(
    [
        [0.0],
        10.0
        ** np.linspace(
            _J_LOG10_MIN,
            _J_LOG10_MAX,
            int(round((_J_LOG10_MAX - _J_LOG10_MIN) * _J_PER_DECADE)) + 1,
        ),
    ]
)
_J_TRIL = np.tril_indices(_J_S.size - 1)


@jax.jit
def J_creep(x: "float | Array", s: "float | Array") -> "Array":
    """
    Dimensionless creep compliance G_scale * J(t), s = t/tau0, from G_relax.

    Solves the Volterra identity  G(t) J(0) + integral_0^t G(t-u) dJ(u) = 1
    (equivalently  integral_0^t G(t-u) J(u) du = t) with J piecewise linear on
    a fixed log-spaced grid, using the closed-form integral of G for the cell
    weights and a forward (triangular) solve. The identity is collocated at the
    interior cell points (60% of the cell; collocation at the right end points is only first-order
    accurate for the weakly singular kernel G ~ s^-a); relative error vs a
    96/192 pts/decade reference is <= ~1e-3 for x in [1.05, 2.5]. JIT/grad-safe in x.
    """
    a = _a_exponent(x)
    grid = jnp.asarray(_J_S)
    ds = grid[1:] - grid[:-1]
    mids = grid[:-1] + _J_COLLOC * ds
    # Phi(m_i - s_j) on the lower triangle only (gammainc is the cost driver)
    ii, jj = _J_TRIL
    Phi = (
        jnp.zeros((mids.size, grid.size))
        .at[ii, jj]
        .set(_Phi_relax(a, mids[ii] - grid[jj]))
    )
    # A[i, j] = integral of G(m_i - u) over the part of cell j below m_i
    # (Phi[i, i+1] stays 0: the argument m_i - s_{i+1} < 0)
    A = Phi[:, :-1] - Phi[:, 1:]
    rhs = 1.0 - G_relax(x, mids)  # J(0) = 1/G(0) = 1
    q = jax.scipy.linalg.solve_triangular(A, rhs, lower=True)  # dJ/ds per cell
    J_grid = jnp.concatenate([jnp.ones(1), 1.0 + jnp.cumsum(q * ds)])

    s = jnp.maximum(jnp.asarray(s, dtype=jnp.float64), _S_FLOOR)
    ls, lg = jnp.log(s), jnp.log(grid[1:])
    logJ = jnp.log(J_grid[1:])
    slope = (logJ[-1] - logJ[-2]) / (lg[-1] - lg[-2])
    inside = jnp.interp(ls, lg, logJ)
    late = logJ[-1] + slope * (ls - lg[-1])
    early = 1.0 + q[0] * s  # first cell: J linear from J(0) = 1
    return jnp.where(
        ls > lg[-1], jnp.exp(late), jnp.where(s < grid[1], early, jnp.exp(inside))
    )


# ============================================================================
# Partition Function Z(x, omega)
# ============================================================================


@jax.jit
def Z(x: float, omega_tau0: "float | Array") -> "float | Array":
    """
    Auxiliary normalization integral for the exponential trap distribution.

    Computes:
        Z(x) = integral_0^inf rho(E) * exp(-E/x) dE = x / (x + 1)

    IMPORTANT -- this is NOT the Sollich 1998 equilibrium partition function.
    The physically correct SGR equilibrium partition function weights traps
    by the inverse-hopping-rate Boltzmann factor exp(+E/x) (deeper traps
    hop out more slowly and are therefore more heavily populated at steady
    state), giving Z_Sollich(x) = integral rho(E)*exp(E/x) dE = x/(x-1),
    finite only for x > 1 and diverging as x -> 1+ (the mathematical
    signature of the SGR glass transition). The exp(-E/x) formula computed
    here is smooth and finite for all x > 0 and does NOT reproduce that
    divergence, so it cannot be used as the SGR equilibrium partition
    function or to normalize an equilibrium trap-occupation distribution.

    This function is not currently called by SGRConventional or SGRGeneric
    (confirmed dead code) and is kept only for the frequency-independence
    behavior tested against it; do not wire it into equilibrium-occupation
    weighting expecting Sollich's Z(x) = x/(x-1).

    Parameters
    ----------
    x : float
        Effective noise temperature. Must be positive.
    omega_tau0 : float or jnp.ndarray
        Dimensionless frequency omega * tau0 (included for API consistency,
        but Z is independent of frequency for equilibrium SGR).

    Returns
    -------
    float or jnp.ndarray
        Z(x) = x / (x + 1) (dimensionless)

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from rheojax.utils.sgr_kernels import Z
    >>>
    >>> # Single value
    >>> Z(1.5, 1.0)  # ≈ 0.6
    >>>
    >>> # Array of frequencies (Z independent of omega for equilibrium)
    >>> omega_vals = jnp.logspace(-2, 2, 50)
    >>> Z_vals = Z(1.5, omega_vals)  # All same value

    Notes
    -----
    - Z(x) = x / (x + 1), bounded in [0, 1) for all x > 0
    - Z → 0 as x → 0, Z → 1 as x → ∞
    - Does NOT diverge at x=1 and therefore does NOT capture the SGR glass
      transition (see docstring above); not the Sollich partition function
    - In equilibrium SGR, Z is frequency-independent
    """
    x_safe = jnp.maximum(x, 1e-10)

    # Z = integral_0^inf exp(-E) * exp(-E/x) dE
    #   = integral_0^inf exp(-E(1 + 1/x)) dE
    #   = 1 / (1 + 1/x)
    #   = x / (x + 1)

    Z_val = x_safe / (x_safe + 1.0)

    # R5-JAX-001: Replace Python if on jnp.ndim() with NumPy-style broadcasting.
    # The original code dispatched via `if jnp.ndim(omega_tau0) == 0` which
    # freezes one branch inside JIT when omega_tau0 is a traced value.
    #
    # Z(x) is frequency-independent; omega_tau0 is included only for API
    # consistency (e.g., callers that pass (x, omega) pairs uniformly).
    # The output shape should follow standard broadcast rules between x and
    # omega_tau0:
    #   - Z(scalar x, scalar omega)  → scalar
    #   - Z(scalar x, array omega)   → array of omega.shape (all same value)
    #   - Z(array x, scalar omega)   → array of x.shape
    #   - Z(array x, array omega)    → broadcast(x.shape, omega.shape)
    #
    # jnp.broadcast_shapes() + broadcast_to handles all four cases without
    # any Python branch on ndim, making this safe inside JIT.
    out_shape = jnp.broadcast_shapes(jnp.shape(x), jnp.shape(omega_tau0))
    return jnp.broadcast_to(Z_val, out_shape)


# ============================================================================
# Power-Law Scaling Verification
# ============================================================================


@jax.jit
def power_law_exponent(x: float) -> float:
    """
    Theoretical power-law exponent for SGR model.

    For 1 < x < 2, the SGR model predicts:
        G'(omega) ~ omega^(x-1)
        G''(omega) ~ omega^(x-1)

    Parameters
    ----------
    x : float
        Effective noise temperature

    Returns
    -------
    float
        Power-law exponent (x - 1)

    Examples
    --------
    >>> from rheojax.utils.sgr_kernels import power_law_exponent
    >>> power_law_exponent(1.5)  # 0.5
    >>> power_law_exponent(1.8)  # 0.8

    Notes
    -----
    - Valid for 1 < x < 2 (power-law fluid regime)
    - For x < 1: Solid-like with yield stress (no power-law)
    - For x > 2: finite zero-shear viscosity, G'' ~ omega and
      G' ~ omega^min(x-1, 2) (logarithmic corrections at x = 2 and x = 3)
    """
    return x - 1.0


# ============================================================================
# Convenience Exports
# ============================================================================

__all__ = [
    "rho_trap",
    "G0",
    "Gp",
    "G_relax",
    "J_creep",
    "Z",
    "power_law_exponent",
]
