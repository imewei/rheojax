"""JAX-accelerated physics kernels for Transient Network Theory (TNT) models.

This module provides JIT-compiled functions for:
1. Breakage rate functions (constant, Bell, power-law)
2. Stress formulas (linear, FENE-P)
3. Convective derivative terms (upper-convected, Gordon-Schowalter)
4. Analytical solutions for steady and oscillatory shear
5. ODE right-hand sides for transient protocols

All functions are designed for float64 precision and JAX compatibility.

Key Equation
------------
The TNT constitutive equation for the conformation tensor S::

    dS/dt = L·S + S·L^T + g₀·I - β(S)·S

where:
- S is the conformation tensor (dimensionless, equilibrium S = I)
- L is the velocity gradient tensor
- g₀ is the creation rate (= β_eq for equilibrium)
- β(S) is the destruction (breakage) rate

Stress is computed from the conformation tensor::

    σ = G·stress_fn(S) + η_s·γ̇

State Vector Convention
-----------------------
For 3D incompressible simple shear, we use a 4-component state::

    state = [S_xx, S_yy, S_zz, S_xy]

Equilibrium: S = I → [1, 1, 1, 0]
"""

from __future__ import annotations

import numpy as np

from rheojax.core.jax_config import safe_import_jax

jax, jnp = safe_import_jax()


def protocol_origin(t):
    """Protocol start time: 0 (or t[0] if negative), never the first sample."""
    return jnp.minimum(t[0], 0.0)


def stiff_creep_solver():
    """Kvaerno5 with an exact-Jacobian Newton root finder.

    The default chord (VeryChord) root finder reuses a stale Jacobian; its
    implicit-function backward pass then hits a singular linear solve (hard
    ``_EquinoxRuntimeError`` under ``jax.grad``) for the stiff creep constraint
    with nonlinear (Bell) breakage. Newton keeps forward values (|dy| ~ 1e-10)
    and gives finite, FD-consistent gradients.

    Termination (``_CreepNewton``): the Cauchy criterion, or a Newton
    correction below ``kappa`` times the step tolerance after at least two
    iterations. With a small resolved solvent viscosity the rate
    (sigma - sigma_elastic)/eta_s carries round-off eps*sigma/eta_s, so the
    Cauchy residual test alone can never pass (every step rejected until
    max_steps). The Kelley rate criterion fails instead once the iterate sits
    at round-off (the contraction-rate estimate is noise >= 1), which rejected
    every step of long, high-stress creep with a resolved solvent.
    """
    import diffrax

    return diffrax.Kvaerno5(
        root_finder=diffrax.with_stepsize_controller_tols(_creep_newton_cls())()
    )


def _creep_newton_cls():
    import optimistix as optx

    global _CREEP_NEWTON
    if _CREEP_NEWTON is None:

        class _CreepNewton(optx.Newton):
            def terminate(self, fn, y, args, options, state, tags):
                terminate, result = super().terminate(fn, y, args, options, state, tags)
                small_step = (
                    (state.step >= 2)
                    & (state.diffsize < self.kappa)
                    & (state.result == optx.RESULTS.successful)
                )
                return terminate | small_step, optx.RESULTS.where(
                    small_step, optx.RESULTS.successful, result
                )

        _CREEP_NEWTON = _CreepNewton
    return _CREEP_NEWTON


_CREEP_NEWTON = None


# Drift-correction time of the zero-solvent creep constraint, relative to the
# model's shortest relaxation time. Order one keeps the correction non-stiff:
# a 1e-6 value put a 1/tau_c eigenvalue on the nonlinear convective coupling
# (2*gamma_dot*S_xy) and the implicit Newton solve thrashed at sigma/G >~ 10.
CREEP_TAU_C_REL = 1.0

# Solvent viscosities eta_s <= CREEP_ETA_S_REL_MIN * G_total * tau_c are
# integrated in the zero-solvent (outer) form. Their boundary layer
# (eta_s/G <= 1e-7 tau_c) is below the double-precision resolvability of the
# exact balance (the rate carries round-off eps*sigma/eta_s; integration fails
# at eta_s/(G tau) ~ 1e-9 for sigma/G = 100), and the outer form differs from
# the exact Jeffreys strain by O(eta_s/(G tau_c)) <= ~2e-7 relative, below the
# integration tolerance.
CREEP_ETA_S_REL_MIN = 1e-7


def creep_solvent_resolved(eta_s, G_total, tau_c):
    """True when the creep solvent boundary layer is integrated exactly.

    Depends on parameters only, so the initial jump (``creep_jump_strain``)
    and the rate (``creep_constrained_rate``) always take the same branch.
    """
    return eta_s > CREEP_ETA_S_REL_MIN * G_total * tau_c


def creep_jump_scale(eta_s, G_total, tau_c):
    """Factor applied to the zero-solvent elastic jump; 0 for a resolved solvent.

    For an unresolved 0 < eta_s the boundary layer is collapsed into the jump:
    a Jeffreys fluid (UCM + solvent, eta_p = G*tau) reaches the outer strain
    (sigma/G)*(eta_p/eta_0)^2 after the layer, and with this initial strain
    the lagged balance of ``creep_constrained_rate`` reproduces the exact
    outer Jeffreys solution (strain and eta_s sensitivity) for single-mode
    linear stress with tau_c = tau. Other kinetics: O(eta_s/(G tau_c)).
    """
    eta_ref = G_total * tau_c
    outer = (eta_ref / (eta_ref + eta_s)) ** 2
    return jnp.where(creep_solvent_resolved(eta_s, G_total, tau_c), 0.0, outer)


def creep_constrained_rate(
    rate_fn, stress_fn, conf, sigma_applied, eta_s, tau_c, G_total
):
    """Shear rate holding sigma_elastic(conf) + eta_s*gamma_dot = sigma_applied.

    ``rate_fn(conf, gamma_dot)`` must be affine in gamma_dot (true for all
    convected network kinetics here): dconf/dt = a + gamma_dot*b. With
    c = d(sigma_elastic)/d(conf):

    - resolved solvent (``creep_solvent_resolved``): gamma_dot =
      (sigma_applied - sigma_elastic)/eta_s (exact; no initial jump, the
      boundary layer of width eta_s/G is integrated).
    - otherwise (including eta_s = 0): lagged balance
      sigma_elastic + eta_s*gamma_dot + tau_c*d(sigma_elastic)/dt =
      sigma_applied, i.e. gamma_dot = (residual - tau_c*c.a)/(eta_s +
      tau_c*c.b). For eta_s = 0 this is the index-reduced constraint
      d(sigma_elastic)/dt = 0 with Baumgarte drift correction (residual
      decays as exp(-t/tau_c)); start on the constraint (elastic jump) and the
      residual stays at round-off for linear stress, which explicit and
      implicit Runge-Kutta both preserve. For 0 < eta_s below the threshold it
      is the outer solution to O(eta_s/(G tau_c)), with the exact steady rate
      and a nonzero eta_s sensitivity.

    No viscosity is added; steady states are exact.

    Returns
    -------
    tuple
        (gamma_dot, dconf/dt)
    """
    a = rate_fn(conf, 0.0)
    b = rate_fn(conf, 1.0) - a
    sigma_elastic, c_a = jax.jvp(stress_fn, (conf,), (a,))
    _, c_b = jax.jvp(stress_fn, (conf,), (b,))
    residual = sigma_applied - sigma_elastic
    resolved = creep_solvent_resolved(eta_s, G_total, tau_c)
    # Safe denominators: the untaken jnp.where branch must stay finite for grads
    gd_solvent = residual / jnp.where(resolved, eta_s, 1.0)
    gd_outer = (residual - tau_c * c_a) / jnp.maximum(eta_s + tau_c * c_b, 1e-300)
    gamma_dot = jnp.where(resolved, gd_solvent, gd_outer)
    return gamma_dot, a + gamma_dot * b


def creep_jump_strain(sigma_applied, G_total, eta_s, tau_c, L_max=None):
    """Elastic strain jump at t=0+ under a step stress.

    Zero for a resolved solvent (the solvent resists an instantaneous strain;
    see ``creep_solvent_resolved``). Otherwise it is the affine step strain of
    the rest state S=I carrying sigma_applied: sigma/G for linear stress, and
    for FENE-P the root of sigma = G*(L^2-3)/(L^2-3-x^2)*x (trS = 3 + x^2), in
    cancellation-free form, times ``creep_jump_scale`` (1 at eta_s = 0). ``tau_c`` must be the value passed to
    ``creep_constrained_rate``.
    """
    if L_max is None:
        jump = sigma_applied / G_total
    else:
        a = L_max * L_max - 3.0
        disc = jnp.sqrt((G_total * a) ** 2 + 4.0 * sigma_applied**2 * a)
        jump = 2.0 * sigma_applied * a / (G_total * a + disc)
    return jump * creep_jump_scale(eta_s, G_total, tau_c)


def require_finite_fit(model, objective, result):
    """Raise instead of marking ``model`` fitted when the optimum is non-finite.

    The scipy least-squares wrapper replaces non-finite residuals by a finite
    penalty, so a fit whose predictions are NaN everywhere can still report
    success. Re-evaluate the objective once at the returned parameters.
    """
    residuals = np.asarray(objective(np.asarray(result.x, dtype=np.float64)))
    if not (np.all(np.isfinite(result.x)) and np.all(np.isfinite(residuals))):
        model.fitted_ = False
        raise RuntimeError(
            f"{type(model).__name__} fit failed: the model prediction at the "
            "optimiser's parameters is not finite. Adjust the initial values "
            "or bounds."
        )


def affine_step_conformation(gamma_0, n_modes=1):
    """Rest state S=I after an affine (upper-convected) step shear gamma_0.

    Returns [S_xx, S_yy, S_zz, S_xy] = [1 + gamma_0^2, 1, 1, gamma_0] per mode.
    """
    mode = jnp.stack([1.0 + gamma_0**2, 1.0, 1.0, gamma_0])
    return jnp.tile(mode, n_modes)


def gs_step_conformation(gamma_0, xi):
    """Rest state S=I after a step shear gamma_0 with Gordon-Schowalter slip xi.

    Integrating dS/dgamma = (convective terms only) from S=I gives, with
    w^2 = xi*(2-xi): S_xy = (1-xi)*sin(w*gamma)/w,
    S_xx = 1 + (2-xi)*(1-xi)*(1-cos(w*gamma))/w^2,
    S_yy = 1 - xi*(1-xi)*(1-cos(w*gamma))/w^2, S_zz = 1. xi = 0 recovers
    ``affine_step_conformation``.
    """
    w2 = xi * (2.0 - xi)
    w = jnp.sqrt(w2)
    small = w < 1e-6
    w_safe = jnp.where(small, 1.0, w)
    wg = w_safe * gamma_0
    # sin(wg)/w and (1-cos(wg))/w^2 with their w -> 0 series
    sinc = jnp.where(
        small, gamma_0 * (1.0 - w2 * gamma_0**2 / 6.0), jnp.sin(wg) / w_safe
    )
    vers = jnp.where(
        small,
        0.5 * gamma_0**2 * (1.0 - w2 * gamma_0**2 / 12.0),
        (1.0 - jnp.cos(wg)) / (w_safe * w_safe),
    )
    return jnp.stack(
        [
            1.0 + (2.0 - xi) * (1.0 - xi) * vers,
            1.0 - xi * (1.0 - xi) * vers,
            1.0,
            (1.0 - xi) * sinc,
        ]
    )


def gs_creep_jump_strain(sigma_applied, stress_fn, xi, gamma_guess):
    """Step strain gamma_0 with stress_fn(gs_step_conformation(gamma_0)) = sigma.

    Newton on the monotone branch 0 <= w*|gamma_0| <= pi/2 (w^2 = xi*(2-xi)),
    fixed iteration count (jit/grad safe). If sigma exceeds the largest
    elastic step stress the strain is clamped at the branch end and the
    creep constraint relaxes the remaining residual.
    """
    w = jnp.sqrt(xi * (2.0 - xi))
    g_max = jnp.where(w > 1e-6, 0.5 * jnp.pi / jnp.maximum(w, 1e-6), jnp.inf)

    # Shear stress is odd in gamma_0 (S_xy odd, diagonals even): solve for
    # |sigma| on the positive branch and restore the sign
    sigma_abs = jnp.abs(sigma_applied)

    def h(g):
        return stress_fn(gs_step_conformation(g, xi)) - sigma_abs

    g = jnp.clip(jnp.abs(gamma_guess), 0.0, g_max)
    for _ in range(40):
        g = jnp.clip(g - h(g) / jnp.maximum(jax.grad(h)(g), 1e-300), 0.0, g_max)
    return jnp.sign(sigma_applied) * g


def creep_initial_state(sigma_applied, G_modes, eta_s, tau_modes):
    """Multimode creep state [S_0, ..., S_{N-1}, gamma] at t=0+ (linear stress)."""
    gamma_0 = creep_jump_strain(
        sigma_applied,
        jnp.sum(G_modes),
        eta_s,
        CREEP_TAU_C_REL * jnp.min(tau_modes),
    )
    return jnp.concatenate(
        [affine_step_conformation(gamma_0, G_modes.shape[0]), gamma_0[None]]
    )


def tnt_multimode_creep_ode_rhs(t, state, sigma_applied, G_modes, tau_modes, eta_s):
    """Multimode UCM creep RHS, state [S_0, ..., S_{N-1}, gamma] (4N+1).

    Holds sum_k G_k S_xy_k + eta_s*gamma_dot = sigma_applied via
    ``creep_constrained_rate``; start from ``creep_initial_state``.
    """
    n_modes = G_modes.shape[0]
    gamma_dot, d_conf = creep_constrained_rate(
        lambda conf, gd: tnt_multimode_ode_rhs(t, conf, gd, G_modes, tau_modes),
        lambda conf: jnp.sum(G_modes * conf[3::4]),
        state[: 4 * n_modes],
        sigma_applied,
        eta_s,
        CREEP_TAU_C_REL * jnp.min(tau_modes),
        jnp.sum(G_modes),
    )
    return jnp.concatenate([d_conf, jnp.array([gamma_dot])])


# =============================================================================
# Breakage Rate Functions
# =============================================================================


@jax.jit
def breakage_constant(S_xx: float, S_yy: float, S_zz: float, tau_b: float) -> float:
    """Constant breakage rate β = 1/τ_b.

    State-independent destruction rate. At equilibrium (S=I),
    creation g₀ = β = 1/τ_b balances destruction.

    Parameters
    ----------
    S_xx, S_yy, S_zz : float
        Conformation tensor diagonal components (dimensionless)
    tau_b : float
        Bond lifetime (s)

    Returns
    -------
    float
        Breakage rate β (1/s)
    """
    return 1.0 / tau_b


@jax.jit
def breakage_bell(
    S_xx: float, S_yy: float, S_zz: float, tau_b: float, nu: float
) -> float:
    """Bell model force-dependent breakage rate.

    β = (1/τ_b) · exp(ν · (stretch - 1))

    where stretch = sqrt(tr(S)/3). At equilibrium (tr(S)=3),
    stretch=1 and β = 1/τ_b.

    Based on Bell's equation for slip-bond kinetics (Bell, 1978).

    Parameters
    ----------
    S_xx, S_yy, S_zz : float
        Conformation tensor diagonal components
    tau_b : float
        Equilibrium bond lifetime (s)
    nu : float
        Force sensitivity parameter (dimensionless)

    Returns
    -------
    float
        Breakage rate β (1/s)
    """
    tr_S = S_xx + S_yy + S_zz
    stretch = jnp.sqrt(jnp.maximum(tr_S / 3.0, 1e-30))
    return (1.0 / tau_b) * jnp.exp(jnp.minimum(nu * (stretch - 1.0), 500.0))


@jax.jit
def breakage_power_law(
    S_xx: float, S_yy: float, S_zz: float, tau_b: float, m_break: float
) -> float:
    """Power-law breakage rate.

    β = (1/τ_b) · stretch^m

    where stretch = sqrt(tr(S)/3).

    Parameters
    ----------
    S_xx, S_yy, S_zz : float
        Conformation tensor diagonal components
    tau_b : float
        Equilibrium bond lifetime (s)
    m_break : float
        Breakage power-law exponent

    Returns
    -------
    float
        Breakage rate β (1/s)
    """
    tr_S = S_xx + S_yy + S_zz
    stretch = jnp.sqrt(jnp.maximum(tr_S / 3.0, 1e-30))
    # Cap to prevent overflow for large m_break (matching Bell model's exp(500) guard)
    return (1.0 / tau_b) * jnp.minimum(jnp.power(stretch, m_break), 1e30)


# =============================================================================
# Stress Functions
# =============================================================================


@jax.jit
def stress_linear_xy(S_xy: float, G: float) -> float:
    """Linear (Gaussian) stress: σ_xy = G · S_xy.

    Parameters
    ----------
    S_xy : float
        Off-diagonal conformation tensor component
    G : float
        Network modulus (Pa)

    Returns
    -------
    float
        Shear stress contribution (Pa)
    """
    return G * S_xy


@jax.jit
def stress_fene_xy(
    S_xx: float, S_yy: float, S_zz: float, S_xy: float, G: float, L_max: float
) -> float:
    """FENE-P stress: σ_xy = G · f(tr(S)) · S_xy.

    f = (L² - 3)/(L² - tr(S)) is the Peterlin spring factor, normalized so
    that f(tr(S)=3) = 1 at equilibrium (S = I). Diverges as tr(S) → L²
    (full extension).

    Parameters
    ----------
    S_xx, S_yy, S_zz : float
        Diagonal conformation tensor components
    S_xy : float
        Off-diagonal component
    G : float
        Network modulus (Pa)
    L_max : float
        Maximum extensibility (dimensionless)

    Returns
    -------
    float
        FENE-P shear stress contribution (Pa)
    """
    tr_S = S_xx + S_yy + S_zz
    L2 = L_max * L_max
    f = (L2 - 3.0) / jnp.maximum(L2 - tr_S, 1e-10)
    return G * f * S_xy


@jax.jit
def stress_fene_n1(
    S_xx: float, S_yy: float, S_zz: float, G: float, L_max: float
) -> float:
    """FENE-P first normal stress difference: N1 = G·f·(S_xx - S_yy).

    Parameters
    ----------
    S_xx, S_yy, S_zz : float
        Diagonal conformation tensor components
    G : float
        Network modulus (Pa)
    L_max : float
        Maximum extensibility

    Returns
    -------
    float
        N1 (Pa)
    """
    tr_S = S_xx + S_yy + S_zz
    L2 = L_max * L_max
    f = (L2 - 3.0) / jnp.maximum(L2 - tr_S, 1e-10)
    return G * f * (S_xx - S_yy)


# =============================================================================
# Convective Derivative Terms
# =============================================================================


@jax.jit
def upper_convected_2d(
    S_xx: float, S_yy: float, S_xy: float, gamma_dot: float
) -> tuple[float, float, float]:
    """Upper-convected derivative terms in simple shear.

    For simple shear with velocity gradient L = [[0, γ̇, 0], [0, 0, 0], [0, 0, 0]]::

        (L·S + S·L^T)_xx = 2γ̇·S_xy
        (L·S + S·L^T)_yy = 0
        (L·S + S·L^T)_xy = γ̇·S_yy

    Note: S_zz has no convective contribution in simple shear.

    Parameters
    ----------
    S_xx : float
        Normal conformation component S_xx
    S_yy : float
        Normal conformation component S_yy
    S_xy : float
        Shear conformation component S_xy
    gamma_dot : float
        Shear rate (1/s)

    Returns
    -------
    tuple[float, float, float]
        Convective terms: (conv_xx, conv_yy, conv_xy)
    """
    conv_xx = 2.0 * gamma_dot * S_xy
    conv_yy = 0.0
    conv_xy = gamma_dot * S_yy
    return conv_xx, conv_yy, conv_xy


@jax.jit
def gordon_schowalter_2d(
    S_xx: float,
    S_yy: float,
    S_zz: float,
    S_xy: float,
    gamma_dot: float,
    xi: float,
) -> tuple[float, float, float]:
    """Gordon-Schowalter derivative terms for non-affine motion.

    Effective velocity gradient L_eff = L - (ξ/2)·D gives::

        conv_xx = (2-ξ)·γ̇·S_xy
        conv_yy = -ξ·γ̇·S_xy
        conv_xy = γ̇·S_yy - (ξ/2)·γ̇·(S_xx + S_yy)

    When ξ=0 recovers upper-convected; ξ=1 gives corotational.
    Non-zero ξ produces N₂ ≠ 0.

    Parameters
    ----------
    S_xx, S_yy, S_zz : float
        Diagonal conformation components
    S_xy : float
        Shear conformation component
    gamma_dot : float
        Shear rate (1/s)
    xi : float
        Slip parameter (0=upper-convected, 1=corotational)

    Returns
    -------
    tuple[float, float, float]
        Convective terms: (conv_xx, conv_yy, conv_xy)
    """
    conv_xx = (2.0 - xi) * gamma_dot * S_xy
    conv_yy = -xi * gamma_dot * S_xy
    conv_xy = gamma_dot * S_yy - 0.5 * xi * gamma_dot * (S_xx + S_yy)
    return conv_xx, conv_yy, conv_xy


# =============================================================================
# Analytical Steady-State Solutions (constant breakage, linear stress)
# =============================================================================


@jax.jit
def tnt_base_steady_conformation(
    gamma_dot: float, tau_b: float
) -> tuple[float, float, float, float]:
    """Steady-state conformation tensor for basic TNT (UCM-like).

    At steady state dS/dt = 0 with constant breakage β = 1/τ_b::

        S_xx = 1 + 2(τ_b·γ̇)²/(1 + (τ_b·γ̇)²)     ... wait, let me derive correctly.

    Actually for UCM network with upper-convected derivative and constant
    breakage/creation (g₀ = β = 1/τ_b):

        conv + g₀·I - β·S = 0

    Components in simple shear:
        2γ̇·S_xy + 1/τ_b - S_xx/τ_b = 0  →  S_xx = 1 + 2τ_b·γ̇·S_xy
        0 + 1/τ_b - S_yy/τ_b = 0          →  S_yy = 1
        0 + 1/τ_b - S_zz/τ_b = 0          →  S_zz = 1
        γ̇·S_yy - S_xy/τ_b = 0             →  S_xy = τ_b·γ̇

    So:
        S_xy = τ_b·γ̇
        S_xx = 1 + 2(τ_b·γ̇)²
        S_yy = 1
        S_zz = 1

    Parameters
    ----------
    gamma_dot : float
        Shear rate (1/s)
    tau_b : float
        Bond lifetime (s)

    Returns
    -------
    tuple[float, float, float, float]
        (S_xx, S_yy, S_zz, S_xy)
    """
    wi = tau_b * gamma_dot
    S_xy = wi
    S_xx = 1.0 + 2.0 * wi * wi
    S_yy = 1.0
    S_zz = 1.0
    return S_xx, S_yy, S_zz, S_xy


@jax.jit
def tnt_base_steady_stress(
    gamma_dot: float, G: float, tau_b: float, eta_s: float
) -> float:
    """Steady shear stress for basic TNT model.

    σ = G·S_xy + η_s·γ̇ = G·τ_b·γ̇ + η_s·γ̇

    This is the UCM steady-state result (no shear thinning for constant breakage).

    Parameters
    ----------
    gamma_dot : float
        Shear rate (1/s)
    G : float
        Network modulus (Pa)
    tau_b : float
        Bond lifetime (s)
    eta_s : float
        Solvent viscosity (Pa·s)

    Returns
    -------
    float
        Steady shear stress (Pa)
    """
    return G * tau_b * gamma_dot + eta_s * gamma_dot


# Vectorized version
tnt_base_steady_stress_vec = jax.jit(
    jax.vmap(tnt_base_steady_stress, in_axes=(0, None, None, None))
)


@jax.jit
def tnt_base_steady_n1(gamma_dot: float, G: float, tau_b: float) -> float:
    """First normal stress difference for basic TNT.

    N₁ = G·(S_xx - S_yy) = G·2·(τ_b·γ̇)² = 2G·τ_b²·γ̇²

    Parameters
    ----------
    gamma_dot : float
        Shear rate (1/s)
    G : float
        Network modulus (Pa)
    tau_b : float
        Bond lifetime (s)

    Returns
    -------
    float
        First normal stress difference N₁ (Pa)
    """
    wi = tau_b * gamma_dot
    return 2.0 * G * wi * wi


tnt_base_steady_n1_vec = jax.jit(jax.vmap(tnt_base_steady_n1, in_axes=(0, None, None)))


# =============================================================================
# SAOS (Small-Amplitude Oscillatory Shear)
# =============================================================================


@jax.jit
def tnt_saos_moduli(
    omega: float, G: float, tau_b: float, eta_s: float
) -> tuple[float, float]:
    """Storage and loss moduli for single-mode TNT (Maxwell-like).

    In the linear regime, all TNT variants reduce to Maxwell behavior::

        G'(ω) = G·(ωτ_b)² / (1 + (ωτ_b)²)
        G''(ω) = G·(ωτ_b) / (1 + (ωτ_b)²) + η_s·ω

    Parameters
    ----------
    omega : float
        Angular frequency (rad/s)
    G : float
        Network modulus (Pa)
    tau_b : float
        Bond lifetime (s)
    eta_s : float
        Solvent viscosity (Pa·s)

    Returns
    -------
    tuple[float, float]
        (G', G'') in Pa
    """
    wt = omega * tau_b
    wt2 = wt * wt
    denom = 1.0 + wt2
    G_prime = G * wt2 / denom
    G_double_prime = G * wt / denom + eta_s * omega
    return G_prime, G_double_prime


tnt_saos_moduli_vec = jax.jit(jax.vmap(tnt_saos_moduli, in_axes=(0, None, None, None)))


@jax.jit
def tnt_multimode_saos_moduli(
    omega: float, G_modes: jnp.ndarray, tau_modes: jnp.ndarray, eta_s: float
) -> tuple[float, float]:
    """Multi-mode SAOS moduli by superposition.

    G'(ω) = Σ G_k·(ωτ_k)² / (1 + (ωτ_k)²)
    G''(ω) = Σ G_k·(ωτ_k) / (1 + (ωτ_k)²) + η_s·ω

    Parameters
    ----------
    omega : float
        Angular frequency (rad/s)
    G_modes : jnp.ndarray
        Mode moduli (Pa), shape (N,)
    tau_modes : jnp.ndarray
        Mode relaxation times (s), shape (N,)
    eta_s : float
        Solvent viscosity (Pa·s)

    Returns
    -------
    tuple[float, float]
        (G', G'') in Pa
    """
    wt = omega * tau_modes
    wt2 = wt * wt
    denom = 1.0 + wt2
    G_prime = jnp.sum(G_modes * wt2 / denom)
    G_double_prime = jnp.sum(G_modes * wt / denom) + eta_s * omega
    return G_prime, G_double_prime


tnt_multimode_saos_moduli_vec = jax.jit(
    jax.vmap(tnt_multimode_saos_moduli, in_axes=(0, None, None, None))
)


# =============================================================================
# Relaxation
# =============================================================================


@jax.jit
def tnt_base_relaxation(t: float, sigma_0: float, tau_b: float) -> float:
    """Single-exponential stress relaxation for basic TNT.

    σ(t) = σ₀ · exp(-t/τ_b)

    Parameters
    ----------
    t : float
        Time since cessation (s)
    sigma_0 : float
        Initial stress at t=0 (Pa)
    tau_b : float
        Bond lifetime / relaxation time (s)

    Returns
    -------
    float
        Relaxing stress (Pa)
    """
    return sigma_0 * jnp.exp(-t / tau_b)


tnt_base_relaxation_vec = jax.jit(
    jax.vmap(tnt_base_relaxation, in_axes=(0, None, None))
)


@jax.jit
def tnt_multimode_relaxation(
    t: float, sigma_0_modes: jnp.ndarray, tau_modes: jnp.ndarray
) -> float:
    """Multi-mode exponential stress relaxation.

    σ(t) = Σ σ₀_k · exp(-t/τ_k)

    Parameters
    ----------
    t : float
        Time (s)
    sigma_0_modes : jnp.ndarray
        Initial stress per mode (Pa), shape (N,)
    tau_modes : jnp.ndarray
        Relaxation times (s), shape (N,)

    Returns
    -------
    float
        Total relaxing stress (Pa)
    """
    return jnp.sum(sigma_0_modes * jnp.exp(-t / tau_modes))


tnt_multimode_relaxation_vec = jax.jit(
    jax.vmap(tnt_multimode_relaxation, in_axes=(0, None, None))
)


# =============================================================================
# Cates Living Polymer
# =============================================================================


@jax.jit
def tnt_cates_effective_tau(tau_rep: float, tau_break: float) -> float:
    """Effective relaxation time for Cates living polymers.

    In the fast-breaking limit (τ_break << τ_rep)::

        τ_d = √(τ_rep · τ_break)

    Parameters
    ----------
    tau_rep : float
        Reptation time (s)
    tau_break : float
        Average breaking time (s)

    Returns
    -------
    float
        Effective relaxation time τ_d (s)
    """
    return jnp.sqrt(jnp.maximum(tau_rep * tau_break, 1e-30))


# =============================================================================
# ODE Right-Hand Sides for Transient Protocols
# =============================================================================


@jax.jit
def tnt_single_mode_ode_rhs(
    t: float,
    state: jnp.ndarray,
    gamma_dot: float,
    G: float,
    tau_b: float,
) -> jnp.ndarray:
    """ODE right-hand side for single-mode TNT (constant breakage).

    State: [S_xx, S_yy, S_zz, S_xy]

    dS/dt = conv(S, γ̇) + (1/τ_b)·I - (1/τ_b)·S

    where conv = L·S + S·L^T (upper-convected).

    Parameters
    ----------
    t : float
        Time (s), unused
    state : jnp.ndarray
        State vector [S_xx, S_yy, S_zz, S_xy]
    gamma_dot : float
        Applied shear rate (1/s)
    G : float
        Network modulus (Pa), unused in ODE but kept for interface consistency
    tau_b : float
        Bond lifetime (s)

    Returns
    -------
    jnp.ndarray
        Time derivatives [dS_xx/dt, dS_yy/dt, dS_zz/dt, dS_xy/dt]
    """
    S_xx, S_yy, S_zz, S_xy = state

    # Upper-convected derivative terms
    conv_xx, conv_yy, conv_xy = upper_convected_2d(S_xx, S_yy, S_xy, gamma_dot)

    # Breakage rate
    beta = 1.0 / tau_b

    # Creation rate (equilibrium balance: g₀ = β at S=I)
    g0 = beta

    # dS/dt = conv + g₀·I - β·S
    dS_xx = conv_xx + g0 - beta * S_xx
    dS_yy = conv_yy + g0 - beta * S_yy
    dS_zz = g0 - beta * S_zz  # No convective term for zz in simple shear
    dS_xy = conv_xy - beta * S_xy  # No identity contribution for off-diagonal

    return jnp.array([dS_xx, dS_yy, dS_zz, dS_xy])


@jax.jit
def tnt_single_mode_ode_rhs_laos(
    t: float,
    state: jnp.ndarray,
    gamma_0: float,
    omega: float,
    G: float,
    tau_b: float,
) -> jnp.ndarray:
    """ODE right-hand side for LAOS.

    γ̇(t) = γ₀·ω·cos(ωt)

    Parameters
    ----------
    t : float
        Time (s)
    state : jnp.ndarray
        State vector [S_xx, S_yy, S_zz, S_xy]
    gamma_0 : float
        Strain amplitude
    omega : float
        Angular frequency (rad/s)
    G : float
        Network modulus (Pa)
    tau_b : float
        Bond lifetime (s)

    Returns
    -------
    jnp.ndarray
        Time derivatives
    """
    gamma_dot = gamma_0 * omega * jnp.cos(omega * t)
    return tnt_single_mode_ode_rhs(t, state, gamma_dot, G, tau_b)


@jax.jit
def tnt_single_mode_creep_ode_rhs(
    t: float,
    state: jnp.ndarray,
    sigma_applied: float,
    G: float,
    tau_b: float,
    eta_s: float,
) -> jnp.ndarray:
    """ODE right-hand side for creep (stress-controlled).

    State: [S_xx, S_yy, S_zz, S_xy, γ]

    The applied stress is held constant::

        σ = G·S_xy + η_s·γ̇

    solved by ``creep_constrained_rate`` (exact for η_s = 0; start from the
    elastic jump, ``creep_jump_strain``/``affine_step_conformation``).

    Parameters
    ----------
    t : float
        Time (s)
    state : jnp.ndarray
        State vector [S_xx, S_yy, S_zz, S_xy, γ]
    sigma_applied : float
        Applied constant stress (Pa)
    G : float
        Network modulus (Pa)
    tau_b : float
        Bond lifetime (s)
    eta_s : float
        Solvent viscosity (Pa·s)

    Returns
    -------
    jnp.ndarray
        Time derivatives [dS_xx/dt, dS_yy/dt, dS_zz/dt, dS_xy/dt, dγ/dt]
    """
    gamma_dot, d_conf = creep_constrained_rate(
        lambda conf, gd: tnt_single_mode_ode_rhs(t, conf, gd, G, tau_b),
        lambda conf: G * conf[3],
        state[:4],
        sigma_applied,
        eta_s,
        CREEP_TAU_C_REL * tau_b,
        G,
    )
    return jnp.concatenate([d_conf, jnp.array([gamma_dot])])


@jax.jit
def tnt_single_mode_relaxation_ode_rhs(
    t: float,
    state: jnp.ndarray,
    G: float,
    tau_b: float,
) -> jnp.ndarray:
    """ODE right-hand side for stress relaxation (γ̇ = 0).

    Parameters
    ----------
    t : float
        Time (s)
    state : jnp.ndarray
        State vector [S_xx, S_yy, S_zz, S_xy]
    G : float
        Network modulus (Pa)
    tau_b : float
        Bond lifetime (s)

    Returns
    -------
    jnp.ndarray
        Time derivatives
    """
    return tnt_single_mode_ode_rhs(t, state, 0.0, G, tau_b)


# =============================================================================
# Multi-Mode ODE (for StickyRouse, MultiSpecies)
# =============================================================================


@jax.jit
def tnt_multimode_ode_rhs(
    t: float,
    state: jnp.ndarray,
    gamma_dot: float,
    G_modes: jnp.ndarray,
    tau_modes: jnp.ndarray,
) -> jnp.ndarray:
    """ODE right-hand side for multi-mode TNT dynamics.

    State: [S_xx_0, S_yy_0, S_zz_0, S_xy_0, ..., S_xy_{N-1}]
    Total length: 4*N

    Each mode evolves independently with its own (G_k, τ_k).

    Parameters
    ----------
    t : float
        Time (s)
    state : jnp.ndarray
        Concatenated state vector, shape (4*N,)
    gamma_dot : float
        Applied shear rate (1/s)
    G_modes : jnp.ndarray
        Mode moduli (Pa), shape (N,)
    tau_modes : jnp.ndarray
        Mode relaxation times (s), shape (N,)

    Returns
    -------
    jnp.ndarray
        Time derivatives, shape (4*N,)
    """
    n_modes = G_modes.shape[0]
    state_reshaped = state.reshape((n_modes, 4))

    def single_mode_rhs(mode_state, mode_params):
        G_k, tau_k = mode_params
        return tnt_single_mode_ode_rhs(t, mode_state, gamma_dot, G_k, tau_k)

    mode_params = jnp.stack([G_modes, tau_modes], axis=1)
    d_states = jax.vmap(single_mode_rhs)(state_reshaped, mode_params)
    return d_states.flatten()


# =============================================================================
# Variant-Aware ODE RHS Builders (Python-level dispatch before trace)
# =============================================================================
#
# Factory functions that return JIT-compiled ODE RHS functions for specific
# variant combinations. Python-level if/else on (breakage_type, use_fene,
# use_gs) is resolved at JAX trace time, so each combination compiles to an
# optimized function that executes only the relevant code path.
#
# All returned functions accept the full set of variant parameters. Parameters
# irrelevant to the selected variant are passed but ignored by the trace.


def build_tnt_ode_rhs(breakage_type="constant", use_fene=False, use_gs=False):
    """Build a variant-specific ODE RHS for single-mode TNT.

    Parameters
    ----------
    breakage_type : str
        "constant", "bell", "power_law", or "stretch_creation"
    use_fene : bool
        If True, FENE-P stress type (affects creation normalization)
    use_gs : bool
        If True, use Gordon-Schowalter convective derivative

    Returns
    -------
    callable
        JIT-compiled ``f(t, state, gamma_dot, G, tau_b, nu, m_break,
        kappa, L_max, xi) -> dstate`` with state = [S_xx, S_yy, S_zz, S_xy].
    """

    @jax.jit
    def ode_rhs(t, state, gamma_dot, G, tau_b, nu, m_break, kappa, L_max, xi):
        S_xx, S_yy, S_zz, S_xy = state

        # --- Breakage rate beta(S) and creation rate g0 ---
        if breakage_type == "constant":
            beta = 1.0 / tau_b
            g0 = beta
        elif breakage_type == "bell":
            beta = breakage_bell(S_xx, S_yy, S_zz, tau_b, nu)
            g0 = 1.0 / tau_b
        elif breakage_type == "power_law":
            beta = breakage_power_law(S_xx, S_yy, S_zz, tau_b, m_break)
            g0 = 1.0 / tau_b
        elif breakage_type == "stretch_creation":
            beta = 1.0 / tau_b
            tr_S = S_xx + S_yy + S_zz
            stretch = jnp.sqrt(jnp.maximum(tr_S / 3.0, 1e-30))
            g0 = jnp.maximum((1.0 + kappa * (stretch - 1.0)) / tau_b, 0.0)
        else:
            beta = 1.0 / tau_b
            g0 = beta

        # --- FENE-P finite extensibility: scale destruction by the Peterlin
        # factor f(trS) = (L_max^2 - 3)/(L_max^2 - trS), normalized so that
        # f(trS=3) = 1 at equilibrium (S=I), preserving beta*f = beta = g0
        # there. As trS -> L_max^2, f -> inf so -beta*f*S diverges and
        # overwhelms any finite convective growth, capping trS strictly
        # below L_max^2 (standard FENE-P closure). ---
        if use_fene:
            tr_S = S_xx + S_yy + S_zz
            L2 = L_max * L_max
            f_peterlin = (L2 - 3.0) / jnp.maximum(L2 - tr_S, 1e-10)
            beta = beta * f_peterlin

        # --- Convective derivative ---
        if use_gs:
            conv_xx, conv_yy, conv_xy = gordon_schowalter_2d(
                S_xx, S_yy, S_zz, S_xy, gamma_dot, xi
            )
        else:
            conv_xx, conv_yy, conv_xy = upper_convected_2d(S_xx, S_yy, S_xy, gamma_dot)

        # --- dS/dt = conv + g0*I - beta*S ---
        dS_xx = conv_xx + g0 - beta * S_xx
        dS_yy = conv_yy + g0 - beta * S_yy
        dS_zz = g0 - beta * S_zz
        dS_xy = conv_xy - beta * S_xy

        return jnp.array([dS_xx, dS_yy, dS_zz, dS_xy])

    return jax.checkpoint(ode_rhs)


def build_tnt_creep_ode_rhs(breakage_type="constant", use_fene=False, use_gs=False):
    """Build variant-specific creep ODE RHS (5-state: S + gamma).

    Stress is held constant; shear rate derived from stress constraint.

    Returns
    -------
    callable
        JIT-compiled ``f(t, state, sigma_applied, G, tau_b, eta_s, nu,
        m_break, kappa, L_max, xi) -> dstate`` with
        state = [S_xx, S_yy, S_zz, S_xy, gamma].
    """
    rate_ode = build_tnt_ode_rhs(breakage_type, use_fene, use_gs)

    @jax.jit
    def ode_rhs(
        t,
        state,
        sigma_applied,
        G,
        tau_b,
        eta_s,
        nu,
        m_break,
        kappa,
        L_max,
        xi,
    ):
        def stress_fn(conf):
            if use_fene:
                return stress_fene_xy(conf[0], conf[1], conf[2], conf[3], G, L_max)
            return stress_linear_xy(conf[3], G)

        def conf_rate(conf, gd):
            return rate_ode(t, conf, gd, G, tau_b, nu, m_break, kappa, L_max, xi)

        gamma_dot, d_conf = creep_constrained_rate(
            conf_rate,
            stress_fn,
            state[:4],
            sigma_applied,
            eta_s,
            CREEP_TAU_C_REL * tau_b,
            G,
        )
        return jnp.concatenate([d_conf, jnp.array([gamma_dot])])

    return jax.checkpoint(ode_rhs)


def build_tnt_laos_ode_rhs(breakage_type="constant", use_fene=False, use_gs=False):
    """Build variant-specific LAOS ODE RHS.

    Oscillatory shear: gamma_dot(t) = gamma_0 * omega * cos(omega * t).

    Returns
    -------
    callable
        JIT-compiled ``f(t, state, gamma_0, omega, G, tau_b, nu,
        m_break, kappa, L_max, xi) -> dstate``.
    """
    rate_ode = build_tnt_ode_rhs(breakage_type, use_fene, use_gs)

    @jax.jit
    def ode_rhs(
        t,
        state,
        gamma_0,
        omega,
        G,
        tau_b,
        nu,
        m_break,
        kappa,
        L_max,
        xi,
    ):
        gamma_dot = gamma_0 * omega * jnp.cos(omega * t)
        return rate_ode(
            t,
            state,
            gamma_dot,
            G,
            tau_b,
            nu,
            m_break,
            kappa,
            L_max,
            xi,
        )

    return jax.checkpoint(ode_rhs)


def build_tnt_relaxation_ode_rhs(
    breakage_type="constant", use_fene=False, use_gs=False
):
    """Build variant-specific relaxation ODE RHS (gamma_dot = 0).

    Returns
    -------
    callable
        JIT-compiled ``f(t, state, G, tau_b, nu, m_break, kappa,
        L_max, xi) -> dstate``.
    """
    rate_ode = build_tnt_ode_rhs(breakage_type, use_fene, use_gs)

    @jax.jit
    def ode_rhs(t, state, G, tau_b, nu, m_break, kappa, L_max, xi):
        return rate_ode(
            t,
            state,
            0.0,
            G,
            tau_b,
            nu,
            m_break,
            kappa,
            L_max,
            xi,
        )

    return jax.checkpoint(ode_rhs)
