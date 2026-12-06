"""JIT-compiled ODE kernels for ITT-MCT models.

This module provides high-performance JAX-jitted functions for ITT-MCT
protocol integrations using the Volterra ODE approach with Prony modes.

Functions
---------
f12_volterra_flow_curve_rhs
    ODE right-hand side for steady flow with F₁₂ model
f12_volterra_startup_rhs
    ODE right-hand side for startup flow
f12_volterra_oscillation_rhs
    ODE right-hand side for small amplitude oscillation
f12_volterra_creep_rhs
    ODE right-hand side for creep compliance
f12_volterra_relaxation_rhs
    ODE right-hand side for stress relaxation
f12_volterra_laos_rhs
    ODE right-hand side for large amplitude oscillatory shear

Notes
-----
The Volterra approach converts the integral MCT equation to ODEs using
auxiliary variables Kᵢ for each Prony mode:

    dKᵢ/dt = -Kᵢ/τᵢ + gᵢ × m(Φ) × dΦ/dt

This is the "running memory kernel Prony" form appropriate for MCT's
state-dependent kernel m(Φ). The m(Φ) factor is evaluated at the current
correlator value, not at a fixed reference — this is required because the
memory kernel evolves with the correlator. For a FIXED kernel, the simpler
dKᵢ/dt = -Kᵢ/τᵢ + gᵢ × dΦ/dt (standard Prony) would apply.

The memory integral ∫₀^t m(t-s) f(s) ds becomes Σᵢ Kᵢ(t).

Schematic Approximations
------------------------
This module implements the F₁₂ *schematic* ITT-MCT model, which makes several
simplifications compared to the full microscopic theory:

1. **Scalar correlator**: Full MCT tracks Φ(k,t) at each wave vector k.
   The schematic model uses a single scalar Φ(t) representing an "average"
   correlator. This loses k-dependent information but enables fast computation.

2. **Polynomial memory kernel**: Full MCT computes m(k,t) from integrals over
   all wave vectors weighted by the structure factor S(k). The F₁₂ schematic
   uses m(Φ) = v₁Φ + v₂Φ², which captures the essential feedback mechanism
   (slow relaxation → strong cage → slower relaxation) with empirical vertices.

3. **Strain decorrelation**: Full ITT-MCT advects wave vectors under flow,
   computing how each k(t,t') evolves. The schematic model approximates this
   with a simple decorrelation function h(γ) that depends only on accumulated
   strain, not on the detailed advection history.

4. **Stress from single correlator**: Full theory integrates over k-space.
   The schematic uses σ(t) = ∫ γ̇(t') G_∞ Φ(t,t')² dt', which captures
   qualitative behavior but not quantitative stress magnitudes.

These approximations are standard in the MCT literature (see Fuchs & Cates 2002,
Brader et al. 2008) and provide good qualitative predictions with ~5 parameters.
"""

from functools import partial

import numpy as np

from rheojax.core.jax_config import safe_import_jax

jax, jnp = safe_import_jax()


# =============================================================================
# F₁₂ Memory Kernel Helpers
# =============================================================================


@partial(jax.jit, static_argnames=())
def f12_memory(
    phi: jnp.ndarray,
    v1: float,
    v2: float,
) -> jnp.ndarray:
    """F₁₂ memory kernel m(Φ) = v₁Φ + v₂Φ².

    SCHEMATIC APPROXIMATION: The full MCT memory kernel involves a k-space
    integral over vertex functions V(k,q,|k-q|) weighted by S(k). The F₁₂
    polynomial form is the simplest approximation that captures the glass
    transition bifurcation at v₂ = 4 (for v₁ = 0).
    """
    return v1 * phi + v2 * phi * phi


@partial(jax.jit, static_argnames=())
def strain_decorrelation_gaussian(
    gamma: jnp.ndarray,
    gamma_c: float,
) -> jnp.ndarray:
    """Gaussian strain decorrelation h(γ) = exp(-(γ/γ_c)²).

    This is the most common form in the ITT-MCT literature (Fuchs & Cates 2002).
    It provides faster decay at large strains than the Lorentzian form.

    SCHEMATIC APPROXIMATION: Full ITT-MCT tracks advected wave vectors k(t,t')
    and computes decorrelation from the angle-averaged correlation of advected
    density modes. The Gaussian form is an empirical fit to this behavior.
    """
    return jnp.exp(-((gamma / gamma_c) ** 2))


@partial(jax.jit, static_argnames=())
def strain_decorrelation_lorentzian(
    gamma: jnp.ndarray,
    gamma_c: float,
) -> jnp.ndarray:
    """Lorentzian strain decorrelation h(γ) = 1 / (1 + (γ/γ_c)²).

    Alternative form with slower algebraic decay at large strains.
    Used in some MCT studies (e.g., Brader et al. 2008).

    Compared to Gaussian:
    - Slower decay: h(γ) ~ 1/γ² vs exp(-γ²)
    - Broader transition region around γ_c
    - May better capture materials with extended yielding transitions
    """
    return 1.0 / (1.0 + (gamma / gamma_c) ** 2)


@partial(jax.jit, static_argnames=("use_lorentzian",))
def strain_decorrelation(
    gamma: jnp.ndarray,
    gamma_c: float,
    use_lorentzian: bool = False,
) -> jnp.ndarray:
    """Strain decorrelation function h(γ) for ITT-MCT.

    Parameters
    ----------
    gamma : jnp.ndarray
        Accumulated strain since reference time
    gamma_c : float
        Critical strain for cage breaking (typically 0.05-0.2)
    use_lorentzian : bool, default False
        If True, use Lorentzian form h(γ) = 1/(1+(γ/γ_c)²)
        If False (default), use Gaussian form h(γ) = exp(-(γ/γ_c)²)

    Returns
    -------
    jnp.ndarray
        Decorrelation factor h(γ) in [0, 1]

    Notes
    -----
    SCHEMATIC APPROXIMATION: This function replaces the full advected-wavevector
    calculation of the two-time correlator Φ(t,t'). In full ITT-MCT:

        Φ(t,t') = ⟨ρ_k(t,t')(t) ρ_{-k}(t')⟩ / NS(k)

    where k(t,t') is the back-advected wave vector. The schematic approximation
    factors this as Φ(t,t') ≈ Φ_eq(t-t') × h(γ(t,t')), which captures the
    essential physics that accumulated strain destroys the cage correlation.
    """
    if use_lorentzian:
        return strain_decorrelation_lorentzian(gamma, gamma_c)
    else:
        return strain_decorrelation_gaussian(gamma, gamma_c)


# =============================================================================
# Flow Curve (Steady Shear) Integration
# =============================================================================


@partial(jax.jit, static_argnames=("n_modes", "use_lorentzian", "memory_form"))
def f12_volterra_flow_curve_rhs(
    state: jnp.ndarray,
    t: float,
    gamma_dot: float,
    v1: float,
    v2: float,
    Gamma: float,
    gamma_c: float,
    G_inf: float,
    g: jnp.ndarray,  # Prony amplitudes
    tau: jnp.ndarray,  # Prony times
    n_modes: int,
    use_lorentzian: bool = False,
    memory_form: str = "simplified",
) -> jnp.ndarray:
    """ODE right-hand side for steady flow correlator evolution.

    State vector: [Φ, K₁, K₂, ..., K_n, γ_accumulated]
    where Kᵢ are Prony mode auxiliary variables.

    Parameters
    ----------
    state : jnp.ndarray
        Current state [Φ, K₁...K_n, γ]
    t : float
        Current time
    gamma_dot : float
        Applied shear rate
    v1, v2 : float
        F₁₂ vertex coefficients
    Gamma : float
        Bare relaxation rate
    gamma_c : float
        Critical strain for decorrelation
    G_inf : float
        High-frequency modulus
    g, tau : jnp.ndarray
        Prony mode amplitudes and times
    n_modes : int
        Number of Prony modes
    use_lorentzian : bool, default False
        Use Lorentzian (True) or Gaussian (False) decorrelation
    memory_form : str, default "simplified"
        Memory kernel form:
        - "simplified": single decorrelation h[γ_acc] (standard schematic)
        - "full": two-time decorrelation h[γ_total] × h[γ_mode] per Prony mode

    Returns
    -------
    jnp.ndarray
        Time derivatives [dΦ/dt, dK₁/dt, ..., dK_n/dt, dγ/dt]
    """
    # Unpack state (gamma_accumulated not needed in this RHS: the
    # memory-kernel double-count fix removed its only consumer, the
    # strain-decorrelated advected correlator used for m(Phi))
    phi = state[0]
    K = state[1 : 1 + n_modes]

    # Memory integral from Prony modes: ∫ m(t-s) dΦ/ds ds ≈ Σ Kᵢ
    # g, tau are Prony-fit to the m(t) time series itself
    # (prony_decompose_memory), so the standard/fixed-kernel Prony form
    # applies (no extra m(Φ) factor here — see the dK_dt update below).
    memory_integral = jnp.sum(K)

    # MCT equation: dΦ/dt = -Γ(Φ + memory_integral)
    dphi_dt = -Gamma * (phi + memory_integral)

    # Prony mode evolution with memory form selection
    if memory_form == "full":
        # Full two-time: mode-specific decorrelation h[γ_dot × τᵢ]
        # Each Prony mode sees strain accumulated over its characteristic time
        gamma_mode = gamma_dot * tau  # Effective strain age per mode
        h_mode = strain_decorrelation(gamma_mode, gamma_c, use_lorentzian)
        # Mode evolution with mode-specific memory decorrelation. g, tau are
        # Prony-fit to the m(t) time series itself (prony_decompose_memory),
        # so the standard/fixed-kernel Prony form applies here — no extra
        # m(Φ) factor (see module docstring "For a FIXED kernel ... standard
        # Prony"); multiplying by m_phi again would double-count the
        # state-dependence already baked into g, tau.
        dK_dt = -K / tau + g * h_mode * dphi_dt
    else:
        # Simplified: single decorrelation (standard schematic behavior)
        dK_dt = -K / tau + g * dphi_dt

    # Strain accumulation
    dgamma_dt = gamma_dot

    return jnp.concatenate([jnp.array([dphi_dt]), dK_dt, jnp.array([dgamma_dt])])


# =============================================================================
# Startup Flow Integration
# =============================================================================


@partial(jax.jit, static_argnames=("n_modes", "use_lorentzian", "memory_form"))
def f12_volterra_startup_rhs(
    state: jnp.ndarray,
    t: float,
    gamma_dot: float,
    v1: float,
    v2: float,
    Gamma: float,
    gamma_c: float,
    G_inf: float,
    g: jnp.ndarray,
    tau: jnp.ndarray,
    n_modes: int,
    use_lorentzian: bool = False,
    memory_form: str = "simplified",
) -> jnp.ndarray:
    """ODE right-hand side for startup flow.

    State vector: [Φ, K₁, ..., K_n, γ, σ]

    Tracks stress evolution σ(t) = γ̇ ∫₀^t G(t') dt' during startup.

    Parameters
    ----------
    memory_form : str, default "simplified"
        Memory kernel form: "simplified" or "full"
    """
    # Unpack state
    phi = state[0]
    K = state[1 : 1 + n_modes]
    gamma_acc = state[1 + n_modes]
    # state[2 + n_modes] is sigma (stress) - computed separately

    # Strain decorrelation
    h_gamma = strain_decorrelation(gamma_acc, gamma_c, use_lorentzian)
    phi_advected = phi * h_gamma

    # Memory integral: g, tau are Prony-fit to the m(t) time series itself
    # (prony_decompose_memory), so the standard/fixed-kernel Prony form
    # applies below (no extra m(Φ) factor).
    memory_integral = jnp.sum(K)

    # Correlator evolution
    dphi_dt = -Gamma * (phi + memory_integral)

    # Prony modes with memory form selection
    if memory_form == "full":
        gamma_mode = gamma_dot * tau
        h_mode = strain_decorrelation(gamma_mode, gamma_c, use_lorentzian)
        dK_dt = -K / tau + g * h_mode * dphi_dt
    else:
        dK_dt = -K / tau + g * dphi_dt

    # Strain accumulation
    dgamma_dt = gamma_dot

    # Stress accumulation: dσ/dt = G_∞ Φ_adv(t)² γ̇  (Fuchs & Cates 2002)
    dsigma_dt = G_inf * phi_advected * phi_advected * gamma_dot

    return jnp.concatenate(
        [jnp.array([dphi_dt]), dK_dt, jnp.array([dgamma_dt, dsigma_dt])]
    )


# =============================================================================
# Small Amplitude Oscillation (SAOS)
# =============================================================================


@partial(jax.jit, static_argnames=("n_modes",))
def f12_equilibrium_correlator_rhs(
    state: jnp.ndarray,
    t: float,
    v1: float,
    v2: float,
    Gamma: float,
    g: jnp.ndarray,
    tau: jnp.ndarray,
    n_modes: int,
) -> jnp.ndarray:
    """ODE for equilibrium (quiescent) correlator Φ_eq(t).

    State: [Φ, K₁, ..., K_n]

    No strain decorrelation - pure relaxation dynamics.
    """
    phi = state[0]
    K = state[1 : 1 + n_modes]

    # Memory integral: g, tau are Prony-fit to the m(t) time series itself
    # (prony_decompose_memory), so the standard/fixed-kernel Prony form
    # applies (no extra m(Φ) factor — see module docstring). v1, v2 are kept
    # in the signature for call-site/API compatibility with the other
    # Volterra RHS functions.
    memory_integral = jnp.sum(K)

    # Correlator decay
    dphi_dt = -Gamma * (phi + memory_integral)

    # Prony modes
    dK_dt = -K / tau + g * dphi_dt

    return jnp.concatenate([jnp.array([dphi_dt]), dK_dt])


@partial(jax.jit, static_argnames=())
def compute_complex_modulus_from_correlator(
    omega: jnp.ndarray,
    t: jnp.ndarray,
    phi_eq: jnp.ndarray,
    G_inf: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute G*(ω) from equilibrium correlator via Fourier transform.

    G*(ω) = iω ∫₀^∞ G(t) e^{-iωt} dt
          = iω × G_inf × ∫₀^∞ Φ_eq(t) e^{-iωt} dt

    Parameters
    ----------
    omega : jnp.ndarray
        Angular frequencies (rad/s)
    t : jnp.ndarray
        Time array for correlator
    phi_eq : jnp.ndarray
        Equilibrium correlator values
    G_inf : float
        High-frequency modulus

    Returns
    -------
    G_prime : jnp.ndarray
        Storage modulus G'(ω)
    G_double_prime : jnp.ndarray
        Loss modulus G''(ω)
    """

    # G(t) = G_∞ Φ_eq(t)²  (Fuchs & Cates 2002), piecewise-linear between
    # nodes with G(0) = G_∞ (Φ(0) = 1) prepended and G(t_end) held constant.
    # Each segment is integrated against e^{-iωt} exactly (trapezoid on the
    # log grid aliases once ω Δt ~ 1, which gave G'' < 0 at ω ~ 1e3), via
    # G*(ω) = G_∞ [f_0 + Σ_j s_j e^{-iωt_j}(1 - e^{-iωΔ_j})/(iω)],
    # s_j = Δf_j/Δ_j; expm1 keeps ωΔ_j << 1 free of cancellation.
    tt = jnp.concatenate([jnp.zeros(1), t])
    ff = jnp.concatenate([jnp.ones(1), phi_eq * phi_eq])
    dt = jnp.diff(tt)
    slope = jnp.diff(ff) / jnp.where(dt > 0, dt, 1.0)

    def modulus_single_omega(omega_val):
        seg = (
            slope
            * jnp.exp(-1j * omega_val * tt[:-1])
            * (-jnp.expm1(-1j * omega_val * dt))
            / (1j * omega_val)
        )
        return G_inf * (ff[0] + jnp.sum(seg))

    G_star = jax.vmap(modulus_single_omega)(omega)

    G_prime = jnp.real(G_star)
    G_double_prime = jnp.imag(G_star)

    return G_prime, G_double_prime


# =============================================================================
# Creep Compliance Integration
# =============================================================================


@partial(jax.jit, static_argnames=("n_modes", "use_lorentzian", "memory_form"))
def f12_volterra_creep_rhs(
    state: jnp.ndarray,
    t: float,
    sigma_applied: float,
    v1: float,
    v2: float,
    Gamma: float,
    gamma_c: float,
    G_inf: float,
    g: jnp.ndarray,
    tau: jnp.ndarray,
    n_modes: int,
    use_lorentzian: bool = False,
    memory_form: str = "simplified",
) -> jnp.ndarray:
    """ODE right-hand side for creep at constant stress.

    State: [Φ, K₁, ..., K_n, γ, γ̇]

    The shear rate γ̇(t) is implicitly determined by the constraint
    σ₀ = ∫ γ̇(t') G(t,t') dt'.

    For simplicity, we use an explicit approximation where γ̇ adjusts
    to maintain the applied stress.

    Parameters
    ----------
    memory_form : str, default "simplified"
        Memory kernel form: "simplified" or "full"
    """
    # Unpack state
    phi = state[0]
    K = state[1 : 1 + n_modes]
    gamma_acc = state[1 + n_modes]
    gamma_dot_current = state[2 + n_modes]

    # Strain decorrelation
    h_gamma = strain_decorrelation(gamma_acc, gamma_c, use_lorentzian)
    phi_advected = phi * h_gamma

    # Memory integral: g, tau are Prony-fit to the m(t) time series itself
    # (prony_decompose_memory), so the standard/fixed-kernel Prony form
    # applies below (no extra m(Φ) factor).
    memory_integral = jnp.sum(K)

    # Correlator evolution
    dphi_dt = -Gamma * (phi + memory_integral)

    # Prony modes with memory form selection
    if memory_form == "full":
        gamma_mode = gamma_dot_current * tau
        h_mode = strain_decorrelation(gamma_mode, gamma_c, use_lorentzian)
        dK_dt = -K / tau + g * h_mode * dphi_dt
    else:
        dK_dt = -K / tau + g * dphi_dt

    # Strain rate from stress constraint (simplified)
    # σ = G(t) × γ̇ → γ̇ ≈ σ / G(t) where G(t) = G_inf × Φ²
    # (Fuchs & Cates 2002; consistent with the startup/SAOS kernels which use Φ²)
    G_current = G_inf * jnp.maximum(phi_advected, 1e-10) ** 2
    gamma_dot_target = sigma_applied / G_current

    # Cap at the bare (fully-decorrelated) Newtonian rate σ₀/η₀ with
    # η₀ = G_inf/Γ: Γ is this model's "bare relaxation rate" and G_inf its
    # high-frequency modulus (see f12_volterra_flow_curve_rhs's docstring
    # above), so G_inf/Γ is the Maxwell-type modulus×relaxation-time bare
    # viscosity scale of the fully cage-broken (Φ→0) fluid — the same Γ used
    # a few lines below for tau_adjust = 1/Γ. Without this cap,
    # gamma_dot_target is unbounded as phi_advected -> 0: once accumulated
    # strain crosses gamma_c, h(γ) drives
    # phi_advected toward the 1e-10 floor, G_current toward its square, and
    # gamma_dot_target toward ~1e17-1e19 within a 20s window regardless of how
    # small sigma_applied is (there is no restoring force once cage-breaking
    # starts). A fully decorrelated material is just a Newtonian fluid, so the
    # rate must saturate at σ₀/η₀ rather than diverge.
    gamma_dot_fluid = sigma_applied * Gamma / G_inf
    gamma_dot_target = jnp.minimum(gamma_dot_target, gamma_dot_fluid)

    # Smooth adjustment toward target rate
    tau_adjust = 1.0 / Gamma  # Adjustment timescale
    dgamma_dot_dt = (gamma_dot_target - gamma_dot_current) / tau_adjust

    # Strain accumulation
    dgamma_dt = gamma_dot_current

    return jnp.concatenate(
        [jnp.array([dphi_dt]), dK_dt, jnp.array([dgamma_dt, dgamma_dot_dt])]
    )


# =============================================================================
# Stress Relaxation Integration
# =============================================================================


@partial(jax.jit, static_argnames=("n_modes", "use_lorentzian", "memory_form"))
def f12_volterra_relaxation_rhs(
    state: jnp.ndarray,
    t: float,
    gamma_pre: float,
    v1: float,
    v2: float,
    Gamma: float,
    gamma_c: float,
    G_inf: float,
    g: jnp.ndarray,
    tau: jnp.ndarray,
    n_modes: int,
    use_lorentzian: bool = False,
    memory_form: str = "simplified",
) -> jnp.ndarray:
    """ODE right-hand side for stress relaxation after cessation of flow.

    State: [Φ, K₁, ..., K_n, σ]

    After stopping, γ̇ = 0 but the correlator continues to evolve
    with memory of the pre-shear history.

    Parameters
    ----------
    memory_form : str, default "simplified"
        Memory kernel form: "simplified" or "full"
    """
    # Unpack state
    phi = state[0]
    K = state[1 : 1 + n_modes]
    # state[1 + n_modes] is sigma (stress) - computed separately

    # Strain decorrelation is encoded entirely in the initial condition
    # Φ(0) = h(γ_pre) (see docstring below); gamma_c/use_lorentzian remain
    # in the signature for call-site/API compatibility with the other
    # Volterra RHS functions.

    # Memory integral: g, tau are Prony-fit to the m(t) time series itself
    # (prony_decompose_memory), so the standard/fixed-kernel Prony form
    # applies below (no extra m(Φ) factor).
    memory_integral = jnp.sum(K)

    # Correlator evolution (toward equilibrium, modulated by pre-strain)
    dphi_dt = -Gamma * (phi + memory_integral)

    # Prony modes with memory form selection
    # For relaxation (γ̇=0), full form reduces to simplified since γ_mode = 0
    # But we keep the structure for consistency
    if memory_form == "full":
        # During relaxation, γ̇=0, so h_mode → 1 (no additional decorrelation)
        # This is physically correct: no strain accumulation during relaxation
        dK_dt = -K / tau + g * dphi_dt
    else:
        dK_dt = -K / tau + g * dphi_dt

    # Stress relaxation: σ(t) = G_∞ γ_pre Φ(t)²  (Fuchs & Cates 2002)
    # where Φ(0) = h(γ_pre) encodes step-strain decorrelation via the IC.
    # dσ/dt = G_∞ γ_pre × 2Φ dΦ/dt  (no extra h — it's in the IC)
    dsigma_dt = G_inf * gamma_pre * 2.0 * phi * dphi_dt

    return jnp.concatenate([jnp.array([dphi_dt]), dK_dt, jnp.array([dsigma_dt])])


# =============================================================================
# LAOS (Large Amplitude Oscillatory Shear)
# =============================================================================


def fit_laos_stress_modes(
    t: np.ndarray,
    phi_eq: np.ndarray,
    G_inf: float,
    Gamma: float,
    omega: float,
    modes_per_decade: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Prony-decompose the linear relaxation modulus G(s) = G_inf Φ_eq(s)².

    Non-negative least squares of G(s) onto exponentials exp(-s/λ_k) plus
    one non-decaying (rate 0) mode that carries a glass plateau Φ_eq(∞)².
    λ_k are log-spaced in [max(0.05/Γ, t[1]), 3 t_max] (Φ² cannot vary
    faster than ~exp(-2Γ s)). Host-side (NumPy/SciPy); callers pass concrete arrays.

    Parameters
    ----------
    t : array, shape (N,)
        Lag-time grid, t[0] == 0.
    phi_eq : array, shape (N,)
        Equilibrium correlator on ``t``.

    omega : float
        Drive frequency (unused; kept for API compatibility -- fast modes
        carry viscous stress at every ω so no ω-dependent mode floor applies).

    Returns
    -------
    G_modes, rates : arrays, shape (M,)
        Mode moduli (Pa) and decay rates 1/λ_k (rate 0 = elastic mode).
    """
    from scipy.optimize import lsq_linear

    t = np.asarray(t, dtype=float)
    G = float(G_inf) * np.asarray(phi_eq, dtype=float) ** 2
    # Fast modes still carry viscous stress G_k λ_k γ̇ (dropping them under-
    # predicts G'' at low ω), so there is no ω-dependent floor. Only Φ²'s own
    # decay scale (Γ can wander to ~1e5 in fits) and the grid resolution
    # (no data below t[1]) bound the fastest mode.
    lam_min = max(0.05 / max(float(Gamma), 1e-12), float(t[1]) if len(t) > 1 else 0.0)
    lam_max = max(3.0 * t[-1], 10.0 * lam_min)
    n = max(int(np.ceil(modes_per_decade * np.log10(lam_max / lam_min))) + 1, 2)
    rates = np.concatenate(
        [[0.0], 1.0 / np.logspace(np.log10(lam_min), np.log10(lam_max), n)]
    )
    A = np.exp(-t[:, None] * rates[None, :])
    # Relative weighting keeps the late-time tail (small G) resolved.
    w = 1.0 / np.maximum(G, 1e-3 * G_inf)
    G_modes = lsq_linear(A * w[:, None], G * w, bounds=(0.0, np.inf), method="bvls").x
    return G_modes, rates


def laos_max_step(gamma_0, omega, gamma_c):
    """Step cap that resolves the h(gamma)^2 windows of the LAOS stress ODE.

    h^2 is nonzero only for |gamma| <~ gamma_c, i.e. in windows of width
    ~gamma_c/(gamma_0 omega) around the strain zero crossings; an adaptive
    integrator can otherwise step clean over them. At small amplitude the
    cap is one drive period (inactive). Traceable (jnp only).
    """
    window = 0.2 * gamma_c / (jnp.abs(gamma_0) * omega)
    return jnp.minimum(2.0 * jnp.pi / omega, window)


@partial(jax.jit, static_argnames=("use_lorentzian",))
def f12_volterra_laos_rhs(
    state: jnp.ndarray,
    t: float,
    gamma_0: float,
    omega: float,
    gamma_c: float,
    G_modes: jnp.ndarray,
    rates: jnp.ndarray,
    use_lorentzian: bool = False,
) -> jnp.ndarray:
    """ODE right-hand side for LAOS.

    State: [σ_1, ..., σ_M] (Prony-mode stresses; total σ = Σ σ_k).

    Applied strain γ(t) = γ₀ sin(ωt). The stress is the Volterra integral
    σ(t) = ∫₀^t γ̇(t') h(γ(t'))² G(t - t') dt' with the *lag-time* relaxation
    modulus G(s) = G_∞ Φ_eq(s)² (Prony form G_k, rate_k from
    :func:`fit_laos_stress_modes`), i.e. dσ_k/dt = G_k h² γ̇ - rate_k σ_k.
    The correlator is never evaluated at absolute time (that froze the stress
    once Φ(t) → 0). h² is the same decorrelation factor as Φ_adv² in the
    startup kernel, here evaluated at the instantaneous strain |γ(t)|.
    """
    gamma_current = gamma_0 * jnp.sin(omega * t)
    gamma_dot_current = gamma_0 * omega * jnp.cos(omega * t)
    h_gamma = strain_decorrelation(jnp.abs(gamma_current), gamma_c, use_lorentzian)
    return G_modes * h_gamma * h_gamma * gamma_dot_current - rates * state


# =============================================================================
# Harmonic Analysis for LAOS
# =============================================================================


@partial(jax.jit, static_argnames=("n_harmonics",))
def extract_laos_harmonics(
    t: jnp.ndarray,
    sigma: jnp.ndarray,
    omega: float,
    n_harmonics: int = 5,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Extract Fourier harmonics from LAOS stress response.

    σ(t) = Σ_n [σ'_n sin(nωt) + σ''_n cos(nωt)]

    Parameters
    ----------
    t : jnp.ndarray
        Time array
    sigma : jnp.ndarray
        Stress response
    omega : float
        Fundamental frequency
    n_harmonics : int, default 5
        Number of harmonics to extract (including fundamental)

    Returns
    -------
    sigma_prime_n : jnp.ndarray
        In-phase (elastic) coefficients [σ'₁, σ'₃, σ'₅, ...]
    sigma_double_prime_n : jnp.ndarray
        Out-of-phase (viscous) coefficients [σ''₁, σ''₃, σ''₅, ...]
    """
    # Normalize by the ACTUAL integration span, not a single period: t may
    # (and by the docstring's own contract, often should, to let transients
    # decay) cover several periods, and ∫ over N periods of a periodic
    # signal is N times the single-period integral. Dividing by the true
    # span t[-1]-t[0] reduces to the standard 2/T single-period formula when
    # t spans exactly one period, and stays correct for N periods (avoiding
    # an ~N-fold inflation of every harmonic amplitude).
    t_span = t[-1] - t[0]

    # Build odd harmonic indices (1, 3, 5, ...) as a static array at trace time.
    # n_harmonics is static (static_argnames), so this list is resolved at compile
    # time and the resulting jnp.array has a fixed, known shape.
    n_vec = jnp.array(list(range(1, 2 * n_harmonics, 2)), dtype=jnp.float64)
    # n_vec: shape (n_harmonics,)

    # Compute all harmonic basis functions simultaneously.
    # n_vec[:, None] * omega * t[None, :] → shape (n_harmonics, len_t)
    phase = n_vec[:, None] * (omega * t[None, :])
    sin_mat = jnp.sin(phase)  # (n_harmonics, len_t)
    cos_mat = jnp.cos(phase)  # (n_harmonics, len_t)

    # sigma[None, :] broadcasts to (n_harmonics, len_t)
    sigma_sin = sigma[None, :] * sin_mat  # (n_harmonics, len_t)
    sigma_cos = sigma[None, :] * cos_mat  # (n_harmonics, len_t)

    # Vectorised trapezoid integration over time axis (axis=1).
    # jnp.trapezoid accepts 2D y with axis= keyword: output shape (n_harmonics,).
    integrals_sin = jnp.trapezoid(sigma_sin, t, axis=1)
    integrals_cos = jnp.trapezoid(sigma_cos, t, axis=1)

    sigma_primes = 2.0 * integrals_sin / t_span
    sigma_double_primes = 2.0 * integrals_cos / t_span

    return sigma_primes, sigma_double_primes
