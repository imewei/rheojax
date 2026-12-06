"""diffrax-based ODE solvers for ITT-MCT models.

This module provides JAX-native ODE solving using diffrax, enabling:
- JIT compilation of entire solve loops
- vmap parallelization over shear rates
- Automatic differentiation through ODE solutions
- Adaptive time stepping with early termination

The diffrax solvers provide 100-500x speedup over scipy-based integration.

Functions
---------
solve_flow_curve_single
    Solve flow curve ODE for a single shear rate
solve_flow_curve_batch
    Vectorized solve over multiple shear rates
compute_adaptive_t_max
    Physics-based adaptive integration time

Notes
-----
diffrax requires vector fields with signature `f(t, y, args)` where args
is a PyTree containing all parameters. This differs from the scipy-style
signature used in _kernels.py.

References
----------
- diffrax documentation: https://docs.kidger.site/diffrax/
- Patrick Kidger (2021) "On Neural Differential Equations", arXiv:2202.02435
"""

import functools
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from rheojax.core.jax_config import lazy_import, safe_import_jax

diffrax = lazy_import("diffrax")
from rheojax.logging import get_logger
from rheojax.models.itt_mct._kernels import (
    f12_equilibrium_correlator_rhs,
    f12_volterra_creep_rhs,
    f12_volterra_laos_rhs,
    f12_volterra_relaxation_rhs,
    f12_volterra_startup_rhs,
    fit_laos_stress_modes,
    laos_max_step,
    strain_decorrelation,
)

jax, jnp = safe_import_jax()

logger = get_logger(__name__)


# =============================================================================
# Parameter Container for diffrax
# =============================================================================


class FlowCurveParams(NamedTuple):
    """Parameters for flow curve ODE integration.

    Using NamedTuple for JAX compatibility (PyTree).
    Only contains JAX-compatible types (float, jnp.ndarray).
    Non-JAX fields (n_modes, use_lorentzian, memory_form) are
    captured in vector field closures via make_flow_curve_*().
    """

    gamma_dot: float  # Shear rate
    v1: float  # Linear vertex
    v2: float  # Quadratic vertex
    Gamma: float  # Bare relaxation rate
    gamma_c: float  # Critical strain
    G_inf: float  # High-frequency modulus
    g: jnp.ndarray  # Prony amplitudes
    tau: jnp.ndarray  # Prony times


@functools.partial(jax.jit, static_argnums=(0, 6))
def _solve_trajectory(
    vector_field: Callable,
    state0: jnp.ndarray,
    params: NamedTuple,
    t_array: jnp.ndarray,
    rtol: float,
    atol: float,
    max_steps: int,
    dtmax: float | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Shared diffrax trajectory-solve helper for SaveAt(ts=...) sites.

    Used by every ITT-MCT protocol except flow curve (which vmaps over
    many shear rates and only needs the final state, SaveAt(t1=True)).
    These sites solve one condition per call and need the full
    trajectory at the caller's t_eval array.

    JIT-compiled with `vector_field` and `max_steps` static: repeat
    calls with the same vector-field closure (see the `make_*_vector_field`
    factories' `lru_cache`, which keeps closure identity stable across
    calls) and the same t_array shape reuse the compiled trace instead
    of retracing every call.

    Returns
    -------
    ys : jnp.ndarray, shape (len(t_array), state_dim)
        Full state trajectory at the requested times.
    failed : jnp.ndarray (scalar bool)
        True if the solver did not report success, or the output
        contains NaN. Callers use this to trigger a whole-call scipy
        fallback (see the migration spec's "Fallback strategy" section).
    """
    t_array = jnp.asarray(t_array)
    term = diffrax.ODETerm(vector_field)
    solver = diffrax.Tsit5()
    stepsize_controller = diffrax.PIDController(rtol=rtol, atol=atol, dtmax=dtmax)

    solution = diffrax.diffeqsolve(
        term,
        solver,
        t0=0.0,
        t1=jnp.max(t_array),
        dt0=0.01,
        y0=state0,
        args=params,
        stepsize_controller=stepsize_controller,
        saveat=diffrax.SaveAt(ts=t_array),
        max_steps=max_steps,
        throw=False,
    )

    solver_ok = solution.result == diffrax.RESULTS.successful
    has_nan = jnp.any(jnp.isnan(solution.ys))
    failed = (~solver_ok) | has_nan

    return solution.ys, failed


class EquilibriumCorrelatorParams(NamedTuple):
    """Parameters for the equilibrium (quiescent) correlator ODE."""

    v1: float
    v2: float
    Gamma: float
    g: jnp.ndarray
    tau: jnp.ndarray


@functools.cache
def make_equilibrium_correlator_vector_field(n_modes: int) -> Callable:
    """Create diffrax-compatible vector field for the equilibrium correlator.

    Reuses f12_equilibrium_correlator_rhs unchanged — only the argument
    order changes, from scipy's (state, t, *args) to diffrax's
    (t, state, args).

    @functools.cache is load-bearing: _solve_trajectory's @jax.jit
    treats this closure as a static arg, so repeat calls must return
    the identical object for the compiled trace to be reused instead
    of retraced (see _solve_trajectory's docstring).
    """

    def vector_field(
        t: float, state: jnp.ndarray, args: EquilibriumCorrelatorParams
    ) -> jnp.ndarray:
        return f12_equilibrium_correlator_rhs(
            state, t, args.v1, args.v2, args.Gamma, args.g, args.tau, n_modes
        )

    return vector_field


def solve_equilibrium_correlator_trajectory(
    t_array: jnp.ndarray,
    v1: float,
    v2: float,
    Gamma: float,
    g: jnp.ndarray,
    tau: jnp.ndarray,
    n_modes: int,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    max_steps: int = 65536,
) -> jnp.ndarray:
    """Solve the equilibrium correlator Phi_eq(t) using diffrax.

    Returns Phi_eq at t_array, clipped to [0, 1]. Returns an all-NaN
    array (same shape as t_array) if the solve fails — callers retry
    the whole call via the scipy path in that case.
    """
    vector_field = make_equilibrium_correlator_vector_field(n_modes)
    params = EquilibriumCorrelatorParams(v1=v1, v2=v2, Gamma=Gamma, g=g, tau=tau)

    state0 = jnp.zeros(1 + n_modes)
    state0 = state0.at[0].set(1.0)  # Phi(0) = 1

    ys, failed = _solve_trajectory(
        vector_field, state0, params, jnp.asarray(t_array), rtol, atol, max_steps
    )

    phi = jnp.clip(ys[:, 0], 0.0, 1.0)
    return jnp.where(failed, jnp.nan, phi)


class StartupParams(NamedTuple):
    """Parameters for startup-flow ODE integration."""

    gamma_dot: float
    v1: float
    v2: float
    Gamma: float
    gamma_c: float
    G_inf: float
    g: jnp.ndarray
    tau: jnp.ndarray


@functools.cache
def make_startup_vector_field(
    n_modes: int,
    use_lorentzian: bool = False,
    memory_form: str = "simplified",
) -> Callable:
    """Diffrax-compatible vector field for startup flow, reusing
    f12_volterra_startup_rhs unchanged.

    @functools.cache is load-bearing: _solve_trajectory's @jax.jit
    treats this closure as a static arg, so repeat calls must return
    the identical object for the compiled trace to be reused instead
    of retraced (see _solve_trajectory's docstring)."""

    def vector_field(t: float, state: jnp.ndarray, args: StartupParams) -> jnp.ndarray:
        return f12_volterra_startup_rhs(
            state,
            t,
            args.gamma_dot,
            args.v1,
            args.v2,
            args.Gamma,
            args.gamma_c,
            args.G_inf,
            args.g,
            args.tau,
            n_modes,
            use_lorentzian,
            memory_form=memory_form,
        )

    return vector_field


def solve_startup_trajectory(
    t_array: jnp.ndarray,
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
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_steps: int = 65536,
) -> jnp.ndarray:
    """Solve startup-flow stress growth sigma(t) using diffrax.

    State: [Phi, K_1..K_n, gamma, sigma]. Returns sigma(t_array),
    NaN-filled on failure.
    """
    vector_field = make_startup_vector_field(n_modes, use_lorentzian, memory_form)
    params = StartupParams(
        gamma_dot=gamma_dot,
        v1=v1,
        v2=v2,
        Gamma=Gamma,
        gamma_c=gamma_c,
        G_inf=G_inf,
        g=g,
        tau=tau,
    )

    state0 = jnp.zeros(3 + n_modes)
    state0 = state0.at[0].set(1.0)  # Phi(0) = 1

    ys, failed = _solve_trajectory(
        vector_field, state0, params, jnp.asarray(t_array), rtol, atol, max_steps
    )

    sigma = ys[:, -1]
    return jnp.where(failed, jnp.nan, sigma)


class RelaxationParams(NamedTuple):
    """Parameters for stress-relaxation ODE integration."""

    gamma_pre: float
    v1: float
    v2: float
    Gamma: float
    gamma_c: float
    G_inf: float
    g: jnp.ndarray
    tau: jnp.ndarray


@functools.cache
def make_relaxation_vector_field(
    n_modes: int,
    use_lorentzian: bool = False,
    memory_form: str = "simplified",
) -> Callable:
    """Diffrax-compatible vector field for stress relaxation, reusing
    f12_volterra_relaxation_rhs unchanged. State is [Phi, K_1..K_n, sigma]
    (n+2) -- the sigma slot is solved but never read; the caller
    reconstructs stress algebraically from Phi to avoid a round-off
    drift-to-negative bug the scipy path is already fixed to avoid.

    @functools.cache is load-bearing: _solve_trajectory's @jax.jit
    treats this closure as a static arg, so repeat calls must return
    the identical object for the compiled trace to be reused instead
    of retraced (see _solve_trajectory's docstring)."""

    def vector_field(
        t: float, state: jnp.ndarray, args: RelaxationParams
    ) -> jnp.ndarray:
        return f12_volterra_relaxation_rhs(
            state,
            t,
            args.gamma_pre,
            args.v1,
            args.v2,
            args.Gamma,
            args.gamma_c,
            args.G_inf,
            args.g,
            args.tau,
            n_modes,
            use_lorentzian,
            memory_form=memory_form,
        )

    return vector_field


def solve_relaxation_trajectory(
    t_array: jnp.ndarray,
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
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_steps: int = 65536,
) -> jnp.ndarray:
    """Solve for the relaxation correlator Phi(t) using diffrax.

    Returns Phi(t_array) clipped to [0, 1] -- NOT sigma. Callers must
    reconstruct sigma(t) = G_inf * gamma_pre * Phi(t)**2 themselves.
    NaN-filled on failure.
    """
    vector_field = make_relaxation_vector_field(n_modes, use_lorentzian, memory_form)

    if use_lorentzian:
        h_pre = 1.0 / (1.0 + (gamma_pre / gamma_c) ** 2)
    else:
        h_pre = jnp.exp(-((gamma_pre / gamma_c) ** 2))

    params = RelaxationParams(
        gamma_pre=gamma_pre,
        v1=v1,
        v2=v2,
        Gamma=Gamma,
        gamma_c=gamma_c,
        G_inf=G_inf,
        g=g,
        tau=tau,
    )

    # State: [Phi, K_1..K_n, sigma] (n+2). sigma(0) is set to match the
    # scipy IC but is never read by this function's return value.
    state0 = jnp.zeros(2 + n_modes)
    state0 = state0.at[0].set(h_pre)
    state0 = state0.at[1 + n_modes].set(G_inf * gamma_pre * h_pre * h_pre)

    ys, failed = _solve_trajectory(
        vector_field, state0, params, jnp.asarray(t_array), rtol, atol, max_steps
    )

    phi = jnp.clip(ys[:, 0], 0.0, 1.0)
    return jnp.where(failed, jnp.nan, phi)


class CreepParams(NamedTuple):
    """Parameters for creep-compliance ODE integration."""

    sigma_applied: float
    v1: float
    v2: float
    Gamma: float
    gamma_c: float
    G_inf: float
    g: jnp.ndarray
    tau: jnp.ndarray


@functools.cache
def make_creep_vector_field(
    n_modes: int,
    use_lorentzian: bool = False,
    memory_form: str = "simplified",
) -> Callable:
    """Diffrax-compatible vector field for creep compliance, reusing
    f12_volterra_creep_rhs unchanged.

    @functools.cache is load-bearing: _solve_trajectory's @jax.jit
    treats this closure as a static arg, so repeat calls must return
    the identical object for the compiled trace to be reused instead
    of retraced (see _solve_trajectory's docstring)."""

    def vector_field(t: float, state: jnp.ndarray, args: CreepParams) -> jnp.ndarray:
        return f12_volterra_creep_rhs(
            state,
            t,
            args.sigma_applied,
            args.v1,
            args.v2,
            args.Gamma,
            args.gamma_c,
            args.G_inf,
            args.g,
            args.tau,
            n_modes,
            use_lorentzian,
            memory_form=memory_form,
        )

    return vector_field


def solve_creep_trajectory(
    t_array: jnp.ndarray,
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
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_steps: int = 65536,
) -> jnp.ndarray:
    """Solve creep strain gamma(t) using diffrax.

    State: [Phi, K_1..K_n, gamma, gamma_dot]. Returns gamma(t_array) --
    callers compute J = gamma / sigma_applied. NaN-filled on failure.

    Creep is the stiffest of the 5 new sites (gamma_dot relaxes toward
    an implicit target derived from sigma_applied / G_current, producing
    sharp transients near the glass transition) -- most likely of the 5
    to need the whole-call scipy fallback in practice.
    """
    vector_field = make_creep_vector_field(n_modes, use_lorentzian, memory_form)
    params = CreepParams(
        sigma_applied=sigma_applied,
        v1=v1,
        v2=v2,
        Gamma=Gamma,
        gamma_c=gamma_c,
        G_inf=G_inf,
        g=g,
        tau=tau,
    )

    # State: [Phi, K_1..K_n, gamma, gamma_dot]. gamma(0) = elastic jump
    # sigma_applied/G_inf; gamma_dot(0) = 0 (rate starts from rest).
    state0 = jnp.zeros(3 + n_modes)
    state0 = state0.at[0].set(1.0)
    state0 = state0.at[1 + n_modes].set(sigma_applied / G_inf)

    ys, failed = _solve_trajectory(
        vector_field, state0, params, jnp.asarray(t_array), rtol, atol, max_steps
    )

    gamma = ys[:, -2]
    return jnp.where(failed, jnp.nan, gamma)


# =============================================================================
# diffrax-compatible Vector Fields
# =============================================================================


def make_flow_curve_vector_field(
    n_modes: int,
    use_lorentzian: bool = False,
    memory_form: str = "simplified",
):
    """Create diffrax-compatible vector field for flow curve ODE.

    Parameters
    ----------
    n_modes : int
        Number of Prony modes (static for JIT)
    use_lorentzian : bool, default False
        If True, use Lorentzian decorrelation; if False, use Gaussian
    memory_form : str, default "simplified"
        Memory kernel form:
        - "simplified": single decorrelation h[γ_acc]
        - "full": two-time decorrelation h[γ_total] × h[γ_mode]

    Returns
    -------
    callable
        Vector field function with signature (t, state, args) -> derivatives

    Notes
    -----
    Uses pre-allocated array with .at[].set() instead of jnp.concatenate
    to reduce JIT compilation time by avoiding dynamic shape tracing.
    """
    # Pre-compute state dimension for fixed-size output
    state_dim = 2 + n_modes  # [Phi, K_1..K_n, gamma_accumulated]
    use_full_memory = memory_form == "full"

    def vector_field(
        t: float, state: jnp.ndarray, args: FlowCurveParams
    ) -> jnp.ndarray:
        """ODE right-hand side for steady flow.

        State: [Phi, K_1, ..., K_n, gamma_accumulated]
        """
        # Unpack state (gamma_accumulated not needed in this RHS: the
        # memory-kernel double-count fix removed its only consumer, the
        # strain-decorrelated advected correlator used for m(Phi))
        phi = state[0]
        K = state[1 : 1 + n_modes]
        _gamma_acc = state[1 + n_modes]

        # Unpack parameters (v1, v2 kept on FlowCurveParams for API
        # compatibility with the scipy-based _kernels.py call sites; the
        # standard/fixed-kernel Prony form used here does not consume them)
        gamma_dot = args.gamma_dot
        Gamma = args.Gamma
        gamma_c = args.gamma_c
        g = args.g
        tau = args.tau

        # Memory integral from Prony modes: g, tau are Prony-fit to the m(t)
        # time series itself (prony_decompose_memory), so the
        # standard/fixed-kernel Prony form applies below (no extra m(Phi)
        # factor -- matches the scipy-based _kernels.py fix).
        memory_integral = jnp.sum(K)

        # MCT equation: dPhi/dt = -Gamma * (Phi + memory_integral)
        dphi_dt = -Gamma * (phi + memory_integral)

        # Prony mode evolution with memory form selection
        if use_full_memory:
            # Full two-time: mode-specific decorrelation
            gamma_mode = gamma_dot * tau
            h_mode = strain_decorrelation(gamma_mode, gamma_c, use_lorentzian)
            dK_dt = -K / tau + g * h_mode * dphi_dt
        else:
            # Simplified: standard schematic
            dK_dt = -K / tau + g * dphi_dt

        # Strain accumulation
        dgamma_dt = gamma_dot

        # Pre-allocated output with .at[].set() for faster JIT compilation
        deriv = jnp.zeros(state_dim)
        deriv = deriv.at[0].set(dphi_dt)
        deriv = deriv.at[1 : 1 + n_modes].set(dK_dt)
        deriv = deriv.at[1 + n_modes].set(dgamma_dt)

        return deriv

    # Wrap with checkpoint to trade compute for memory during NUTS reverse-mode AD
    return jax.checkpoint(vector_field)


# =============================================================================
# Adaptive Time and Termination
# =============================================================================


@jax.jit
def compute_adaptive_t_max(
    gamma_dot: float,
    Gamma: float,
    gamma_c: float,
    min_t_max: float = 10.0,
    max_t_max: float = 1000.0,
    n_relaxations: float = 20.0,
) -> float:
    """Compute physics-based adaptive integration time.

    The relaxation timescale depends on shear rate:
    - At high gamma_dot: tau_eff ~ gamma_c / gamma_dot (cage breaking)
    - At low gamma_dot: tau_eff ~ 1 / Gamma (bare relaxation)

    Parameters
    ----------
    gamma_dot : float
        Shear rate
    Gamma : float
        Bare relaxation rate
    gamma_c : float
        Critical strain
    min_t_max : float
        Minimum integration time
    max_t_max : float
        Maximum integration time (safety cap)
    n_relaxations : float
        Number of relaxation times to integrate

    Returns
    -------
    float
        Adaptive t_max for ODE integration
    """
    # Effective relaxation time: use the LONGER timescale so the strain has
    # time to accumulate to O(gamma_c) before the integration window closes
    # (min() here previously locked t_max to tau_bare at low gamma_dot,
    # starving strain accumulation and collapsing the yield-stress plateau).
    tau_bare = 1.0 / Gamma
    tau_shear = gamma_c / jnp.maximum(gamma_dot, 1e-10)
    tau_eff = jnp.maximum(tau_bare, tau_shear)

    # Integration time = n_relaxations * effective timescale
    t_max = n_relaxations * tau_eff

    # Clamp to reasonable bounds
    t_max = jnp.clip(t_max, min_t_max, max_t_max)

    return t_max


def make_steady_state_event(n_modes: int, threshold: float = 1e-6):
    """Create event function for steady-state termination.

    Parameters
    ----------
    n_modes : int
        Number of Prony modes
    threshold : float
        Threshold for |dPhi/dt| to consider steady state

    Returns
    -------
    callable
        Event condition function
    """

    def event_fn(state, **kwargs):
        """Returns negative when steady state reached."""
        # We check if the correlator derivative is small
        # This is a simplified check - full would recompute derivatives
        phi = state[0]
        # Simple heuristic: steady state when phi is small or stable
        # In practice, we rely on adaptive t_max more than events
        return jnp.abs(phi - 0.5) - 0.49  # Triggers when phi very small or ~1

    return event_fn


# =============================================================================
# Single Shear Rate Solver
# =============================================================================


def make_flow_curve_with_stress_vector_field(
    n_modes: int,
    use_lorentzian: bool = False,
    memory_form: str = "simplified",
):
    """Create vector field that also integrates stress.

    The stress is the time integral: σ = G_inf * γ̇ * ∫₀^∞ Φ(t) * h(γ(t)) dt

    State: [Phi, K_1, ..., K_n, gamma, sigma_integral]

    Parameters
    ----------
    n_modes : int
        Number of Prony modes (static for JIT)
    use_lorentzian : bool, default False
        If True, use Lorentzian decorrelation; if False, use Gaussian
    memory_form : str, default "simplified"
        Memory kernel form:
        - "simplified": single decorrelation h[γ_acc]
        - "full": two-time decorrelation h[γ_total] × h[γ_mode]

    Notes
    -----
    Uses pre-allocated array with .at[].set() instead of jnp.concatenate
    to reduce JIT compilation time by avoiding dynamic shape tracing.
    """
    # Pre-compute state dimension for fixed-size output
    state_dim = 3 + n_modes  # [Phi, K_1..K_n, gamma, sigma_integral]
    use_full_memory = memory_form == "full"

    def vector_field(
        t: float, state: jnp.ndarray, args: FlowCurveParams
    ) -> jnp.ndarray:
        """ODE right-hand side including stress integration."""
        # Unpack state
        phi = state[0]
        K = state[1 : 1 + n_modes]
        gamma_acc = state[1 + n_modes]
        # sigma_integral = state[2 + n_modes]  # Not needed in RHS

        # Unpack parameters (v1, v2 kept on FlowCurveParams for API
        # compatibility with the scipy-based _kernels.py call sites; the
        # standard/fixed-kernel Prony form used here does not consume them)
        gamma_dot = args.gamma_dot
        Gamma = args.Gamma
        gamma_c = args.gamma_c
        G_inf = args.G_inf
        g = args.g
        tau = args.tau

        # Strain decorrelation (use_lorentzian captured from closure); the
        # advected correlator is still needed below for the stress integrand,
        # independent of the (now-removed) memory-kernel m(Phi) factor.
        h_gamma = strain_decorrelation(gamma_acc, gamma_c, use_lorentzian)
        phi_advected = phi * h_gamma

        # Memory integral from Prony modes: g, tau are Prony-fit to the m(t)
        # time series itself (prony_decompose_memory), so the
        # standard/fixed-kernel Prony form applies below (no extra m(Phi)
        # factor -- matches the scipy-based _kernels.py fix).
        memory_integral = jnp.sum(K)

        # MCT equation
        dphi_dt = -Gamma * (phi + memory_integral)

        # Prony mode evolution with memory form selection
        if use_full_memory:
            gamma_mode = gamma_dot * tau
            h_mode = strain_decorrelation(gamma_mode, gamma_c, use_lorentzian)
            dK_dt = -K / tau + g * h_mode * dphi_dt
        else:
            dK_dt = -K / tau + g * dphi_dt

        # Strain accumulation
        dgamma_dt = gamma_dot

        # Stress integrand: d(σ_integral)/dt = G_∞ × γ̇ × Φ_adv²  (Fuchs & Cates 2002)
        dsigma_dt = G_inf * gamma_dot * phi_advected * phi_advected

        # Pre-allocated output with .at[].set() for faster JIT compilation
        deriv = jnp.zeros(state_dim)
        deriv = deriv.at[0].set(dphi_dt)
        deriv = deriv.at[1 : 1 + n_modes].set(dK_dt)
        deriv = deriv.at[1 + n_modes].set(dgamma_dt)
        deriv = deriv.at[2 + n_modes].set(dsigma_dt)

        return deriv

    # Wrap with checkpoint to trade compute for memory during NUTS reverse-mode AD
    return jax.checkpoint(vector_field)


def solve_flow_curve_single(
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
    rtol: float = 1e-5,
    atol: float = 1e-7,
    max_steps: int = 16384,
) -> float:
    """Solve flow curve ODE for single shear rate using diffrax.

    The stress is computed as the time integral:
        σ = G_inf * γ̇ * ∫₀^∞ Φ(t) * h(γ(t)) dt

    Parameters
    ----------
    gamma_dot : float
        Shear rate
    v1, v2 : float
        F12 vertex coefficients
    Gamma : float
        Bare relaxation rate
    gamma_c : float
        Critical strain
    G_inf : float
        High-frequency modulus
    g, tau : jnp.ndarray
        Prony mode parameters
    n_modes : int
        Number of Prony modes
    use_lorentzian : bool, default False
        If True, use Lorentzian strain decorrelation h(γ) = 1/(1+(γ/γ_c)²)
        If False (default), use Gaussian form h(γ) = exp(-(γ/γ_c)²)
    memory_form : str, default "simplified"
        Memory kernel form:
        - "simplified": single decorrelation h[γ_acc]
        - "full": two-time decorrelation h[γ_total] × h[γ_mode]
    rtol, atol : float
        Relative and absolute tolerances
    max_steps : int
        Maximum ODE solver steps

    Returns
    -------
    float
        Steady-state stress sigma
    """
    # Create vector field with stress integration
    vector_field = make_flow_curve_with_stress_vector_field(
        n_modes, use_lorentzian, memory_form
    )

    # Bundle parameters (non-JAX fields captured in vector field closure)
    params = FlowCurveParams(
        gamma_dot=gamma_dot,
        v1=v1,
        v2=v2,
        Gamma=Gamma,
        gamma_c=gamma_c,
        G_inf=G_inf,
        g=g,
        tau=tau,
    )

    # Initial state: [Phi=1, K_i=0, gamma=0, sigma_integral=0]
    state0 = jnp.zeros(3 + n_modes)
    state0 = state0.at[0].set(1.0)  # Phi(0) = 1

    # Adaptive integration time - use longer time for stress convergence
    t_max = compute_adaptive_t_max(gamma_dot, Gamma, gamma_c, n_relaxations=50.0)

    # diffrax ODE term
    term = diffrax.ODETerm(vector_field)

    # Solver: Tsit5 is a good general-purpose choice (similar to RK45)
    solver = diffrax.Tsit5()

    # Step size controller
    stepsize_controller = diffrax.PIDController(rtol=rtol, atol=atol)

    # Solve ODE - only save final state
    solution = diffrax.diffeqsolve(
        term,
        solver,
        t0=0.0,
        t1=t_max,
        dt0=0.01,
        y0=state0,
        args=params,
        stepsize_controller=stepsize_controller,
        saveat=diffrax.SaveAt(t1=True),  # Only save final state
        max_steps=max_steps,
        throw=False,  # Return partial result on failure (for optimization)
    )

    # Extract stress integral from final state
    final_state = solution.ys[0]  # Shape: (state_dim,)
    sigma = final_state[2 + n_modes]  # The integrated stress

    # Accept result if solver succeeded OR if max_steps was reached but
    # the stress integral has converged. Convergence criterion: the strain
    # decorrelation h(γ_acc) < 1e-6, meaning the stress integrand is
    # negligible and the integral won't change further.
    gamma_acc = final_state[1 + n_modes]
    h_remaining = strain_decorrelation(gamma_acc, gamma_c, use_lorentzian)
    converged = h_remaining < 1e-6

    solver_ok = solution.result == diffrax.RESULTS.successful
    sigma = jnp.where(solver_ok | converged, sigma, jnp.nan)

    return sigma


# =============================================================================
# Batched Solver (vmapped)
# =============================================================================


def _make_batched_solver(
    n_modes: int,
    use_lorentzian: bool = False,
    memory_form: str = "simplified",
):
    """Create JIT-compiled batched flow curve solver.

    Parameters
    ----------
    n_modes : int
        Number of Prony modes (must be static for JIT)
    use_lorentzian : bool, default False
        If True, use Lorentzian decorrelation; if False, use Gaussian
    memory_form : str, default "simplified"
        Memory kernel form: "simplified" or "full"

    Returns
    -------
    callable
        Batched solver function
    """

    # Inner solve function that will be vmapped
    def _solve_single(gamma_dot, v1, v2, Gamma, gamma_c, G_inf, g, tau):
        return solve_flow_curve_single(
            gamma_dot=gamma_dot,
            v1=v1,
            v2=v2,
            Gamma=Gamma,
            gamma_c=gamma_c,
            G_inf=G_inf,
            g=g,
            tau=tau,
            n_modes=n_modes,
            use_lorentzian=use_lorentzian,
            memory_form=memory_form,
        )

    # vmap over gamma_dot, keeping other params fixed
    _solve_batch = jax.vmap(
        _solve_single,
        in_axes=(0, None, None, None, None, None, None, None),  # Only gamma_dot varies
    )

    # JIT compile the entire batch operation
    @jax.jit
    def solve_batch(gamma_dot_array, v1, v2, Gamma, gamma_c, G_inf, g, tau):
        return _solve_batch(gamma_dot_array, v1, v2, Gamma, gamma_c, G_inf, g, tau)

    return solve_batch


# Cache for batched solvers (keyed by (n_modes, use_lorentzian, memory_form))
_BATCHED_SOLVER_CACHE: dict[tuple[int, bool, str], Callable] = {}


def solve_flow_curve_batch(
    gamma_dot_array: jnp.ndarray,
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
    """Solve flow curve for multiple shear rates using vmap + JIT.

    This is the main entry point for fast flow curve computation.
    First call will trigger JIT compilation (~5-10s), subsequent calls
    are very fast (<0.5s for 50 points).

    Parameters
    ----------
    gamma_dot_array : jnp.ndarray
        Array of shear rates
    v1, v2 : float
        F12 vertex coefficients
    Gamma : float
        Bare relaxation rate
    gamma_c : float
        Critical strain
    G_inf : float
        High-frequency modulus
    g, tau : jnp.ndarray
        Prony mode parameters
    n_modes : int
        Number of Prony modes
    use_lorentzian : bool, default False
        If True, use Lorentzian strain decorrelation h(γ) = 1/(1+(γ/γ_c)²)
        If False (default), use Gaussian form h(γ) = exp(-(γ/γ_c)²)
    memory_form : str, default "simplified"
        Memory kernel form:
        - "simplified": single decorrelation h[γ_acc]
        - "full": two-time decorrelation h[γ_total] × h[γ_mode]

    Returns
    -------
    jnp.ndarray
        Steady-state stress array sigma(gamma_dot)
    """
    # Cache key includes n_modes, use_lorentzian, and memory_form
    cache_key = (n_modes, use_lorentzian, memory_form)

    # Get or create cached solver for this configuration
    if cache_key not in _BATCHED_SOLVER_CACHE:
        logger.debug(
            f"Creating batched solver for n_modes={n_modes}, "
            f"use_lorentzian={use_lorentzian}, memory_form={memory_form}"
        )
        _BATCHED_SOLVER_CACHE[cache_key] = _make_batched_solver(
            n_modes, use_lorentzian, memory_form
        )

    solver = _BATCHED_SOLVER_CACHE[cache_key]

    # Convert to JAX array if needed
    gamma_dot_array = jnp.asarray(gamma_dot_array)
    g = jnp.asarray(g)
    tau = jnp.asarray(tau)

    # Run batched solve
    return solver(gamma_dot_array, v1, v2, Gamma, gamma_c, G_inf, g, tau)


class LaosParams(NamedTuple):
    """Parameters for LAOS ODE integration."""

    gamma_0: float
    omega: float
    gamma_c: float
    G_modes: jnp.ndarray  # Prony moduli of G(s) = G_inf Phi_eq(s)^2
    rates: jnp.ndarray  # Prony decay rates 1/lambda_k (0 = elastic mode)


@functools.cache
def make_laos_vector_field(use_lorentzian: bool = False) -> Callable:
    """Diffrax-compatible vector field for LAOS (f12_volterra_laos_rhs).

    The oscillatory driving (gamma_0 * sin(omega * t)) is explicit in the
    RHS's t argument -- diffrax handles it natively.

    @functools.cache is load-bearing: _solve_trajectory's @jax.jit
    treats this closure as a static arg, so repeat calls must return
    the identical object for the compiled trace to be reused instead
    of retraced (see _solve_trajectory's docstring)."""

    def vector_field(t: float, state: jnp.ndarray, args: LaosParams) -> jnp.ndarray:
        return f12_volterra_laos_rhs(
            state,
            t,
            args.gamma_0,
            args.omega,
            args.gamma_c,
            args.G_modes,
            args.rates,
            use_lorentzian,
        )

    return vector_field


def solve_laos_trajectory(
    t_array: jnp.ndarray,
    gamma_0: float,
    omega: float,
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
    rtol: float = 1e-6,
    atol: float = 1e-8,
    max_steps: int = 65536,
) -> jnp.ndarray:
    """Solve LAOS stress response sigma(t) using diffrax.

    sigma(t) = int gamma_dot(t') h(gamma(t'))^2 G(t - t') dt' with the
    lag-time modulus G(s) = G_inf Phi_eq(s)^2: Phi_eq is solved here with
    the (g, tau) memory Prony modes, Prony-decomposed
    (fit_laos_stress_modes), and the per-mode stresses are integrated.
    ``memory_form`` is accepted for API compatibility but has no effect
    (the linear-memory correlator is strain-independent).
    Returns sigma(t_array), NaN-filled on failure.
    """
    t_np = np.asarray(t_array, dtype=float)
    t_grid = np.concatenate(
        [[0.0], np.logspace(-4, np.log10(max(t_np.max(), 1e-3)), 600)]
    )
    phi = np.asarray(
        solve_equilibrium_correlator_trajectory(
            jnp.asarray(t_grid), v1, v2, Gamma, g, tau, n_modes
        )
    )
    if np.any(np.isnan(phi)):
        return jnp.full(t_np.shape, jnp.nan)
    G_modes, rates = fit_laos_stress_modes(t_grid, phi, G_inf, Gamma, omega)

    vector_field = make_laos_vector_field(use_lorentzian)
    params = LaosParams(
        gamma_0=gamma_0,
        omega=omega,
        gamma_c=gamma_c,
        G_modes=jnp.asarray(G_modes),
        rates=jnp.asarray(rates),
    )

    # Step cap so Tsit5 cannot jump over the narrow h(gamma)^2 windows at the
    # strain zero crossings (rel. error ~1 at gamma_0 = 10 without it).
    dtmax = jax.lax.stop_gradient(laos_max_step(gamma_0, omega, gamma_c))
    # Budget >= 8 capped steps per span, rounded to a power of two (static arg).
    n_capped = int(np.ceil(8.0 * t_np.max() / float(dtmax)))
    max_steps = max(max_steps, 1 << max(n_capped - 1, 1).bit_length())

    ys, failed = _solve_trajectory(
        vector_field,
        jnp.zeros(len(rates)),
        params,
        jnp.asarray(t_array),
        rtol,
        atol,
        max_steps,
        dtmax,
    )

    sigma = jnp.sum(ys, axis=1)
    return jnp.where(failed, jnp.nan, sigma)


# =============================================================================
# Convenience Functions
# =============================================================================


def is_diffrax_available() -> bool:
    """Check if diffrax is available and working."""
    import importlib.util

    return importlib.util.find_spec("diffrax") is not None


def clear_solver_cache():
    """Clear the cached batched solvers and vector-field closures.

    Useful if parameters change and you want to force recompilation.
    """
    global _BATCHED_SOLVER_CACHE
    _BATCHED_SOLVER_CACHE.clear()
    make_equilibrium_correlator_vector_field.cache_clear()
    make_startup_vector_field.cache_clear()
    make_relaxation_vector_field.cache_clear()
    make_creep_vector_field.cache_clear()
    make_laos_vector_field.cache_clear()
    logger.debug("Cleared diffrax solver cache")


def precompile_flow_curve_solver(
    n_modes: int = 10,
    n_points: int = 5,
    use_lorentzian: bool = False,
    memory_form: str = "simplified",
) -> float:
    """Pre-compile the batched flow curve solver with dummy data.

    Triggers JIT compilation so subsequent calls are fast.
    Call this once at startup if you need predictable timing.

    Parameters
    ----------
    n_modes : int, default 10
        Number of Prony modes to compile for
    n_points : int, default 5
        Number of shear rate points in dummy batch
    use_lorentzian : bool, default False
        Compile for Lorentzian (True) or Gaussian (False) decorrelation
    memory_form : str, default "simplified"
        Memory kernel form: "simplified" or "full"

    Returns
    -------
    float
        Compilation time in seconds

    Examples
    --------
    >>> from rheojax.models.itt_mct._kernels_diffrax import precompile_flow_curve_solver
    >>> compile_time = precompile_flow_curve_solver(n_modes=10)
    >>> print(f"Compilation took {compile_time:.1f}s")

    Notes
    -----
    First call to the solver triggers JIT compilation which can take
    30-90 seconds depending on n_modes. This function triggers that
    compilation with minimal dummy data so the cost is paid upfront.
    """
    import time

    logger.info(
        f"Pre-compiling flow curve solver for n_modes={n_modes}, "
        f"use_lorentzian={use_lorentzian}, memory_form={memory_form}"
    )
    start_time = time.time()

    # Create minimal dummy data
    gamma_dot_dummy = jnp.logspace(-1, 1, n_points)
    g_dummy = jnp.ones(n_modes) / n_modes
    tau_dummy = jnp.logspace(-2, 2, n_modes)

    # Trigger compilation
    _ = solve_flow_curve_batch(
        gamma_dot_dummy,
        v1=0.0,
        v2=3.0,  # Fluid state for faster convergence
        Gamma=1.0,
        gamma_c=0.1,
        G_inf=1e6,
        g=g_dummy,
        tau=tau_dummy,
        n_modes=n_modes,
        use_lorentzian=use_lorentzian,
        memory_form=memory_form,
    )

    # Block until computation finishes
    jax.block_until_ready(_)

    compile_time = time.time() - start_time
    logger.info(f"Pre-compilation completed in {compile_time:.1f}s")

    return compile_time
