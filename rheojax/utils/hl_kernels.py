"""JAX-accelerated physics kernels for Hébraud–Lequeux (HL) model.

This module implements the core physics equations and time-evolution solvers
for the HL model using JAX. It uses a Finite Volume discretization of the
Fokker-Planck equation governing the probability density of local stresses.

Key functions:
- step_hl: Single time step evolution (advection + diffusion + yielding + renewal)
- run_flow_curve: Steady-state solver for flow curves
- run_startup: Transient solver for startup flow
- run_relaxation: Solver for stress relaxation
- run_creep: Solver for creep (exact stress control, elastic jump at t = 0)
- run_laos: Solver for oscillatory shear (SAOS/LAOS)

References:
    - P. Hébraud and F. Lequeux, Phys. Rev. Lett. 81, 2934 (1998)
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from rheojax.core.jax_config import safe_import_jax

# Safe import ensures float64
jax, jnp = safe_import_jax()
jit, lax = jax.jit, jax.lax

if TYPE_CHECKING:
    from jax import Array

# ============================================================================
# Types and Constants
# ============================================================================


class HLGrid(NamedTuple):
    """Grid specification for HL solver.

    Attributes:
        sigma: Stress grid points (centers)
        ds: Grid spacing (d_sigma)
        n_bins: Number of bins
    """

    sigma: Array
    ds: float
    n_bins: int


def _minmod(a: Array, b: Array) -> Array:
    """Minmod slope limiter: 0 unless a, b agree in sign, else the smaller magnitude."""
    return jnp.where(
        a * b <= 0.0, 0.0, jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b))
    )


class HLState(NamedTuple):
    """State container for HL simulation.

    Attributes:
        P: Probability density array, shape (n_bins,)
        stress: Macroscopic stress (scalar)
        activity: Gamma (yield rate)
        diffusion: D (diffusion coefficient)
        time: Current simulation time
    """

    P: Array
    stress: float
    activity: float
    diffusion: float
    time: float


# ============================================================================
# Grid Construction
# ============================================================================


def make_grid(sigma_max: float = 5.0, n_bins: int = 501) -> HLGrid:
    """Create discretization grid for stress P(sigma).

    Args:
        sigma_max: Maximum stress (grid extends from -sigma_max to sigma_max)
        n_bins: Number of bins (should be odd to have a center bin at 0)

    Returns:
        HLGrid named tuple
    """
    sigma = jnp.linspace(-sigma_max, sigma_max, n_bins)
    ds = sigma[1] - sigma[0]
    return HLGrid(sigma, ds, n_bins)


# ============================================================================
# Core Physics Kernel
# ============================================================================


def _physics_step(
    state: HLState,
    gdot: float,
    grid: HLGrid,
    alpha: float,
    tau: float,
    sigma_c: float,
    dt: float,
    modulus: float,
) -> HLState:
    """Single explicit Euler step for HL model physics."""
    P, _, _, _, t = state
    sigma, ds, n_bins = grid

    # 1. Calculate Activity (Gamma)
    # Mass in yield regions (|sigma| > sigma_c)
    mask_yield = jnp.abs(sigma) > sigma_c
    yield_mass = jnp.sum(P * mask_yield)  # P >= 0, so |dP_yield| sums to yield_mass/tau
    yield_pop = yield_mass * ds

    # Yield Rate: Gamma = (1/tau) * yield_pop
    Gamma = yield_pop / tau

    # 2. Calculate Diffusion (Closure)
    # D must have units stress^2/time. The mechanical-noise amplitude scales
    # as sigma_c^2 (HL 1998: D = alpha * sigma_c^2 * Gamma). Without this
    # factor, stress/sigma_c is not scale invariant under a change of sigma_c.
    D = alpha * sigma_c**2 * Gamma

    # 3. Evolution Operator (Operator Splitting)

    # A. Advection (drift due to shear)
    # Elastic loading: dsigma/dt = G0 * gdot with the explicit elastic
    # modulus G0 (``modulus``), kept separate from the yield threshold.
    v = modulus * gdot

    P_left = jnp.concatenate([jnp.zeros(1), P[:-1]])
    P_right = jnp.concatenate([P[1:], jnp.zeros(1)])

    # Second-order TVD (minmod-limited) finite-volume advection, replacing
    # plain first-order upwind. First-order upwind's O(ds) numerical
    # diffusion/dispersion produces a spurious G'' in SAOS even for a
    # purely-elastic (never-yielding) system; the minmod-limited slope
    # keeps the scheme TVD (no new oscillations near extrema) while
    # recovering second-order accuracy elsewhere, reducing that artifact.
    # Ref: LeVeque, "Finite Volume Methods for Hyperbolic Problems", Ch. 6.
    diff_b = P - P_left
    diff_f = P_right - P
    slope = _minmod(diff_b, diff_f) / ds
    slope_right = jnp.concatenate([slope[1:], jnp.zeros(1)])

    nu = v * dt / ds
    # Upwind selection on the scalar sign of v (bitwise identical to computing
    # both fluxes and jnp.where-ing: x - a*s == x + (-a)*s exactly).
    upwind = v > 0
    c_adv = jnp.where(upwind, 0.5 * ds * (1.0 - nu), -(0.5 * ds * (1.0 + nu)))
    flux = v * (
        jnp.where(upwind, P, P_right) + c_adv * jnp.where(upwind, slope, slope_right)
    )
    flux_left = jnp.concatenate([jnp.zeros(1), flux[:-1]])
    dP_adv = -(flux - flux_left) / ds

    # B. Diffusion (Central Difference) with zero-padded ghost cells
    # D * d2P/dsigma2
    dP_diff = D * (P_left - 2.0 * P + P_right) / (ds**2)

    # C. Yielding (Sink)
    # -(1/tau) * P  where |sigma| > sigma_c
    dP_yield = -(1.0 / tau) * mask_yield * P

    # D. Reinjection (Source at sigma=0)
    # Total mass lost in step C
    mass_lost_rate = yield_mass / tau * ds

    # Static shape (grid.n_bins is traced when step_hl is jitted with the grid
    # pytree). Masks instead of scatter .at[].set/.add keep the step fusible.
    n_cells = sigma.shape[0]
    idx = jnp.arange(n_cells)
    center_idx = n_cells // 2
    is_center = idx == center_idx
    # Source at the center bin (approx delta function)
    dP_source = jnp.where(is_center, mass_lost_rate / ds, 0.0)

    # Update P with Forward Euler
    P_new = P + dt * (dP_adv + dP_diff + dP_yield + dP_source)

    # Mass reaching the domain edges (undersized sigma_max, or high shear
    # rate) would otherwise be silently discarded by the boundary zeroing
    # below and then implicitly re-injected everywhere via the blanket
    # renormalization. Instead, route it through the same physical sigma=0
    # reinjection channel used for yielded mass, so it isn't smeared across
    # bins that never yielded.
    boundary_loss = jnp.maximum(P_new[0], 0.0) + jnp.maximum(P_new[-1], 0.0)

    # Boundary condition: Zero at edges
    P_new = jnp.where((idx == 0) | (idx == n_cells - 1), 0.0, P_new)

    # Enforce positivity
    P_new = jnp.maximum(P_new, 0.0)
    P_new = jnp.where(is_center, P_new + boundary_loss, P_new)

    # Renormalize (safety net for residual explicit-Euler mass drift)
    norm = jnp.sum(P_new) * ds
    P_new = P_new / (norm + 1e-12)

    # Calculate Observables
    stress_new = jnp.sum(P_new * sigma) * ds

    return HLState(P_new, stress_new, Gamma, D, t + dt)


# Fixed sub-steps per outer step_hl call (see KRN-002 in step_hl).
N_SUB_FIXED = 25


def cfl_outer_dt(velocity: float, sigma_max: float, n_bins: int) -> float:
    """Largest outer dt keeping step_hl's advection Courant number <= 0.5.

    ``velocity`` is the drift speed ``modulus * |gdot|`` (its maximum for a
    time-dependent rate); each outer step is split into ``N_SUB_FIXED``
    sub-steps on a grid of spacing ``2 * sigma_max / (n_bins - 1)``.
    """
    ds = 2.0 * float(sigma_max) / (int(n_bins) - 1)
    return 0.5 * N_SUB_FIXED * ds / max(abs(float(velocity)), 1e-12)


@jit
def step_hl(
    state: HLState,
    gdot: float,
    grid: HLGrid,
    alpha: float,
    tau: float,
    sigma_c: float,
    dt: float,
    modulus: float | None = None,
) -> HLState:
    """Advance HL model by one time step with fixed conservative sub-stepping.

    Implements the Fokker-Planck equation with operator splitting.

    Uses a fixed number of sub-steps (not a dynamically computed CFL bound —
    see KRN-002 below) chosen to satisfy the advection CFL condition
    ``dt_sub * |sigma_c * gdot| / ds < 1`` for typical (alpha, tau, sigma_c,
    gdot) combinations (the advection velocity is ``modulus * gdot``; with
    the default ``modulus = sigma_c`` it is ``sigma_c * gdot``). Callers that
    derive dt from a CFL estimate (e.g. ``_compute_dt_and_steps_for_rate``)
    must use that effective velocity, not ``gdot`` alone. This function does not
    separately verify the diffusion stability limit
    ``D * dt_sub / ds**2 <= 0.5``; for very small tau (near its 1e-6 s lower
    bound) combined with large sigma_c/alpha, callers should reduce the
    outer dt.

    Args:
        state: Current HLState
        gdot: Shear rate (1/s)
        grid: Discretization grid
        alpha: Coupling parameter (<0.5 for glass)
        tau: Yield timescale (s)
        sigma_c: Yield stress threshold (Pa)
        dt: Time step (s)
        modulus: Elastic modulus G0 (Pa) of the drift ``G0 * gdot``.
            ``None`` uses ``sigma_c`` (single-stress-scale convention).

    Returns:
        Updated HLState
    """
    if modulus is None:
        modulus = sigma_c
    # KRN-002: Use fixed conservative sub-stepping instead of dynamic
    # fori_loop bound. Dynamic n_sub from traced dt/dt_stable is invalid
    # inside lax.scan — the bound must be static. Use 25 sub-steps which
    # satisfies CFL (dt_sub * |sigma_c * gdot| / ds < 1) up to ~2.5x higher
    # effective rates than n_sub=10. For extreme sigma_c*gdot, callers
    # should reduce dt.
    n_sub_fixed = N_SUB_FIXED
    dt_sub = dt / n_sub_fixed

    # Execute sub-steps
    def body_fun(i, current_state):
        return _physics_step(
            current_state, gdot, grid, alpha, tau, sigma_c, dt_sub, modulus
        )

    final_state = lax.fori_loop(0, n_sub_fixed, body_fun, state)

    return final_state


# ============================================================================
# Protocol Kernels (JIT Compiled)
# ============================================================================


@partial(jit, static_argnames=["steps", "n_bins"])
def flow_curve_kernel(
    gdot: float,
    alpha: float,
    tau: float,
    sigma_c: float,
    dt: float,
    sigma_max: float,
    n_bins: int,
    steps: int,
    modulus: float | None = None,
) -> float:
    """Core flow curve simulation kernel (``modulus=None`` uses ``sigma_c``)."""
    grid = make_grid(sigma_max, n_bins)
    sigma, ds, _ = grid

    # Initialize Gaussian centered at 0. Width scales with sigma_c (clipped
    # to the grid) so a small yield threshold still starts from a genuinely
    # quiescent state (little initial mass already beyond |sigma| > sigma_c).
    ic_scale = jnp.clip(sigma_c, 1e-6, sigma_max) ** 2
    P0 = jnp.exp(-(sigma**2) / (0.1 * ic_scale))
    P0 = P0 / (jnp.sum(P0) * ds)
    init_state = HLState(P0, 0.0, 0.0, 0.0, 0.0)

    def body(state, _):
        return step_hl(state, gdot, grid, alpha, tau, sigma_c, dt, modulus), None

    final_state, _ = lax.scan(body, init_state, None, length=steps)
    return final_state.stress


@partial(jit, static_argnames=["n_steps", "n_bins"])
def startup_kernel(
    n_steps: int,
    gdot: float,
    alpha: float,
    tau: float,
    sigma_c: float,
    dt: float,
    sigma_max: float,
    n_bins: int,
    modulus: float | None = None,
) -> tuple[Array, Array]:
    """Core startup simulation kernel (``modulus=None`` uses ``sigma_c``)."""
    grid = make_grid(sigma_max, n_bins)
    sigma, ds, _ = grid

    # Initialize relaxed state (approximate). Width scales with sigma_c
    # (clipped to the grid) so the "relaxed" P0 doesn't already have
    # substantial mass beyond the yield threshold at t=0.
    ic_scale = jnp.clip(sigma_c, 1e-6, sigma_max) ** 2
    P0 = jnp.exp(-(sigma**2) / (0.05 * ic_scale))
    P0 = P0 / (jnp.sum(P0) * ds)
    init_state = HLState(P0, 0.0, 0.0, 0.0, 0.0)

    def body(state, _):
        new_state = step_hl(state, gdot, grid, alpha, tau, sigma_c, dt, modulus)
        return new_state, new_state.stress

    _, stress_history = lax.scan(body, init_state, None, length=n_steps)
    time_history = jnp.arange(n_steps) * dt + dt

    return time_history, stress_history


@partial(jit, static_argnames=["n_steps", "n_bins"])
def relaxation_kernel(
    n_steps: int,
    gamma0: float,
    alpha: float,
    tau: float,
    sigma_c: float,
    dt: float,
    sigma_max: float,
    n_bins: int,
    modulus: float | None = None,
) -> tuple[Array, Array]:
    """Core relaxation simulation kernel.

    The step strain loads every block elastically by ``modulus * gamma0``
    (``modulus=None`` uses ``sigma_c``, the same modulus as the drift in
    the loading protocols), so ``stress / gamma0`` starts at the modulus.
    """
    grid = make_grid(sigma_max, n_bins)
    sigma, ds, _ = grid
    if modulus is None:
        modulus = sigma_c

    # Initial state: Relaxed P0 shifted by G0*gamma0. Width scales with sigma_c
    # (clipped to the grid) so the "relaxed" P0 doesn't already have
    # substantial mass beyond the yield threshold at t=0.
    ic_scale = jnp.clip(sigma_c, 1e-6, sigma_max) ** 2
    P0 = jnp.exp(-((sigma - modulus * gamma0) ** 2) / (0.05 * ic_scale))
    P0 = P0 / (jnp.sum(P0) * ds)
    init_stress = jnp.sum(P0 * sigma) * ds
    init_state = HLState(P0, init_stress, 0.0, 0.0, 0.0)

    def body(state, _):
        # gdot = 0 for relaxation
        new_state = step_hl(state, 0.0, grid, alpha, tau, sigma_c, dt)
        return new_state, new_state.stress

    _, stress_history = lax.scan(body, init_state, None, length=n_steps)
    time_history = jnp.arange(n_steps) * dt + dt

    return time_history, stress_history


# Newton iterations per creep update (the update is affine in the trial rate
# except for the TVD limiter, positivity and boundary terms, so four iterations
# from the previous rate reach round-off).
N_NEWTON_CREEP = 4


def creep_sigma_max(sigma_max, stress_target, sigma_c):
    """Grid half-width used by the creep kernel: wide enough for the jump.

    The elastic jump puts every block at sigma*. Unyielded blocks keep
    loading until they yield (rate 1/tau), so under flow the density has an
    exponential tail of scale about sigma* above the yield region; mass
    leaving the grid is reinjected at 0 and, if not negligible, no finite
    rate holds sigma*. The grid (same n_bins) is therefore widened to
    12 |sigma*| + 2 sigma_c (tail beyond it ~exp(-12)).
    """
    return jnp.maximum(sigma_max, 12.0 * jnp.abs(stress_target) + 2.0 * sigma_c)


def creep_stable_dt(
    dt: float,
    sigma_max: float,
    n_bins: int,
    stress_target: float,
    alpha: float,
    tau: float,
    sigma_c: float,
) -> float:
    """Largest outer creep dt <= ``dt`` meeting the explicit diffusion limit.

    ``step_hl`` diffuses with D = alpha sigma_c^2 Gamma and Gamma <= 1/tau
    (the yielded population is at most 1), so D dt_sub / ds^2 <= 0.45 holds
    for dt <= 0.45 N_SUB_FIXED ds^2 tau / (alpha sigma_c^2), with ds of the
    widened creep grid. After the elastic jump beyond sigma_c the activity
    starts at its maximum 1/tau, so this bound is reached at once.
    """
    # Host arithmetic (same value as creep_sigma_max): under jit/NUTS tracing
    # any jnp op is staged, so float() of it would raise.
    sc = float(sigma_c)
    sm = max(float(sigma_max), 12.0 * abs(float(stress_target)) + 2.0 * sc)
    ds = 2.0 * sm / (int(n_bins) - 1)
    d_max = max(float(alpha), 1e-300) * sc**2 / max(float(tau), 1e-300)
    return min(float(dt), 0.45 * N_SUB_FIXED * ds**2 / d_max)


def _creep_scan(
    n_steps: int,
    stress_target: float,
    alpha: float,
    tau: float,
    sigma_c: float,
    dt: float,
    sigma_max: float,
    n_bins: int,
    modulus: float | None = None,
) -> tuple[Array, Array, Array]:
    """Stress-controlled HL evolution: (strain jump, strain history, stress history).

    At t = 0+ the blocks load elastically by the jump gamma_0 = sigma*/G0 (the
    relaxed density shifted by sigma*), so J(0+) = 1/G0. Each update then
    uses the constant rate that makes the mean stress after the update equal
    sigma* (Newton on the full discrete update, including yielding, the TVD
    limiter and grid-boundary reinjection), so no controller gain enters.
    ``sigma_max`` is raised to at least 12 |sigma*| + 2 sigma_c (same
    ``n_bins``); ``dt`` must meet the diffusion limit (``creep_stable_dt``). The rate is capped at the advection CFL limit of the grid;
    if sigma* is still not attainable the stress history shows the shortfall.
    """
    if modulus is None:
        modulus = sigma_c
    # Widened so a target beyond sigma_max still leaves mass on the grid.
    sigma_max = creep_sigma_max(sigma_max, stress_target, sigma_c)
    grid = make_grid(sigma_max, n_bins)
    sigma, ds, _ = grid
    # Largest rate whose drift keeps step_hl's Courant number <= 0.5. A target
    # the grid cannot hold (mass leaving a too-small grid is reinjected at 0,
    # so the mean stress falls as the rate rises) would otherwise drive the
    # rate without bound; at the cap the stress falls short of sigma*.
    gdot_max = 0.5 * N_SUB_FIXED * ds / (jnp.abs(modulus) * dt)

    # Relaxed density (width scales with sigma_c, clipped to the grid) shifted
    # by the elastic jump. The relaxed weights use the peak-subtracted exponent
    # (the Gaussian can be far narrower than ds on a widened grid, where plain
    # exp underflows to an all-zero vector), and each weight is deposited at
    # sigma_j + sigma* on its two neighbouring nodes by linear interpolation,
    # which conserves mass and the first moment: <sigma>(0+) = sigma* for any
    # grid size and target.
    ic_scale = jnp.clip(sigma_c, 1e-6, sigma_max) ** 2
    log_w = -(sigma**2) / (0.05 * ic_scale)
    w = jnp.exp(log_w - jnp.max(log_w))
    w = w / jnp.sum(w)
    f = (sigma + stress_target - sigma[0]) / ds
    i0 = jnp.clip(jnp.floor(f).astype(jnp.int32), 0, n_bins - 2)
    frac = f - i0
    inside = (frac >= 0.0) & (frac <= 1.0)
    w = jnp.where(inside, w, 0.0)
    P0 = jnp.zeros(n_bins).at[i0].add(w * (1.0 - frac)).at[i0 + 1].add(w * frac)
    P0 = P0 / (jnp.sum(P0) * ds)
    gamma_jump = stress_target / modulus
    init_state = HLState(P0, jnp.sum(P0 * sigma) * ds, 0.0, 0.0, 0.0)

    def body(carry, _):
        state, gdot, gamma = carry

        def stress_after(g):
            return step_hl(state, g, grid, alpha, tau, sigma_c, dt, modulus).stress

        for _k in range(N_NEWTON_CREEP):
            f, df = jax.jvp(stress_after, (gdot,), (jnp.ones_like(gdot),))
            # d<sigma>/d gdot = G0 dt for interior mass; guard a degenerate slope.
            df = jnp.where(jnp.abs(df) > 1e-300, df, modulus * dt)
            gdot = jnp.clip(gdot - (f - stress_target) / df, -gdot_max, gdot_max)
        new_state = step_hl(state, gdot, grid, alpha, tau, sigma_c, dt, modulus)
        new_gamma = gamma + gdot * dt
        return (new_state, gdot, new_gamma), (new_gamma, new_state.stress)

    init_carry = (init_state, jnp.zeros_like(gamma_jump), gamma_jump)
    _, (gamma_hist, stress_hist) = lax.scan(body, init_carry, None, length=n_steps)
    return gamma_jump, gamma_hist, stress_hist


@partial(jit, static_argnames=["n_steps", "n_bins"])
def creep_kernel(
    n_steps: int,
    stress_target: float,
    alpha: float,
    tau: float,
    sigma_c: float,
    kp: float,
    dt: float,
    sigma_max: float,
    n_bins: int,
    modulus: float | None = None,
) -> tuple[Array, Array]:
    """Core creep kernel: times and strains including the t = 0 elastic jump.

    Returns ``(time, gamma)`` of length ``n_steps + 1`` starting at t = 0
    with gamma(0) = sigma*/G0 (``modulus=None`` uses ``sigma_c``). The stress
    is held at sigma* exactly by ``_creep_scan``; ``kp`` (the gain of the
    former servo controller) is accepted for signature compatibility and
    has no effect.
    """
    del kp
    gamma_jump, gamma_hist, _ = _creep_scan(
        n_steps, stress_target, alpha, tau, sigma_c, dt, sigma_max, n_bins, modulus
    )
    time = jnp.arange(n_steps + 1) * dt
    gamma = jnp.concatenate([jnp.reshape(gamma_jump, (1,)), gamma_hist])
    return time, gamma


@partial(jit, static_argnames=["n_steps", "n_bins"])
def laos_kernel(
    n_steps: int,
    gamma0: float,
    omega: float,
    alpha: float,
    tau: float,
    sigma_c: float,
    dt: float,
    sigma_max: float,
    n_bins: int,
    modulus: float | None = None,
) -> tuple[Array, Array]:
    """Core LAOS simulation kernel (``modulus=None`` uses ``sigma_c``)."""
    grid = make_grid(sigma_max, n_bins)
    sigma, ds, _ = grid

    # Initialize relaxed. Width scales with sigma_c (clipped to the grid) so
    # the "relaxed" P0 doesn't already have substantial mass beyond the
    # yield threshold at t=0.
    ic_scale = jnp.clip(sigma_c, 1e-6, sigma_max) ** 2
    P0 = jnp.exp(-(sigma**2) / (0.05 * ic_scale))
    P0 = P0 / (jnp.sum(P0) * ds)
    init_state = HLState(P0, 0.0, 0.0, 0.0, 0.0)

    def body(state, step_idx):
        # Step covers [i*dt, (i+1)*dt] and is stamped at (i+1)*dt; evaluating
        # the rate at the midpoint removes a -omega*dt/2 phase lag (G'' < 0).
        t_curr = (step_idx + 0.5) * dt
        gdot = gamma0 * omega * jnp.cos(omega * t_curr)
        new_state = step_hl(state, gdot, grid, alpha, tau, sigma_c, dt, modulus)
        return new_state, new_state.stress

    _, stress_history = lax.scan(body, init_state, jnp.arange(n_steps))
    time_history = jnp.arange(n_steps) * dt + dt

    return time_history, stress_history


# ============================================================================
# Public Protocol Runners (Non-Jitted Wrappers)
# ============================================================================


def _compute_dt_and_steps_for_rate(
    gdot_val: float,
    tau: float,
    sigma_c: float,
    ds: float = 0.02,
    max_steps: int = 30_000,
    bucket_size: int = 5_000,
    modulus: float | None = None,
) -> tuple[float, int]:
    """Compute adaptive (dt, steps) for a given shear rate.

    Uses larger dt for low shear rates (CFL allows it) so that all rates
    converge within max_steps outer steps. The CFL sub-stepping inside
    step_hl handles numerical stability automatically.

    Returns:
        (dt, steps) tuple where dt is the outer time step and steps is
        the number of outer lax.scan iterations.
    """
    gdot_abs = abs(gdot_val) if not hasattr(gdot_val, "item") else abs(float(gdot_val))
    gdot_abs = max(gdot_abs, 1e-9)

    # Target simulation time for steady state.
    # With the fixed advection velocity sigma_c * gdot (see _physics_step),
    # the strain needed to reach the yield boundary is O(1) regardless of
    # sigma_c (previously this scaled strain_target with sigma_c, which
    # assumed the old unscaled velocity=gdot convention; left in place it
    # now forces an unnecessarily coarse dt at large sigma_c).
    strain_target = 10.0
    time_strain = strain_target / gdot_abs
    time_relax = 10.0 * tau
    t_total = max(time_strain, time_relax)

    # Adaptive dt: scale up to fit t_total in max_steps.
    # Constraint: keep CFL sub-steps per outer step <= 50
    # so that fori_loop overhead stays manageable.
    # The CFL bound must use the *effective* advection velocity
    # sigma_c * gdot (step_hl's advection speed is sigma_c * gdot, not
    # gdot alone -- see the scale-invariance fix in _physics_step),
    # otherwise this cap under-restricts dt whenever sigma_c > 1.
    effective_velocity = abs(sigma_c if modulus is None else modulus) * gdot_abs
    dt_desired = t_total / max_steps
    dt_max_cfl = 50 * 0.5 * ds / (effective_velocity + 1e-12)

    dt = max(dt_desired, 0.001)  # minimum dt = 1ms
    dt = min(dt, dt_max_cfl)  # cap to avoid excessive sub-stepping
    dt = min(dt, 0.5)  # absolute ceiling

    steps = int(t_total / dt) + 1
    steps = min(steps, max_steps)
    steps = max(steps, 5_000)

    # Bucket to nearest bucket_size to minimize JIT recompilations
    steps = ((steps + bucket_size - 1) // bucket_size) * bucket_size
    steps = min(steps, max_steps)

    return dt, steps


@partial(jit, static_argnames=["steps", "n_bins"])
def _flow_curve_batch(
    gdots: Array,
    dts: Array,
    alpha: float,
    tau: float,
    sigma_c: float,
    sigma_max: float,
    n_bins: int,
    steps: int,
    modulus: float | None = None,
) -> Array:
    """flow_curve_kernel over a batch of (gdot, dt) pairs with equal ``steps``."""
    return jax.vmap(
        lambda g, d: flow_curve_kernel(
            g, alpha, tau, sigma_c, d, sigma_max, n_bins, steps, modulus
        )
    )(gdots, dts)


def run_flow_curve(
    gdots: Array,
    alpha: float,
    tau: float,
    sigma_c: float,
    dt: float = 0.005,
    sigma_max: float = 5.0,
    n_bins: int = 501,
    steps: int = 20000,
    per_rate_schedule: list[tuple[float, int]] | None = None,
    modulus: float | None = None,
) -> Array:
    """Calculate flow curve (steady state stress vs shear rate).

    Args:
        modulus: Elastic modulus of the drift (``None`` uses ``sigma_c``).
        per_rate_schedule: If provided, a list of (dt_i, steps_i) tuples,
            one per shear rate. Uses adaptive dt so low rates (which need
            more physical time) use larger dt while high rates use smaller dt.
            Must be computed outside any JIT context (concrete values).
    """
    if per_rate_schedule is not None:
        # Per-rate adaptive schedule. Rates sharing a step count are solved in
        # ONE vmapped scan (dt is a traced per-rate value): the small-array
        # per-substep cost is dispatch-bound on CPU, so batching K rates costs
        # ~1/3 of K sequential scans with identical results. Only the final
        # stress is carried, so memory is O(K * n_bins).
        n_rates = len(gdots)
        groups: dict[int, list[int]] = {}
        for i in range(n_rates):
            groups.setdefault(int(per_rate_schedule[i][1]), []).append(i)
        order: list[int] = []
        parts = []
        for steps_g, idx in groups.items():
            dts_g = jnp.asarray([per_rate_schedule[i][0] for i in idx])
            parts.append(
                _flow_curve_batch(
                    jnp.asarray(gdots)[jnp.asarray(idx)],
                    dts_g,
                    alpha,
                    tau,
                    sigma_c,
                    sigma_max,
                    n_bins,
                    steps_g,
                    modulus,
                )
            )
            order.extend(idx)
        if not parts:  # empty schedule: previous per-rate loop returned shape (0,)
            return jnp.zeros((0,))
        inverse = np.argsort(np.asarray(order))
        return jnp.concatenate(parts)[jnp.asarray(inverse)]
    else:
        # Uniform step count: use vmap for efficiency
        vectorized_kernel = jax.vmap(
            lambda g: flow_curve_kernel(
                g, alpha, tau, sigma_c, dt, sigma_max, n_bins, steps, modulus
            )
        )
        return vectorized_kernel(gdots)


def run_startup(
    t: Array,
    gdot: float,
    alpha: float,
    tau: float,
    sigma_c: float,
    dt: float = 0.005,
    sigma_max: float = 5.0,
    n_bins: int = 501,
    modulus: float | None = None,
) -> Array:
    """Simulate startup shear flow."""
    # Ensure t is accessible and calculate steps
    t_max = float(t[-1]) if hasattr(t[-1], "item") else float(t[-1])
    n_steps = int(t_max / dt) + 1

    time_hist, stress_hist = startup_kernel(
        n_steps, gdot, alpha, tau, sigma_c, dt, sigma_max, n_bins, modulus
    )

    time_full = jnp.concatenate([jnp.array([0.0]), time_hist])
    stress_full = jnp.concatenate([jnp.array([0.0]), stress_hist])

    return jnp.interp(t, time_full, stress_full)


def run_relaxation(
    t: Array,
    gamma0: float,
    alpha: float,
    tau: float,
    sigma_c: float,
    dt: float = 0.005,
    sigma_max: float = 5.0,
    n_bins: int = 501,
    modulus: float | None = None,
) -> Array:
    """Simulate stress relaxation after step strain; returns G(t)."""
    t_max = float(t[-1]) if hasattr(t[-1], "item") else float(t[-1])
    n_steps = int(t_max / dt) + 1

    time_hist, stress_hist = relaxation_kernel(
        n_steps, gamma0, alpha, tau, sigma_c, dt, sigma_max, n_bins, modulus
    )
    if modulus is None:
        modulus = sigma_c

    # Initial stress for t=0
    # Duplicating init logic for correct interpolation at t=0
    grid = make_grid(sigma_max, n_bins)
    sigma, ds, _ = grid
    P0 = jnp.exp(-((sigma - modulus * gamma0) ** 2) / 0.05)
    P0 = P0 / (jnp.sum(P0) * ds)
    init_stress = jnp.sum(P0 * sigma) * ds

    time_full = jnp.concatenate([jnp.array([0.0]), time_hist])
    stress_full = jnp.concatenate([jnp.array([init_stress]), stress_hist])

    sigma_t = jnp.interp(t, time_full, stress_full)
    # KRN-007: Guard against gamma0=0 division
    gamma0_safe = jnp.where(jnp.abs(gamma0) > 1e-15, gamma0, 1e-15)
    return sigma_t / gamma0_safe


def run_creep(
    t: Array,
    stress_target: float,
    alpha: float,
    tau: float,
    sigma_c: float,
    kp: float = 1.0,
    dt: float = 0.005,
    sigma_max: float = 5.0,
    n_bins: int = 501,
    modulus: float | None = None,
) -> Array:
    """Creep compliance J(t) = gamma(t)/sigma*; ``kp`` has no effect (see
    ``creep_kernel``)."""
    t_max = float(t[-1]) if hasattr(t[-1], "item") else float(t[-1])
    n_steps = int(t_max / dt) + 1

    time_full, gamma_full = creep_kernel(
        n_steps, stress_target, alpha, tau, sigma_c, kp, dt, sigma_max, n_bins, modulus
    )

    gamma_t = jnp.interp(t, time_full, gamma_full)
    # Guard stress_target == 0 (creep compliance J = gamma / stress).
    stress_target_safe = jnp.where(jnp.abs(stress_target) > 1e-15, stress_target, 1e-15)
    return gamma_t / stress_target_safe


def run_laos(
    time: Array,
    gamma0: float,
    omega: float,
    alpha: float,
    tau: float,
    sigma_c: float,
    dt: float = 0.005,
    sigma_max: float = 5.0,
    n_bins: int = 501,
    modulus: float | None = None,
) -> Array:
    """Simulate LAOS."""
    t_max = float(time[-1]) if hasattr(time[-1], "item") else float(time[-1])
    n_steps = int(t_max / dt) + 1

    time_hist, stress_hist = laos_kernel(
        n_steps, gamma0, omega, alpha, tau, sigma_c, dt, sigma_max, n_bins, modulus
    )

    time_full = jnp.concatenate([jnp.array([0.0]), time_hist])
    stress_full = jnp.concatenate([jnp.array([0.0]), stress_hist])

    return jnp.interp(time, time_full, stress_full)


def saos_kernel(
    omega_val: float,
    alpha: float,
    tau: float,
    sigma_c: float,
    gamma0: float = 0.01,
    n_cycles: int = 10,
    dt: float | None = None,
    sigma_max: float = 5.0,
    n_bins: int = 501,
    modulus: float | None = None,
) -> tuple[float, float]:
    """Extract G'(omega) and G''(omega) from small-amplitude LAOS.

    Runs laos_kernel at small gamma0 (linear regime), then FFTs the last
    cycle to extract the first harmonic.

    Known limitation: the explicit-Euler time stepping and finite-volume
    advection discretization (now a minmod-limited TVD scheme, previously
    plain first-order upwind) leave a small residual numerical G'' bias
    (a few percent of G' or less, growing mildly with omega) even in the
    purely-elastic, never-yielding limit where the true G'' is exactly
    zero. Do not mistake a small negative or otherwise inconsistent G''
    near/above the glass transition (where the physical G'' is itself
    small) for a physical effect without checking this bound, e.g. by
    increasing n_bins/n_cycles and confirming G'' magnitude shrinks.

    Phase convention:
        gamma(t) = gamma0 * sin(omega*t)
        sigma(t) = gamma0 * [G' * sin(omega*t) + G'' * cos(omega*t)]

    Args:
        omega_val: Angular frequency (rad/s)
        alpha: HL diffusion parameter
        tau: Structural relaxation time (s)
        sigma_c: Yield stress scale (Pa)
        gamma0: Strain amplitude (default 0.01 for linear regime)
        n_cycles: Number of oscillation cycles to simulate
        dt: Time step (auto-computed if None)
        sigma_max: Stress grid maximum
        n_bins: Number of grid bins
        modulus: Elastic modulus G0 (``None`` uses ``sigma_c``)

    Returns:
        (G_prime, G_double_prime) tuple
    """
    omega_val = max(abs(float(omega_val)), 1e-12)  # enforce positive frequency
    period = 2.0 * jnp.pi / omega_val
    if dt is None:
        dt = min(0.005, float(period) / 100.0)

    t_max = n_cycles * period
    n_steps = int(t_max / dt) + 1

    time_hist, stress_hist = laos_kernel(
        n_steps, gamma0, omega_val, alpha, tau, sigma_c, dt, sigma_max, n_bins, modulus
    )

    # Extract last cycle
    # Number of points in the last cycle
    n_last = int(period / dt)
    t_last = time_hist[-n_last:]
    s_last = stress_hist[-n_last:]

    # Fourier projection onto sin and cos at fundamental frequency
    phase = omega_val * t_last
    sin_vals = jnp.sin(phase)
    cos_vals = jnp.cos(phase)

    # Normalize: <sin^2> = 0.5, so multiply by 2/N
    n_pts = len(t_last)
    G_prime = 2.0 * jnp.sum(s_last * sin_vals) / (n_pts * gamma0)
    G_double_prime = 2.0 * jnp.sum(s_last * cos_vals) / (n_pts * gamma0)

    # JAX scalars, not float(): run_saos and NUTS trace through this.
    return G_prime, G_double_prime


def run_saos(
    omega: Array,
    alpha: float,
    tau: float,
    sigma_c: float,
    gamma0: float = 0.01,
    n_cycles: int = 10,
    sigma_max: float = 5.0,
    n_bins: int = 501,
    modulus: float | None = None,
) -> Array:
    """Compute G'(omega) and G''(omega) over a frequency array.

    Args:
        omega: Angular frequency array (rad/s)
        alpha: HL diffusion parameter
        tau: Structural relaxation time (s)
        sigma_c: Yield stress scale (Pa)
        gamma0: Strain amplitude (default 0.01)
        n_cycles: Number of cycles per frequency
        sigma_max: Stress grid maximum
        n_bins: Number of grid bins
        modulus: Elastic modulus G0 (``None`` uses ``sigma_c``)

    Returns:
        Array of shape (M, 2) with columns [G', G'']
    """
    # Host values: the per-frequency schedule is static, and jnp indexing
    # would be staged under an enclosing jit (omega must be concrete).
    omega_np = np.asarray(omega, dtype=np.float64)
    n_freqs = len(omega_np)

    G_prime_list = []
    G_double_prime_list = []

    for i in range(n_freqs):
        omega_i = float(omega_np[i])
        dt_i = min(0.005, (2.0 * np.pi / omega_i) / 100.0)

        Gp, Gpp = saos_kernel(
            omega_i,
            alpha,
            tau,
            sigma_c,
            gamma0=gamma0,
            n_cycles=n_cycles,
            dt=dt_i,
            sigma_max=sigma_max,
            n_bins=n_bins,
            modulus=modulus,
        )
        G_prime_list.append(Gp)
        G_double_prime_list.append(Gpp)

    return jnp.column_stack([jnp.array(G_prime_list), jnp.array(G_double_prime_list)])
