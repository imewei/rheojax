"""
SGR Population Balance Solver (Eulerian Approach).

This module provides an Eulerian PDE solver for the Soft Glassy Rheology (SGR)
model using operator splitting. The probability density P(E, ell) is discretized
on a 2D grid and evolved via advection, yielding, and renewal operators.

Best for:
- Smooth SAOS spectra without stochastic noise
- LAOS harmonics analysis (I3/I1)
- Gradient-based fitting via autodiff

References:
    - P. Sollich, Physical Review E, 1998, 58(1), 738-759
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from rheojax.core.jax_config import safe_import_jax
from rheojax.logging import get_logger

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()

# Module logger
logger = get_logger(__name__)

if TYPE_CHECKING:
    from jax import Array


# ============================================================================
# Grid and State Container
# ============================================================================


class SGRPBGrid(NamedTuple):
    """Grid specification for Population Balance solver.

    Attributes:
        E_edges: Energy bin edges, shape (N_E + 1,)
        ell_edges: Strain bin edges, shape (N_ell + 1,)
        E_centers: Energy bin centers, shape (N_E,)
        ell_centers: Strain bin centers, shape (N_ell,)
        dE: Energy spacing
        dell: Strain spacing
    """

    E_edges: Array
    ell_edges: Array
    E_centers: Array
    ell_centers: Array
    dE: float
    dell: float


class SGRPBState(NamedTuple):
    """State container for Population Balance simulation.

    Attributes:
        P: Probability density matrix, shape (N_E, N_ell)
        time: Current simulation time (scalar)
    """

    P: Array
    time: float


# ============================================================================
# Grid Construction
# ============================================================================


def create_grid(
    E_max: float = 10.0,
    ell_max: float = 2.0,
    N_E: int = 64,
    N_ell: int = 128,
) -> SGRPBGrid:
    """Create discretization grid for P(E, ell).

    Parameters
    ----------
    E_max : float
        Maximum trap energy
    ell_max : float
        Maximum absolute strain (grid is symmetric: [-ell_max, ell_max]).
        Elements strained past it are renewed as if they had yielded (mass is
        conserved), which biases the stress unless that outflow is
        negligible. Elements with E <= E_max lose their barrier at
        sqrt(2 E_max / k) and then survive a further strain of order
        gamma_dot / Gamma0, so steady flow needs ell_max above
        sqrt(2 E_max / k) + several gamma_dot / Gamma0. The simulate_*
        functions log a warning when the final density reaches the boundary.
    N_E : int
        Number of energy bins
    N_ell : int
        Number of strain bins. Odd N_ell has a cell centred on ell = 0; for
        even N_ell, injection at ell = 0 is split equally between the two
        central cells.

    Returns
    -------
    SGRPBGrid
        Grid specification
    """
    E_edges = jnp.linspace(0.0, E_max, N_E + 1)
    ell_edges = jnp.linspace(-ell_max, ell_max, N_ell + 1)

    E_centers = 0.5 * (E_edges[:-1] + E_edges[1:])
    ell_centers = 0.5 * (ell_edges[:-1] + ell_edges[1:])
    # exactly antisymmetric, so a symmetric density carries zero stress
    ell_centers = 0.5 * (ell_centers - ell_centers[::-1])

    dE = E_edges[1] - E_edges[0]
    dell = ell_edges[1] - ell_edges[0]

    return SGRPBGrid(
        E_edges=E_edges,
        ell_edges=ell_edges,
        E_centers=E_centers,
        ell_centers=ell_centers,
        dE=dE,
        dell=dell,
    )


# ============================================================================
# Initialization
# ============================================================================


def _ell_zero_weights(grid: SGRPBGrid) -> Array:
    """Weights over strain cells representing ell = 0 (sum to 1, symmetric)."""
    a = jnp.abs(grid.ell_centers)
    w = (a <= jnp.min(a) + 1e-9 * grid.dell).astype(jnp.float64)
    return w / jnp.sum(w)


def initialize_equilibrium(grid: SGRPBGrid, xg: float = 1.0) -> SGRPBState:
    """Initialize P(E, ell) at equilibrium (ell=0, E from prior).

    The equilibrium distribution has all mass at ell=0 with E distributed
    according to rho(E) = exp(-E/xg).

    Parameters
    ----------
    grid : SGRPBGrid
        Discretization grid
    xg : float
        Glass transition temperature (energy scale)

    Returns
    -------
    SGRPBState
        Initial state with P concentrated at ell=0
    """
    # Trap distribution rho(E) = (1/xg) * exp(-E/xg)
    rho_E = (1.0 / xg) * jnp.exp(-grid.E_centers / xg)
    rho_E = rho_E / jnp.sum(rho_E * grid.dE)  # Normalize

    # Initialize P: all mass at ell = 0 (split symmetrically on even grids)
    P = rho_E[:, None] * _ell_zero_weights(grid)[None, :] / grid.dell

    return SGRPBState(P=P, time=0.0)


# ============================================================================
# Operators
# ============================================================================


@jax.jit
def advection_operator(
    P: Array,
    gamma_dot: float,
    dt: float,
    dell: float,
) -> Array:
    """Advection step: ell -> ell + gamma_dot * dt.

    Exact conservative remap of the cell averages for a uniform shift
    Delta = gamma_dot * dt: with Delta/dell = m + f (m integer, 0 <= f < 1),
    each cell moves m cells and a fraction f spills into the next one. This
    is the donor-cell (upwind) flux generalised to any Courant number, so it
    is positive and stable for every step size. Mass shifted past
    +-ell_max leaves the grid here; :func:`step_pb` reinjects it.

    Parameters
    ----------
    P : Array
        Probability density, shape (N_E, N_ell)
    gamma_dot : float
        Shear rate
    dt : float
        Time step
    dell : float
        Strain grid spacing

    Returns
    -------
    Array
        Updated P after advection
    """
    c = gamma_dot * dt / dell
    c_abs = jnp.abs(c)
    m = jnp.floor(c_abs)
    f = c_abs - m
    n_ell = P.shape[1]
    # Work in the direction of motion: flip for negative shifts.
    Q = jnp.where(c >= 0, P, P[:, ::-1])
    src = jnp.arange(n_ell) - m.astype(jnp.int32)

    def shifted(offset):
        j = src - offset
        valid = (j >= 0) & (j < n_ell)
        return jnp.where(valid[None, :], Q[:, jnp.clip(j, 0, n_ell - 1)], 0.0)

    Q_new = (1.0 - f) * shifted(0) + f * shifted(1)
    return jnp.where(c >= 0, Q_new, Q_new[:, ::-1])


@jax.jit
def yield_operator(
    P: Array,
    grid: SGRPBGrid,
    dt: float,
    x: float,
    k: float = 1.0,
    Gamma0: float = 1.0,
) -> tuple[Array, float]:
    """Yielding step: remove mass from traps according to yield rate.

    Parameters
    ----------
    P : Array
        Probability density, shape (N_E, N_ell)
    grid : SGRPBGrid
        Discretization grid
    dt : float
        Time step
    x : float
        Effective noise temperature
    k : float
        Elastic spring constant
    Gamma0 : float
        Attempt rate

    Returns
    -------
    tuple[Array, float]
        (P_after_yield, total_yield_mass)
    """
    # Compute yield rate on grid
    E_2d, ell_2d = jnp.meshgrid(grid.E_centers, grid.ell_centers, indexing="ij")

    # Barrier height: E - (1/2)*k*ell^2
    barrier = E_2d - 0.5 * k * ell_2d**2
    barrier_safe = jnp.maximum(barrier, 0.0)

    # Yield rate
    Gamma = Gamma0 * jnp.exp(-barrier_safe / x)

    # Fraction yielding in dt
    yield_fraction = 1.0 - jnp.exp(-Gamma * dt)

    # Mass removed
    delta_P_yield = P * yield_fraction

    # Total yielded mass
    M_yield = jnp.sum(delta_P_yield) * grid.dE * grid.dell

    # Update P
    P_after_yield = P - delta_P_yield

    return P_after_yield, M_yield


@jax.jit
def renewal_operator(
    P: Array,
    grid: SGRPBGrid,
    M_yield: float,
    xg: float = 1.0,
) -> Array:
    """Renewal step: inject yielded mass at ell=0 with trap prior rho(E).

    Parameters
    ----------
    P : Array
        Probability density after yielding, shape (N_E, N_ell)
    grid : SGRPBGrid
        Discretization grid
    M_yield : float
        Total mass that yielded
    xg : float
        Glass transition temperature

    Returns
    -------
    Array
        P after renewal
    """
    # Trap distribution rho(E)
    rho_E = (1.0 / xg) * jnp.exp(-grid.E_centers / xg)
    rho_E = rho_E / jnp.sum(rho_E * grid.dE)  # Normalize

    # Add mass at ell = 0 according to rho(E) (split symmetrically on even grids)
    w_ell = _ell_zero_weights(grid)
    P_new = P + M_yield * rho_E[:, None] * w_ell[None, :] / grid.dell

    return P_new


# ============================================================================
# Full Step
# ============================================================================


@jax.jit
def step_pb(
    state: SGRPBState,
    grid: SGRPBGrid,
    gamma_dot: float,
    dt: float,
    x: float,
    k: float = 1.0,
    Gamma0: float = 1.0,
    xg: float = 1.0,
) -> tuple[SGRPBState, float]:
    """Advance Population Balance by one time step (operator splitting).

    Parameters
    ----------
    state : SGRPBState
        Current state
    grid : SGRPBGrid
        Discretization grid
    gamma_dot : float
        Shear rate
    dt : float
        Time step
    x : float
        Effective noise temperature
    k, Gamma0, xg : float
        Model parameters

    Returns
    -------
    tuple[SGRPBState, float]
        (new_state, stress)
    """
    P, time = state.P, state.time

    # Step 1: Advection (exactly conservative apart from boundary outflow)
    P1 = advection_operator(P, gamma_dot, dt, grid.dell)
    M_out = (jnp.sum(P) - jnp.sum(P1)) * grid.dE * grid.dell

    # Step 2: Yielding
    P2, M_yield = yield_operator(P1, grid, dt, x, k, Gamma0)

    # Step 3: Renewal. Elements strained past +-ell_max are counted as yielded
    # and renewed, so probability mass is conserved exactly; this truncation
    # biases the stress unless ell_max is large enough that the outflow is
    # negligible (see create_grid).
    P3 = renewal_operator(P2, grid, M_yield + M_out, xg)

    # Compute stress: sigma = k * integral(ell * P(E, ell) dE dell)
    ell_2d = jnp.meshgrid(grid.E_centers, grid.ell_centers, indexing="ij")[1]
    sigma = k * jnp.sum(ell_2d * P3) * grid.dE * grid.dell

    new_state = SGRPBState(P=P3, time=time + dt)
    return new_state, sigma


# ============================================================================
# High-Level Simulation Functions
# ============================================================================


def _warn_if_truncated(P: Array, grid: SGRPBGrid) -> None:
    """Log a warning when the density reaches the strain boundary."""
    if isinstance(P, jax.core.Tracer):
        return
    edge = float((jnp.sum(P[:, 0]) + jnp.sum(P[:, -1])) * grid.dE * grid.dell)
    if edge > 1e-6:
        logger.warning(
            "SGR population balance: probability reaches the strain boundary "
            "+-ell_max; elements leaving it are renewed as yielded, which "
            "biases the stress. Increase ell_max (keeping dell) until the "
            "stress no longer changes.",
            boundary_mass=edge,
            ell_max=float(grid.ell_edges[-1]),
        )


def simulate_constant_rate(
    gamma_dot: float,
    t_total: float,
    dt: float,
    x: float,
    grid: SGRPBGrid | None = None,
    k: float = 1.0,
    Gamma0: float = 1.0,
    xg: float = 1.0,
) -> tuple[Array, Array]:
    """Simulate steady shear at constant rate using Population Balance.

    Parameters
    ----------
    gamma_dot : float
        Shear rate
    t_total : float
        Total simulation time
    dt : float
        Time step
    x : float
        Effective noise temperature
    grid : SGRPBGrid, optional
        Discretization grid (default: auto-generated)
    k, Gamma0, xg : float
        Model parameters

    Returns
    -------
    tuple[Array, Array]
        (time_array, stress_array)
    """
    if grid is None:
        grid = create_grid()

    n_steps = int(t_total / dt)
    state = initialize_equilibrium(grid, xg)

    def scan_fn(state, _):
        new_state, sigma = step_pb(state, grid, gamma_dot, dt, x, k, Gamma0, xg)
        return new_state, (new_state.time, sigma)

    final, (times, stresses) = jax.lax.scan(scan_fn, state, None, length=n_steps)
    _warn_if_truncated(final.P, grid)

    return times, stresses


def simulate_oscillatory(
    gamma_0: float,
    omega: float,
    n_cycles: int,
    points_per_cycle: int,
    x: float,
    grid: SGRPBGrid | None = None,
    k: float = 1.0,
    Gamma0: float = 1.0,
    xg: float = 1.0,
) -> tuple[Array, Array, Array]:
    """Simulate oscillatory shear using Population Balance.

    Parameters
    ----------
    gamma_0 : float
        Strain amplitude
    omega : float
        Angular frequency (rad/s)
    n_cycles : int
        Number of oscillation cycles
    points_per_cycle : int
        Time points per cycle
    x : float
        Effective noise temperature
    grid : SGRPBGrid, optional
        Discretization grid
    k, Gamma0, xg : float
        Model parameters

    Returns
    -------
    tuple[Array, Array, Array]
        (time_array, strain_array, stress_array), all at the end of each step:
        sample i is at t_i = (i + 1) * dt with strain gamma_0 sin(omega t_i).
    """
    if grid is None:
        grid = create_grid()

    period = 2.0 * jnp.pi / omega
    dt = period / points_per_cycle
    n_steps = n_cycles * points_per_cycle

    state = initialize_equilibrium(grid, xg)

    def scan_fn(state, step_idx):
        t = state.time
        # rate at the step midpoint: the strain increment then matches
        # gamma_0 sin(omega t) to O(dt^3) per step
        gamma_dot = gamma_0 * omega * jnp.cos(omega * (t + 0.5 * dt))

        new_state, sigma = step_pb(state, grid, gamma_dot, dt, x, k, Gamma0, xg)
        t_end = new_state.time
        return new_state, (t_end, gamma_0 * jnp.sin(omega * t_end), sigma)

    final, (times, strains, stresses) = jax.lax.scan(
        scan_fn, state, jnp.arange(n_steps)
    )
    _warn_if_truncated(final.P, grid)

    return times, strains, stresses


# ============================================================================
# Exports
# ============================================================================

__all__ = [
    "SGRPBGrid",
    "SGRPBState",
    "create_grid",
    "initialize_equilibrium",
    "advection_operator",
    "yield_operator",
    "renewal_operator",
    "step_pb",
    "simulate_constant_rate",
    "simulate_oscillatory",
]
