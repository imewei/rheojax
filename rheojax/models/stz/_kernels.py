"""JAX-accelerated physics kernels for STZ model.

This module implements the core physics equations for the Shear Transformation Zone
(STZ) model using JAX. It follows the Langer (2008) formulation.

Key functions:
- rate_factor_C: Activation rate factor with log-cosh stability
- transition_T: Bias factor using tanh
- stz_density: Density of zones (Lambda)
- plastic_rate: Plastic strain rate calculation
- chi_evolution_langer2008: Effective temperature evolution (Langer 2008)
- lambda_evolution: STZ density evolution (for Standard/Full variants)
- m_evolution: Orientational bias evolution (for Full variant)
- stz_ode_rhs: Vector field for Diffrax
"""

from __future__ import annotations

from rheojax.core.jax_config import safe_import_jax

# Safe import ensures float64
jax, jnp = safe_import_jax()


# shortcut: |sigma|/sigma_y > 100 saturates (no steady state beyond it); raising it
# breaks implicit-solver stability/gradients, so extreme (G0/sigma_y, Lambda~e^-100)
# parameter sets are not supported.
_C_X_MAX = 100.0


def _bound_lambda(Lambda):
    # Physical STZ density lies in [0, 1] (Lambda_eq = exp(-ez/chi)); bounding the
    # state seen by the rate law keeps rejected implicit-solver trial steps finite.
    return jnp.clip(Lambda, 0.0, 1.0)


def _bound_m(m, m_inf):
    # m saturates toward +/-m_inf; bound trial-step values (same reason as Lambda).
    mb = jnp.maximum(1.0, jnp.abs(m_inf))
    return jnp.clip(m, -mb, mb)


@jax.jit
def rate_factor_C(stress: float, sigma_y: float) -> float:
    """Compute rate factor C(sigma) using overflow-safe log-cosh.

    C(sigma) = cosh(sigma / sigma_y)

    For large arguments, cosh(x) ~ exp(|x|) / 2.
    We compute this in log space to avoid overflow, then exp().

    Args:
        stress: Deviatoric stress (Pa)
        sigma_y: Yield stress scale (Pa)

    Returns:
        Rate factor C (dimensionless, >= 1)
    """
    sigma_y_safe = jnp.maximum(jnp.abs(sigma_y), 1e-30)
    x = stress / sigma_y_safe

    # Safe computation of cosh(x)
    # log(cosh(x)) = |x| - log(2) + log(1 + exp(-2|x|))
    # Saturate at |x| = _C_X_MAX (cosh ~ 1e43): rejected implicit-solver trial
    # steps can reach |x| > 710, where exp overflows and the reverse-mode
    # cotangent becomes NaN, which aborts implicit-adjoint solves with an error.
    abs_x = jnp.minimum(jnp.abs(x), _C_X_MAX)
    log_cosh = abs_x - jnp.log(2.0) + jnp.log1p(jnp.exp(-2.0 * abs_x))

    return jnp.exp(log_cosh)


@jax.jit
def transition_T(stress: float, sigma_y: float) -> float:
    """Compute transition bias T(sigma) using tanh.

    T(sigma) = tanh(sigma / sigma_y)

    Represents the bias of forward vs backward transformations.

    Args:
        stress: Deviatoric stress (Pa)
        sigma_y: Yield stress scale (Pa)

    Returns:
        Transition bias T (dimensionless, [-1, 1])
    """
    sigma_y_safe = jnp.maximum(jnp.abs(sigma_y), 1e-30)
    return jnp.tanh(stress / sigma_y_safe)


@jax.jit
def stz_density(chi: float, ez: float = 1.0) -> float:
    """Compute equilibrium STZ density Lambda(chi).

    Lambda = exp(-ez / chi)

    Args:
        chi: Effective temperature (dimensionless)
        ez: STZ formation energy (dimensionless, default 1.0)

    Returns:
        STZ density Lambda (dimensionless)
    """
    # Avoid division by zero
    chi_safe = jnp.maximum(chi, 1e-6)
    return jnp.exp(-ez / chi_safe)


@jax.jit
def plastic_rate(
    stress: float,
    Lambda: float,
    chi: float,  # noqa: ARG001 — kept for call-site uniformity with ODE state vectors
    sigma_y: float,
    tau0: float,
    epsilon0: float,
    m: float = 0.0,
) -> float:
    """Compute plastic strain rate.

    gamma_dot_pl = (2 * epsilon0 / tau0) * Lambda * C(sigma) * (T(sigma) - m)

    Lambda is passed explicitly (either a state variable or computed from chi
    via ``stz_density``).  The ``chi`` argument is unused here but retained so
    that callers can forward the full ODE state without repackaging. ``m`` is
    the orientational bias state (Full variant only); it defaults to 0.0,
    which recovers the Minimal/Standard behavior exactly (T(sigma) unbiased).

    Args:
        stress: Deviatoric stress (Pa)
        Lambda: STZ density (pre-computed or state variable)
        chi: Effective temperature (unused — kept for API uniformity)
        sigma_y: Yield stress scale (Pa)
        tau0: Molecular attempt time (s)
        epsilon0: Characteristic strain increment (dimensionless)
        m: Orientational bias (Full variant state variable, default 0.0)

    Returns:
        Plastic strain rate (1/s)
    """
    C = rate_factor_C(stress, sigma_y)
    T = transition_T(stress, sigma_y) - m

    prefactor = (2.0 * epsilon0) / tau0

    return prefactor * Lambda * C * T


@jax.jit
def chi_evolution_langer2008(
    chi: float,
    chi_inf: float,
    gamma_dot_pl: float,
    stress: float,
    sigma_y: float,
    c0: float,
) -> float:
    """Compute effective temperature evolution d(chi)/dt.

    Follows Langer (2008) formulation:
    d(chi)/dt = (gamma_dot_pl * stress / (c0 * sigma_y)) * (chi_inf - chi)

    Usually the rate is proportional to plastic work W_pl = stress * gamma_dot_pl.
    Scaling factor c0 represents specific heat.

    Args:
        chi: Current effective temperature
        chi_inf: Steady-state effective temperature
        gamma_dot_pl: Plastic strain rate (1/s)
        stress: Deviatoric stress (Pa)
        sigma_y: Yield stress scale (Pa) (for normalization)
        c0: Effective specific heat parameter (dimensionless or energy units)

    Returns:
        d(chi)/dt
    """
    # Plastic work rate (signed)
    work_rate = stress * gamma_dot_pl

    # Normalized driving force
    # For Minimal/Standard (m=0), gamma_dot_pl always shares sign with stress,
    # so work_rate >= 0 already. For Full (m != 0), T(sigma) - m can flip sign
    # relative to stress (e.g. right after a LAOS stress reversal while m is
    # still large), making work_rate momentarily negative. That is genuine
    # negative plastic power, not ordinary dissipation, so it must not drive
    # chi toward chi_inf as if it were positive — clamp instead of abs().
    # Rate factor kappa * W_pl / sigma_y; c0 handles the scaling.
    rate = jnp.maximum(work_rate, 0.0) / jnp.maximum(c0 * sigma_y, 1e-30)

    # Evolution
    dchi = rate * (chi_inf - chi)

    return dchi


@jax.jit
def lambda_evolution(
    Lambda: float,
    chi: float,
    tau_relax: float,
    ez: float = 1.0,
) -> float:
    """Compute STZ density evolution d(Lambda)/dt.

    For Standard/Full variants where Lambda is a state variable.
    Relaxation toward equilibrium Lambda_eq(chi) = exp(-ez/chi).

    d(Lambda)/dt = -(Lambda - exp(-ez/chi)) / tau_relax

    Args:
        Lambda: Current STZ density
        chi: Current effective temperature
        tau_relax: Relaxation timescale (s)
        ez: STZ formation energy (dimensionless, default 1.0)

    Returns:
        d(Lambda)/dt
    """
    Lambda_eq = stz_density(chi, ez)
    tau_safe = jnp.maximum(jnp.abs(tau_relax), 1e-30)
    return -(Lambda - Lambda_eq) / tau_safe


@jax.jit
def m_evolution(
    m: float,
    stress: float,
    gamma_dot_pl: float,
    sigma_y: float,
    m_inf: float,
    rate_m: float,
) -> float:
    """Compute orientational bias m evolution.

    For Full variant.
    dm/dt = rate_m * gamma_dot_pl * (m_inf * sign(stress) - m)

    Args:
        m: Current orientational bias
        stress: Current stress
        gamma_dot_pl: Plastic strain rate
        sigma_y: Yield stress
        m_inf: Saturation value for m
        rate_m: Rate coefficient

    Returns:
        dm/dt
    """
    target = m_inf * jnp.sign(stress)
    return rate_m * jnp.abs(gamma_dot_pl) * (target - m)


def stz_ode_rhs(
    t: float,
    y: jnp.ndarray,
    args: dict,
) -> jnp.ndarray:
    """ODE vector field for STZ model.

    Computes dy/dt for state vector y.

    State vector y depends on variant:
    - Minimal: [stress, chi]
    - Standard: [stress, chi, Lambda]
    - Full: [stress, chi, Lambda, m]

    Args:
        t: Time (s)
        y: State vector
        args: Dictionary of parameters and inputs:
            - gamma_dot: Current total strain rate (1/s)
            - G0: Shear modulus (Pa)
            - sigma_y: Yield stress (Pa)
            - tau0: Attempt time (s)
            - epsilon0: Strain increment
            - chi_inf: Steady state chi
            - c0: Specific heat
            - ez: STZ formation energy (default 1.0)
            - tau_beta: Relaxation time for Lambda (Standard/Full)
            - m_inf: m saturation (Full)
            - rate_m: m rate (Full)

    Returns:
        dy/dt: Time derivative of state vector
    """
    # We can infer variant from y.shape
    n_states = y.shape[0]

    # Unpack state
    stress = y[0]
    chi = y[1]

    # Default values
    Lambda = 0.0
    m = 0.0

    # Get ez from args (default 1.0 for backward compatibility)
    ez = args.get("ez", 1.0)

    # Logic based on shape/variant
    if n_states == 2:  # Minimal
        Lambda = stz_density(chi, ez)
    elif n_states == 3:  # Standard
        Lambda = _bound_lambda(y[2])
    elif n_states == 4:  # Full
        Lambda = _bound_lambda(y[2])
        m = _bound_m(y[3], args.get("m_inf", 0.1))
    else:
        # Fallback for scalar/other shapes
        Lambda = stz_density(chi, ez)

    # Get parameters from args
    G0 = args["G0"]
    sigma_y = args["sigma_y"]
    tau0 = args["tau0"]
    epsilon0 = args["epsilon0"]
    chi_inf = args["chi_inf"]
    c0 = args["c0"]

    # Get forcing
    gamma_dot_tot = args.get("gamma_dot", 0.0)

    # Bound the stress seen by the rate laws (see rate_factor_C); the stress
    # state itself is unbounded.
    stress_b = jnp.clip(stress, -_C_X_MAX * sigma_y, _C_X_MAX * sigma_y)

    # Compute plastic rate (m biases T(sigma); 0.0 for Minimal/Standard)
    d_gamma_pl = plastic_rate(stress_b, Lambda, chi, sigma_y, tau0, epsilon0, m)

    # 1. Stress evolution: d_sigma/dt = G0 * (gamma_dot_tot - gamma_dot_pl)
    d_sigma = G0 * (gamma_dot_tot - d_gamma_pl)

    # 2. Chi evolution
    d_chi = chi_evolution_langer2008(chi, chi_inf, d_gamma_pl, stress_b, sigma_y, c0)

    # 3. Lambda evolution (O(1) — computed unconditionally, sliced away if unused)
    tau_beta = args.get("tau_beta", tau0 * 100.0)
    d_lambda = lambda_evolution(Lambda, chi, tau_beta, ez)

    # 4. m evolution (O(1) — computed unconditionally, sliced away if unused)
    m_inf = args.get("m_inf", 0.1)
    rate_m = args.get("rate_m", 1.0)
    d_m = m_evolution(m, stress_b, d_gamma_pl, sigma_y, m_inf, rate_m)

    # Fixed-size array, statically sliced to n_states (shape known at trace time)
    return jnp.array([d_sigma, d_chi, d_lambda, d_m])[:n_states]


def stz_creep_ode_rhs(
    t: float,
    y: jnp.ndarray,
    args: dict,
) -> jnp.ndarray:
    """ODE vector field for STZ model in creep mode.

    For creep (constant stress), the state vector tracks strain instead of stress.
    d_stress/dt = 0 implies gamma_dot_tot = gamma_dot_pl.

    State vector y depends on variant:
    - Minimal: [strain, chi]
    - Standard: [strain, chi, Lambda]
    - Full: [strain, chi, Lambda, m]

    Args:
        t: Time (s)
        y: State vector
        args: Dictionary of parameters and inputs:
            - sigma_applied: Constant applied stress (Pa)
            - ez: STZ formation energy (default 1.0)
            - ... (other parameters same as stz_ode_rhs)

    Returns:
        dy/dt: Time derivative of state vector
    """
    n_states = y.shape[0]

    # Unpack state
    # y[0] is strain
    chi = y[1]

    # Default values
    Lambda = 0.0
    m = 0.0

    # Get ez from args (default 1.0 for backward compatibility)
    ez = args.get("ez", 1.0)

    # Logic based on shape/variant
    if n_states == 2:  # Minimal
        Lambda = stz_density(chi, ez)
    elif n_states == 3:  # Standard
        Lambda = _bound_lambda(y[2])
    elif n_states == 4:  # Full
        Lambda = _bound_lambda(y[2])
        m = _bound_m(y[3], args.get("m_inf", 0.1))
    else:
        Lambda = stz_density(chi, ez)

    # Get parameters
    sigma_y = args["sigma_y"]
    tau0 = args["tau0"]
    epsilon0 = args["epsilon0"]
    chi_inf = args["chi_inf"]
    c0 = args["c0"]

    # Constant stress input
    stress = args["sigma_applied"]

    # Compute plastic rate (m biases T(sigma); 0.0 for Minimal/Standard)
    d_gamma_pl = plastic_rate(stress, Lambda, chi, sigma_y, tau0, epsilon0, m)

    # 1. Strain evolution
    # In creep, d_stress/dt = 0 => gamma_dot_tot = gamma_dot_pl
    # So d_strain/dt = d_gamma_pl
    d_strain = d_gamma_pl

    # 2. Chi evolution
    d_chi = chi_evolution_langer2008(chi, chi_inf, d_gamma_pl, stress, sigma_y, c0)

    # 3. Lambda evolution (O(1) — computed unconditionally, sliced away if unused)
    tau_beta = args.get("tau_beta", tau0 * 100.0)
    d_lambda = lambda_evolution(Lambda, chi, tau_beta, ez)

    # 4. m evolution (O(1) — computed unconditionally, sliced away if unused)
    m_inf = args.get("m_inf", 0.1)
    rate_m = args.get("rate_m", 1.0)
    d_m = m_evolution(m, stress, d_gamma_pl, sigma_y, m_inf, rate_m)

    # Fixed-size array, statically sliced to n_states (shape known at trace time)
    return jnp.array([d_strain, d_chi, d_lambda, d_m])[:n_states]
