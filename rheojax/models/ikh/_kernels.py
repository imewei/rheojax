"""IKH model kernels: ODE formulations and return mapping algorithms.

This module provides JAX-accelerated kernels for the MIKH and ML-IKH models:

1. Maxwell ODE formulation (for creep/relaxation protocols)
2. Radial return mapping (for startup/LAOS protocols)
3. Multi-mode kernels (for ML-IKH)

Key corrections over previous implementation:
- Lambda timing: Structure updated AFTER stress calculation
- AF dynamic recovery: Included in plastic multiplier denominator
- Maxwell relaxation term: -(G/η)σ for proper viscoelastic response
"""

from functools import partial

from rheojax.core.jax_config import safe_import_jax

jax, jnp = safe_import_jax()


# =============================================================================
# Utility Functions
# =============================================================================


def macaulay(x):
    """Macaulay brackets: max(x, 0)."""
    return jnp.maximum(x, 0.0)


# =============================================================================
# Structure Evolution
# =============================================================================


@jax.jit
def evolution_lambda(lam, gamma_dot_p_abs, params):
    """Evolution of structural parameter lambda.

    d(lambda)/dt = k1*(1 - lambda) - k2*lambda*|γ̇ᵖ|

    Using the original parameterization:
    d(lambda)/dt = (1 - lambda)/tau_thix - Gamma*lambda*|γ̇ᵖ|

    Reference: Fredrickson & Helfand (1988); Isayev, Cho, Huang (1995).
    Eq. (2): dlambda/dt = (1 - lambda)/tau_thix - Gamma*lambda*|gamma_dot_p|

    Args:
        lam: Current structural parameter (0 to 1).
        gamma_dot_p_abs: Absolute plastic shear rate.
        params: Dictionary containing 'tau_thix' (or 'k1') and 'Gamma' (or 'k2').

    Returns:
        Rate of change of lambda.
    """
    # Canonicalize to k1/k2 from tau_thix/Gamma
    tau_thix = params.get("tau_thix", 1.0 / params["k1"] if "k1" in params else 1.0)
    Gamma = params.get("Gamma", params.get("k2", 0.0))
    k1 = 1.0 / jnp.maximum(tau_thix, 1e-12)
    k2 = Gamma

    # Build-up term (Brownian/chemical recovery)
    build_up = k1 * (1.0 - lam)

    # Breakdown term (shear induced)
    break_down = k2 * lam * gamma_dot_p_abs

    return build_up - break_down


# =============================================================================
# Maxwell ODE Formulation (for creep/relaxation)
# =============================================================================


@jax.jit
def ikh_maxwell_ode_rhs(t, y, args):
    """ODE RHS for Maxwell formulation (stress relaxation / startup).

    State: y = [σ, α, λ]
    - σ: Deviatoric stress
    - α: Backstress (kinematic hardening)
    - λ: Structural parameter (0 to 1)

    Equations:
        dσ/dt = G(γ̇ - γ̇ᵖ) - (G/η)σ      (Maxwell + plastic)
        dα/dt = C·γ̇ᵖ - γ_dyn·|α|^(m-1)·α·|γ̇ᵖ|   (Armstrong-Frederick)
        dλ/dt = k1(1-λ) - k2·λ·|γ̇ᵖ|     (thixotropy)

    Plastic flow rule (Perzyna-type):
        γ̇ᵖ = <f>/μ_p · sign(ξ)
        f = |ξ| - σ_y(λ)
        ξ = σ - α

    Args:
        t: Time
        y: State vector [σ, α, λ]
        args: Parameter dictionary

    Returns:
        dy/dt: Time derivative of state vector
    """
    sigma, alpha, lam = y[0], y[1], y[2]

    # Extract parameters (guard G to prevent nan from G/eta when G=0)
    G = jnp.maximum(args["G"], 1e-30)
    eta = args.get("eta", 1e12)  # Maxwell viscosity (large = elastic)
    C = args["C"]
    gamma_dyn = args.get("gamma_dyn", args.get("q", 1.0))
    m = args.get("m", 1.0)  # AF exponent
    sigma_y0 = args["sigma_y0"]
    delta_sigma_y = args.get("delta_sigma_y", args.get("k3", 0.0))
    mu_p = args.get("mu_p", 1e-6)  # Plastic viscosity (regularization)

    # Applied shear rate
    gamma_dot = args.get("gamma_dot", 0.0)

    # Current yield stress
    sigma_y = sigma_y0 + delta_sigma_y * lam

    # Relative stress (shifted by backstress)
    xi = sigma - alpha
    xi_abs = jnp.abs(xi)
    sign_xi = jnp.sign(xi + 1e-20)  # Regularized sign

    # Yield function
    f_yield = xi_abs - sigma_y

    # Plastic strain rate (Perzyna regularization)
    # γ̇ᵖ = <f>/μ_p · sign(ξ)
    gamma_dot_p = macaulay(f_yield) / jnp.maximum(mu_p, 1e-12) * sign_xi
    gamma_dot_p_abs = jnp.abs(gamma_dot_p)

    # Elastic strain rate
    gamma_dot_e = gamma_dot - gamma_dot_p

    # Stress evolution: Maxwell + plasticity
    # dσ/dt = G·γ̇ᵉ - (G/η)·σ = G(γ̇ - γ̇ᵖ) - (G/η)σ
    d_sigma = G * gamma_dot_e - (G / eta) * sigma

    # Backstress evolution: Armstrong-Frederick
    # dα/dt = C·γ̇ᵖ - γ_dyn·|α|^(m-1)·α·|γ̇ᵖ|
    alpha_abs = jnp.abs(alpha)
    recovery_term = (
        gamma_dyn * jnp.power(alpha_abs + 1e-6, m - 1) * alpha * gamma_dot_p_abs
    )
    d_alpha = C * gamma_dot_p - recovery_term

    # Structure evolution
    d_lambda = evolution_lambda(lam, gamma_dot_p_abs, args)

    return jnp.array([d_sigma, d_alpha, d_lambda])


@jax.jit
def creep_maxwell_branch_stress(sigma_applied, alpha, sigma_y, eta, eta_inf, mu_p):
    """Stress carried by the Maxwell/plastic branch during creep.

    The solvent dashpot ``eta_inf`` is in PARALLEL with the Maxwell/plastic
    branch (``sigma_total = sigma + eta_inf * gamma_dot``, same topology as
    flow curve / startup / SAOS), so under constant applied stress::

        sigma_applied = sigma_M + eta_inf * gamma_dot
        gamma_dot     = gamma_dot_p(sigma_M) + sigma_M / eta

    This is linear in ``sigma_M`` on each side of the Perzyna yield
    threshold, so it is solved in closed form (no stiff ODE state). For
    ``eta_inf = 0`` it reduces to ``sigma_M = sigma_applied``.
    """
    mu = jnp.maximum(mu_p, 1e-12)
    k = eta_inf / jnp.maximum(eta, 1e-12)
    x_el = sigma_applied / (1.0 + k)
    sgn = jnp.sign(x_el - alpha + 1e-20)
    x_pl = (sigma_applied + eta_inf * (alpha + sgn * sigma_y) / mu) / (
        1.0 + eta_inf / mu + k
    )
    return jnp.where(jnp.abs(x_el - alpha) > sigma_y, x_pl, x_el)


def ikh_creep_branch_stress(alpha, lam, args):
    """Maxwell/plastic branch stress of MIKH creep at state (alpha, lambda).

    Shared by the creep RHS and the strain reconstruction
    gamma = gamma_inelastic + sigma_M / G, so both use the same branch stress.
    """
    sigma_y = args["sigma_y0"] + args.get("delta_sigma_y", args.get("k3", 0.0)) * lam
    return creep_maxwell_branch_stress(
        args["sigma_applied"],
        alpha,
        sigma_y,
        args.get("eta", 1e12),
        args.get("eta_inf", 0.0),
        args.get("mu_p", 1e-6),
    )


@jax.jit
def ikh_creep_ode_rhs(t, y, args):
    """ODE RHS for stress-controlled creep.

    State: y = [γ_in, α, λ]
    - γ_in: Inelastic strain (Maxwell dashpot + plastic)
    - α: Backstress
    - λ: Structural parameter

    For creep, stress is constant (σ = σ_applied), so we track strain.

    Equations (branch balance solved quasi-statically):
        σ_applied = σ_M + η_inf·γ̇        (η_inf parallel, as in flow curve)
        dγ_in/dt = σ_M/η + γ̇ᵖ(σ_M - α)
        γ = γ_in + σ_M/G                  (reconstructed by the caller)

    ``σ_M`` is obtained in closed form by ``ikh_creep_branch_stress``.

    Args:
        t: Time
        y: State vector [γ, α, λ]
        args: Parameter dictionary

    Returns:
        dy/dt: Time derivative of state vector
    """
    # y[0] is the inelastic strain - not needed for derivative computation
    alpha, lam = y[1], y[2]

    # Extract parameters
    eta = args.get("eta", 1e12)
    C = args["C"]
    gamma_dyn = args.get("gamma_dyn", args.get("q", 1.0))
    m = args.get("m", 1.0)
    sigma_y0 = args["sigma_y0"]
    delta_sigma_y = args.get("delta_sigma_y", args.get("k3", 0.0))
    mu_p = args.get("mu_p", 1e-6)

    # Current yield stress
    sigma_y = sigma_y0 + delta_sigma_y * lam

    # Stress in the Maxwell/plastic branch (eta_inf is parallel; see helper)
    sigma_M = ikh_creep_branch_stress(alpha, lam, args)

    # Relative stress for yield check
    xi = sigma_M - alpha
    xi_abs = jnp.abs(xi)
    sign_xi = jnp.sign(xi + 1e-20)

    # Yield function
    f_yield = xi_abs - sigma_y

    # Plastic strain rate
    gamma_dot_p = macaulay(f_yield) / jnp.maximum(mu_p, 1e-12) * sign_xi
    gamma_dot_p_abs = jnp.abs(gamma_dot_p)

    # Inelastic strain rate: plastic + Maxwell dashpot. The elastic strain
    # sigma_M/G is added at the saved times by the caller.
    d_gamma = gamma_dot_p + sigma_M / jnp.maximum(eta, 1e-12)

    # Backstress evolution
    alpha_abs = jnp.abs(alpha)
    recovery_term = (
        gamma_dyn * jnp.power(alpha_abs + 1e-6, m - 1) * alpha * gamma_dot_p_abs
    )
    d_alpha = C * gamma_dot_p - recovery_term

    # Structure evolution
    d_lambda = evolution_lambda(lam, gamma_dot_p_abs, args)

    return jnp.array([d_gamma, d_alpha, d_lambda])


# -----------------------------------------------------------------------------
# Multi-Mode ODE Kernels (ML-IKH)
# -----------------------------------------------------------------------------


def make_ml_ikh_maxwell_ode_rhs_per_mode(n_modes):
    """Factory that returns an ODE RHS with n_modes captured statically.

    This avoids JAX tracing issues with dynamic slicing (y[:n_modes])
    by closing over n_modes as a Python int.
    """

    def _ode_rhs(t, y, args):
        # Extract state components using static n_modes
        sigmas = y[:n_modes]
        alphas = y[n_modes : 2 * n_modes]
        lambdas = y[2 * n_modes : 3 * n_modes]

        # Applied shear rate
        gamma_dot = args.get("gamma_dot", 0.0)

        # Per-mode parameter arrays
        G_arr = args["G"]  # Shape (n_modes,)
        C_arr = args["C"]  # Shape (n_modes,)
        gamma_dyn_arr = args["gamma_dyn"]
        sigma_y0_arr = args["sigma_y0"]
        delta_sigma_y_arr = args["delta_sigma_y"]
        tau_thix_arr = args["tau_thix"]
        Gamma_arr = args["Gamma"]
        eta_arr = args.get("eta", jnp.full(n_modes, 1e12))
        mu_p_arr = args.get("mu_p", jnp.full(n_modes, 1e-3))
        m_arr = args.get("m", jnp.ones(n_modes))

        def mode_evolution(
            sigma_i,
            alpha_i,
            lam_i,
            G_i,
            C_i,
            gamma_dyn_i,
            sigma_y0_i,
            delta_sigma_y_i,
            tau_thix_i,
            Gamma_i,
            eta_i,
            mu_p_i,
            m_i,
        ):
            """Compute derivatives for a single mode."""
            # Current yield stress for this mode
            sigma_y_i = sigma_y0_i + delta_sigma_y_i * lam_i

            # Relative stress
            xi_i = sigma_i - alpha_i
            xi_abs = jnp.abs(xi_i)
            sign_xi = jnp.sign(xi_i + 1e-20)

            # Yield function
            f_yield = xi_abs - sigma_y_i

            # Plastic strain rate (Perzyna regularization)
            gamma_dot_p = macaulay(f_yield) / jnp.maximum(mu_p_i, 1e-12) * sign_xi
            gamma_dot_p_abs = jnp.abs(gamma_dot_p)

            # Elastic strain rate for this mode
            gamma_dot_e = gamma_dot - gamma_dot_p

            # Stress evolution: Maxwell + plasticity (guard G_i for nan safety)
            G_safe = jnp.maximum(G_i, 1e-30)
            d_sigma = G_safe * gamma_dot_e - (G_safe / eta_i) * sigma_i

            # Backstress evolution: Armstrong-Frederick
            alpha_abs = jnp.abs(alpha_i)
            recovery = (
                gamma_dyn_i
                * jnp.power(alpha_abs + 1e-6, m_i - 1)
                * alpha_i
                * gamma_dot_p_abs
            )
            d_alpha = C_i * gamma_dot_p - recovery

            # Structure evolution
            k1_i = 1.0 / jnp.maximum(tau_thix_i, 1e-12)
            k2_i = Gamma_i
            d_lambda = k1_i * (1.0 - lam_i) - k2_i * lam_i * gamma_dot_p_abs

            return d_sigma, d_alpha, d_lambda

        # Vectorize over modes
        d_sigmas, d_alphas, d_lambdas = jax.vmap(mode_evolution)(
            sigmas,
            alphas,
            lambdas,
            G_arr,
            C_arr,
            gamma_dyn_arr,
            sigma_y0_arr,
            delta_sigma_y_arr,
            tau_thix_arr,
            Gamma_arr,
            eta_arr,
            mu_p_arr,
            m_arr,
        )

        return jnp.concatenate([d_sigmas, d_alphas, d_lambdas])

    return _ode_rhs


def ml_ikh_maxwell_ode_rhs_per_mode(t, y, args):
    """ODE RHS for multi-mode Maxwell formulation (per-mode yield surfaces).

    State: y = [σ_1, ..., σ_N, α_1, ..., α_N, λ_1, ..., λ_N]  (3N states)
    - σ_i: Deviatoric stress for mode i
    - α_i: Backstress for mode i
    - λ_i: Structural parameter for mode i

    Each mode evolves independently. Total stress is sum of mode stresses.

    NOTE: This legacy wrapper reads n_modes from args at runtime.
    For JIT-traced contexts (e.g. diffrax), use make_ml_ikh_maxwell_ode_rhs_per_mode(n_modes)
    to capture n_modes statically in a closure.

    Args:
        t: Time
        y: State vector of length 3*n_modes
        args: Parameter dictionary including 'n_modes' and per-mode parameters

    Returns:
        dy/dt: Time derivative of state vector
    """
    n_modes = args["n_modes"]
    return make_ml_ikh_maxwell_ode_rhs_per_mode(n_modes)(t, y, args)


def make_ml_ikh_maxwell_ode_rhs_weighted_sum(n_modes):
    """Factory that returns an ODE RHS with n_modes captured statically.

    This avoids JAX tracing issues with dynamic slicing (y[2:2+n_modes])
    by closing over n_modes as a Python int.
    """

    def _ode_rhs(t, y, args):
        # Extract state using static n_modes
        sigma = y[0]
        alpha = y[1]
        lambdas = y[2 : 2 + n_modes]

        # Global parameters (guard G for nan safety)
        G = jnp.maximum(args["G"], 1e-30)
        C = args["C"]
        gamma_dyn = args.get("gamma_dyn", 1.0)
        m = args.get("m", 1.0)
        sigma_y0 = args["sigma_y0"]
        k3 = args.get("k3", 0.0)
        eta = args.get("eta", 1e12)
        mu_p = args.get("mu_p", 1e-6)
        gamma_dot = args.get("gamma_dot", 0.0)

        # Per-mode parameters
        tau_thix_arr = args["tau_thix"]
        Gamma_arr = args["Gamma"]
        w_arr = args.get("w", jnp.ones(n_modes) / n_modes)

        # Global yield stress from weighted sum of lambdas
        sigma_y = sigma_y0 + k3 * jnp.sum(w_arr * lambdas)

        # Relative stress
        xi = sigma - alpha
        xi_abs = jnp.abs(xi)
        sign_xi = jnp.sign(xi + 1e-20)

        # Yield function and plastic flow
        f_yield = xi_abs - sigma_y
        gamma_dot_p = macaulay(f_yield) / jnp.maximum(mu_p, 1e-12) * sign_xi
        gamma_dot_p_abs = jnp.abs(gamma_dot_p)

        # Elastic strain rate
        gamma_dot_e = gamma_dot - gamma_dot_p

        # Stress evolution
        d_sigma = G * gamma_dot_e - (G / eta) * sigma

        # Backstress evolution
        alpha_abs = jnp.abs(alpha)
        recovery = (
            gamma_dyn * jnp.power(alpha_abs + 1e-6, m - 1) * alpha * gamma_dot_p_abs
        )
        d_alpha = C * gamma_dot_p - recovery

        # Lambda evolution for each mode (share same plastic rate)
        def evolve_lambda(lam_i, tau_i, Gamma_i):
            k1_i = 1.0 / jnp.maximum(tau_i, 1e-12)
            k2_i = Gamma_i
            return k1_i * (1.0 - lam_i) - k2_i * lam_i * gamma_dot_p_abs

        d_lambdas = jax.vmap(evolve_lambda)(lambdas, tau_thix_arr, Gamma_arr)

        return jnp.concatenate([jnp.array([d_sigma, d_alpha]), d_lambdas])

    return _ode_rhs


def ml_ikh_maxwell_ode_rhs_weighted_sum(t, y, args):
    """ODE RHS for multi-mode Maxwell formulation (weighted-sum yield surface).

    State: y = [σ, α, λ_1, ..., λ_N]  (2+N states)
    - σ: Global deviatoric stress
    - α: Global backstress
    - λ_i: Structural parameter for mode i

    Single yield surface with weighted structure contribution.

    NOTE: This legacy wrapper reads n_modes from args at runtime.
    For JIT-traced contexts (e.g. diffrax), use make_ml_ikh_maxwell_ode_rhs_weighted_sum(n_modes)
    to capture n_modes statically in a closure.

    Args:
        t: Time
        y: State vector of length 2+n_modes
        args: Parameter dictionary

    Returns:
        dy/dt: Time derivative of state vector
    """
    n_modes = args["n_modes"]
    return make_ml_ikh_maxwell_ode_rhs_weighted_sum(n_modes)(t, y, args)


def make_ml_ikh_creep_ode_rhs_per_mode(n_modes):
    """Factory that returns an ODE RHS with n_modes captured statically.

    This avoids JAX tracing issues with dynamic slicing (y[1:1+n_modes])
    by closing over n_modes as a Python int.

    Modes are connected in PARALLEL (per the class docstring: "Total stress
    = Sum(sigma_i)"), so under stress-controlled creep they must share a
    common strain rate; the externally applied stress is distributed across
    modes according to each mode's own stress state, not re-applied in full
    to every mode. State now tracks per-mode stress sigma_i explicitly so the
    shared strain rate can be solved for algebraically at each step:
    sigma_applied = sum_i(sigma_i) + eta_inf*gamma_dot.
    """

    def _ode_rhs(t, y, args):
        # Extract state using static n_modes
        # y[0] is gamma (total strain) - not needed for derivative computation
        sigmas = y[1 : 1 + n_modes]
        alphas = y[1 + n_modes : 1 + 2 * n_modes]
        lambdas = y[1 + 2 * n_modes : 1 + 3 * n_modes]

        # Applied stress (constant in creep)
        sigma_applied = args["sigma_applied"]
        eta_inf = args.get("eta_inf", 0.0)

        # Per-mode parameters
        G_arr = args["G"]
        C_arr = args["C"]
        gamma_dyn_arr = args["gamma_dyn"]
        sigma_y0_arr = args["sigma_y0"]
        delta_sigma_y_arr = args["delta_sigma_y"]
        tau_thix_arr = args["tau_thix"]
        Gamma_arr = args["Gamma"]
        eta_arr = args.get("eta", jnp.full(n_modes, 1e12))
        mu_p_arr = args.get("mu_p", jnp.full(n_modes, 1e-3))
        m_arr = args.get("m", jnp.ones(n_modes))

        def mode_terms(
            sigma_i,
            alpha_i,
            lam_i,
            G_i,
            C_i,
            gamma_dyn_i,
            sigma_y0_i,
            delta_sigma_y_i,
            tau_thix_i,
            Gamma_i,
            eta_i,
            mu_p_i,
            m_i,
        ):
            """Compute per-mode plastic rate, viscous term, and internal-state
            derivatives, given the mode's OWN stress sigma_i (not the full
            external stress)."""
            # Mode yield stress
            sigma_y_i = sigma_y0_i + delta_sigma_y_i * lam_i

            # Relative stress uses this mode's own stress state
            xi_i = sigma_i - alpha_i
            xi_abs = jnp.abs(xi_i)
            sign_xi = jnp.sign(xi_i + 1e-20)

            # Yield function
            f_yield = xi_abs - sigma_y_i

            # Plastic strain rate
            gamma_dot_p_i = macaulay(f_yield) / jnp.maximum(mu_p_i, 1e-12) * sign_xi
            gamma_dot_p_abs = jnp.abs(gamma_dot_p_i)

            # Backstress evolution
            alpha_abs = jnp.abs(alpha_i)
            recovery = (
                gamma_dyn_i
                * jnp.power(alpha_abs + 1e-6, m_i - 1)
                * alpha_i
                * gamma_dot_p_abs
            )
            d_alpha = C_i * gamma_dot_p_i - recovery

            # Lambda evolution
            k1_i = 1.0 / jnp.maximum(tau_thix_i, 1e-12)
            k2_i = Gamma_i
            d_lambda = k1_i * (1.0 - lam_i) - k2_i * lam_i * gamma_dot_p_abs

            # Mode's own Maxwell dashpot term: (G_i/eta_i)*sigma_i
            G_safe = jnp.maximum(G_i, 1e-30)
            visc_i = G_safe / jnp.maximum(eta_i, 1e-12) * sigma_i

            return G_safe, gamma_dot_p_i, visc_i, d_alpha, d_lambda

        # Vectorize over modes
        G_safe_arr, gamma_dot_p_arr, visc_arr, d_alphas, d_lambdas = jax.vmap(
            mode_terms
        )(
            sigmas,
            alphas,
            lambdas,
            G_arr,
            C_arr,
            gamma_dyn_arr,
            sigma_y0_arr,
            delta_sigma_y_arr,
            tau_thix_arr,
            Gamma_arr,
            eta_arr,
            mu_p_arr,
            m_arr,
        )

        # Shared strain rate (parallel topology: all modes see the same
        # gamma_dot). Solve the stress-balance constraint
        # sigma_applied = sum(sigma_i) + eta_inf*gamma_dot for gamma_dot:
        #   eta_inf > 0: gamma_dot = (sigma_applied - sum(sigma_i)) / eta_inf
        #   eta_inf == 0: sum(sigma_i) must stay constant, so
        #                 d/dt[sum(sigma_i)] = 0 gives
        #                 gamma_dot = sum(G_i*gdot_p_i + visc_i) / sum(G_i)
        sum_sigma = jnp.sum(sigmas)
        sum_G = jnp.sum(G_safe_arr)
        gamma_dot_no_solvent = jnp.sum(
            G_safe_arr * gamma_dot_p_arr + visc_arr
        ) / jnp.maximum(sum_G, 1e-30)
        gamma_dot_with_solvent = (sigma_applied - sum_sigma) / jnp.maximum(
            eta_inf, 1e-30
        )
        d_gamma = jnp.where(eta_inf > 0, gamma_dot_with_solvent, gamma_dot_no_solvent)

        # Per-mode stress evolution under the shared strain rate
        d_sigmas = G_safe_arr * (d_gamma - gamma_dot_p_arr) - visc_arr

        return jnp.concatenate([jnp.array([d_gamma]), d_sigmas, d_alphas, d_lambdas])

    return _ode_rhs


def ml_ikh_creep_ode_rhs_per_mode(t, y, args):
    """ODE RHS for multi-mode creep (per-mode yield surfaces).

    State: y = [γ, σ_1, ..., σ_N, α_1, ..., α_N, λ_1, ..., λ_N]  (1+3N states)
    - γ: Total strain (shared across modes: PARALLEL connection)
    - σ_i: Stress carried by mode i (Σσ_i + η_inf·γ̇ = σ_applied)
    - α_i: Backstress for mode i
    - λ_i: Structural parameter for mode i

    For creep, total stress is constant but is distributed across modes;
    modes share a common strain rate solved from the stress-balance
    constraint (see make_ml_ikh_creep_ode_rhs_per_mode).

    NOTE: This legacy wrapper reads n_modes from args at runtime.
    For JIT-traced contexts (e.g. diffrax), use make_ml_ikh_creep_ode_rhs_per_mode(n_modes)
    to capture n_modes statically in a closure.

    Args:
        t: Time
        y: State vector
        args: Parameter dictionary

    Returns:
        dy/dt: Time derivative of state vector
    """
    n_modes = args["n_modes"]
    return make_ml_ikh_creep_ode_rhs_per_mode(n_modes)(t, y, args)


def ml_ikh_ws_creep_branch_stress(alpha, lambdas, args):
    """Branch stress of weighted-sum ML-IKH creep at state (alpha, lambdas).

    Shared by the creep RHS and the strain reconstruction
    gamma = gamma_inelastic + sigma_M / G.
    """
    n_modes = lambdas.shape[0]
    w_arr = args.get("w", jnp.ones(n_modes) / n_modes)
    sigma_y = args["sigma_y0"] + args.get("k3", 0.0) * jnp.sum(w_arr * lambdas)
    return creep_maxwell_branch_stress(
        args["sigma_applied"],
        alpha,
        sigma_y,
        args.get("eta", 1e12),
        args.get("eta_inf", 0.0),
        args.get("mu_p", 1e-6),
    )


def make_ml_ikh_creep_ode_rhs_weighted_sum(n_modes):
    """Factory that returns an ODE RHS with n_modes captured statically.

    This avoids JAX tracing issues with dynamic slicing (y[2:2+n_modes])
    by closing over n_modes as a Python int.
    """

    def _ode_rhs(t, y, args):
        # Extract state using static n_modes
        # y[0] is the inelastic strain - not needed for derivative computation
        alpha = y[1]
        lambdas = y[2 : 2 + n_modes]

        # Global parameters
        C = args["C"]
        gamma_dyn = args.get("gamma_dyn", 1.0)
        m = args.get("m", 1.0)
        sigma_y0 = args["sigma_y0"]
        k3 = args.get("k3", 0.0)
        eta = args.get("eta", 1e12)
        mu_p = args.get("mu_p", 1e-6)

        # Per-mode parameters
        tau_thix_arr = args["tau_thix"]
        Gamma_arr = args["Gamma"]
        w_arr = args.get("w", jnp.ones(n_modes) / n_modes)

        # Global yield stress
        sigma_y = sigma_y0 + k3 * jnp.sum(w_arr * lambdas)

        # Stress in the Maxwell/plastic branch (eta_inf is parallel)
        sigma_M = ml_ikh_ws_creep_branch_stress(alpha, lambdas, args)

        # Relative stress
        xi = sigma_M - alpha
        xi_abs = jnp.abs(xi)
        sign_xi = jnp.sign(xi + 1e-20)

        # Yield function and plastic flow
        f_yield = xi_abs - sigma_y
        gamma_dot_p = macaulay(f_yield) / jnp.maximum(mu_p, 1e-12) * sign_xi
        gamma_dot_p_abs = jnp.abs(gamma_dot_p)

        # Strain rate: plastic + Maxwell dashpot
        d_gamma = gamma_dot_p + sigma_M / jnp.maximum(eta, 1e-12)

        # Backstress evolution
        alpha_abs = jnp.abs(alpha)
        recovery = (
            gamma_dyn * jnp.power(alpha_abs + 1e-6, m - 1) * alpha * gamma_dot_p_abs
        )
        d_alpha = C * gamma_dot_p - recovery

        # Lambda evolution for each mode
        def evolve_lambda(lam_i, tau_i, Gamma_i):
            k1_i = 1.0 / jnp.maximum(tau_i, 1e-12)
            k2_i = Gamma_i
            return k1_i * (1.0 - lam_i) - k2_i * lam_i * gamma_dot_p_abs

        d_lambdas = jax.vmap(evolve_lambda)(lambdas, tau_thix_arr, Gamma_arr)

        return jnp.concatenate([jnp.array([d_gamma, d_alpha]), d_lambdas])

    return _ode_rhs


def ml_ikh_creep_ode_rhs_weighted_sum(t, y, args):
    """ODE RHS for multi-mode creep (weighted-sum yield surface).

    State: y = [γ, α, λ_1, ..., λ_N]  (2+N states)
    - γ: Total strain
    - α: Global backstress
    - λ_i: Structural parameter for mode i

    Single yield surface with weighted structure contribution.

    NOTE: This legacy wrapper reads n_modes from args at runtime.
    For JIT-traced contexts (e.g. diffrax), use make_ml_ikh_creep_ode_rhs_weighted_sum(n_modes)
    to capture n_modes statically in a closure.

    Args:
        t: Time
        y: State vector
        args: Parameter dictionary

    Returns:
        dy/dt: Time derivative of state vector
    """
    n_modes = args["n_modes"]
    return make_ml_ikh_creep_ode_rhs_weighted_sum(n_modes)(t, y, args)


# =============================================================================
# Radial Return Mapping (for startup/LAOS)
# =============================================================================


_AF_G_ITERS = 2  # converged: 2, 3 and 4 agree to <0.01% (LAOS, startup)


@jax.jit
def _af_return_map(sigma_trial, alpha_n, sigma_y, G, C, gamma_dyn, m):
    """Implicit Armstrong-Frederick radial return (unconditionally stable).

    With backstress ``alpha_{n+1} = (alpha_n + C s dp) / (1 + g dp)`` (backward
    Euler on the dynamic-recovery term, ``g = gamma_dyn |alpha|^(m-1)``
    iterated at the step-mean |alpha|, exact for m = 1) and ``sigma_{n+1} = sigma_trial - G s dp``, the consistency
    condition ``|sigma_{n+1} - alpha_{n+1}| = sigma_y`` becomes the quadratic

        G g dp^2 + (G + C - g a - g F) dp - F = 0,   a = s alpha_n,

    ``F = <|sigma_trial - alpha_n| - sigma_y>``, which has exactly one positive
    root. The explicit update it replaces diverged once ``g dp > 2``.

    Returns:
        (d_gamma_p, sigma_next, alpha_next, sign_xi)
    """
    xi_trial = sigma_trial - alpha_n
    sign_xi = jnp.sign(xi_trial + 1e-20)
    F = macaulay(jnp.abs(xi_trial) - sigma_y)

    def solve(g):
        Gg = G * g
        b = G + C - g * sign_xi * alpha_n - g * F
        # 1e-100 keeps sqrt differentiable at b = F = 0 (unselected where-branch)
        disc = jnp.sqrt(b * b + 4.0 * Gg * F + 1e-100)
        # Cancellation-free positive root for either sign of b
        d_p = jnp.where(
            b >= 0,
            2.0 * F / jnp.maximum(b + disc, 1e-30),
            (disc - b) / (2.0 * jnp.maximum(Gg, 1e-30)),
        )
        return d_p, (alpha_n + C * sign_xi * d_p) / (1.0 + g * d_p)

    abs_n = jnp.abs(alpha_n)
    d_p, alpha_next = solve(gamma_dyn * jnp.power(abs_n + 1e-6, m - 1))
    # For m < 1, g ~ |alpha|^(m-1) blows up at alpha ~ 0 (yield onset, LAOS
    # reversal): re-evaluate it at the mean |alpha| over the step (fixed point,
    # fixed count => jit/grad safe). For m = 1, g is constant: no-op.
    for _ in range(_AF_G_ITERS):
        a_mid = 0.5 * (abs_n + jnp.abs(alpha_next))
        d_p, alpha_next = solve(gamma_dyn * jnp.power(a_mid + 1e-6, m - 1))
    sigma_next = sigma_trial - G * d_p * sign_xi
    return d_p, sigma_next, alpha_next, sign_xi


@jax.jit
def radial_return_step_corrected(state, inputs, params):
    """Corrected radial return mapping step for MIKH model.

    FIXES over original implementation:
    1. Lambda updated AFTER stress (timing fix)
    2. AF dynamic recovery in plastic multiplier denominator
    3. Proper plastic strain rate computation

    .. note::
        This is a rate-independent elastoplastic formulation used for
        startup/LAOS (and flow_curve/oscillation time-domain routes through
        it). It does NOT read ``eta`` or ``mu_p`` — those only parameterize
        the separate rate-dependent Perzyna-viscoplastic Maxwell ODE used
        for creep/relaxation (see ``ikh_maxwell_ode_rhs`` /
        ``ikh_creep_ode_rhs``). The two solvers are intentionally different
        constitutive laws sharing a parameter namespace; ``eta``/``mu_p``
        have no effect on results from this function.

    Args:
        state: Tuple (sigma, alpha, lam)
        inputs: Tuple (dt, d_gamma)
        params: Dictionary of model parameters

    Returns:
        new_state: (sigma_next, alpha_next, lambda_next)
        output: (sigma_total, d_gamma_p) - total stress and plastic strain increment
    """
    sigma_n, alpha_n, lambda_n = state
    dt, d_gamma = inputs

    # Extract parameters (guard G for nan safety)
    G = jnp.maximum(params["G"], 1e-30)
    C = params["C"]
    gamma_dyn = params.get("gamma_dyn", params.get("q", 1.0))
    m = params.get("m", 1.0)
    sigma_y0 = params["sigma_y0"]
    delta_sigma_y = params.get("delta_sigma_y", params.get("k3", 0.0))
    eta_inf = params.get("eta_inf", 0.0)

    # Shear rate for lambda evolution
    gamma_dot = d_gamma / jnp.maximum(dt, 1e-12)

    # Current yield stress (using lambda_n, NOT updated value)
    sigma_y_current = sigma_y0 + delta_sigma_y * lambda_n

    # 1. Elastic Predictor
    sigma_trial = sigma_n + G * d_gamma
    xi_trial = sigma_trial - alpha_n
    xi_abs = jnp.abs(xi_trial)

    # 2. Yield Condition
    f_yield = xi_abs - sigma_y_current
    is_plastic = f_yield > 0

    # 3. Plastic corrector + AF backstress: implicit (stable on coarse steps)
    d_gamma_p, sigma_next, alpha_next, _ = _af_return_map(
        sigma_trial, alpha_n, sigma_y_current, G, C, gamma_dyn, m
    )

    # 4. Lambda update AFTER stress (timing fix). Applied below as backward
    # Euler (breakdown uses the plastic increment): stays in [0, 1] and does
    # not overshoot on coarse steps where k2*d_gamma_p > 1.
    tau_thix = params.get("tau_thix", 1.0 / params["k1"] if "k1" in params else 1.0)
    k1 = 1.0 / jnp.maximum(tau_thix, 1e-12)
    k2 = params.get("Gamma", params.get("k2", 0.0))

    # Select elastic or plastic values
    sigma_final = jnp.where(is_plastic, sigma_next, sigma_trial)
    alpha_final = jnp.where(is_plastic, alpha_next, alpha_n)
    d_gamma_p_final = jnp.where(is_plastic, d_gamma_p, 0.0)

    # Lambda always evolves; elastic steps have d_gamma_p_final = 0 (build-up only)
    lambda_final = (lambda_n + k1 * dt) / (1.0 + k1 * dt + k2 * d_gamma_p_final)

    # 5. Total stress (with viscous background)
    sigma_total = sigma_final + eta_inf * gamma_dot

    return (sigma_final, alpha_final, lambda_final), (sigma_total, d_gamma_p_final)


# Legacy wrapper for backward compatibility
@jax.jit
def radial_return_step(state, inputs, params):
    """Legacy wrapper - calls corrected version and unpacks output."""
    new_state, (sigma_total, _) = radial_return_step_corrected(state, inputs, params)
    return new_state, sigma_total


# =============================================================================
# Scan Kernels
# =============================================================================


def _protocol_increments(times, strains):
    """Per-step (dt, d_gamma) with the protocol starting at t = 0.

    For ``times[0] > 0`` the first step is the ramp 0 -> times[0] from
    ``strain = 0``; for ``times[0] <= 0`` the first increment is zero
    (legacy behaviour, bit-identical).
    """
    late = times[0] > 0
    t_prev = jnp.where(late, 0.0, times[0])
    g_prev = jnp.where(late, 0.0, strains[0])
    return jnp.diff(times, prepend=t_prev), jnp.diff(strains, prepend=g_prev)


@partial(jax.jit, static_argnums=(2,))
def ikh_scan_kernel(times, strains, use_viscosity=True, **params):
    """Scan kernel for IKH model processing a full time series.

    Args:
        times: Array of time points.
        strains: Array of strain points.
        use_viscosity: Whether to include eta_inf term (static arg).
        params: Model parameters.

    Returns:
        sigma_total_series: Array of stress values.
    """
    # Calculate increments
    dts, d_gammas = _protocol_increments(times, strains)

    # Initial state: (sigma=0, alpha=0, lambda=1)
    init_state = (0.0, 0.0, 1.0)

    # Temporarily modify params if viscosity disabled
    params_local = dict(params)
    if not use_viscosity:
        params_local["eta_inf"] = 0.0

    def scan_fn(state, inputs):
        dt, d_gamma = inputs
        new_state, (stress, _) = radial_return_step_corrected(
            state, (dt, d_gamma), params_local
        )
        return new_state, stress

    scan_fn = jax.checkpoint(scan_fn)

    # Run scan
    inputs = (dts, d_gammas)
    _, stress_series = jax.lax.scan(scan_fn, init_state, inputs)

    return stress_series


# =============================================================================
# ML-IKH Multi-Mode Kernels
# =============================================================================


@partial(jax.jit, static_argnums=(2, 3))
def ml_ikh_scan_kernel(
    times, strains, num_modes, use_viscosity=True, eta_inf=0.0, **params
):
    """Multi-Lambda IKH scan kernel (per-mode yield surfaces).

    Each mode has independent yield surface. Total stress is sum of mode stresses.

    Args:
        times: Array of time points.
        strains: Array of strains.
        num_modes: Number of modes.
        use_viscosity: Static boolean.
        eta_inf: Global high-shear viscosity (scalar).
        params: Dictionary where keys like 'G', 'C' map to arrays of shape (num_modes,).

    Returns:
        sigma_total_series: Sum of stresses from all modes.
    """
    dts, d_gammas = _protocol_increments(times, strains)

    # Vectorize step over modes
    # State shape: (num_modes,) for each variable
    init_state = (jnp.zeros(num_modes), jnp.zeros(num_modes), jnp.ones(num_modes))

    # Per-mode params (no global viscosity at mode level)
    mode_params = dict(params)
    mode_params["eta_inf"] = jnp.zeros(num_modes)

    def vmap_return_step(states, dt_dgamma, mode_params):
        """Apply return step to each mode."""
        sigma_vec, alpha_vec, lambda_vec = states
        dt, d_gamma = dt_dgamma

        def single_mode_step(
            sigma, alpha, lam, G, C, gamma_dyn, sigma_y0, delta_sigma_y, tau_thix, Gamma
        ):
            p = {
                "G": G,
                "C": C,
                "gamma_dyn": gamma_dyn,
                "sigma_y0": sigma_y0,
                "delta_sigma_y": delta_sigma_y,
                "tau_thix": tau_thix,
                "Gamma": Gamma,
                "eta_inf": 0.0,
            }
            new_state, (stress, _) = radial_return_step_corrected(
                (sigma, alpha, lam), (dt, d_gamma), p
            )
            return new_state, stress

        new_states, stresses = jax.vmap(single_mode_step)(
            sigma_vec,
            alpha_vec,
            lambda_vec,
            mode_params["G"],
            mode_params["C"],
            mode_params["gamma_dyn"],
            mode_params["sigma_y0"],
            mode_params["delta_sigma_y"],
            mode_params["tau_thix"],
            mode_params["Gamma"],
        )
        return new_states, stresses

    def step_fn(state, inputs):
        dt, d_gamma = inputs
        new_state_tuple, stresses = vmap_return_step(state, (dt, d_gamma), mode_params)

        # Sum stresses from all modes
        total_stress = jnp.sum(stresses)

        # Add global viscosity
        if use_viscosity:
            gamma_dot = d_gamma / jnp.maximum(dt, 1e-12)
            total_stress = total_stress + eta_inf * gamma_dot

        return new_state_tuple, total_stress

    step_fn = jax.checkpoint(step_fn)

    _, stress_series = jax.lax.scan(step_fn, init_state, (dts, d_gammas))

    return stress_series


@partial(jax.jit, static_argnums=(2, 3))
def ml_ikh_weighted_sum_kernel(times, strains, num_modes, use_viscosity=True, **params):
    """ML-IKH with weighted-sum yield surface.

    Single global yield surface: σ_y = σ_y0 + k3·Σ(w_i·λ_i)
    All modes share the elastic/plastic response.

    Args:
        times: Array of time points.
        strains: Array of strains.
        num_modes: Number of structural modes.
        use_viscosity: Static boolean.
        params: Dictionary containing:
            - G: Global shear modulus
            - C: Global hardening modulus
            - gamma_dyn: Global dynamic recovery
            - sigma_y0: Base yield stress
            - k3: Structure-yield coupling
            - eta_inf: High-shear viscosity
            - tau_thix_i, Gamma_i, w_i: Per-mode structure parameters

    Returns:
        sigma_total_series: Stress time series.
    """
    dts, d_gammas = _protocol_increments(times, strains)

    # Extract global parameters
    G = jnp.maximum(params["G"], 1e-30)
    C = params["C"]
    gamma_dyn = params.get("gamma_dyn", 1.0)
    m = params.get("m", 1.0)
    sigma_y0 = params["sigma_y0"]
    k3 = params.get("k3", 0.0)
    eta_inf = params.get("eta_inf", 0.0) if use_viscosity else 0.0

    # Extract per-mode parameters (arrays of length num_modes)
    tau_thix_arr = params["tau_thix"]  # Array
    Gamma_arr = params["Gamma"]  # Array
    w_arr = params.get("w", jnp.ones(num_modes) / num_modes)  # Weights, default uniform

    # Initial state: (sigma=0, alpha=0, lambda_1=1, ..., lambda_N=1)
    init_sigma = 0.0
    init_alpha = 0.0
    init_lambdas = jnp.ones(num_modes)

    def step_fn(state, inputs):
        sigma_n, alpha_n, lambdas_n = state
        dt, d_gamma = inputs

        gamma_dot = d_gamma / jnp.maximum(dt, 1e-12)

        # Weighted sum yield stress
        sigma_y = sigma_y0 + k3 * jnp.sum(w_arr * lambdas_n)

        # Elastic predictor
        sigma_trial = sigma_n + G * d_gamma
        xi_trial = sigma_trial - alpha_n
        xi_abs = jnp.abs(xi_trial)

        # Yield condition
        f_yield = xi_abs - sigma_y
        is_plastic = f_yield > 0

        # Plastic corrector with implicit AF update
        d_gamma_p, sigma_next, alpha_next, _ = _af_return_map(
            sigma_trial, alpha_n, sigma_y, G, C, gamma_dyn, m
        )

        # Lambda evolution per mode: backward Euler (stable on coarse steps);
        # elastic steps have zero plastic increment (build-up only).
        d_gamma_p_eff = jnp.where(is_plastic, d_gamma_p, 0.0)
        k1_arr = 1.0 / jnp.maximum(tau_thix_arr, 1e-12)
        lambdas_final = (lambdas_n + k1_arr * dt) / (
            1.0 + k1_arr * dt + Gamma_arr * d_gamma_p_eff
        )

        # Select
        sigma_final = jnp.where(is_plastic, sigma_next, sigma_trial)
        alpha_final = jnp.where(is_plastic, alpha_next, alpha_n)

        # Total stress
        sigma_total = sigma_final + eta_inf * gamma_dot

        new_state = (sigma_final, alpha_final, lambdas_final)
        return new_state, sigma_total

    step_fn = jax.checkpoint(step_fn)

    init_state = (init_sigma, init_alpha, init_lambdas)
    _, stress_series = jax.lax.scan(step_fn, init_state, (dts, d_gammas))

    return stress_series


# =============================================================================
# Flow Curve (Steady State)
# =============================================================================


@jax.jit
def ikh_flow_curve_steady_state(gamma_dot, **params):
    """Compute steady-state flow curve for IKH model.

    At steady state (Dimitriou & McKinley 2014, Eq. 28):
    - λ_ss = k1/(k1 + k2·|γ̇|)      [structure balance]
    - α_sat = (C/γ_dyn)^(1/m)       [backstress saturation]
    - σ_y = σ_y0 + Δσ_y·λ_ss        [yield stress]
    - σ = α_sat + σ_y + η_inf·|γ̇|  [total stress above yield]

    .. note::
        This closed form is the steady state of the rate-independent
        return-mapping formulation (``radial_return_step_corrected``, used
        for startup/LAOS), which does not depend on ``eta``/``mu_p``. It is
        NOT the steady state of the separate rate-dependent Perzyna
        Maxwell ODE (``ikh_maxwell_ode_rhs``, used for creep/relaxation),
        whose long-time limit depends on ``eta`` and ``mu_p`` as well.
        ``eta``/``mu_p`` are intentionally absent here for the same reason
        they are absent from the return-mapping step.

    Args:
        gamma_dot: Array of shear rates
        **params: Model parameters

    Returns:
        sigma: Array of steady-state stresses
    """
    # Extract parameters
    sigma_y0 = params["sigma_y0"]
    delta_sigma_y = params.get("delta_sigma_y", params.get("k3", 0.0))
    eta_inf = params.get("eta_inf", 0.0)
    C = params.get("C", 0.0)
    gamma_dyn = params.get("gamma_dyn", params.get("q", 1.0))
    m = params.get("m", 1.0)

    # Structure kinetics — canonicalize to k1/k2
    tau_thix = params.get("tau_thix", 1.0 / params["k1"] if "k1" in params else 1.0)
    Gamma = params.get("Gamma", params.get("k2", 0.0))
    k1 = 1.0 / jnp.maximum(tau_thix, 1e-12)
    k2 = Gamma

    gamma_dot_abs = jnp.abs(gamma_dot)

    # Steady-state lambda
    lambda_ss = k1 / (k1 + k2 * gamma_dot_abs + 1e-20)

    # Steady-state yield stress
    sigma_y_ss = sigma_y0 + delta_sigma_y * lambda_ss

    # Backstress saturation: solve C - γ_dyn·α^m = 0 => α_sat = (C/γ_dyn)^(1/m)
    # (reduces to C/γ_dyn for m=1, Armstrong-Frederick)
    alpha_sat = jnp.power(
        C / jnp.maximum(gamma_dyn, 1e-12), 1.0 / jnp.maximum(m, 1e-12)
    )

    # Total stress (backstress + yield + viscous)
    sigma = alpha_sat + sigma_y_ss + eta_inf * gamma_dot_abs

    return sigma


@partial(jax.jit, static_argnums=(1,))
def ml_ikh_flow_curve_steady_state_per_mode(gamma_dot, n_modes, **params):
    """Multi-mode steady-state flow curve (per-mode yield surfaces).

    At steady state for each mode i (Dimitriou & McKinley 2014, Eq. 28):
    - λ_ss_i = k1_i/(k1_i + k2_i·|γ̇|)  [structure balance]
    - α_sat_i = C_i/γ_dyn_i              [backstress saturation]
    - σ_y_i = σ_y0_i + Δσ_y_i·λ_ss_i    [mode yield stress]

    Total: σ = Σᵢ (α_sat_i + σ_y_i) + η_inf·|γ̇|

    .. note::
        Steady state of the rate-independent return-mapping formulation
        (see ``ikh_flow_curve_steady_state``'s note); does not depend on
        ``eta``/``mu_p``, which only parameterize the separate ODE
        (creep/relaxation) path.

    Args:
        gamma_dot: Array of shear rates
        n_modes: Number of modes (static for JIT)
        **params: Mode parameters with keys G_i, C_i, gamma_dyn_i, sigma_y0_i,
                  delta_sigma_y_i, tau_thix_i, Gamma_i for i=1..n_modes, plus eta_inf

    Returns:
        sigma: Array of steady-state stresses
    """
    gamma_dot_abs = jnp.abs(gamma_dot)
    eta_inf = params.get("eta_inf", 0.0)

    # Build mode parameter arrays at trace time (Python loop runs once during JIT
    # compilation, not per call). Stacking into arrays lets XLA emit a single
    # fused broadcast+matmul kernel instead of n_modes separate scalar ops.
    sigma_y0_arr = jnp.stack([params[f"sigma_y0_{i}"] for i in range(1, n_modes + 1)])
    delta_sigma_y_arr = jnp.stack(
        [params.get(f"delta_sigma_y_{i}", 0.0) for i in range(1, n_modes + 1)]
    )
    C_arr = jnp.stack([params.get(f"C_{i}", 0.0) for i in range(1, n_modes + 1)])
    gamma_dyn_arr = jnp.stack(
        [params.get(f"gamma_dyn_{i}", 1.0) for i in range(1, n_modes + 1)]
    )
    # Canonicalize to k1/k2 from tau_thix/Gamma (avoids JIT retrace)
    tau_thix_arr = jnp.stack(
        [
            params.get(f"tau_thix_{i}", 1.0 / params.get(f"k1_{i}", 1.0))
            for i in range(1, n_modes + 1)
        ]
    )
    k1_arr = 1.0 / jnp.maximum(tau_thix_arr, 1e-12)
    k2_arr = jnp.stack(
        [
            params.get(f"Gamma_{i}", params.get(f"k2_{i}", 0.0))
            for i in range(1, n_modes + 1)
        ]
    )

    # Per-mode backstress saturation: α_sat_i = C_i/γ_dyn_i
    alpha_sat_arr = C_arr / jnp.maximum(gamma_dyn_arr, 1e-12)  # (n_modes,)

    # Vectorized over modes: (n_modes, 1) broadcasts against (N,)
    lambda_ss = k1_arr[:, None] / (
        k1_arr[:, None] + k2_arr[:, None] * gamma_dot_abs[None, :] + 1e-20
    )  # (n_modes, N)
    sigma_y = (
        sigma_y0_arr[:, None] + delta_sigma_y_arr[:, None] * lambda_ss
    )  # (n_modes, N)
    sigma_total = (
        jnp.sum(alpha_sat_arr[:, None] + sigma_y, axis=0) + eta_inf * gamma_dot_abs
    )  # (N,)

    return sigma_total


@partial(jax.jit, static_argnums=(1,))
def ml_ikh_flow_curve_steady_state_weighted_sum(gamma_dot, n_modes, **params):
    """Multi-mode steady-state flow curve (weighted-sum yield surface).

    At steady state (Dimitriou & McKinley 2014, Eq. 28):
    - λ_ss_i = k1_i/(k1_i + k2_i·|γ̇|)   [structure balance per mode]
    - α_sat = (C/γ_dyn)^(1/m)             [backstress saturation]
    - σ_y = σ_y0 + k3·Σᵢ(w_i·λ_ss_i)     [global yield stress]

    Total: σ = α_sat + σ_y + η_inf·|γ̇|

    .. note::
        Steady state of the rate-independent return-mapping formulation
        (see ``ikh_flow_curve_steady_state``'s note); does not depend on
        ``eta``/``mu_p``, which only parameterize the separate ODE
        (creep/relaxation) path.

    Args:
        gamma_dot: Array of shear rates
        n_modes: Number of modes (static for JIT)
        **params: Contains sigma_y0, k3, C, gamma_dyn, w_i, tau_thix_i, Gamma_i, eta_inf

    Returns:
        sigma: Array of steady-state stresses
    """
    gamma_dot_abs = jnp.abs(gamma_dot)

    sigma_y0 = params["sigma_y0"]
    k3 = params.get("k3", 0.0)
    eta_inf = params.get("eta_inf", 0.0)
    C = params.get("C", 0.0)
    gamma_dyn = params.get("gamma_dyn", 1.0)
    m = params.get("m", 1.0)

    # Build mode parameter arrays at trace time, then vectorize over modes.
    w_arr = jnp.stack(
        [params.get(f"w_{i}", 1.0 / n_modes) for i in range(1, n_modes + 1)]
    )
    # Canonicalize to k1/k2 from tau_thix/Gamma (avoids JIT retrace)
    tau_thix_arr = jnp.stack(
        [
            params.get(f"tau_thix_{i}", 1.0 / params.get(f"k1_{i}", 1.0))
            for i in range(1, n_modes + 1)
        ]
    )
    k1_arr = 1.0 / jnp.maximum(tau_thix_arr, 1e-12)
    k2_arr = jnp.stack(
        [
            params.get(f"Gamma_{i}", params.get(f"k2_{i}", 0.0))
            for i in range(1, n_modes + 1)
        ]
    )

    # Vectorized: (n_modes, 1) broadcasts against gamma_dot_abs (N,)
    lambda_ss = k1_arr[:, None] / (
        k1_arr[:, None] + k2_arr[:, None] * gamma_dot_abs[None, :] + 1e-20
    )  # (n_modes, N)
    weighted_lambda_sum = jnp.sum(w_arr[:, None] * lambda_ss, axis=0)  # (N,)

    # Backstress saturation: solve C - γ_dyn·α^m = 0 => α_sat = (C/γ_dyn)^(1/m)
    alpha_sat = jnp.power(
        C / jnp.maximum(gamma_dyn, 1e-12), 1.0 / jnp.maximum(m, 1e-12)
    )

    # Global yield stress
    sigma_y = sigma_y0 + k3 * weighted_lambda_sum

    # Total stress (backstress + yield + viscous)
    sigma = alpha_sat + sigma_y + eta_inf * gamma_dot_abs

    return sigma
