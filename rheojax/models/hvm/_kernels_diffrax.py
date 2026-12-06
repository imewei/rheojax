"""diffrax ODE solvers for HVM (Hybrid Vitrimer Model).

Provides adaptive ODE integration for protocols that require numerical
solution: startup, relaxation, creep, and LAOS. Uses diffrax with
adaptive step size control.

State Vector (simple shear, 11 components)
-------------------------------------------
    y[0:3]  = [mu_E_xx, mu_E_yy, mu_E_xy]       # E-network distribution
    y[3:6]  = [mu_E_nat_xx, mu_E_nat_yy, mu_E_nat_xy]  # E-network natural state
    y[6:9]  = [mu_D_xx, mu_D_yy, mu_D_xy]        # D-network distribution
    y[9]    = gamma                                 # accumulated strain
    y[10]   = D                                     # damage variable

Solver Selection
-----------------
- TST active (kinetics='stress'/'stretch'): Tsit5 with tighter tolerances
  with PIDController(rtol=1e-8, atol=1e-10)
- Constant rates / SAOS regime: Tsit5 (explicit, faster)
  with PIDController(rtol=1e-6, atol=1e-8)
"""

from __future__ import annotations

import numpy as np

from rheojax.core.jax_config import lazy_import, safe_import_jax

diffrax = lazy_import("diffrax")
from rheojax.models.hvm._kernels import (
    hvm_ber_rate_stress,
    hvm_ber_rate_stretch,
    hvm_damage_rhs,
    hvm_exchangeable_rhs_shear,
    hvm_total_stress_shear,
)
from rheojax.models.vlb._kernels import vlb_mu_rhs_shear

jax, jnp = safe_import_jax()


def _protocol_origin(t):
    """Protocol start time: 0 (or t[0] if negative), never the first sample.

    Raises ValueError for concrete (non-traced) unsorted ``t``.
    """
    if not isinstance(t, jax.core.Tracer):
        t_np = np.asarray(t)
        if t_np.size > 1 and np.any(np.diff(t_np) < 0):
            raise ValueError("time array must be sorted in ascending order")
    return jnp.minimum(t[0], 0.0)


# =============================================================================
# Equilibrium Initial Condition
# =============================================================================


def _hvm_initial_state() -> jnp.ndarray:
    """Create equilibrium initial state vector.

    At equilibrium:
    - mu^E = mu^E_nat = I  (exchangeable at natural state)
    - mu^D = I              (dissociative at equilibrium)
    - gamma = 0             (no strain)
    - D = 0                 (no damage)
    """
    # [mu_E_xx, mu_E_yy, mu_E_xy, mu_E_nat_xx, mu_E_nat_yy, mu_E_nat_xy,
    #  mu_D_xx, mu_D_yy, mu_D_xy, gamma, D]
    return jnp.array(
        [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        dtype=jnp.float64,
    )


# =============================================================================
# BER Rate Computation Helper
# =============================================================================


def _make_k_ber_fn(kinetics: str):
    """Create a BER rate function for the given kinetics type.

    Returns a function that computes k_BER from the state vector.
    Using Python ``if`` at creation time avoids evaluating the unused
    branch on every ODE step, giving ~30% speedup and halving NUTS AD
    memory (only one branch is traced/differentiated).

    Parameters
    ----------
    kinetics : str
        'stress' or 'stretch' — resolved once at creation time.
    """
    _use_stress = kinetics == "stress"

    def _compute_k_ber(
        y: jnp.ndarray,
        G_E: float,
        nu_0: float,
        E_a: float,
        V_act: float,
        T: float,
    ) -> float:
        """Compute BER rate from state vector."""
        if _use_stress:
            sigma_E_xx = G_E * (y[0] - y[3])
            sigma_E_yy = G_E * (y[1] - y[4])
            sigma_E_xy = G_E * (y[2] - y[5])
            return hvm_ber_rate_stress(
                sigma_E_xx, sigma_E_yy, sigma_E_xy, nu_0, E_a, V_act, T
            )
        else:
            return hvm_ber_rate_stretch(
                y[0], y[1], y[3], y[4], G_E, nu_0, E_a, V_act, T
            )

    return _compute_k_ber


# =============================================================================
# ODE Vector Fields
# =============================================================================


def _make_startup_vector_field(
    kinetics: str,
    include_damage: bool,
    include_dissociative: bool,
):
    """Create ODE vector field for startup shear.

    gamma_dot is constant, passed via args dict.
    Uses Python ``if`` for compile-time constants (kinetics, include_*)
    to avoid tracing dead branches during NUTS reverse-mode AD.
    """
    _k_ber_fn = _make_k_ber_fn(kinetics)

    def vector_field(t, y, args):
        gamma_dot = args["gamma_dot"]
        G_E = args["G_E"]
        k_d_D = args["k_d_D"]
        nu_0 = args["nu_0"]
        E_a = args["E_a"]
        V_act = args["V_act"]
        T = args["T"]

        # Unpack state
        mu_E_xx, mu_E_yy, mu_E_xy = y[0], y[1], y[2]
        mu_E_nat_xx, mu_E_nat_yy, mu_E_nat_xy = y[3], y[4], y[5]
        mu_D_xx, mu_D_yy, mu_D_xy = y[6], y[7], y[8]

        # Compute BER rate (only selected kinetics branch is traced)
        k_BER = _k_ber_fn(y, G_E, nu_0, E_a, V_act, T)

        # E-network evolution (6 equations)
        dmu_E_xx, dmu_E_yy, dmu_E_xy, dmu_E_nat_xx, dmu_E_nat_yy, dmu_E_nat_xy = (
            hvm_exchangeable_rhs_shear(
                mu_E_xx,
                mu_E_yy,
                mu_E_xy,
                mu_E_nat_xx,
                mu_E_nat_yy,
                mu_E_nat_xy,
                gamma_dot,
                k_BER,
            )
        )

        # D-network evolution (resolved at closure creation time)
        if include_dissociative:
            dmu_D_xx, dmu_D_yy, _dmu_D_zz, dmu_D_xy = vlb_mu_rhs_shear(
                mu_D_xx,
                mu_D_yy,
                1.0,
                mu_D_xy,
                gamma_dot,
                k_d_D,
            )
        else:
            dmu_D_xx, dmu_D_yy, dmu_D_xy = 0.0, 0.0, 0.0

        # Strain accumulation
        dgamma = gamma_dot

        # Damage evolution (resolved at closure creation time)
        if include_damage:
            G_P = args["G_P"]
            G_D = args["G_D"]
            Gamma_0 = args["Gamma_0"]
            lambda_crit = args["lambda_crit"]
            D_val = y[10]
            dD = hvm_damage_rhs(
                mu_E_xx,
                mu_E_yy,
                mu_E_nat_xx,
                mu_E_nat_yy,
                mu_D_xx,
                mu_D_yy,
                D_val,
                G_P,
                G_E,
                G_D,
                Gamma_0,
                lambda_crit,
            )
        else:
            dD = 0.0

        return jnp.array(
            [
                dmu_E_xx,
                dmu_E_yy,
                dmu_E_xy,
                dmu_E_nat_xx,
                dmu_E_nat_yy,
                dmu_E_nat_xy,
                dmu_D_xx,
                dmu_D_yy,
                dmu_D_xy,
                dgamma,
                dD,
            ]
        )

    # Wrap with checkpoint to trade compute for memory during NUTS reverse-mode AD
    return jax.checkpoint(vector_field)


def _make_relaxation_vector_field(
    kinetics: str,
    include_damage: bool,
    include_dissociative: bool,
):
    """Create ODE vector field for stress relaxation.

    After step strain, gamma_dot = 0. State starts from deformed
    configuration with gamma = gamma_step.
    """
    _k_ber_fn = _make_k_ber_fn(kinetics)

    def vector_field(t, y, args):
        G_E = args["G_E"]
        k_d_D = args["k_d_D"]
        nu_0 = args["nu_0"]
        E_a = args["E_a"]
        V_act = args["V_act"]
        T = args["T"]

        mu_E_xx, mu_E_yy, mu_E_xy = y[0], y[1], y[2]
        mu_E_nat_xx, mu_E_nat_yy, mu_E_nat_xy = y[3], y[4], y[5]
        mu_D_xx, mu_D_yy, mu_D_xy = y[6], y[7], y[8]

        gamma_dot = 0.0

        k_BER = _k_ber_fn(y, G_E, nu_0, E_a, V_act, T)

        dmu_E_xx, dmu_E_yy, dmu_E_xy, dmu_E_nat_xx, dmu_E_nat_yy, dmu_E_nat_xy = (
            hvm_exchangeable_rhs_shear(
                mu_E_xx,
                mu_E_yy,
                mu_E_xy,
                mu_E_nat_xx,
                mu_E_nat_yy,
                mu_E_nat_xy,
                gamma_dot,
                k_BER,
            )
        )

        if include_dissociative:
            dmu_D_xx, dmu_D_yy, _, dmu_D_xy = vlb_mu_rhs_shear(
                mu_D_xx,
                mu_D_yy,
                1.0,
                mu_D_xy,
                gamma_dot,
                k_d_D,
            )
        else:
            dmu_D_xx, dmu_D_yy, dmu_D_xy = 0.0, 0.0, 0.0

        # Damage evolution (resolved at closure creation time). A step
        # strain leaves mu_E/mu_D far from their natural/equilibrium
        # states, so the damage driving term is generally nonzero
        # immediately after the step and damage must keep accumulating
        # during relaxation when include_damage=True.
        if include_damage:
            G_P = args["G_P"]
            G_D = args["G_D"]
            Gamma_0 = args["Gamma_0"]
            lambda_crit = args["lambda_crit"]
            D_val = y[10]
            dD = hvm_damage_rhs(
                mu_E_xx,
                mu_E_yy,
                mu_E_nat_xx,
                mu_E_nat_yy,
                mu_D_xx,
                mu_D_yy,
                D_val,
                G_P,
                G_E,
                G_D,
                Gamma_0,
                lambda_crit,
            )
        else:
            dD = 0.0

        return jnp.array(
            [
                dmu_E_xx,
                dmu_E_yy,
                dmu_E_xy,
                dmu_E_nat_xx,
                dmu_E_nat_yy,
                dmu_E_nat_xy,
                dmu_D_xx,
                dmu_D_yy,
                dmu_D_xy,
                0.0,  # dgamma = 0 during relaxation
                dD,
            ]
        )

    return jax.checkpoint(vector_field)


def _make_laos_vector_field(
    kinetics: str,
    include_damage: bool,
    include_dissociative: bool,
):
    """Create ODE vector field for LAOS.

    Oscillatory shear: gamma(t) = gamma_0 * sin(omega * t)
                       gamma_dot(t) = gamma_0 * omega * cos(omega * t)
    """
    _k_ber_fn = _make_k_ber_fn(kinetics)

    def vector_field(t, y, args):
        gamma_0 = args["gamma_0"]
        omega = args["omega"]
        G_E = args["G_E"]
        k_d_D = args["k_d_D"]
        nu_0 = args["nu_0"]
        E_a = args["E_a"]
        V_act = args["V_act"]
        T = args["T"]

        mu_E_xx, mu_E_yy, mu_E_xy = y[0], y[1], y[2]
        mu_E_nat_xx, mu_E_nat_yy, mu_E_nat_xy = y[3], y[4], y[5]
        mu_D_xx, mu_D_yy, mu_D_xy = y[6], y[7], y[8]

        gamma_dot = gamma_0 * omega * jnp.cos(omega * t)
        k_BER = _k_ber_fn(y, G_E, nu_0, E_a, V_act, T)

        dmu_E_xx, dmu_E_yy, dmu_E_xy, dmu_E_nat_xx, dmu_E_nat_yy, dmu_E_nat_xy = (
            hvm_exchangeable_rhs_shear(
                mu_E_xx,
                mu_E_yy,
                mu_E_xy,
                mu_E_nat_xx,
                mu_E_nat_yy,
                mu_E_nat_xy,
                gamma_dot,
                k_BER,
            )
        )

        if include_dissociative:
            dmu_D_xx, dmu_D_yy, _, dmu_D_xy = vlb_mu_rhs_shear(
                mu_D_xx,
                mu_D_yy,
                1.0,
                mu_D_xy,
                gamma_dot,
                k_d_D,
            )
        else:
            dmu_D_xx, dmu_D_yy, dmu_D_xy = 0.0, 0.0, 0.0

        dgamma = gamma_dot

        if include_damage:
            G_P = args["G_P"]
            G_D = args["G_D"]
            Gamma_0 = args["Gamma_0"]
            lambda_crit = args["lambda_crit"]
            D_val = y[10]
            dD = hvm_damage_rhs(
                mu_E_xx,
                mu_E_yy,
                mu_E_nat_xx,
                mu_E_nat_yy,
                mu_D_xx,
                mu_D_yy,
                D_val,
                G_P,
                G_E,
                G_D,
                Gamma_0,
                lambda_crit,
            )
        else:
            dD = 0.0

        return jnp.array(
            [
                dmu_E_xx,
                dmu_E_yy,
                dmu_E_xy,
                dmu_E_nat_xx,
                dmu_E_nat_yy,
                dmu_E_nat_xy,
                dmu_D_xx,
                dmu_D_yy,
                dmu_D_xy,
                dgamma,
                dD,
            ]
        )

    return jax.checkpoint(vector_field)


def _make_creep_vector_field(
    kinetics: str,
    include_damage: bool,
    include_dissociative: bool,
):
    """Create ODE vector field for creep.

    Constant applied stress sigma_0. At each step, solve for gamma_dot
    from the stress balance:
    sigma_0 = (1-D)*G_P*gamma + G_E*(mu^E_xy - mu^E_nat_xy) + G_D*mu^D_xy

    The P-network acts as a spring, so the "viscous" contribution comes
    from E and D network relaxation allowing strain accumulation.

    Uses Python ``if`` for compile-time constants (kinetics, include_*)
    to avoid tracing dead branches during NUTS reverse-mode AD.

    Note (known limitation): this quasi-static feedback law starts from
    gamma(0) = 0 (see ``_hvm_initial_state``) and only asymptotically
    drives sigma toward sigma_0; it does *not* apply the instantaneous
    elastic strain jump gamma(0+) = sigma_0 / G_tot that a standard
    viscoelastic solid shows under a stress step (correspondence
    principle, J(0) = 1/G(0) = 1/G_tot). It is therefore not valid at
    very short times / high frequencies and disagrees at t=0 with the
    closed-form ``hvm_creep_compliance_linear`` (which does include the
    instantaneous jump but is otherwise unused elsewhere in this
    module). Changing this behavior is a deliberate follow-up requiring
    coordination with ``test_creep_initial_rate_uses_physical_viscosity``,
    which currently pins gamma(0)=0 and gamma_dot(0)=sigma_0/eta_eff.
    """
    _k_ber_fn = _make_k_ber_fn(kinetics)

    def vector_field(t, y, args):
        sigma_0 = args["sigma_0"]
        G_P = args["G_P"]
        G_E = args["G_E"]
        G_D = args["G_D"]
        k_d_D = args["k_d_D"]
        nu_0 = args["nu_0"]
        E_a = args["E_a"]
        V_act = args["V_act"]
        T = args["T"]

        mu_E_xx, mu_E_yy, mu_E_xy = y[0], y[1], y[2]
        mu_E_nat_xx, mu_E_nat_yy, mu_E_nat_xy = y[3], y[4], y[5]
        mu_D_xx, mu_D_yy, mu_D_xy = y[6], y[7], y[8]
        gamma = y[9]
        D_val = y[10]

        # Solve stress balance for gamma_dot
        # sigma_0 = (1-D)*G_P*gamma + G_E*(mu_E_xy - mu_E_nat_xy) + G_D*mu_D_xy
        # + eta_eff * gamma_dot
        #
        # For a network with no explicit solvent viscosity, we need to
        # construct an effective viscosity from the network dynamics.
        # The total stress rate must equal zero (constant sigma_0), so:
        # dsigma/dt = 0 => G_P*gamma_dot + G_E*d(mu_E_xy - mu_E_nat_xy)/dt + G_D*dmu_D_xy/dt = 0
        #
        # For stability, we use the quasi-static approximation:
        # gamma_dot = sigma_residual / eta_eff
        sigma_elastic = hvm_total_stress_shear(
            gamma,
            mu_E_xy,
            mu_E_nat_xy,
            mu_D_xy,
            G_P,
            G_E,
            G_D,
            D_val,
        )
        sigma_residual = sigma_0 - sigma_elastic

        # Effective viscosity = sum of network viscosities
        # eta_E = G_E / (2*k_BER), eta_D = G_D / k_d_D
        k_BER = _k_ber_fn(y, G_E, nu_0, E_a, V_act, T)
        k_BER_safe = jnp.maximum(k_BER, 1e-30)
        k_d_D_safe = jnp.maximum(k_d_D, 1e-30)

        eta_E = G_E / (2.0 * k_BER_safe)
        if include_dissociative:
            eta_D = G_D / k_d_D_safe
        else:
            eta_D = 0.0
        # Numerical floor only (not a physical viscosity contribution) to
        # avoid divide-by-zero when eta_E == eta_D == 0; matches the
        # k_BER_safe/k_d_D_safe clamp pattern above.
        eta_eff = eta_E + eta_D

        gamma_dot = sigma_residual / jnp.maximum(eta_eff, 1e-30)

        dmu_E_xx, dmu_E_yy, dmu_E_xy, dmu_E_nat_xx, dmu_E_nat_yy, dmu_E_nat_xy = (
            hvm_exchangeable_rhs_shear(
                mu_E_xx,
                mu_E_yy,
                mu_E_xy,
                mu_E_nat_xx,
                mu_E_nat_yy,
                mu_E_nat_xy,
                gamma_dot,
                k_BER,
            )
        )

        if include_dissociative:
            dmu_D_xx, dmu_D_yy, _dmu_D_zz, dmu_D_xy = vlb_mu_rhs_shear(
                mu_D_xx,
                mu_D_yy,
                1.0,
                mu_D_xy,
                gamma_dot,
                k_d_D,
            )
        else:
            dmu_D_xx, dmu_D_yy, dmu_D_xy = 0.0, 0.0, 0.0

        dgamma = gamma_dot

        if include_damage:
            Gamma_0 = args["Gamma_0"]
            lambda_crit = args["lambda_crit"]
            dD = hvm_damage_rhs(
                mu_E_xx,
                mu_E_yy,
                mu_E_nat_xx,
                mu_E_nat_yy,
                mu_D_xx,
                mu_D_yy,
                D_val,
                G_P,
                G_E,
                G_D,
                Gamma_0,
                lambda_crit,
            )
        else:
            dD = 0.0

        return jnp.array(
            [
                dmu_E_xx,
                dmu_E_yy,
                dmu_E_xy,
                dmu_E_nat_xx,
                dmu_E_nat_yy,
                dmu_E_nat_xy,
                dmu_D_xx,
                dmu_D_yy,
                dmu_D_xy,
                dgamma,
                dD,
            ]
        )

    return jax.checkpoint(vector_field)


# =============================================================================
# Solver Dispatcher
# =============================================================================


def _solve_hvm_ode(
    t: jnp.ndarray,
    vector_field,
    y0: jnp.ndarray,
    args: dict,
    use_stiff_solver: bool = True,
    max_steps: int = 500_000,
) -> diffrax.Solution:
    """Solve HVM ODE system with appropriate solver.

    Parameters
    ----------
    t : jnp.ndarray
        Time array for output
    vector_field : callable
        ODE vector field function
    y0 : jnp.ndarray
        Initial state vector
    args : dict
        Parameters for the vector field
    use_stiff_solver : bool
        If True, use tighter tolerances (1e-8/1e-10); otherwise standard (1e-6/1e-8)
    max_steps : int
        Maximum ODE steps

    Returns
    -------
    diffrax.Solution
        ODE solution
    """
    term = diffrax.ODETerm(vector_field)
    solver = diffrax.Tsit5()

    # Tsit5 used for all cases (Kvaerno5 causes lineax LU transpose
    # TracerBoolConversionError during JAX tracing). Tighter tolerances
    # when TST kinetics are active (use_stiff_solver=True).
    if use_stiff_solver:
        stepsize_controller = diffrax.PIDController(rtol=1e-8, atol=1e-10)
    else:
        stepsize_controller = diffrax.PIDController(rtol=1e-6, atol=1e-8)

    t0 = _protocol_origin(t)
    t1 = t[-1]
    dt0 = (t1 - t0) / max(t.shape[0], 1000)

    saveat = diffrax.SaveAt(ts=t)

    sol = diffrax.diffeqsolve(
        term,
        solver,
        t0,
        t1,
        dt0,
        y0,
        args=args,
        saveat=saveat,
        stepsize_controller=stepsize_controller,
        max_steps=max_steps,
        throw=False,
    )

    return sol


def _mask_failed_solution_ys(sol: diffrax.Solution) -> jnp.ndarray:
    """Extract sol.ys, masking with NaN if the solver failed.

    diffrax throw=False returns garbage ys when the solver hits max_steps
    or diverges. sol.result == 0 means success; nonzero means failure.
    The BayesianMixin NaN guard then rejects these parameter regions.
    """
    failed = sol.result != diffrax.RESULTS.successful
    return jnp.where(failed, jnp.nan, sol.ys)


# =============================================================================
# Public Solver Functions
# =============================================================================


def hvm_solve_startup(
    t: jnp.ndarray,
    gamma_dot: float,
    params: dict,
    kinetics: str = "stress",
    include_damage: bool = False,
    include_dissociative: bool = True,
) -> diffrax.Solution:
    """Solve startup shear ODE.

    Parameters
    ----------
    t : jnp.ndarray
        Time array (s)
    gamma_dot : float
        Constant applied shear rate (1/s)
    params : dict
        Model parameters (G_P, G_E, G_D, k_d_D, nu_0, E_a, V_act, T,
        Gamma_0, lambda_crit)
    kinetics : str
        TST coupling type
    include_damage : bool
        Whether damage is active
    include_dissociative : bool
        Whether D-network is present

    Returns
    -------
    diffrax.Solution
        ODE solution with y shape (n_times, 11)
    """
    vf = _make_startup_vector_field(kinetics, include_damage, include_dissociative)
    y0 = _hvm_initial_state()

    args = {**params, "gamma_dot": gamma_dot}
    # Set defaults for optional params
    args.setdefault("G_D", 0.0)
    args.setdefault("k_d_D", 1.0)
    args.setdefault("Gamma_0", 0.0)
    args.setdefault("lambda_crit", 10.0)

    # TST kinetics (stress/stretch) produce stiff BER rate changes
    return _solve_hvm_ode(t, vf, y0, args, use_stiff_solver=(kinetics != "none"))


def hvm_solve_relaxation(
    t: jnp.ndarray,
    gamma_step: float,
    params: dict,
    kinetics: str = "stress",
    include_damage: bool = False,
    include_dissociative: bool = True,
) -> diffrax.Solution:
    """Solve stress relaxation ODE after step strain.

    The initial condition is set by applying an instantaneous step strain
    gamma_step to the equilibrium state. For affine/neo-Hookean kinematics
    (consistent with dmu_xx/dt = 2*gamma_dot*mu_xy in this module's own
    vector fields), the distribution tensors are:
    mu^E_xy(0) = gamma_step, mu^E_xx(0) = 1 + gamma_step^2
    mu^D_xy(0) = gamma_step, mu^D_xx(0) = 1 + gamma_step^2

    Parameters
    ----------
    t : jnp.ndarray
        Time array after step (s)
    gamma_step : float
        Applied step strain
    params : dict
        Model parameters
    kinetics : str
        TST coupling type
    include_damage : bool
        Whether damage is active
    include_dissociative : bool
        Whether D-network is present

    Returns
    -------
    diffrax.Solution
        ODE solution
    """
    vf = _make_relaxation_vector_field(kinetics, include_damage, include_dissociative)

    # Initial state: step strain applied to E and D networks
    # mu_xy = gamma_step (from affine deformation)
    # mu_xx = 1 + gamma_step^2 (affine/neo-Hookean kinematics; matches
    # N1 = G*gamma_step^2 and this module's own dmu_xx/dt = 2*gamma_dot*mu_xy)
    mu_xx_init = 1.0 + gamma_step**2
    mu_yy_init = 1.0
    mu_xy_init = gamma_step

    y0 = jnp.array(
        [
            mu_xx_init,
            mu_yy_init,
            mu_xy_init,  # E-network (deformed)
            1.0,
            1.0,
            0.0,  # E-network natural state (at equilibrium)
            mu_xx_init,
            mu_yy_init,
            mu_xy_init,  # D-network (deformed)
            gamma_step,  # gamma = gamma_step
            0.0,  # D = 0
        ],
        dtype=jnp.float64,
    )

    args = {**params}
    args.setdefault("G_D", 0.0)
    args.setdefault("k_d_D", 1.0)
    args.setdefault("Gamma_0", 0.0)
    args.setdefault("lambda_crit", 10.0)

    # TST kinetics (stress/stretch) produce stiff BER rate changes
    return _solve_hvm_ode(t, vf, y0, args, use_stiff_solver=(kinetics != "none"))


def hvm_solve_creep(
    t: jnp.ndarray,
    sigma_0: float,
    params: dict,
    kinetics: str = "stress",
    include_damage: bool = False,
    include_dissociative: bool = True,
) -> diffrax.Solution:
    """Solve creep ODE under constant stress.

    Starts from the equilibrium state (gamma=0) and drives gamma_dot via
    a quasi-static feedback law toward sigma_0; it does not apply the
    instantaneous elastic strain jump gamma(0+) = sigma_0/G_tot that a
    real solid shows at t=0 (see ``_make_creep_vector_field`` docstring
    for the full rationale and the reconciliation note against
    ``hvm_creep_compliance_linear``). Treat outputs near t=0 as only
    approximate; they become accurate once bond-exchange/dissociative
    relaxation dominates.

    Parameters
    ----------
    t : jnp.ndarray
        Time array (s)
    sigma_0 : float
        Applied constant stress (Pa)
    params : dict
        Model parameters
    kinetics : str
        TST coupling type
    include_damage : bool
        Whether damage is active
    include_dissociative : bool
        Whether D-network is present

    Returns
    -------
    diffrax.Solution
        ODE solution
    """
    vf = _make_creep_vector_field(kinetics, include_damage, include_dissociative)
    y0 = _hvm_initial_state()

    args = {**params, "sigma_0": sigma_0}
    args.setdefault("G_D", 0.0)
    args.setdefault("k_d_D", 1.0)
    args.setdefault("Gamma_0", 0.0)
    args.setdefault("lambda_crit", 10.0)

    # TST kinetics (stress/stretch) produce stiff BER rate changes
    return _solve_hvm_ode(t, vf, y0, args, use_stiff_solver=(kinetics != "none"))


def hvm_solve_laos(
    t: jnp.ndarray,
    gamma_0: float,
    omega: float,
    params: dict,
    kinetics: str = "stress",
    include_damage: bool = False,
    include_dissociative: bool = True,
) -> diffrax.Solution:
    """Solve LAOS ODE under oscillatory shear.

    Parameters
    ----------
    t : jnp.ndarray
        Time array (s)
    gamma_0 : float
        Strain amplitude
    omega : float
        Angular frequency (rad/s)
    params : dict
        Model parameters
    kinetics : str
        TST coupling type
    include_damage : bool
        Whether damage is active
    include_dissociative : bool
        Whether D-network is present

    Returns
    -------
    diffrax.Solution
        ODE solution
    """
    vf = _make_laos_vector_field(kinetics, include_damage, include_dissociative)
    y0 = _hvm_initial_state()

    args = {**params, "gamma_0": gamma_0, "omega": omega}
    args.setdefault("G_D", 0.0)
    args.setdefault("k_d_D", 1.0)
    args.setdefault("Gamma_0", 0.0)
    args.setdefault("lambda_crit", 10.0)

    # TST kinetics (stress/stretch) produce stiff BER rate changes
    return _solve_hvm_ode(t, vf, y0, args, use_stiff_solver=(kinetics != "none"))
