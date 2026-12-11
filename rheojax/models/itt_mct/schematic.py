"""ITT-MCT Schematic F₁₂ Model.

The F₁₂ schematic model is a simplified Mode-Coupling Theory that captures
the essential physics of the glass transition with minimal parameters:

- Glass transition at v₂ = 4 (for v₁ = 0)
- Yield stress in glass state (ε ≥ 0)
- Shear thinning from cage breaking
- Two-step relaxation (β and α processes)

Parameters
----------
v1 : float
    Linear vertex coefficient (typically 0)
v2 : float
    Quadratic vertex coefficient (glass transition at v₂_c = 4)
Gamma : float
    Bare relaxation rate (1/s)
gamma_c : float
    Critical strain for cage breaking (dimensionless)
G_inf : float
    High-frequency modulus (Pa)
epsilon : float
    Separation parameter ε = (v₂ - v₂_c)/v₂_c

References
----------
Götze W. (2009) "Complex Dynamics of Glass-Forming Liquids", Chapter 4
Fuchs M. & Cates M.E. (2002) Phys. Rev. Lett. 89, 248304
"""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
from scipy.integrate import solve_ivp

from rheojax.core.inventory import Protocol
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.parameters import ParameterSet
from rheojax.core.registry import ModelRegistry
from rheojax.logging import get_logger
from rheojax.models.itt_mct._base import ITTMCTBase
from rheojax.models.itt_mct._kernels import (
    compute_complex_modulus_from_correlator,
    extract_laos_harmonics,
    f12_equilibrium_correlator_rhs,
    f12_memory,
    f12_volterra_creep_rhs,
    f12_volterra_laos_rhs,
    f12_volterra_relaxation_rhs,
    f12_volterra_startup_rhs,
    fit_laos_stress_modes,
    laos_max_step,
)
from rheojax.utils.mct_kernels import (
    glass_transition_criterion,
)

# Try to import diffrax-based solvers for fast ODE integration
try:
    from rheojax.models.itt_mct._kernels_diffrax import (
        is_diffrax_available,
        precompile_flow_curve_solver,
        solve_creep_trajectory,
        solve_equilibrium_correlator_trajectory,
        solve_flow_curve_batch,
        solve_laos_trajectory,
        solve_relaxation_trajectory,
        solve_startup_trajectory,
    )

    _HAS_DIFFRAX = is_diffrax_available()
except ImportError:
    _HAS_DIFFRAX = False

    def precompile_flow_curve_solver(*args, **kwargs):  # type: ignore[misc]
        """Stub when diffrax not available."""
        return 0.0

    def solve_laos_trajectory(*args, **kwargs):  # type: ignore[misc]
        """Stub when diffrax not available."""
        return np.full((len(args[0]),), np.nan)


jax, jnp = safe_import_jax()

logger = get_logger(__name__)


def _default_steady_state_t_max(
    gamma_dot: float, Gamma: float, gamma_c: float
) -> float:
    """Adaptive integration horizon for _compute_steady_state_stress_scipy.

    Uses tau_eff = max(tau_bare, tau_shear) so strain has time to
    accumulate to O(gamma_c) before the integration window closes at low
    gamma_dot. Matches compute_adaptive_t_max in _kernels_diffrax.py
    (min() here previously locked t_max to tau_bare at low gamma_dot,
    starving strain accumulation and collapsing the yield-stress plateau).
    """
    tau_bare = 1.0 / Gamma
    tau_shear = gamma_c / max(gamma_dot, 1e-10)
    tau_eff = max(tau_bare, tau_shear)
    t_max = 50.0 * tau_eff
    return max(10.0, min(t_max, 1000.0))


@ModelRegistry.register(
    "itt_mct_schematic",
    protocols=[
        Protocol.FLOW_CURVE,
        Protocol.OSCILLATION,
        Protocol.STARTUP,
        Protocol.CREEP,
        Protocol.RELAXATION,
        Protocol.LAOS,
    ],
)
class ITTMCTSchematic(ITTMCTBase):
    """ITT-MCT Schematic F₁₂ Model.

    The F₁₂ model uses a quadratic memory kernel m(Φ) = v₁Φ + v₂Φ²
    to describe the cage effect in dense colloidal suspensions.

    The glass transition occurs when the non-ergodicity parameter f
    (long-time limit of Φ) becomes non-zero, which happens at v₂ = v₂_c = 4
    for v₁ = 0.

    Parameters
    ----------
    epsilon : float, optional
        Separation parameter. If provided, v₂ is set to achieve this ε.
        ε < 0: fluid state
        ε = 0: critical point (arrested at the critical plateau f_c)
        ε > 0: glass state
    v2 : float, optional
        Quadratic vertex coefficient. Alternative to epsilon.
    integration_method : {"volterra", "history"}, default "volterra"
        Integration method for memory kernel
    n_prony_modes : int, default 10
        Number of Prony modes for Volterra integration
    decorrelation_form : {"gaussian", "lorentzian"}, default "gaussian"
        Strain decorrelation function form:
        - "gaussian": h(γ) = exp(-(γ/γ_c)²) - faster exponential decay
        - "lorentzian": h(γ) = 1/(1+(γ/γ_c)²) - slower algebraic decay
    memory_form : {"simplified", "full"}, default "simplified"
        Memory kernel form:
        - "simplified": single decorrelation m(Φ) = h[γ_acc] × (v₁Φ + v₂Φ²)
        - "full": two-time decorrelation m(t,s,t₀) = h[γ(t,t₀)] × h[γ(t,s)] × (v₁Φ + v₂Φ²)
    stress_form : {"schematic", "microscopic"}, default "schematic"
        Stress computation form:
        - "schematic": σ = G_∞ × γ̇ × ∫ Φ² × h(γ) dt (standard schematic)
        - "microscopic": σ = (k_BT/60π²) × ∫dk k⁴ [S'/S²]² Φ² (structure factor weighted)
    phi_volume : float, optional
        Volume fraction for Percus-Yevick S(k). Required if stress_form="microscopic".
    k_BT : float, default 1.0
        Thermal energy k_B × T in Joules. Default 1.0 gives dimensionless stress.
    sigma_particle : float, default 1.0
        Particle diameter (m), used only when stress_form="microscopic" to make
        the k_BT-weighted stress prefactor dimensionally consistent with k_BT.
        Default 1.0 matches the dimensionless (k_BT=1.0) convention.

    Attributes
    ----------
    parameters : ParameterSet
        Model parameters with the following:
        - v1: Linear vertex (default 0)
        - v2: Quadratic vertex (default 2.0, fluid state)
        - Gamma: Bare relaxation rate (default 1.0 s⁻¹)
        - gamma_c: Critical strain (default 0.1)
        - G_inf: High-frequency modulus (default 1e6 Pa)

    Examples
    --------
    >>> model = ITTMCTSchematic(epsilon=-0.1)  # Fluid state
    >>> model.get_glass_transition_info()
    {'is_glass': False, 'epsilon': -0.1, ...}

    >>> model = ITTMCTSchematic(epsilon=0.05)  # Glass state
    >>> sigma = model.predict(np.logspace(-3, 2, 50), test_mode='flow_curve')
    >>> # Shows yield stress at low rates

    >>> # Use Lorentzian decorrelation for materials with extended yielding
    >>> model = ITTMCTSchematic(epsilon=0.05, decorrelation_form="lorentzian")

    >>> # Use full two-time memory kernel (Fuchs & Cates 2002)
    >>> model = ITTMCTSchematic(epsilon=0.05, memory_form="full")

    >>> # Use microscopic stress with Percus-Yevick S(k)
    >>> model = ITTMCTSchematic(
    ...     epsilon=0.05,
    ...     stress_form="microscopic",
    ...     phi_volume=0.5,
    ...     k_BT=4.11e-21,  # Room temperature
    ...     sigma_particle=1e-6,  # 1 micron particle diameter (m)
    ... )
    """

    # Constructor settings the forward reads; they key the fit reference.
    _fit_check_settings = (
        "n_prony_modes",
        "_decorrelation_form",
        "_memory_form",
        "_stress_form",
        "_phi_volume",  # with k_BT and sigma_particle: the microscopic prefactor
        "_k_BT",
        "_sigma_particle",
    )

    flow_quantity = "stress"

    def __init__(
        self,
        epsilon: float | None = None,
        v2: float | None = None,
        integration_method: Literal["volterra", "history"] = "volterra",
        n_prony_modes: int = 10,
        decorrelation_form: Literal["gaussian", "lorentzian"] = "gaussian",
        memory_form: Literal["simplified", "full"] = "simplified",
        stress_form: Literal["schematic", "microscopic"] = "schematic",
        phi_volume: float | None = None,
        k_BT: float = 1.0,
        sigma_particle: float = 1.0,
    ):
        """Initialize F₁₂ Schematic Model.

        Parameters
        ----------
        epsilon : float, optional
            Separation parameter ε = (v₂ - v₂_c)/v₂_c.
            Mutually exclusive with v2.
        v2 : float, optional
            Direct vertex coefficient. Mutually exclusive with epsilon.
        integration_method : str, default "volterra"
            Integration method for memory kernel
        n_prony_modes : int, default 10
            Number of Prony modes
        decorrelation_form : {"gaussian", "lorentzian"}, default "gaussian"
            Form of the strain decorrelation function h(γ):
            - "gaussian": h(γ) = exp(-(γ/γ_c)²) - faster decay (default, Fuchs & Cates 2002)
            - "lorentzian": h(γ) = 1/(1+(γ/γ_c)²) - slower algebraic decay (Brader et al. 2008)
        memory_form : {"simplified", "full"}, default "simplified"
            Memory kernel form:
            - "simplified": single decorrelation m(Φ) = h[γ_acc] × (v₁Φ + v₂Φ²)
            - "full": two-time decorrelation m(t,s,t₀) = h[γ(t,t₀)] × h[γ(t,s)] × (v₁Φ + v₂Φ²)
        stress_form : {"schematic", "microscopic"}, default "schematic"
            Stress computation form:
            - "schematic": σ = G_∞ × γ̇ × ∫ Φ² × h(γ) dt (standard schematic)
            - "microscopic": σ = (k_BT/60π²) × ∫dk k⁴ [S'/S²]² Φ² (structure factor weighted)
        phi_volume : float, optional
            Volume fraction for Percus-Yevick S(k). Required if stress_form="microscopic".
        k_BT : float, default 1.0
            Thermal energy k_B × T in Joules. Default 1.0 gives dimensionless stress.
            Use 4.11e-21 J for T=298K with real units.
        sigma_particle : float, default 1.0
            Particle diameter (m), used only when stress_form="microscopic" to
            make the k_BT-weighted stress prefactor dimensionally consistent
            with a real k_BT (default 1.0 matches the dimensionless convention).
        """
        # Store initialization parameters before parent __init__
        self._init_epsilon = epsilon
        self._init_v2 = v2

        # Validate decorrelation form
        if decorrelation_form not in ("gaussian", "lorentzian"):
            raise ValueError(
                f"decorrelation_form must be 'gaussian' or 'lorentzian', got {decorrelation_form!r}"
            )
        self._use_lorentzian = decorrelation_form == "lorentzian"
        self._decorrelation_form = decorrelation_form

        # Validate memory form
        if memory_form not in ("simplified", "full"):
            raise ValueError(
                f"memory_form must be 'simplified' or 'full', got {memory_form!r}"
            )
        self._memory_form = memory_form

        # Validate stress form
        if stress_form not in ("schematic", "microscopic"):
            raise ValueError(
                f"stress_form must be 'schematic' or 'microscopic', got {stress_form!r}"
            )
        if stress_form == "microscopic" and phi_volume is None:
            raise ValueError("phi_volume is required when stress_form='microscopic'")
        self._stress_form = stress_form
        self._phi_volume = phi_volume
        self._k_BT = k_BT
        self._sigma_particle = sigma_particle

        # Pre-compute microscopic stress prefactor if needed
        self._microscopic_stress_prefactor = None
        if stress_form == "microscopic":
            from rheojax.utils.mct_kernels import get_microscopic_stress_prefactor

            assert phi_volume is not None
            # Pass sigma_particle so the k_BT-weighted prefactor is
            # dimensionally consistent with a real k_BT (previously sigma
            # silently defaulted to 1.0 regardless of k_BT). k_min/k_max are
            # scaled by 1/sigma_particle to keep the same dimensionless
            # k*sigma integration range (default [1, 30]) as sigma_particle
            # changes from the dimensionless default of 1.0.
            self._microscopic_stress_prefactor = get_microscopic_stress_prefactor(
                phi_volume,
                k_min=1.0 / sigma_particle,
                k_max=30.0 / sigma_particle,
                k_BT=k_BT,
                sigma=sigma_particle,
            )

        super().__init__(
            integration_method=integration_method,
            n_prony_modes=n_prony_modes,
        )

        # Track physics params for Prony cache invalidation. Elements are
        # Optional because ParameterSet.get_value() can return None for an
        # unset parameter; the tuple is only ever equality-compared as a
        # cache key, so None entries are harmless.
        self._prony_param_hash: tuple[float | None, ...] | None = None

        # Set v2 from epsilon or direct value
        if epsilon is not None and v2 is not None:
            raise ValueError("Specify either epsilon or v2, not both")

        v1 = self.parameters.get_value("v1")
        assert v1 is not None
        v2_critical = self._get_v2_critical(v1)

        if epsilon is not None:
            v2_value = v2_critical * (1 + epsilon)
            self.parameters.set_value("v2", v2_value)
        elif v2 is not None:
            self.parameters.set_value("v2", v2)

    def _setup_parameters(self) -> None:
        """Initialize F₁₂ model parameters."""
        self.parameters = ParameterSet()

        # Vertex coefficients
        self.parameters.add(
            name="v1",
            value=0.0,
            bounds=(0.0, 5.0),
            units="-",
            description="Linear vertex coefficient (typically 0 for F₁₂)",
        )

        self.parameters.add(
            name="v2",
            value=2.0,  # Default: fluid state
            bounds=(0.5, 10.0),
            units="-",
            description="Quadratic vertex coefficient (glass at v₂ > 4)",
        )

        # Dynamics
        self.parameters.add(
            name="Gamma",
            value=1.0,
            bounds=(1e-6, 1e6),
            units="1/s",
            description="Bare relaxation rate",
        )

        # Strain decorrelation
        self.parameters.add(
            name="gamma_c",
            value=0.1,
            bounds=(0.01, 0.5),
            units="-",
            description="Critical strain for cage breaking",
        )

        # Modulus
        self.parameters.add(
            name="G_inf",
            value=1e6,
            bounds=(1.0, 1e12),
            units="Pa",
            description="High-frequency elastic modulus",
        )

    def _get_v2_critical(self, v1: float) -> float:
        """Get critical v₂ value for glass transition.

        Uses the same exact closed-form as ``glass_transition_criterion``
        (mct_kernels.py): eliminating v₂ between the fixed-point equation
        f/(1-f) = v₁f + v₂f² and the marginal stability condition
        1/(1-f)² = v₁ + 2v₂f gives v₂_c = (1 + √(1-v₁))². This must match
        ``get_glass_transition_info()`` exactly, since both ``epsilon`` and
        ``get_glass_transition_info()`` are read back and compared by
        callers.

        Parameters
        ----------
        v1 : float
            Linear vertex coefficient

        Returns
        -------
        float
            Critical v₂ value (0.0 if v₁ ≥ 1, where v₂_c is undefined)
        """
        if v1 >= 1.0:
            return 0.0
        s = (1.0 - v1) ** 0.5
        return (1.0 + s) ** 2

    def _compute_equilibrium_correlator(
        self,
        t: jnp.ndarray,
        use_diffrax: bool | None = None,
    ) -> jnp.ndarray:
        """Compute equilibrium (quiescent) correlator Phi_eq(t).

        Dispatches to the diffrax fast path when available, falling back
        to scipy on failure. See _compute_equilibrium_correlator_scipy
        and _compute_equilibrium_correlator_diffrax for the two backends.
        """
        should_use_diffrax = use_diffrax if use_diffrax is not None else _HAS_DIFFRAX

        if should_use_diffrax and _HAS_DIFFRAX:
            return self._compute_equilibrium_correlator_diffrax(t)
        return self._compute_equilibrium_correlator_scipy(t)

    def _compute_equilibrium_correlator_diffrax(
        self,
        t: jnp.ndarray,
    ) -> jnp.ndarray:
        """Fast equilibrium correlator using diffrax. Falls back to scipy
        (whole-call retry) if the diffrax solve fails."""
        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")

        assert v1 is not None
        assert v2 is not None
        assert Gamma is not None

        t_arr = jnp.asarray(t)
        t_max = float(jnp.max(t_arr))

        if self._prony_amplitudes is None:
            tau_modes = np.logspace(-3, np.log10(t_max), self.n_prony_modes)
            g_modes = tau_modes ** (-0.3)
            g_modes /= g_modes.sum()
            self._prony_amplitudes = g_modes
            self._prony_times = tau_modes

        g = jnp.array(self._prony_amplitudes)
        tau = jnp.array(self._prony_times)

        phi = solve_equilibrium_correlator_trajectory(
            t_arr, v1, v2, Gamma, g, tau, self.n_prony_modes
        )

        if np.any(np.isnan(np.array(phi))):
            return self._compute_equilibrium_correlator_scipy(t)

        return phi

    def _compute_equilibrium_correlator_scipy(
        self,
        t: jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute equilibrium (quiescent) correlator Φ_eq(t).

        Solves the MCT equation without shear:
        ∂Φ/∂t + Γ[Φ + ∫₀^t m(Φ) ∂Φ/∂s ds] = 0

        Parameters
        ----------
        t : jnp.ndarray
            Time array

        Returns
        -------
        jnp.ndarray
            Equilibrium correlator Φ_eq(t)
        """
        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")

        t_np = np.array(t)
        t_max = t_np.max()

        # Get or initialize Prony modes (bootstrap with power-law seed)
        if self._prony_amplitudes is None:
            tau_modes = np.logspace(-3, np.log10(t_max), self.n_prony_modes)
            # Power-law taper preserves weight at ALL timescales,
            # critical for MCT glass states where Φ_eq has a non-ergodic
            # plateau. Exponent a ≈ 0.3 matches MCT critical dynamics.
            g_modes = tau_modes ** (-0.3)
            g_modes /= g_modes.sum()  # Normalize
            self._prony_amplitudes = g_modes
            self._prony_times = tau_modes

        g = jnp.array(self._prony_amplitudes)
        tau = jnp.array(self._prony_times)

        # Initial state: [Φ, K₁, K₂, ..., K_n]
        state0 = np.zeros(1 + self.n_prony_modes)
        state0[0] = 1.0  # Φ(0) = 1

        def rhs_numpy(t_val, state):
            """Numpy wrapper for ODE solver."""
            state_jax = jnp.array(state)
            deriv = f12_equilibrium_correlator_rhs(
                state_jax, t_val, v1, v2, Gamma, g, tau, self.n_prony_modes
            )
            return np.array(deriv)

        # Solve ODE
        sol = solve_ivp(
            rhs_numpy,
            [0, t_max],
            state0,
            t_eval=t_np,
            method="LSODA",
            rtol=1e-8,
            atol=1e-10,
        )

        # Extract correlator
        phi_eq = jnp.array(sol.y[0, :])

        # Ensure physical bounds
        phi_eq = jnp.clip(phi_eq, 0.0, 1.0)

        return phi_eq

    def _compute_memory_kernel(
        self,
        phi: jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute memory kernel m(Φ) = v₁Φ + v₂Φ².

        Parameters
        ----------
        phi : jnp.ndarray
            Correlator values

        Returns
        -------
        jnp.ndarray
            Memory kernel values
        """
        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        return f12_memory(phi, v1, v2)

    def get_glass_transition_info(self) -> dict[str, Any]:
        """Get information about the glass transition state.

        Returns
        -------
        dict
            Glass transition properties:
            - is_glass: bool
            - epsilon: separation parameter
            - v2_critical: critical v₂ value
            - f_neq: non-ergodicity parameter
            - lambda_exponent: MCT exponent parameter
        """
        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        assert v1 is not None
        assert v2 is not None
        return glass_transition_criterion(v1, v2)

    @property
    def epsilon(self) -> float:
        """Get separation parameter ε = (v₂ - v₂_c)/v₂_c."""
        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        assert v1 is not None
        assert v2 is not None
        v2_c = self._get_v2_critical(v1)
        return (v2 - v2_c) / v2_c

    @epsilon.setter
    def epsilon(self, value: float) -> None:
        """Set separation parameter and update v₂ accordingly."""
        v1 = self.parameters.get_value("v1")
        assert v1 is not None
        v2_c = self._get_v2_critical(v1)
        v2_new = v2_c * (1 + value)
        self.parameters.set_value("v2", v2_new)

    # =========================================================================
    # Protocol Implementations
    # =========================================================================

    def _predict_flow_curve(
        self,
        gamma_dot: np.ndarray,
        use_diffrax: bool | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Predict steady-state flow curve σ(γ̇).

        Parameters
        ----------
        gamma_dot : np.ndarray
            Shear rate array (1/s)
        use_diffrax : bool, optional
            Force use of diffrax (True) or scipy (False).
            If None (default), uses diffrax when available.

        Returns
        -------
        np.ndarray
            Steady-state stress σ (Pa)
        """
        gamma_dot = np.asarray(gamma_dot)

        # Get parameters
        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")
        gamma_c = self.parameters.get_value("gamma_c")
        G_inf = self.parameters.get_value("G_inf")

        # Assert parameters are not None
        assert v1 is not None
        assert v2 is not None
        assert Gamma is not None
        assert gamma_c is not None
        assert G_inf is not None

        # Determine which solver to use
        should_use_diffrax = use_diffrax if use_diffrax is not None else _HAS_DIFFRAX

        # Invalidate Prony cache if physics params changed, then init
        self._check_prony_cache()
        if self._prony_amplitudes is None:
            self.initialize_prony_modes(use_diffrax=should_use_diffrax)

        g = self._prony_amplitudes
        tau = self._prony_times
        assert g is not None
        assert tau is not None

        if should_use_diffrax and _HAS_DIFFRAX:
            return self._predict_flow_curve_diffrax(
                gamma_dot, v1, v2, Gamma, gamma_c, G_inf, g, tau
            )
        else:
            return self._predict_flow_curve_scipy(
                gamma_dot, v1, v2, Gamma, gamma_c, G_inf, g, tau
            )

    def _predict_flow_curve_diffrax(
        self,
        gamma_dot: np.ndarray,
        v1: float,
        v2: float,
        Gamma: float,
        gamma_c: float,
        G_inf: float,
        g: np.ndarray,
        tau: np.ndarray,
    ) -> np.ndarray:
        """Fast flow curve prediction using diffrax + vmap.

        First call triggers JIT compilation (~5-10s), subsequent calls
        are very fast (<0.5s for 50 points).
        """
        # Handle zero shear rates separately (yield stress)
        mask_zero = gamma_dot < 1e-15
        mask_nonzero = ~mask_zero

        # Use microscopic prefactor if stress_form is microscopic
        G_eff = G_inf
        if (
            self._stress_form == "microscopic"
            and self._microscopic_stress_prefactor is not None
        ):
            G_eff = self._microscopic_stress_prefactor

        sigma = np.zeros_like(gamma_dot)

        # Zero shear rate: yield stress if glass. This is the gamma_dot->0+
        # limit of sigma = G_eff*gamma_dot*int_0^inf Phi_adv(t)^2 dt with
        # Phi_adv ~ f_neq*h(gamma_dot*t): substituting x = gamma_dot*t gives
        # sigma -> G_eff*f_neq^2*int_0^inf h(x)^2 dx, i.e. G_eff*gamma_c*f_neq^2
        # times sqrt(pi)/(2*sqrt(2)) (Gaussian h) or pi/4 (Lorentzian h) --
        # not a bare gamma_c*f_neq^2 (which would be discontinuous with the
        # finite-rate branch as gamma_dot -> 0).
        if np.any(mask_zero):
            info = self.get_glass_transition_info()
            if info["is_glass"]:
                f_neq = info["f_neq"]
                decorrelation_prefactor = (
                    np.pi / 4.0
                    if self._use_lorentzian
                    else np.sqrt(np.pi) / (2.0 * np.sqrt(2.0))
                )
                sigma[mask_zero] = (
                    G_eff * gamma_c * f_neq * f_neq * decorrelation_prefactor
                )
            # else: sigma stays 0

        # Non-zero shear rates: batched diffrax solve
        if np.any(mask_nonzero):
            gamma_dot_nonzero = gamma_dot[mask_nonzero]

            # Call batched diffrax solver with memory_form
            # The ODE naturally captures yield stress through the non-zero
            # plateau of the advected correlator in the glass state — no
            # post-ODE sigma_y addition needed (matches scipy path).
            sigma_nonzero = solve_flow_curve_batch(
                jnp.asarray(gamma_dot_nonzero),
                v1,
                v2,
                Gamma,
                gamma_c,
                G_eff,  # Use effective modulus (G_inf or microscopic)
                jnp.asarray(g),
                jnp.asarray(tau),
                self.n_prony_modes,
                self._use_lorentzian,
                self._memory_form,
            )

            sigma_arr = np.array(
                sigma_nonzero
            )  # writable copy (np.asarray → read-only JAX view)

            # NaN fallback: diffrax may fail at low γ̇ in glass state
            # (explicit solver exceeds max_steps due to stiff Prony modes).
            # Fall back to scipy for these points (implicit RK45 handles stiffness).
            nan_mask = np.isnan(sigma_arr)
            if np.any(nan_mask):
                nan_rates = gamma_dot_nonzero[nan_mask]
                for j, gd in enumerate(nan_rates):
                    sigma_arr[np.where(nan_mask)[0][j]] = (
                        self._compute_steady_state_stress_scipy(float(gd))
                    )

            sigma[mask_nonzero] = sigma_arr

        return sigma

    def _predict_flow_curve_scipy(
        self,
        gamma_dot: np.ndarray,
        v1: float,
        v2: float,
        Gamma: float,
        gamma_c: float,
        G_inf: float,
        g: np.ndarray,
        tau: np.ndarray,
    ) -> np.ndarray:
        """Slow flow curve prediction using scipy (fallback).

        Warning: This is ~100x slower than diffrax version.
        """
        # Use microscopic prefactor if stress_form is microscopic
        G_eff = G_inf
        if (
            self._stress_form == "microscopic"
            and self._microscopic_stress_prefactor is not None
        ):
            G_eff = self._microscopic_stress_prefactor

        sigma = np.zeros_like(gamma_dot)

        for i, gd in enumerate(gamma_dot):
            if gd < 1e-15:
                # Zero shear rate: yield stress if glass, zero if fluid.
                # This is the gamma_dot->0+ limit of the finite-rate branch's
                # integral (see _predict_flow_curve_diffrax for the derivation).
                info = self.get_glass_transition_info()
                if info["is_glass"]:
                    # Yield stress
                    f_neq = info["f_neq"]
                    decorrelation_prefactor = (
                        np.pi / 4.0
                        if self._use_lorentzian
                        else np.sqrt(np.pi) / (2.0 * np.sqrt(2.0))
                    )
                    sigma[i] = G_eff * gamma_c * f_neq * f_neq * decorrelation_prefactor
                else:
                    sigma[i] = 0.0
            else:
                # Integrate to steady state
                sigma[i] = self._compute_steady_state_stress_scipy(gd)

        return sigma

    def _compute_steady_state_stress_scipy(
        self,
        gamma_dot: float,
        t_max: float | None = None,
    ) -> float:
        """Compute steady-state stress at a single shear rate.

        The stress is computed as the time integral:
            σ = G_eff * γ̇ * ∫₀^∞ Φ(t) * h(γ(t)) dt

        Parameters
        ----------
        gamma_dot : float
            Shear rate
        t_max : float, optional
            Maximum integration time. If None, uses adaptive time.

        Returns
        -------
        float
            Steady-state stress
        """
        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")
        gamma_c = self.parameters.get_value("gamma_c")
        G_inf = self.parameters.get_value("G_inf")

        assert v1 is not None
        assert v2 is not None
        assert Gamma is not None
        assert gamma_c is not None
        assert G_inf is not None

        # Use microscopic prefactor if stress_form is microscopic
        G_eff = G_inf
        if (
            self._stress_form == "microscopic"
            and self._microscopic_stress_prefactor is not None
        ):
            G_eff = self._microscopic_stress_prefactor

        self._check_prony_cache()
        if self._prony_amplitudes is None:
            self.initialize_prony_modes(use_diffrax=False)

        assert self._prony_amplitudes is not None
        assert self._prony_times is not None
        g = jnp.array(self._prony_amplitudes)
        tau = jnp.array(self._prony_times)

        # Adaptive integration time
        if t_max is None:
            t_max = _default_steady_state_t_max(gamma_dot, Gamma, gamma_c)

        # Initial state: [Φ, K₁..K_n, γ, σ_integral]
        state0 = np.zeros(3 + self.n_prony_modes)
        state0[0] = 1.0  # Φ(0) = 1
        # γ(0) = 0, σ_integral(0) = 0

        use_full_memory = self._memory_form == "full"

        def rhs_numpy(t_val, state):
            # Extract state
            phi = state[0]
            K = state[1 : 1 + self.n_prony_modes]
            gamma_acc = state[1 + self.n_prony_modes]

            # Strain decorrelation (use model's decorrelation form)
            if self._use_lorentzian:
                h_gamma = 1.0 / (1.0 + (gamma_acc / gamma_c) ** 2)
            else:
                h_gamma = np.exp(-((gamma_acc / gamma_c) ** 2))
            phi_advected = phi * h_gamma

            # Memory integral from Prony modes: g, tau are Prony-fit to the
            # m(t) time series itself (prony_decompose_memory), so the
            # standard/fixed-kernel Prony form applies below (no extra m(Φ)
            # factor -- matches the f12_volterra_flow_curve_rhs fix).
            memory_integral = np.sum(K)

            # MCT equation
            dphi_dt = -Gamma * (phi + memory_integral)

            # Prony mode evolution with memory form
            if use_full_memory:
                # Full two-time: mode-specific decorrelation
                gamma_mode = gamma_dot * np.asarray(tau)
                if self._use_lorentzian:
                    h_mode = 1.0 / (1.0 + (gamma_mode / gamma_c) ** 2)
                else:
                    h_mode = np.exp(-((gamma_mode / gamma_c) ** 2))
                dK_dt = -K / np.asarray(tau) + np.asarray(g) * h_mode * dphi_dt
            else:
                dK_dt = -K / np.asarray(tau) + np.asarray(g) * dphi_dt

            # Strain accumulation
            dgamma_dt = gamma_dot

            # Stress integrand: d(σ_integral)/dt = G_eff × γ̇ × Φ_adv²  (Fuchs & Cates 2002)
            dsigma_dt = G_eff * gamma_dot * phi_advected * phi_advected

            return np.concatenate([[dphi_dt], dK_dt, [dgamma_dt, dsigma_dt]])

        # Integrate ODE
        t_span = [0, t_max]
        sol = solve_ivp(rhs_numpy, t_span, state0, method="LSODA", rtol=1e-5, atol=1e-7)

        if not sol.success:
            # LSODA did not reach t_max (e.g. stiff Prony-mode dynamics deep
            # in the glass state). Retry with Radau (L-stable implicit RK),
            # the same fallback isotropic.py's Volterra solver uses for
            # stiff MCT dynamics, rather than silently reading the stress at
            # whatever time the failed integration stopped at.
            logger.warning(
                "F12 steady-state ODE (LSODA) did not converge at "
                "gamma_dot=%.3g (%s). Retrying with Radau.",
                gamma_dot,
                sol.message,
            )
            sol = solve_ivp(
                rhs_numpy, t_span, state0, method="Radau", rtol=1e-5, atol=1e-7
            )
            if not sol.success:
                raise RuntimeError(
                    f"F12 steady-state stress ODE failed to converge at "
                    f"gamma_dot={gamma_dot:.3g} with both LSODA and Radau: "
                    f"{sol.message}"
                )

        # Extract stress integral from final state
        sigma = sol.y[2 + self.n_prony_modes, -1]

        return float(sigma)

    def _predict_oscillation(
        self,
        omega: np.ndarray,
        return_components: bool = False,
        use_diffrax: bool | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Predict linear viscoelastic moduli G*(ω).

        Parameters
        ----------
        omega : np.ndarray
            Angular frequency (rad/s)
        return_components : bool, default False
            If True, return (G', G'') as shape (n, 2)

        Returns
        -------
        np.ndarray
            Complex modulus G* = G' + iG'' by default.
            If return_components=True, returns (n, 2) array [G', G''].
        """
        omega = np.asarray(omega)
        G_inf = self.parameters.get_value("G_inf")
        assert G_inf is not None

        # Ensure Prony modes are refined (not just bootstrap seed).
        # Without this, _compute_equilibrium_correlator uses crude bootstrap
        # modes → misses glass plateau → G'(ω) shows ω² instead of plateau.
        self._check_prony_cache()
        if self._prony_amplitudes is None:
            self.initialize_prony_modes(use_diffrax=use_diffrax)

        # Need equilibrium correlator over sufficient time range
        # Cover several periods of the slowest frequency AND the structural
        # relaxation: truncating G(t) before it has decayed leaves a spurious
        # boundary term (G'' < 0 at high omega when t_max = 100/omega << tau_alpha).
        omega_min = omega.min()
        t_max = max(100.0 / omega_min, 1.0e3)
        t = np.logspace(-4, np.log10(t_max), 2000)

        # Compute equilibrium correlator (uses refined Prony modes)
        phi_eq = np.array(
            self._compute_equilibrium_correlator(jnp.array(t), use_diffrax=use_diffrax)
        )

        # Compute G*(ω) via Fourier transform
        G_prime, G_double_prime = compute_complex_modulus_from_correlator(
            jnp.array(omega),
            jnp.array(t),
            jnp.array(phi_eq),
            G_inf,
        )

        G_prime = np.array(G_prime)
        G_double_prime = np.array(G_double_prime)

        if return_components:
            return np.column_stack([G_prime, G_double_prime])
        return G_prime + 1j * G_double_prime

    def _predict_startup(
        self,
        t: np.ndarray,
        gamma_dot: float = 1.0,
        use_diffrax: bool | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Predict stress growth in startup flow.

        Dispatches to the diffrax fast path when available, falling back
        to scipy on failure.
        """
        should_use_diffrax = use_diffrax if use_diffrax is not None else _HAS_DIFFRAX

        if should_use_diffrax and _HAS_DIFFRAX:
            return self._predict_startup_diffrax(t, gamma_dot)
        return self._predict_startup_scipy(t, gamma_dot=gamma_dot)

    def _predict_startup_diffrax(
        self,
        t: np.ndarray,
        gamma_dot: float,
    ) -> np.ndarray:
        """Fast startup-flow prediction using diffrax. Falls back to
        scipy (whole-call retry) if the diffrax solve fails."""
        t = np.asarray(t)

        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")
        gamma_c = self.parameters.get_value("gamma_c")
        G_inf = self.parameters.get_value("G_inf")

        assert v1 is not None
        assert v2 is not None
        assert Gamma is not None
        assert gamma_c is not None
        assert G_inf is not None

        self._check_prony_cache()
        if self._prony_amplitudes is None:
            self.initialize_prony_modes(use_diffrax=True)

        g = jnp.array(self._prony_amplitudes)
        tau = jnp.array(self._prony_times)

        sigma = solve_startup_trajectory(
            jnp.asarray(t),
            gamma_dot,
            v1,
            v2,
            Gamma,
            gamma_c,
            G_inf,
            g,
            tau,
            self.n_prony_modes,
            self._use_lorentzian,
            memory_form=self._memory_form,
        )

        sigma_arr = np.array(sigma)
        if np.any(np.isnan(sigma_arr)):
            return self._predict_startup_scipy(t, gamma_dot=gamma_dot)

        return sigma_arr

    def _predict_startup_scipy(
        self,
        t: np.ndarray,
        gamma_dot: float = 1.0,
        **kwargs,
    ) -> np.ndarray:
        """Predict stress growth in startup flow.

        Parameters
        ----------
        t : np.ndarray
            Time array (s)
        gamma_dot : float, default 1.0
            Applied shear rate (1/s)

        Returns
        -------
        np.ndarray
            Stress response σ(t) (Pa)
        """
        t = np.asarray(t)

        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")
        gamma_c = self.parameters.get_value("gamma_c")
        G_inf = self.parameters.get_value("G_inf")

        assert v1 is not None
        assert v2 is not None
        assert Gamma is not None
        assert gamma_c is not None
        assert G_inf is not None

        self._check_prony_cache()
        if self._prony_amplitudes is None:
            self.initialize_prony_modes(use_diffrax=False)

        assert self._prony_amplitudes is not None
        assert self._prony_times is not None
        g = jnp.array(self._prony_amplitudes)
        tau = jnp.array(self._prony_times)

        # Initial state: [Φ, K₁..K_n, γ, σ]
        state0 = np.zeros(3 + self.n_prony_modes)
        state0[0] = 1.0  # Φ(0) = 1
        state0[-2] = 0.0  # γ(0) = 0
        state0[-1] = 0.0  # σ(0) = 0

        def rhs_numpy(t_val, state):
            state_jax = jnp.array(state)
            deriv = f12_volterra_startup_rhs(
                state_jax,
                t_val,
                gamma_dot,
                v1,
                v2,
                Gamma,
                gamma_c,
                G_inf,
                g,
                tau,
                self.n_prony_modes,
                self._use_lorentzian,
                memory_form=self._memory_form,
            )
            return np.array(deriv)

        sol = solve_ivp(
            rhs_numpy,
            [0, t.max()],
            state0,
            t_eval=t,
            method="LSODA",
            rtol=1e-6,
            atol=1e-8,
        )

        # Extract stress
        sigma = sol.y[-1, :]

        return sigma

    def _predict_creep(
        self,
        t: np.ndarray,
        sigma_applied: float = 1.0,
        use_diffrax: bool | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Predict creep compliance J(t).

        Dispatches to the diffrax fast path when available, falling back
        to scipy on failure.
        """
        should_use_diffrax = use_diffrax if use_diffrax is not None else _HAS_DIFFRAX

        if should_use_diffrax and _HAS_DIFFRAX:
            return self._predict_creep_diffrax(t, sigma_applied)
        return self._predict_creep_scipy(t, sigma_applied=sigma_applied)

    def _predict_creep_diffrax(
        self,
        t: np.ndarray,
        sigma_applied: float,
    ) -> np.ndarray:
        """Fast creep prediction using diffrax. Falls back to scipy
        (whole-call retry) if the diffrax solve fails -- most likely of
        the 5 new sites to actually need this, since creep is the
        stiffest near the glass transition."""
        t = np.asarray(t)

        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")
        gamma_c = self.parameters.get_value("gamma_c")
        G_inf = self.parameters.get_value("G_inf")

        assert v1 is not None
        assert v2 is not None
        assert Gamma is not None
        assert gamma_c is not None
        assert G_inf is not None

        self._check_prony_cache()
        if self._prony_amplitudes is None:
            self.initialize_prony_modes(use_diffrax=True)

        g = jnp.array(self._prony_amplitudes)
        tau = jnp.array(self._prony_times)

        gamma = solve_creep_trajectory(
            jnp.asarray(t),
            sigma_applied,
            v1,
            v2,
            Gamma,
            gamma_c,
            G_inf,
            g,
            tau,
            self.n_prony_modes,
            self._use_lorentzian,
            memory_form=self._memory_form,
        )

        gamma_arr = np.array(gamma)
        if np.any(np.isnan(gamma_arr)):
            return self._predict_creep_scipy(t, sigma_applied=sigma_applied)

        return gamma_arr / sigma_applied

    def _predict_creep_scipy(
        self,
        t: np.ndarray,
        sigma_applied: float = 1.0,
        **kwargs,
    ) -> np.ndarray:
        """Predict creep compliance J(t).

        Parameters
        ----------
        t : np.ndarray
            Time array (s)
        sigma_applied : float, default 1.0
            Applied stress (Pa)

        Returns
        -------
        np.ndarray
            Creep compliance J(t) = γ(t)/σ₀ (1/Pa)
        """
        t = np.asarray(t)

        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")
        gamma_c = self.parameters.get_value("gamma_c")
        G_inf = self.parameters.get_value("G_inf")

        assert v1 is not None
        assert v2 is not None
        assert Gamma is not None
        assert gamma_c is not None
        assert G_inf is not None

        self._check_prony_cache()
        if self._prony_amplitudes is None:
            self.initialize_prony_modes(use_diffrax=False)

        assert self._prony_amplitudes is not None
        assert self._prony_times is not None
        g = jnp.array(self._prony_amplitudes)
        tau = jnp.array(self._prony_times)

        # Initial state: [Φ, K₁..K_n, γ, γ̇]
        # R10-SCH-001: correct creep IC.
        # At t=0⁺ there is an instantaneous elastic strain jump γ_e(0) = σ₀/G_inf
        # (the "elastic jump" in a Maxwell-type creep experiment).
        # The shear rate γ̇ starts at 0 — it evolves from the constraint equation.
        # Setting state0[-1] = sigma_applied/G_inf was assigning this elastic strain
        # to γ̇ instead of γ, giving a physically wrong initial condition.
        state0 = np.zeros(3 + self.n_prony_modes)
        state0[0] = 1.0  # Φ(0) = 1
        state0[-2] = sigma_applied / G_inf  # γ(0) = σ₀/G_inf (elastic jump)
        state0[-1] = 0.0  # γ̇(0) = 0 (rate starts from rest)

        def rhs_numpy(t_val, state):
            state_jax = jnp.array(state)
            deriv = f12_volterra_creep_rhs(
                state_jax,
                t_val,
                sigma_applied,
                v1,
                v2,
                Gamma,
                gamma_c,
                G_inf,
                g,
                tau,
                self.n_prony_modes,
                self._use_lorentzian,
                memory_form=self._memory_form,
            )
            return np.array(deriv)

        sol = solve_ivp(
            rhs_numpy,
            [0, t.max()],
            state0,
            t_eval=t,
            method="LSODA",
            rtol=1e-6,
            atol=1e-8,
        )

        # Extract strain and compute compliance
        gamma = sol.y[-2, :]
        J = gamma / sigma_applied

        return J

    def _predict_relaxation(
        self,
        t: np.ndarray,
        gamma_pre: float = 0.01,
        use_diffrax: bool | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Predict stress relaxation after flow cessation.

        Dispatches to the diffrax fast path when available, falling back
        to scipy on failure.
        """
        should_use_diffrax = use_diffrax if use_diffrax is not None else _HAS_DIFFRAX

        if should_use_diffrax and _HAS_DIFFRAX:
            return self._predict_relaxation_diffrax(t, gamma_pre)
        return self._predict_relaxation_scipy(t, gamma_pre=gamma_pre)

    def _predict_relaxation_diffrax(
        self,
        t: np.ndarray,
        gamma_pre: float,
    ) -> np.ndarray:
        """Fast relaxation prediction using diffrax. Falls back to scipy
        (whole-call retry) if the diffrax solve fails.

        Stress is reconstructed algebraically from the correlator
        trajectory (sigma = G_inf * gamma_pre * Phi**2), matching the
        scipy path exactly -- see solve_relaxation_trajectory's docstring
        for why this must not read an ODE-integrated sigma state.
        """
        t = np.asarray(t)

        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")
        gamma_c = self.parameters.get_value("gamma_c")
        G_inf = self.parameters.get_value("G_inf")

        assert v1 is not None
        assert v2 is not None
        assert Gamma is not None
        assert gamma_c is not None
        assert G_inf is not None

        self._check_prony_cache()
        if self._prony_amplitudes is None:
            self.initialize_prony_modes(use_diffrax=True)

        g = jnp.array(self._prony_amplitudes)
        tau = jnp.array(self._prony_times)

        phi = solve_relaxation_trajectory(
            jnp.asarray(t),
            gamma_pre,
            v1,
            v2,
            Gamma,
            gamma_c,
            G_inf,
            g,
            tau,
            self.n_prony_modes,
            self._use_lorentzian,
            memory_form=self._memory_form,
        )

        phi_arr = np.array(phi)
        if np.any(np.isnan(phi_arr)):
            return self._predict_relaxation_scipy(t, gamma_pre=gamma_pre)

        phi_clipped = np.clip(phi_arr, 0.0, 1.0)
        return G_inf * gamma_pre * phi_clipped * phi_clipped

    def _predict_relaxation_scipy(
        self,
        t: np.ndarray,
        gamma_pre: float = 0.01,
        **kwargs,
    ) -> np.ndarray:
        """Predict stress relaxation after flow cessation.

        Parameters
        ----------
        t : np.ndarray
            Time array (s) after stopping
        gamma_pre : float, default 0.01
            Pre-shear strain before relaxation

        Returns
        -------
        np.ndarray
            Relaxing stress σ(t) (Pa)
        """
        t = np.asarray(t)

        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")
        gamma_c = self.parameters.get_value("gamma_c")
        G_inf = self.parameters.get_value("G_inf")

        assert v1 is not None
        assert v2 is not None
        assert Gamma is not None
        assert gamma_c is not None
        assert G_inf is not None

        self._check_prony_cache()
        if self._prony_amplitudes is None:
            self.initialize_prony_modes(use_diffrax=False)

        assert self._prony_amplitudes is not None
        assert self._prony_times is not None
        g = jnp.array(self._prony_amplitudes)
        tau = jnp.array(self._prony_times)

        # Initial state after pre-shear: [Φ, K₁..K_n, σ]
        # h(γ_pre) represents the decorrelated correlator after an
        # instantaneous step strain γ_pre. The cage correlation is
        # partially destroyed by the applied strain, so Φ(0) = h(γ_pre)
        # rather than 1.0 — this is the standard MCT step-strain IC.
        if self._use_lorentzian:
            h_gamma = 1.0 / (1.0 + (gamma_pre / gamma_c) ** 2)
        else:
            h_gamma = np.exp(-((gamma_pre / gamma_c) ** 2))
        h_pre = h_gamma  # h(γ_pre): strain decorrelation at the pre-shear amplitude
        state0 = np.zeros(2 + self.n_prony_modes)
        state0[0] = h_pre  # Φ(0) = h(γ_pre) — decorrelated by step strain
        state0[1 + self.n_prony_modes] = (
            G_inf * gamma_pre * h_pre * h_pre
        )  # σ(0) = G_∞ γ_pre h²

        def rhs_numpy(t_val, state):
            state_jax = jnp.array(state)
            deriv = f12_volterra_relaxation_rhs(
                state_jax,
                t_val,
                gamma_pre,
                v1,
                v2,
                Gamma,
                gamma_c,
                G_inf,
                g,
                tau,
                self.n_prony_modes,
                self._use_lorentzian,
                memory_form=self._memory_form,
            )
            return np.array(deriv)

        sol = solve_ivp(
            rhs_numpy,
            [0, t.max()],
            state0,
            t_eval=t,
            method="LSODA",
            rtol=1e-6,
            atol=1e-8,
        )

        # Stress relaxation modulus: σ(t) = G_∞ γ_pre Φ(t)²  (Fuchs & Cates 2002).
        # Compute σ algebraically from the integrated correlator Φ = sol.y[0]
        # rather than reading the separately-integrated stress state sol.y[-1].
        #
        # Carrying σ as its own ODE state via dσ/dt = G_∞ γ_pre · 2Φ Φ̇ lets the
        # stress accumulate round-off independently of Φ, so it drifts to small
        # *negative* values once Φ → 0 at long times (observed σ(1000) ≈ -9e-3
        # for the fluid). That is unphysical: σ = G_∞ γ_pre Φ² ≥ 0 by
        # construction. The algebraic form is exact, strictly non-negative and
        # drift-free, and still recovers the IC σ(0) = G_∞ γ_pre h(γ_pre)²
        # because Φ(0) = h(γ_pre).
        #
        # Note: this schematic (finite-τ Prony) correlator does not sustain a
        # hard non-ergodic plateau — Φ decays slowly rather than freezing at
        # f_neq — so the glass "residual" is a slow decay, not a true plateau.
        # That is the model's accepted design (cf. test_glass_plateau_modulus,
        # which relaxes its plateau tolerance for the same reason).
        phi = np.clip(sol.y[0, :], 0.0, 1.0)
        sigma = G_inf * gamma_pre * phi * phi

        return sigma

    def _predict_laos(
        self,
        t: np.ndarray,
        gamma_0: float = 0.1,
        omega: float = 1.0,
        use_diffrax: bool | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Predict LAOS stress response.

        Dispatches to the diffrax fast path when available, falling back
        to scipy on failure.
        """
        should_use_diffrax = use_diffrax if use_diffrax is not None else _HAS_DIFFRAX

        if should_use_diffrax and _HAS_DIFFRAX:
            return self._predict_laos_diffrax(t, gamma_0, omega)
        return self._predict_laos_scipy(t, gamma_0=gamma_0, omega=omega)

    def _predict_laos_diffrax(
        self,
        t: np.ndarray,
        gamma_0: float,
        omega: float,
    ) -> np.ndarray:
        """Fast LAOS prediction using diffrax. Falls back to scipy
        (whole-call retry) if the diffrax solve fails."""
        t = np.asarray(t)

        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")
        gamma_c = self.parameters.get_value("gamma_c")
        G_inf = self.parameters.get_value("G_inf")

        assert v1 is not None
        assert v2 is not None
        assert Gamma is not None
        assert gamma_c is not None
        assert G_inf is not None

        self._check_prony_cache()
        if self._prony_amplitudes is None:
            self.initialize_prony_modes(use_diffrax=True)

        g = jnp.array(self._prony_amplitudes)
        tau = jnp.array(self._prony_times)

        sigma = solve_laos_trajectory(
            jnp.asarray(t),
            gamma_0,
            omega,
            v1,
            v2,
            Gamma,
            gamma_c,
            G_inf,
            g,
            tau,
            self.n_prony_modes,
            self._use_lorentzian,
            memory_form=self._memory_form,
        )

        sigma_arr = np.array(sigma)
        if np.any(np.isnan(sigma_arr)):
            return self._predict_laos_scipy(t, gamma_0=gamma_0, omega=omega)

        return sigma_arr

    def _predict_laos_scipy(
        self,
        t: np.ndarray,
        gamma_0: float = 0.1,
        omega: float = 1.0,
    ) -> np.ndarray:
        """Predict LAOS stress response using scipy.

        Parameters
        ----------
        t : np.ndarray
            Time array (s)
        gamma_0 : float, default 0.1
            Strain amplitude
        omega : float, default 1.0
            Angular frequency (rad/s)

        Returns
        -------
        np.ndarray
            Stress response σ(t) (Pa)
        """
        t = np.asarray(t)

        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")
        gamma_c = self.parameters.get_value("gamma_c")
        G_inf = self.parameters.get_value("G_inf")

        assert v1 is not None
        assert v2 is not None
        assert Gamma is not None
        assert gamma_c is not None
        assert G_inf is not None

        self._check_prony_cache()
        if self._prony_amplitudes is None:
            self.initialize_prony_modes(use_diffrax=False)

        # Lag-time relaxation modulus G(s) = G_inf Φ_eq(s)² as Prony modes
        # (same equilibrium G(t) that SAOS uses); σ = Σ σ_k.
        t_grid = np.concatenate(
            [[0.0], np.logspace(-4, np.log10(max(t.max(), 1e-3)), 600)]
        )
        phi_eq = np.asarray(
            self._compute_equilibrium_correlator_scipy(jnp.asarray(t_grid))
        )
        G_modes, rates = fit_laos_stress_modes(t_grid, phi_eq, G_inf, Gamma, omega)
        G_modes_j = jnp.asarray(G_modes)
        rates_j = jnp.asarray(rates)

        def rhs_numpy(t_val, state):
            return np.array(
                f12_volterra_laos_rhs(
                    jnp.asarray(state),
                    t_val,
                    gamma_0,
                    omega,
                    gamma_c,
                    G_modes_j,
                    rates_j,
                    self._use_lorentzian,
                )
            )

        sol = solve_ivp(
            rhs_numpy,
            [0, t.max()],
            np.zeros(len(rates)),
            t_eval=t,
            method="LSODA",
            rtol=1e-6,
            atol=1e-8,
            # Resolve the narrow h(gamma)^2 windows at strain zero crossings.
            max_step=float(laos_max_step(gamma_0, omega, gamma_c)),
        )

        return sol.y.sum(axis=0)

    def get_laos_harmonics(
        self,
        t: np.ndarray,
        gamma_0: float = 0.1,
        omega: float = 1.0,
        n_harmonics: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract Fourier harmonics from LAOS response.

        Parameters
        ----------
        t : np.ndarray
            Time array covering at least one full period
        gamma_0 : float
            Strain amplitude
        omega : float
            Angular frequency
        n_harmonics : int, default 5
            Number of odd harmonics to extract

        Returns
        -------
        sigma_prime_n : np.ndarray
            In-phase coefficients [σ'₁, σ'₃, σ'₅, ...]
        sigma_double_prime_n : np.ndarray
            Out-of-phase coefficients [σ''₁, σ''₃, σ''₅, ...]
        """
        # Compute LAOS response
        sigma = self._predict_laos(t, gamma_0=gamma_0, omega=omega)

        # Extract harmonics
        sigma_prime, sigma_double_prime = extract_laos_harmonics(
            jnp.array(t),
            jnp.array(sigma),
            omega,
            n_harmonics=n_harmonics,
        )

        return np.array(sigma_prime), np.array(sigma_double_prime)

    def model_function(
        self,
        X: np.ndarray,
        params: np.ndarray,
        test_mode: str | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Static model function for Bayesian inference.

        NOTE: Bayesian inference is not yet supported for ITT-MCT models.
        The Prony decomposition depends on parameters (v1, v2) and would need
        to be recomputed for each MCMC sample, which is computationally prohibitive.

        Use NLSQ fitting with bootstrap resampling for uncertainty quantification.

        Parameters
        ----------
        X : np.ndarray
            Independent variable
        params : np.ndarray
            Parameter array [v1, v2, Gamma, gamma_c, G_inf] in parameter order
        test_mode : str, optional
            Protocol type
        **kwargs
            Additional protocol-specific parameters

        Raises
        ------
        NotImplementedError
            Always raised - Bayesian inference not supported for ITT-MCT models
        """
        raise NotImplementedError(
            "Bayesian inference is not yet supported for ITT-MCT models. "
            "The model requires Prony decomposition that depends on parameters "
            "(v1, v2), making MCMC sampling computationally prohibitive. "
            "Use NLSQ fitting with bootstrap resampling for uncertainty quantification."
        )

    def precompile(
        self,
        test_mode: str = "relaxation",
        X=None,
        y=None,
        protocols: list[str] | str | None = None,
        **kwargs,
    ) -> float:
        """Pre-compile diffrax ODE solvers for fast subsequent calls.

        Triggers JIT compilation with dummy data so the first real prediction
        doesn't incur the compilation cost. Useful when predictable timing
        is important (e.g., in interactive applications or benchmarks).

        Parameters
        ----------
        X : array-like, optional
            Representative time array to warm the diffrax solvers with.
            When provided, its length is used for the dummy t_array
            passed to each warmed protocol's solve_X_trajectory, so the
            JIT trace matches the shape real predict()/fit() calls will
            actually use (SaveAt(ts=t_array) retraces on array length).
            When None (default), a fixed 5-point dummy array is used,
            matching today's flow-curve-only precompile() behavior.
        protocols : list[str] | str | None, default None
            Which protocols to warm beyond flow curve. None (default)
            preserves today's behavior -- flow curve only, zero change
            to existing callers' warm-up cost. Pass e.g.
            ["startup", "creep"] to opt into warming others, or "all" to
            warm every protocol. Valid names: "equilibrium_correlator",
            "startup", "creep", "relaxation", "laos".

        Returns
        -------
        float
            Total compilation time in seconds across all warmed
            protocols (0.0 if diffrax not available).

        Examples
        --------
        >>> model = ITTMCTSchematic(epsilon=0.05)
        >>> compile_time = model.precompile()
        >>> print(f"Compilation took {compile_time:.1f}s")
        >>> # Now flow curve predictions will be fast
        >>> sigma = model.predict(gamma_dot, test_mode='flow_curve')

        Notes
        -----
        First call to each protocol's diffrax path triggers JIT
        compilation, which can take tens of seconds. This method triggers
        that compilation upfront so later predict()/fit() calls are fast
        from the start.
        """
        if not _HAS_DIFFRAX:
            logger.warning("diffrax not available, precompilation skipped")
            return 0.0

        self._check_prony_cache()
        if self._prony_amplitudes is None:
            self.initialize_prony_modes()

        total_time = precompile_flow_curve_solver(
            n_modes=self.n_prony_modes,
            use_lorentzian=self._use_lorentzian,
            memory_form=self._memory_form,
        )

        all_protocols: tuple[str, ...] = (
            "equilibrium_correlator",
            "startup",
            "creep",
            "relaxation",
            "laos",
        )
        requested: tuple[str, ...]
        if protocols == "all":
            requested = all_protocols
        elif protocols is None:
            requested = ()
        elif isinstance(protocols, str):
            requested = (protocols,)
        else:
            requested = tuple(protocols)

        g = jnp.array(self._prony_amplitudes)
        tau = jnp.array(self._prony_times)
        t_dummy = jnp.logspace(-2, 1, 5) if X is None else jnp.asarray(X)
        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")
        gamma_c = self.parameters.get_value("gamma_c")
        G_inf = self.parameters.get_value("G_inf")
        assert v1 is not None
        assert v2 is not None
        assert Gamma is not None
        assert gamma_c is not None
        assert G_inf is not None

        for name in requested:
            start_time = time.time()
            if name == "equilibrium_correlator":
                result = solve_equilibrium_correlator_trajectory(
                    t_dummy, v1, v2, Gamma, g, tau, self.n_prony_modes
                )
            elif name == "startup":
                result = solve_startup_trajectory(
                    t_dummy,
                    1.0,
                    v1,
                    v2,
                    Gamma,
                    gamma_c,
                    G_inf,
                    g,
                    tau,
                    self.n_prony_modes,
                    self._use_lorentzian,
                    memory_form=self._memory_form,
                )
            elif name == "creep":
                result = solve_creep_trajectory(
                    t_dummy,
                    1.0,
                    v1,
                    v2,
                    Gamma,
                    gamma_c,
                    G_inf,
                    g,
                    tau,
                    self.n_prony_modes,
                    self._use_lorentzian,
                    memory_form=self._memory_form,
                )
            elif name == "relaxation":
                result = solve_relaxation_trajectory(
                    t_dummy,
                    0.01,
                    v1,
                    v2,
                    Gamma,
                    gamma_c,
                    G_inf,
                    g,
                    tau,
                    self.n_prony_modes,
                    self._use_lorentzian,
                    memory_form=self._memory_form,
                )
            elif name == "laos":
                result = solve_laos_trajectory(
                    t_dummy,
                    0.1,
                    1.0,
                    v1,
                    v2,
                    Gamma,
                    gamma_c,
                    G_inf,
                    g,
                    tau,
                    self.n_prony_modes,
                    self._use_lorentzian,
                    memory_form=self._memory_form,
                )
            else:
                raise ValueError(
                    f"Unknown protocol {name!r} for precompile(); expected one "
                    f"of {all_protocols}"
                )
            jax.block_until_ready(result)
            total_time += time.time() - start_time

        return total_time

    def _check_prony_cache(self) -> None:
        """Invalidate Prony cache if physics parameters changed.

        Tracks (v1, v2, Gamma) — when these change (e.g., during NLSQ),
        the Prony decomposition must be recomputed since the equilibrium
        correlator and memory kernel depend on these parameters.
        """
        v1 = self.parameters.get_value("v1")
        v2 = self.parameters.get_value("v2")
        Gamma = self.parameters.get_value("Gamma")
        current_hash = (v1, v2, Gamma)
        if (
            self._prony_param_hash is not None
            and current_hash != self._prony_param_hash
        ):
            self._prony_amplitudes = None
            self._prony_times = None
        self._prony_param_hash = current_hash

    @property
    def decorrelation_form(self) -> str:
        """Get the strain decorrelation function form."""
        return self._decorrelation_form

    @property
    def memory_form(self) -> str:
        """Get the memory kernel form.

        Returns
        -------
        str
            "simplified" for single decorrelation m(Φ) = h[γ_acc] × (v₁Φ + v₂Φ²)
            "full" for two-time decorrelation m(t,s,t₀) = h[γ(t,t₀)] × h[γ(t,s)] × (v₁Φ + v₂Φ²)
        """
        return self._memory_form

    @property
    def stress_form(self) -> str:
        """Get the stress computation form.

        Returns
        -------
        str
            "schematic" for σ = G_∞ × γ̇ × ∫ Φ² × h(γ) dt
            "microscopic" for σ = (k_BT/60π²) × ∫dk k⁴ [S'/S²]² Φ²
        """
        return self._stress_form

    def __repr__(self) -> str:
        """Return string representation."""
        info = self.get_glass_transition_info()
        state = "glass" if info["is_glass"] else "fluid"
        return (
            f"ITTMCTSchematic("
            f"ε={info['epsilon']:.3f} [{state}], "
            f"v₂={self.parameters.get_value('v2'):.2f}, "
            f"h(γ)={self._decorrelation_form}, "
            f"m={self._memory_form}, "
            f"σ={self._stress_form}, "
            f"G_inf={self.parameters.get_value('G_inf'):.2e} Pa)"
        )
