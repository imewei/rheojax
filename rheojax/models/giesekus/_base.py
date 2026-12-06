"""Base class for Giesekus nonlinear viscoelastic models.

This module provides `GiesekusBase`, the shared foundation for single-mode
and multi-mode Giesekus implementations.

Key Features
------------
- Parameter management with physical bounds
- Protocol dispatch for 6 experimental modes
- ODE integration infrastructure via diffrax
- Diagnostic methods for model validation

The Giesekus Constitutive Equation
----------------------------------
The model relates stress τ to deformation rate D through::

    τ + λ∇̂τ + (αλ/η_p)τ·τ = 2η_p D

where:
- λ is the relaxation time (s)
- α is the mobility factor (0 ≤ α ≤ 0.5)
- η_p is the polymer viscosity (Pa·s)
- ∇̂ denotes the upper-convected derivative

Physical Interpretation
-----------------------
- α = 0: Recovers Upper-Convected Maxwell (no shear-thinning)
- α > 0: Introduces anisotropic mobility → shear-thinning
- α = 0.5: Maximum physical anisotropy

References
----------
- Giesekus, H. (1982). J. Non-Newtonian Fluid Mech. 11, 69-109.
- Bird, R.B. et al. (1987). Dynamics of Polymeric Liquids, Vol. 1.
"""

from __future__ import annotations

import logging
from abc import abstractmethod
from typing import Literal

import numpy as np

from rheojax.core.base import BaseModel
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.parameters import ParameterSet

jax, jnp = safe_import_jax()

logger = logging.getLogger(__name__)


def _protocol_origin(t):
    """Protocol start time: 0 (or t[0] if negative), never the first sample.

    Raises ValueError for concrete (non-traced) unsorted ``t``.
    """
    if not isinstance(t, jax.core.Tracer):
        t_np = np.asarray(t)
        if t_np.size > 1 and np.any(np.diff(t_np) < 0):
            raise ValueError("time array must be sorted in ascending order")
    return jnp.minimum(t[0], 0.0)


def _stiff_creep_solver():
    """Kvaerno5 + exact-Jacobian Newton: creep with eta_s ~ 0 is stiff
    (Tsit5 exhausts max_steps beyond ~30*lambda) and the default chord root
    finder breaks reverse-mode gradients. Same solver as the TNT creep
    (Kelley step-size termination, see
    ``rheojax.models.tnt._kernels.stiff_creep_solver``)."""
    from rheojax.models.tnt._kernels import stiff_creep_solver

    return stiff_creep_solver()


# Protocol type alias
GiesekusProtocol = Literal[
    "flow_curve",
    "oscillation",
    "startup",
    "relaxation",
    "creep",
    "laos",
]


class GiesekusBase(BaseModel):
    """Base class for Giesekus viscoelastic models.

    Implements shared parameter management, protocol dispatch, and
    utility methods for single-mode and multi-mode variants.

    The Giesekus model is a nonlinear differential constitutive equation
    that extends the Upper-Convected Maxwell model with a quadratic
    stress term representing anisotropic molecular mobility.

    Attributes
    ----------
    parameters : ParameterSet
        Model parameters for fitting
    _test_mode : str or None
        Current test mode/protocol
    _trajectory : dict or None
        Internal storage for ODE trajectories (debugging)

    Notes
    -----
    The mobility factor α controls shear-thinning behavior:

    - α = 0: No shear-thinning (UCM limit)
    - α = 0.5: Maximum shear-thinning

    In the zero-shear (Wi → 0) limit only, N₂/N₁ → -α/2, giving an
    approximate experimental route to determine α from normal stress
    measurements taken at low shear rate. At finite/high Wi the true
    ratio deviates strongly toward zero (see
    ``giesekus_steady_normal_stresses`` for the exact, Wi-dependent
    calculation) and -α/2 should not be used to back out α from data
    taken at appreciable shear rates.
    """

    def __init__(self):
        """Initialize Giesekus base model."""
        super().__init__()

        self._setup_parameters()

        # Internal storage for trajectories
        self._trajectory: dict[str, np.ndarray] | None = None

        # Protocol-specific inputs
        self._gamma_dot_applied: float | None = None
        self._sigma_applied: float | None = None
        self._gamma_0: float | None = None
        self._omega_laos: float | None = None

    def _setup_parameters(self):
        """Initialize ParameterSet with Giesekus parameters.

        The Giesekus model has 4 parameters:

        1. η_p (eta_p): Polymer viscosity
           - Units: Pa·s
           - Typical range: 10 - 10,000 Pa·s for polymer melts
           - Physical meaning: Zero-shear polymer contribution to viscosity

        2. λ (lambda_1): Relaxation time
           - Units: s
           - Typical range: 0.01 - 100 s
           - Physical meaning: Characteristic time for stress relaxation

        3. α (alpha): Mobility factor
           - Units: dimensionless
           - Range: 0 ≤ α ≤ 0.5
           - Physical meaning: Degree of anisotropic molecular drag

        4. η_s (eta_s): Solvent viscosity
           - Units: Pa·s
           - Typical range: 0 - 100 Pa·s
           - Physical meaning: Newtonian solvent contribution
        """
        self.parameters = ParameterSet()

        # Polymer viscosity — upper bound 1e10 accommodates high-MW
        # polymer melts where η_p routinely exceeds 1e6 Pa·s.
        self.parameters.add(
            name="eta_p",
            value=100.0,
            bounds=(1e-3, 1e10),
            units="Pa·s",
            description="Polymer viscosity (zero-shear polymer contribution)",
        )

        # Relaxation time
        self.parameters.add(
            name="lambda_1",
            value=1.0,
            bounds=(1e-6, 1e4),
            units="s",
            description="Relaxation time",
        )

        # Mobility factor
        self.parameters.add(
            name="alpha",
            value=0.3,
            bounds=(0.0, 0.5),
            units="dimensionless",
            description="Mobility factor (0=UCM, 0.5=max anisotropy)",
        )

        # Solvent viscosity
        self.parameters.add(
            name="eta_s",
            value=0.0,
            bounds=(0.0, 1e4),
            units="Pa·s",
            description="Solvent viscosity (Newtonian contribution)",
        )

        # Cole-Cole spectral broadening (SAOS only).
        # β = 1 → standard Maxwell (default, backward compatible).
        # β < 1 → broadened relaxation spectrum, allowing a single mode
        # to capture data spanning multiple decades.  Inert for all
        # nonlinear protocols (flow_curve, startup, creep, LAOS) where
        # the full Giesekus ODE is solved.
        self.parameters.add(
            name="beta_cc",
            value=1.0,
            bounds=(0.1, 1.0),
            units="dimensionless",
            description="Cole-Cole broadening exponent (1=Maxwell, <1=broader)",
        )

    # =========================================================================
    # Property Accessors
    # =========================================================================

    @property
    def eta_p(self) -> float:
        """Get polymer viscosity η_p (Pa·s)."""
        val = self.parameters.get_value("eta_p")
        assert val is not None
        return float(val)

    @property
    def lambda_1(self) -> float:
        """Get relaxation time λ (s)."""
        val = self.parameters.get_value("lambda_1")
        assert val is not None
        return float(val)

    @property
    def alpha(self) -> float:
        """Get mobility factor α (dimensionless)."""
        val = self.parameters.get_value("alpha")
        assert val is not None
        return float(val)

    @property
    def eta_s(self) -> float:
        """Get solvent viscosity η_s (Pa·s)."""
        val = self.parameters.get_value("eta_s")
        assert val is not None
        return float(val)

    @property
    def eta_0(self) -> float:
        """Get zero-shear viscosity η₀ = η_p + η_s (Pa·s)."""
        return self.eta_p + self.eta_s

    @property
    def G(self) -> float:
        """Get elastic modulus G = η_p/λ (Pa)."""
        return self.eta_p / self.lambda_1

    @property
    def relaxation_time(self) -> float:
        """Get relaxation time λ (s). Alias for lambda_1."""
        return self.lambda_1

    # =========================================================================
    # Dimensionless Numbers
    # =========================================================================

    def weissenberg_number(self, gamma_dot: float) -> float:
        """Compute Weissenberg number Wi = λ·γ̇.

        The Weissenberg number characterizes the degree of nonlinearity
        in steady shear flow.

        Parameters
        ----------
        gamma_dot : float
            Shear rate (1/s)

        Returns
        -------
        float
            Weissenberg number (dimensionless)
        """
        return self.lambda_1 * abs(gamma_dot)

    def deborah_number(self, omega: float) -> float:
        """Compute Deborah number De = λ·ω.

        The Deborah number characterizes the relative importance of
        elastic vs viscous effects in oscillatory flow.

        Parameters
        ----------
        omega : float
            Angular frequency (rad/s)

        Returns
        -------
        float
            Deborah number (dimensionless)
        """
        return self.lambda_1 * omega

    # =========================================================================
    # Diagnostic Methods
    # =========================================================================

    def get_normal_stress_ratio(self) -> float:
        """Get zero-shear-limit N₂/N₁ ratio.

        For the Giesekus model, the ratio of second to first normal
        stress difference approaches, in the zero-shear (Wi → 0)
        limit only::

            N₂/N₁ → -α/2

        This limit provides an approximate route to determine α from
        normal stress measurements taken at low shear rate. At
        finite/high Wi the true ratio deviates strongly toward zero,
        so this constant value must NOT be used to interpret data
        taken at any appreciable shear rate. For the exact,
        Wi-dependent ratio, compute N1/N2 directly from
        ``giesekus_steady_normal_stresses`` at the Wi of interest.

        Returns
        -------
        float
            Zero-shear-limit N₂/N₁ ratio (negative, between -0.25 and 0)
        """
        return -self.alpha / 2.0

    def get_critical_weissenberg(self) -> float:
        """Get characteristic Weissenberg number for onset of shear-thinning.

        The transition from Newtonian to shear-thinning behavior occurs
        roughly when Wi ≈ 1. For the Giesekus model, the precise onset
        depends on α.

        Returns
        -------
        float
            Approximate Wi for shear-thinning onset
        """
        # Onset scales as 1/sqrt(α) for small α.
        # Use jnp.maximum for gradient safety (safe under AD if ever traced).
        return jnp.where(
            self.alpha > 1e-6,
            1.0 / jnp.sqrt(jnp.maximum(self.alpha, 1e-30)),
            jnp.inf,
        )

    def is_ucm_limit(self, tol: float = 1e-6) -> bool:
        """Check if model is effectively at UCM limit (α ≈ 0).

        Parameters
        ----------
        tol : float, default 1e-6
            Tolerance for α comparison

        Returns
        -------
        bool
            True if α < tol (effectively UCM)
        """
        return self.alpha < tol

    # =========================================================================
    # Parameter Dictionary Methods
    # =========================================================================

    def get_parameter_dict(self) -> dict[str, float]:
        """Get all parameters as a dictionary.

        Returns
        -------
        dict[str, float]
            Dictionary of parameter name → value
        """
        return {
            "eta_p": self.eta_p,
            "lambda_1": self.lambda_1,
            "alpha": self.alpha,
            "eta_s": self.eta_s,
        }

    def set_parameter_dict(self, params: dict[str, float]) -> None:
        """Set parameters from a dictionary.

        Parameters
        ----------
        params : dict[str, float]
            Dictionary of parameter name → value
        """
        for name, value in params.items():
            if name in self.parameters.keys():
                self.parameters.set_value(name, value)

    # =========================================================================
    # Initialization Helpers
    # =========================================================================

    def initialize_from_saos(
        self,
        omega: np.ndarray,
        G_prime: np.ndarray,
        G_double_prime: np.ndarray,
    ) -> None:
        """Initialize parameters from SAOS data.

        Uses the crossover frequency and modulus to estimate λ and η_p,
        and tightens ``lambda_1`` bounds to the data frequency window so
        the crossover stays visible.  Without this, the Cole-Cole
        broadening (``beta_cc < 1``) allows a degenerate solution where
        λ → 0, β → 0.27, G₀ → ∞ — effectively a power-law fit that is
        mathematically optimal but physically meaningless.

        Parameters
        ----------
        omega : np.ndarray
            Angular frequency array (rad/s)
        G_prime : np.ndarray
            Storage modulus G' (Pa)
        G_double_prime : np.ndarray
            Loss modulus G'' (Pa)
        """
        omega = np.asarray(omega)
        G_prime = np.asarray(G_prime)
        G_double_prime = np.asarray(G_double_prime)

        # Find crossover (G' ≈ G'')
        diff = np.abs(G_prime - G_double_prime)
        crossover_idx = np.argmin(diff)

        omega_c = omega[crossover_idx]
        G_c = (G_prime[crossover_idx] + G_double_prime[crossover_idx]) / 2

        # At crossover: ω_c·λ = 1
        lambda_est = 1.0 / omega_c

        # At crossover: G_c ≈ G/2 = η_p/(2λ)
        eta_p_est = 2.0 * G_c * lambda_est

        # Estimate solvent viscosity from high-frequency G''
        # G'' → η_s·ω as ω → ∞
        if len(omega) > 1:
            high_freq_idx = np.argmax(omega)
            eta_s_est = G_double_prime[high_freq_idx] / omega[high_freq_idx]
            eta_s_est = max(
                0.0, eta_s_est - eta_p_est / (1 + omega[-1] ** 2 * lambda_est**2)
            )
        else:
            eta_s_est = 0.0

        # Clip to actual parameter bounds (not hardcoded limits)
        def _clip_to_bounds(name: str, val: float) -> float:
            b = self.parameters[name].bounds
            lo = b[0] if b else -np.inf
            hi = b[1] if b else np.inf
            return float(np.clip(val, lo, hi))

        self.parameters.set_value("lambda_1", _clip_to_bounds("lambda_1", lambda_est))
        self.parameters.set_value("eta_p", _clip_to_bounds("eta_p", eta_p_est))
        self.parameters.set_value("eta_s", _clip_to_bounds("eta_s", eta_s_est))

        # Note: we do NOT tighten lambda_1 bounds here.  For broadband
        # data (e.g. PS145 spanning 4.5 decades), the Cole-Cole optimizer
        # legitimately drives λ → 0 so the entire data range sits in the
        # power-law pre-crossover zone G' ∝ ω^(2β).  Constraining λ to
        # the data window forces a plateau that the data doesn't have,
        # worsening the fit.  The degenerate parameterization (λ→0,
        # β≈0.27) IS the best single-mode Cole-Cole fit for this data
        # shape — the multi-mode model is the proper solution.

        logger.debug(
            f"SAOS initialization: λ={lambda_est:.3e} s, "
            f"η_p={eta_p_est:.3e} Pa·s, η_s={eta_s_est:.3e} Pa·s"
        )

    def initialize_from_flow_curve(
        self,
        gamma_dot: np.ndarray,
        eta: np.ndarray,
    ) -> None:
        """Initialize parameters from viscosity vs shear rate data.

        Uses the zero-shear plateau and shear-thinning onset to estimate
        parameters.

        Parameters
        ----------
        gamma_dot : np.ndarray
            Shear rate array (1/s)
        eta : np.ndarray
            Viscosity array (Pa·s)
        """
        gamma_dot = np.asarray(gamma_dot)
        eta = np.asarray(eta)

        # Sort by shear rate
        sort_idx = np.argsort(gamma_dot)
        gamma_dot = gamma_dot[sort_idx]
        eta = eta[sort_idx]

        # Zero-shear viscosity from low-rate plateau
        eta_0_est = eta[0]

        # Find shear-thinning onset (where η drops to 90% of η₀)
        thinning_idx = np.where(eta < 0.9 * eta_0_est)[0]
        if len(thinning_idx) > 0:
            gamma_dot_c = gamma_dot[thinning_idx[0]]
            lambda_est = 1.0 / gamma_dot_c
        else:
            # No thinning observed, estimate from highest rate
            lambda_est = 0.1 / gamma_dot[-1]

        # Estimate α from the high-Wi shear-stress plateau.
        # As Wi → ∞, the Giesekus polymer shear stress saturates to
        # sigma -> (eta_p/lambda) * sqrt((1-alpha)/alpha) (from the model's
        # own steady-state equations: s_yy -> -1, then s_xy = Wi*f ->
        # sqrt((1-alpha)/alpha); NOT the eta_p/(2*alpha*lambda) plateau used
        # previously, which is only exact at alpha=0.5). Inverting
        # P = sigma_plateau*lambda/eta_p = sqrt((1-alpha)/alpha) gives
        # alpha = 1/(P^2+1) = eta_p^2/(sigma_plateau^2*lambda^2+eta_p^2). Use
        # the highest-rate data point as a proxy for that plateau.
        sigma_plateau_est = eta[-1] * gamma_dot[-1]
        if sigma_plateau_est > 1e-30 and lambda_est > 1e-30:
            alpha_est = np.clip(
                eta_0_est**2 / (sigma_plateau_est**2 * lambda_est**2 + eta_0_est**2),
                0.0,
                0.5,
            )
        else:
            alpha_est = 0.3  # Default

        # Set parameters
        self.parameters.set_value("lambda_1", np.clip(lambda_est, 1e-6, 1e4))
        self.parameters.set_value("eta_p", np.clip(eta_0_est, 1e-3, 1e6))
        self.parameters.set_value("alpha", alpha_est)

        logger.debug(
            f"Flow curve initialization: λ={lambda_est:.3e} s, "
            f"η_p={eta_0_est:.3e} Pa·s, α={alpha_est:.3f}"
        )

    # =========================================================================
    # ODE Integration Utilities
    # =========================================================================

    def _get_ode_solver_settings(
        self,
        t_span: tuple[float, float],
        rtol: float = 1e-6,
        atol: float = 1e-8,
        max_steps: int = 10000,
    ) -> dict:
        """Get default ODE solver settings for diffrax.

        Parameters
        ----------
        t_span : tuple[float, float]
            Time span (t_start, t_end)
        rtol : float, default 1e-6
            Relative tolerance
        atol : float, default 1e-8
            Absolute tolerance
        max_steps : int, default 10000
            Maximum number of steps

        Returns
        -------
        dict
            Settings dictionary for diffrax solver
        """
        return {
            "t0": t_span[0],
            "t1": t_span[1],
            "rtol": rtol,
            "atol": atol,
            "max_steps": max_steps,
        }

    def _get_initial_stress_state(
        self,
        protocol: str,
        gamma_dot: float | None = None,
    ) -> jnp.ndarray:
        """Get initial stress state for ODE integration.

        Parameters
        ----------
        protocol : str
            Protocol name ('startup', 'relaxation', 'creep', 'laos')
        gamma_dot : float, optional
            Shear rate for relaxation (to set steady-state initial condition)

        Returns
        -------
        jnp.ndarray
            Initial state vector [τ_xx, τ_yy, τ_xy, τ_zz]
        """
        if protocol == "startup" or protocol == "laos":
            # Start from rest
            return jnp.zeros(4, dtype=jnp.float64)

        elif protocol == "relaxation" and gamma_dot is not None:
            # Start from steady state at given shear rate. Pass eta_s=0.0
            # (matching single_mode.py's _simulate_relaxation_internal /
            # simulate_relaxation): the relaxation ODE only evolves the
            # polymer stress, and the solvent contribution eta_s*gamma_dot
            # vanishes instantly at cessation of flow, so it must not be
            # baked into this initial condition.
            from rheojax.models.giesekus._kernels import (
                giesekus_steady_stress_components,
            )

            tau_xx, tau_yy, tau_xy, tau_zz = giesekus_steady_stress_components(
                gamma_dot, self.eta_p, self.lambda_1, self.alpha, 0.0
            )
            return jnp.array([tau_xx, tau_yy, tau_xy, tau_zz], dtype=jnp.float64)

        elif protocol == "creep":
            # Start from rest (5-element state with strain)
            return jnp.zeros(5, dtype=jnp.float64)

        else:
            return jnp.zeros(4, dtype=jnp.float64)

    # =========================================================================
    # Abstract Methods (to be implemented by subclasses)
    # =========================================================================

    @abstractmethod
    def _fit(self, x, y, **kwargs):
        """Fit model to data. Must be implemented by subclasses."""
        raise NotImplementedError

    @abstractmethod
    def _predict(self, x, **kwargs):
        """Predict response. Must be implemented by subclasses."""
        raise NotImplementedError

    # =========================================================================
    # String Representation
    # =========================================================================

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"{self.__class__.__name__}("
            f"η_p={self.eta_p:.2e} Pa·s, "
            f"λ={self.lambda_1:.2e} s, "
            f"α={self.alpha:.3f}, "
            f"η_s={self.eta_s:.2e} Pa·s)"
        )
