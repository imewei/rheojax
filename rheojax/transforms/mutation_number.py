"""Mutation number analysis for relaxation data.

This module calculates the mutation number (Δ) from relaxation modulus data
to quantify the degree of time-dependence in viscoelastic materials.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, get_args

import numpy as np

from rheojax.core.base import BaseTransform
from rheojax.core.data import RheoData
from rheojax.core.inventory import TransformType
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.registry import TransformRegistry
from rheojax.core.test_modes import TestMode, detect_test_mode
from rheojax.logging import get_logger

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()

# Module logger
logger = get_logger(__name__)

if TYPE_CHECKING:
    from jax import Array


IntegrationMethod = Literal["trapz", "simpson", "cumulative"]


@TransformRegistry.register("mutation_number", type=TransformType.ANALYSIS)
class MutationNumber(BaseTransform):
    """Calculate mutation number from relaxation modulus data.

    The mutation number (Δ) is a dimensionless parameter that quantifies
    how quickly a viscoelastic material relaxes. It is defined as:

        Δ = ∫[0 to ∞] G(t) dt / (G(0) × τ_avg)

    where:
    - G(t) is the relaxation modulus
    - G(0) is the initial modulus
    - τ_avg is the average relaxation time

    The mutation number ranges from:
    - Δ → 0: Elastic solid (no relaxation)
    - Δ → 1: Viscous fluid (complete relaxation)

    For practical calculations with finite time data:
        Δ = ∫G(t)dt / (G(0) × τ_avg)
        where τ_avg = ∫G(t)dt / G(0)

    This simplifies to:
        Δ = [∫G(t)dt]² / [G(0) × ∫t×G(t)dt]

    Parameters
    ----------
    integration_method : IntegrationMethod, default='trapz'
        Numerical integration method: 'trapz', 'simpson', or 'cumulative'
    extrapolate : bool, default=False
        Whether to extrapolate to infinite time
    extrapolation_model : str, default='exponential'
        Model for extrapolation: 'exponential', 'powerlaw'

    Examples
    --------
    >>> from rheojax.core.data import RheoData
    >>> from rheojax.transforms.mutation_number import MutationNumber
    >>>
    >>> # Create relaxation data
    >>> t = jnp.linspace(0, 100, 1000)
    >>> G_t = 1000 * jnp.exp(-t/10.0)  # Exponential relaxation
    >>> data = RheoData(x=t, y=G_t, domain='time',
    ...                 metadata={'test_mode': 'relaxation'})
    >>>
    >>> # Calculate mutation number
    >>> mutation = MutationNumber(integration_method='trapz')
    >>> delta = mutation.calculate(data)
    >>> print(f"Mutation number: {delta:.4f}")
    """

    def __init__(
        self,
        integration_method: IntegrationMethod = "trapz",
        extrapolate: bool = False,
        extrapolation_model: str = "exponential",
    ):
        """Initialize Mutation Number transform.

        Parameters
        ----------
        integration_method : IntegrationMethod
            Numerical integration method
        extrapolate : bool
            Whether to extrapolate to infinite time
        extrapolation_model : str
            Model for extrapolation
        """
        super().__init__()
        # "power_law" is what saved GUI configs hold.
        if extrapolation_model == "power_law":
            extrapolation_model = "powerlaw"
        # Checked here because _apply_extrapolation() treats a ValueError as a
        # failed tail fit and carries on without the tail.
        if integration_method not in get_args(IntegrationMethod):
            raise ValueError(f"Unknown integration method: {integration_method}")
        if extrapolate and extrapolation_model not in ("exponential", "powerlaw"):
            raise ValueError(
                f"Unknown extrapolation model: {extrapolation_model!r} "
                "(use 'exponential' or 'powerlaw')"
            )
        self.integration_method = integration_method
        self.extrapolate = extrapolate
        self.extrapolation_model = extrapolation_model

    def _integrate(self, x, y) -> float:
        """Perform numerical integration.

        Parameters
        ----------
        x : jnp.ndarray
            Independent variable
        y : jnp.ndarray
            Dependent variable to integrate

        Returns
        -------
        float
            Integral value
        """
        logger.debug(
            "Performing numerical integration",
            method=self.integration_method,
            n_points=len(x),
        )

        # R7-MUT-004: trapz/simpson assume x is sorted/monotonically
        # increasing. Sort (x, y) together so out-of-order time samples
        # produce the correct integral instead of a silently wrong one.
        x = jnp.asarray(x)
        y = jnp.asarray(y)
        sort_idx = jnp.argsort(x)
        x = x[sort_idx]
        y = y[sort_idx]

        if self.integration_method == "trapz":
            # Use trapezoidal rule
            from jax.scipy.integrate import trapezoid

            return float(trapezoid(y, x))
        elif self.integration_method == "simpson":
            # Simpson's rule requires odd number of points
            # Use scipy simpson
            from scipy.integrate import simpson

            x_np = np.array(x) if isinstance(x, jnp.ndarray) else x
            y_np = np.array(y) if isinstance(y, jnp.ndarray) else y
            return float(simpson(y_np, x_np))
        elif self.integration_method == "cumulative":
            # A cumulative (running-sum) trapezoidal integral's final value is
            # mathematically identical to the plain trapezoidal total, so no
            # distinct algorithm exists for this option within this API
            # (which returns a single scalar, not the running array). Rather
            # than silently substituting 'trapz' behavior, make the
            # unimplemented option fail loudly.
            raise NotImplementedError(
                "integration_method='cumulative' is not implemented; use "
                "'trapz' or 'simpson' instead."
            )
        else:
            logger.error(  # type: ignore[unreachable]
                "Unknown integration method",
                method=self.integration_method,
            )
            raise ValueError(f"Unknown integration method: {self.integration_method}")

    def _fit_tail(self, t, G_t) -> tuple[float, float]:
        """Fit the configured decay model to the last samples of G(t).

        Both tail integrals use this single fit so they describe the same
        extrapolated curve. Returns ``(A, k)`` where ``G(t) = A exp(-t / k)``
        for the exponential model (``k`` = tau) and ``G(t) = A t**(-k)`` for
        the power-law model (``k`` = n).
        """
        # n_fit >= 1: for len(t) < 4, len(t)//4 == 0 and t[-0:] would return
        # the FULL array (negative-index wrapping) instead of the tail.
        n_fit = max(1, min(10, len(t) // 4))
        t_fit = t[-n_fit:]
        G_fit = G_t[-n_fit:]
        log_G = jnp.log(jnp.maximum(G_fit, 1e-10))
        log_G_mean = jnp.mean(log_G)

        if self.extrapolation_model == "exponential":
            # ln(G) = ln(A) - t/tau
            t_mean = jnp.mean(t_fit)
            denom = jnp.sum((t_fit - t_mean) ** 2)
            slope = jnp.where(
                denom > 1e-30,
                jnp.sum((t_fit - t_mean) * (log_G - log_G_mean)) / denom,
                0.0,
            )
            A = jnp.exp(log_G_mean - slope * t_mean)
            # A non-decaying tail (slope >= 0) cannot be extrapolated.
            tau = jnp.where(slope < -1e-20, -1.0 / slope, jnp.inf)
            return float(A), float(tau)

        if self.extrapolation_model == "powerlaw":
            # ln(G) = ln(A) - n ln(t)
            log_t = jnp.log(jnp.maximum(t_fit, 1e-30))
            log_t_mean = jnp.mean(log_t)
            denom = jnp.sum((log_t - log_t_mean) ** 2)
            n = jnp.where(
                denom > 1e-30,
                -jnp.sum((log_t - log_t_mean) * (log_G - log_G_mean)) / denom,
                0.0,
            )
            return float(jnp.exp(log_G_mean + n * log_t_mean)), float(n)

        raise ValueError(f"Unknown extrapolation model: {self.extrapolation_model}")

    def _extrapolate_tail(self, t, G_t) -> float:
        """Extrapolated ``integral_{t_max}^{inf} G dt`` (0 if not extrapolable)."""
        A, k = self._fit_tail(t, G_t)
        t_max = float(t[-1])
        if self.extrapolation_model == "exponential":
            if not np.isfinite(k):
                return 0.0
            return float(A * k * np.exp(-t_max / k))
        # Power law converges only for n > 1.
        return float(A / (k - 1) * t_max ** (1 - k)) if k > 1 else 0.0

    def _validate_and_prepare_data(self, rheo_data: RheoData) -> tuple:
        """Validate relaxation data and prepare arrays.

        Parameters
        ----------
        rheo_data : RheoData
            Relaxation modulus data

        Returns
        -------
        tuple
            (t, G_t, G_0) - time array, modulus array, initial modulus

        Raises
        ------
        ValueError
            If data is not valid relaxation data
        """
        logger.debug("Validating and preparing relaxation data")

        # A complex G(t) is documented to be reduced to its real part, so the
        # protocol is judged on that part (complex data alone reads as SAOS).
        probe = rheo_data
        if np.iscomplexobj(np.asarray(rheo_data.y)):
            probe = RheoData(
                x=rheo_data.x,
                y=np.real(np.asarray(rheo_data.y)),
                domain=rheo_data.domain,
                x_units=rheo_data.x_units,
                y_units=rheo_data.y_units,
                initial_test_mode=getattr(rheo_data, "_explicit_test_mode", None),
                metadata=dict(rheo_data.metadata),
            )
        mode = detect_test_mode(probe)
        if mode != TestMode.RELAXATION:
            logger.error(
                "Invalid test mode for mutation number",
                expected="RELAXATION",
                got=str(mode),
            )
            raise ValueError(
                f"Mutation number requires RELAXATION data, got {mode}. "
                f"Ensure data is monotonically decreasing in time domain."
            )

        t = rheo_data.x
        G_t = rheo_data.y

        logger.debug(
            "Data extracted",
            data_points=len(t),  # type: ignore[arg-type]
            time_range=(float(t[0]), float(t[-1])),  # type: ignore[index]
        )

        # Convert to JAX arrays
        if not isinstance(t, jnp.ndarray):
            t = jnp.array(t)
        if not isinstance(G_t, jnp.ndarray):
            G_t = jnp.array(G_t)

        # Sort (t, G_t) together once, here, so every downstream consumer
        # (G_0, equilibrium-tail estimation, extrapolation, integration)
        # agrees on chronological order instead of each reordering — or
        # not reordering — independently.
        sort_idx = jnp.argsort(t)
        t = t[sort_idx]
        G_t = G_t[sort_idx]

        # Handle complex data
        if jnp.iscomplexobj(G_t):
            logger.debug("Converting complex modulus to real part")
            G_t = jnp.real(G_t)

        G_0 = G_t[0]
        if G_0 <= 0:
            logger.error("Initial modulus is not positive", G_0=float(G_0))
            raise ValueError("Initial modulus G(0) must be positive")

        logger.debug("Initial modulus extracted", G_0=float(G_0))

        return t, G_t, G_0

    def _estimate_equilibrium_modulus(self, G_t: Array) -> float:
        """Estimate equilibrium modulus from tail of data.

        Parameters
        ----------
        G_t : jnp.ndarray
            Relaxation modulus data

        Returns
        -------
        float
            Estimated equilibrium modulus G_eq
        """
        # T-15: Clamp n_tail to valid range for short arrays
        n_tail = min(max(1, len(G_t) // 10), len(G_t))
        return float(jnp.mean(G_t[-n_tail:]))

    def _tail_has_plateau(self, t: Array, G_t: Array) -> bool:
        """Return True when the tail of G(t) has levelled off.

        The tail window (last 10 % of samples, at least 2) is regressed
        linearly. The curve is treated as still decaying when the fitted drop
        across the window exceeds 2 % of the window mean. A tail below 0.1 %
        of G(0) is treated as plateaued: it is negligible either way.
        """
        n = len(G_t)
        n_tail = min(max(2, n // 10), n)
        if n_tail < 2:
            return True
        tw = jnp.asarray(t[-n_tail:])
        Gw = jnp.asarray(G_t[-n_tail:])
        level = float(jnp.mean(Gw))
        if level <= 1e-3 * float(G_t[0]):
            return True
        span = float(tw[-1] - tw[0])
        denom = float(jnp.sum((tw - jnp.mean(tw)) ** 2))
        if span <= 0 or denom <= 0:
            return True
        slope = float(jnp.sum((tw - jnp.mean(tw)) * (Gw - level)) / denom)
        return -slope * span <= 0.02 * level

    def _should_extrapolate(self, G_relax: Array, G_0_relax: float) -> bool:
        """Check if extrapolation should be applied.

        Parameters
        ----------
        G_relax : jnp.ndarray
            Relaxing modulus component
        G_0_relax : float
            Initial relaxing modulus

        Returns
        -------
        bool
            Whether extrapolation conditions are met
        """
        if not self.extrapolate:
            return False

        # R7-MUT-002: Ensure n_check >= 1 to avoid G_relax[-0:] returning
        # the full array instead of just the tail.
        n_check = max(1, min(10, len(G_relax) // 4))
        tail_values = G_relax[-n_check:]
        tail_mean = float(jnp.mean(tail_values))
        tail_positive = float(jnp.min(tail_values)) > 0

        # Only extrapolate if tail is positive and > 1% of initial relaxing modulus
        return tail_positive and tail_mean > 0.01 * G_0_relax

    def _extrapolate_tG_integral(self, t: Array, G_relax: Array) -> float:
        """Extrapolated ``integral_{t_max}^{inf} t G dt`` (0 if not extrapolable).

        Uses the same fitted tail as :meth:`_extrapolate_tail`.
        """
        A, k = self._fit_tail(t, G_relax)
        t_max = float(t[-1])
        if self.extrapolation_model == "exponential":
            if not np.isfinite(k):
                return 0.0
            tail = A * k * (k + t_max) * np.exp(-t_max / k)
        else:
            # Power law converges only for n > 2.
            tail = A / (k - 2) * t_max ** (2 - k) if k > 2 else 0.0
        return float(tail) if np.isfinite(tail) and tail > 0 else 0.0

    def _apply_extrapolation(
        self,
        t: Array,
        G_relax: Array,
        G_0_relax: float,
        integral_G: float,
        integral_tG: float,
    ) -> tuple[float, float]:
        """Apply tail extrapolation to integrals.

        Parameters
        ----------
        t : jnp.ndarray
            Time data
        G_relax : jnp.ndarray
            Relaxing modulus component
        G_0_relax : float
            Initial relaxing modulus
        integral_G : float
            Current ∫G_relax dt integral
        integral_tG : float
            Current ∫t×G_relax dt integral

        Returns
        -------
        tuple
            Updated (integral_G, integral_tG) with extrapolation
        """
        if integral_tG <= 0 or not self._should_extrapolate(G_relax, G_0_relax):
            if self.extrapolate:
                logger.warning(
                    "extrapolate=True but tail extrapolation was skipped "
                    "(tail not positive or negligible)"
                )
            return integral_G, integral_tG

        try:
            logger.debug(
                "Applying tail extrapolation",
                extrapolation_model=self.extrapolation_model,
            )
            tail_G = self._extrapolate_tail(t, G_relax)
            if not jnp.isnan(tail_G) and not jnp.isinf(tail_G) and tail_G > 0:
                integral_G += tail_G
                integral_tG += self._extrapolate_tG_integral(t, G_relax)
                logger.debug(
                    "Extrapolation applied successfully",
                    tail_G=tail_G,
                    updated_integral_G=integral_G,
                    updated_integral_tG=integral_tG,
                )
        except (ValueError, RuntimeWarning, ZeroDivisionError) as e:
            logger.debug(
                "Extrapolation failed, continuing without it",
                error=str(e),
            )

        return integral_G, integral_tG

    def _compute_mutation_number(
        self,
        G_0: float,
        G_eq: float,
        G_0_relax: float,
        integral_G: float,
        integral_tG: float,
    ) -> float:
        """Compute mutation number from integrals.

        Parameters
        ----------
        G_0 : float
            Initial modulus
        G_eq : float
            Equilibrium modulus
        G_0_relax : float
            Initial relaxing modulus
        integral_G : float
            ∫G_relax dt integral
        integral_tG : float
            ∫t×G_relax dt integral

        Returns
        -------
        float
            Mutation number clamped to [0, 1]
        """
        if G_0_relax <= 0 or integral_tG <= 0 or G_0 <= 0:
            # Fallback estimate: Δ ≈ 1 - G_eq/G_0 (guard G_0 = 0)
            delta = (1.0 - G_eq / G_0) if G_0 > 0 else 0.0
        else:
            # Δ = [∫G_relax(t)dt]² / [G_0_relax × ∫t×G_relax(t)dt]
            delta = (integral_G**2) / (G_0_relax * integral_tG)

        return float(jnp.clip(delta, 0.0, 1.0))

    def calculate(self, rheo_data: RheoData) -> float:
        """Calculate mutation number from relaxation data.

        Parameters
        ----------
        rheo_data : RheoData
            Relaxation modulus data

        Returns
        -------
        float
            Mutation number Δ

        Raises
        ------
        ValueError
            If data is not relaxation mode
        """
        logger.info(
            "Starting mutation number calculation",
            integration_method=self.integration_method,
            extrapolate=self.extrapolate,
        )

        # Phase 1: Validate and prepare data
        logger.debug("Phase 1: Validating and preparing data")
        t, G_t, G_0 = self._validate_and_prepare_data(rheo_data)

        # Phase 2: Estimate equilibrium modulus
        logger.debug("Phase 2: Estimating equilibrium modulus")
        G_eq = self._estimate_equilibrium_modulus(G_t)
        if self.extrapolate and not self._tail_has_plateau(t, G_t):
            # Still decaying at t_max: the tail mean is not an equilibrium
            # modulus. Treat the material as relaxing to zero and let the
            # tail extrapolation account for the remaining decay.
            logger.info(
                "Tail has not plateaued; assuming G_eq = 0 and extrapolating",
                tail_mean=G_eq,
            )
            G_eq = 0.0
        logger.debug("Equilibrium modulus estimated", G_eq=G_eq)

        # Phase 3: Calculate relaxing component
        logger.debug("Phase 3: Calculating relaxing component")
        G_relax = G_t - G_eq
        G_0_relax = G_0 - G_eq
        logger.debug(
            "Relaxing component calculated",
            G_0_relax=float(G_0_relax),
        )

        # Check for pure elastic solid (no relaxation)
        if G_0_relax <= 0:
            logger.info(
                "Pure elastic solid detected (no relaxation)",
                mutation_number=0.0,
            )
            return 0.0

        # Phase 4: Compute base integrals
        logger.debug("Phase 4: Computing base integrals")
        integral_G = self._integrate(t, G_relax)
        integral_tG = self._integrate(t, t * G_relax)
        logger.debug(
            "Base integrals computed",
            integral_G=integral_G,
            integral_tG=integral_tG,
        )

        # Phase 5: Apply extrapolation if requested
        logger.debug("Phase 5: Applying extrapolation if requested")
        integral_G, integral_tG = self._apply_extrapolation(
            t, G_relax, G_0_relax, integral_G, integral_tG
        )

        # Phase 6: Compute final mutation number
        logger.debug("Phase 6: Computing final mutation number")
        delta = self._compute_mutation_number(
            G_0, G_eq, G_0_relax, integral_G, integral_tG
        )

        logger.info(
            "Mutation number calculation completed",
            mutation_number=delta,
            G_0=float(G_0),
            G_eq=float(G_eq),
        )

        return delta

    def _transform(self, data: RheoData) -> RheoData:
        """Transform relaxation data to mutation number.

        This returns a scalar RheoData with single mutation number value.

        Parameters
        ----------
        data : RheoData
            Relaxation modulus data

        Returns
        -------
        RheoData
            Scalar data containing mutation number
        """
        logger.info(
            "Starting mutation number transform",
            integration_method=self.integration_method,
            extrapolate=self.extrapolate,
        )

        # Calculate mutation number
        delta = self.calculate(data)

        # Create metadata
        new_metadata = (data.metadata or {}).copy()
        new_metadata.update(
            {
                "transform": "mutation_number",
                "mutation_number": delta,
                "integration_method": self.integration_method,
                "extrapolated": self.extrapolate,
            }
        )

        logger.info(
            "Mutation number transform completed",
            mutation_number=delta,
        )

        # Return scalar RheoData
        return RheoData(
            x=jnp.array([0.0]),
            y=jnp.array([delta]),
            x_units=None,
            y_units="dimensionless",
            domain="scalar",
            metadata=new_metadata,
            validate=False,
        )

    def get_relaxation_time(self, rheo_data: RheoData) -> float:
        """Calculate average relaxation time from relaxation data.

        Parameters
        ----------
        rheo_data : RheoData
            Relaxation modulus data

        Returns
        -------
        float
            Average relaxation time τ_avg
        """
        # Get time and modulus data
        t = rheo_data.x
        G_t = rheo_data.y

        # Convert to JAX arrays
        if not isinstance(t, jnp.ndarray):
            t = jnp.array(t)
        if not isinstance(G_t, jnp.ndarray):
            G_t = jnp.array(G_t)

        # Handle complex data
        if jnp.iscomplexobj(G_t):
            G_t = jnp.real(G_t)

        # Get initial modulus
        G_0 = G_t[0]

        # R7-MUT-001: Guard division by zero when G(0) is zero or negative
        if float(G_0) <= 0:
            logger.warning(
                "get_relaxation_time: G(0) is non-positive, returning NaN",
                G_0=float(G_0),
            )
            return float("nan")

        # Subtract the equilibrium/plateau modulus so tau_avg reflects only the
        # decaying component. Integrating raw G(t) is dominated by the constant
        # G_eq*T term, so tau_avg would grow with the measurement window instead
        # of converging to a material property for any solid-like (G_eq > 0)
        # sample.
        G_eq = self._estimate_equilibrium_modulus(G_t)
        G_relax = G_t - G_eq
        G_0_relax = G_0 - G_eq

        if float(G_0_relax) <= 0:
            # Pure elastic solid (no relaxing component): no finite tau.
            return 0.0

        # Calculate ∫G_relax(t)dt
        integral_G = self._integrate(t, G_relax)

        # Average relaxation time
        tau_avg = integral_G / G_0_relax

        return float(tau_avg)

    def get_equilibrium_modulus(self, rheo_data: RheoData) -> float:
        """Estimate equilibrium modulus from long-time behavior.

        Parameters
        ----------
        rheo_data : RheoData
            Relaxation modulus data

        Returns
        -------
        float
            Equilibrium modulus G_eq (0 for viscous fluids)
        """
        G_t = rheo_data.y

        # Convert to array
        if not isinstance(G_t, jnp.ndarray):
            G_t = jnp.array(G_t)

        # Handle complex
        if jnp.iscomplexobj(G_t):
            G_t = jnp.real(G_t)

        # Estimate as average of last 10% of data
        # T-15: Clamp n_tail to valid range for short arrays
        n_tail = min(max(1, len(G_t) // 10), len(G_t))
        G_eq = float(jnp.mean(G_t[-n_tail:]))

        return G_eq


__all__ = ["MutationNumber"]
