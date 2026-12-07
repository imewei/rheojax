"""Smooth noise-robust numerical differentiation for rheological data.

This module provides noise-robust differentiation using Savitzky-Golay filtering
and other smoothing techniques, essential for converting between rheological
functions (e.g., creep compliance → relaxation modulus).
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.signal import savgol_filter

from rheojax.core.base import BaseTransform
from rheojax.core.inventory import TransformType
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.registry import TransformRegistry
from rheojax.logging import get_logger, log_transform

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()

# Module logger
logger = get_logger(__name__)

if TYPE_CHECKING:
    import jax.numpy as jnp_typing

    from rheojax.core.data import RheoData
else:  # pragma: no cover - typing fallback when JAX unavailable
    jnp_typing = np

type JaxArray = jnp_typing.ndarray


DerivativeMethod = Literal["savgol", "finite_diff", "spline", "total_variation"]


@TransformRegistry.register("smooth_derivative", type=TransformType.PROCESSING)
class SmoothDerivative(BaseTransform):
    """Smooth noise-robust numerical differentiation.

    This transform computes derivatives of noisy rheological data using
    regularization techniques to suppress noise amplification. Multiple
    methods are available:

    1. Savitzky-Golay: Fits local polynomials and computes analytical derivatives
    2. Finite Difference: Simple finite differences with optional smoothing
    3. Spline: Fits smoothing splines and computes derivatives
    4. Total Variation: Regularized differentiation minimizing total variation

    Savitzky-Golay is recommended for most applications as it preserves peak
    positions better than simple smoothing while providing good noise suppression.

    Common use cases:
    - Creep compliance J(t) → relaxation modulus G(t) (via numerical inversion)
    - Storage modulus G'(ω) → loss modulus G"(ω) via Kramers-Kronig
    - Time-derivative of strain in controlled-strain experiments

    Parameters
    ----------
    method : DerivativeMethod, default='savgol'
        Differentiation method
    window_length : int, default=11
        Window length for Savitzky-Golay or smoothing (must be odd)
    polyorder : int, default=3
        Polynomial order for Savitzky-Golay (must be < window_length)
    deriv : int, default=1
        Order of derivative (1, 2, 3, ...)
    smooth_before : bool, default=False
        Apply additional smoothing before differentiation
    smooth_after : bool, default=False
        Apply additional smoothing after differentiation

    Examples
    --------
    >>> from rheojax.core.data import RheoData
    >>> from rheojax.transforms.smooth_derivative import SmoothDerivative
    >>>
    >>> # Create noisy creep compliance data
    >>> t = jnp.linspace(0.1, 10, 100)
    >>> J_t = t + 0.1 * jnp.random.normal(size=len(t))  # Noisy linear creep
    >>> data = RheoData(x=t, y=J_t, domain='time')
    >>>
    >>> # Compute smooth derivative
    >>> deriv = SmoothDerivative(window_length=11, polyorder=3)
    >>> dJ_dt = deriv.transform(data)
    >>>
    >>> # For higher-order derivatives
    >>> deriv2 = SmoothDerivative(window_length=15, polyorder=4, deriv=2)
    >>> d2J_dt2 = deriv2.transform(data)
    """

    def __init__(
        self,
        method: DerivativeMethod = "savgol",
        window_length: int = 11,
        polyorder: int = 3,
        deriv: int = 1,
        smooth_before: bool = False,
        smooth_after: bool = False,
        smooth_window: int = 5,
    ):
        """Initialize Smooth Derivative transform.

        Parameters
        ----------
        method : DerivativeMethod
            Differentiation method
        window_length : int
            Window length (must be odd)
        polyorder : int
            Polynomial order for Savitzky-Golay
        deriv : int
            Derivative order
        smooth_before : bool
            Smooth before differentiation
        smooth_after : bool
            Smooth after differentiation
        smooth_window : int
            Smoothing window size
        """
        super().__init__()
        self.method = method
        self.window_length = window_length
        self.polyorder = polyorder
        self.deriv = deriv
        self.smooth_before = smooth_before
        self.smooth_after = smooth_after
        self.smooth_window = smooth_window

        # Validate parameters
        if self.window_length % 2 == 0:
            raise ValueError("window_length must be odd")

        if self.polyorder >= self.window_length:
            raise ValueError("polyorder must be less than window_length")

        if self.deriv < 1:
            raise ValueError("deriv must be at least 1")

        # R7-DERIV-003: A degree-`polyorder` local polynomial fit has an
        # identically-zero `deriv`-order derivative when deriv > polyorder,
        # so savgol would silently return all zeros instead of the real
        # derivative.
        if self.method == "savgol" and self.deriv > self.polyorder:
            raise ValueError(
                f"deriv ({self.deriv}) must be <= polyorder ({self.polyorder}) "
                f"for method='savgol'; a degree-{self.polyorder} local "
                "polynomial fit cannot represent a derivative of higher "
                "order than its own degree (the result would be identically "
                "zero). Increase polyorder or lower deriv."
            )

        # The cubic spline is always degree-3, so any derivative order
        # above 3 is identically zero.
        if self.method == "spline" and self.deriv > 3:
            raise ValueError(
                f"deriv ({self.deriv}) exceeds 3: method='spline' fits a "
                "cubic (degree-3) spline, so derivatives of order 4+ are "
                "identically zero. Use method='savgol' or 'finite_diff' for "
                "higher-order derivatives."
            )

    def _smooth_data(self, y: JaxArray, window: int) -> JaxArray:
        """Apply moving average smoothing.

        Parameters
        ----------
        y : jnp.ndarray
            Data to smooth
        window : int
            Window size

        Returns
        -------
        jnp.ndarray
            Smoothed data
        """
        if window % 2 == 0:
            window += 1
        # mode="same" returns max(N, window) points; clamp to largest odd <= N.
        n = y.shape[0]
        if window > n:
            window = n if n % 2 == 1 else n - 1

        # R7-DERIV-005: plain mode="same" convolution implicitly zero-pads
        # past the edges, biasing the first/last window//2 points toward
        # zero instead of computing a true local average. Normalize by a
        # coverage array (the same convolution applied to a ones-array) so
        # edge points divide by the actual number of overlapping samples.
        kernel = jnp.ones(window)
        smoothed = jnp.convolve(y, kernel, mode="same")
        coverage = jnp.convolve(jnp.ones_like(y), kernel, mode="same")

        return smoothed / coverage

    def _savgol_derivative(self, x: JaxArray, y: JaxArray) -> JaxArray:
        """Compute derivative using Savitzky-Golay filter.

        Parameters
        ----------
        x : jnp.ndarray
            Independent variable
        y : jnp.ndarray
            Dependent variable

        Returns
        -------
        jnp.ndarray
            Derivative dy/dx
        """
        # Convert to numpy for scipy
        x_np = np.array(x) if isinstance(x, jnp.ndarray) else x
        y_np = np.array(y) if isinstance(y, jnp.ndarray) else y

        # Guard: need at least 2 points to compute dx[0], and window_length points
        # for Savitzky-Golay. Fall back to finite differences for small arrays.
        if len(x_np) < 2:
            raise ValueError(
                f"SmoothDerivative requires at least 2 data points, got {len(x_np)}"
            )
        if len(x_np) < self.window_length:
            logger.warning(
                "Data length < window_length; falling back to finite differences",
                data_length=len(x_np),
                window_length=self.window_length,
            )
            return self._finite_diff_derivative(x, y)

        # Check if uniformly spaced
        dx = np.diff(x_np)
        # atol=0.0: uniformity is a purely relative property. NumPy's default
        # atol=1e-8 dominates the tolerance whenever the sampling interval is
        # itself near or below 1e-8 (high-rate LAOS capture), declaring visibly
        # non-uniform spacing "uniform" and handing savgol a wrong `delta`.
        is_uniform = np.allclose(dx, dx[0], rtol=1e-5, atol=0.0)

        if is_uniform:
            # Use scipy's savgol_filter directly
            delta = dx[0]
            # R7-DERIV-002: Guard against zero spacing (duplicate x values).
            # Cannot fall back to finite differences either since jnp.gradient
            # also divides by dx — raise ValueError instead.
            if abs(delta) < 1e-30:
                raise ValueError(
                    "SmoothDerivative: uniform spacing is near-zero "
                    f"(delta={delta:.2e}). Data likely contains duplicate x "
                    "values. Remove duplicates before computing derivatives."
                )
            dy_dx = savgol_filter(
                y_np,
                window_length=self.window_length,
                polyorder=self.polyorder,
                deriv=self.deriv,
                delta=delta,
            )
        else:
            # Non-uniform spacing: Savitzky-Golay requires uniform spacing,
            # so fall back to (unsmoothed) finite differences.
            logger.warning(
                "Non-uniform x spacing; falling back to finite differences "
                "(Savitzky-Golay smoothing not applied)",
                data_length=len(x_np),
            )
            dy_dx = self._finite_diff_derivative(x, y)

        return jnp.array(dy_dx)

    def _finite_diff_derivative(self, x: JaxArray, y: JaxArray) -> JaxArray:
        """Compute derivative using finite differences.

        Parameters
        ----------
        x : jnp.ndarray
            Independent variable
        y : jnp.ndarray
            Dependent variable

        Returns
        -------
        jnp.ndarray
            Derivative dy/dx
        """
        # R7-DERIV-004: jnp.gradient assumes x is sorted/monotonic. Sort
        # (mirroring _spline_derivative) so non-monotonic input produces the
        # correct derivative instead of silently wrong values.
        x_jax = jnp.asarray(x)
        y_jax = jnp.asarray(y)
        sort_idx = jnp.argsort(x_jax)
        x_sorted = x_jax[sort_idx]
        y_sorted = y_jax[sort_idx]

        # Guard against duplicate/near-duplicate x (zero spacing), which
        # makes jnp.gradient divide by zero and silently inject NaN.
        dx = np.diff(np.asarray(x_sorted))
        if dx.size and np.any(np.abs(dx) < 1e-30):
            raise ValueError(
                "SmoothDerivative: finite-difference method requires "
                "distinct x values; data contains duplicate/near-duplicate "
                "x, which causes division by zero. Remove duplicates before "
                "computing derivatives."
            )

        if self.deriv == 1:
            # First derivative using central differences
            dy_dx_sorted = jnp.gradient(y_sorted, x_sorted)
        elif self.deriv == 2:
            # Second derivative
            dy_dx_1 = jnp.gradient(y_sorted, x_sorted)
            dy_dx_sorted = jnp.gradient(dy_dx_1, x_sorted)
        else:
            # Higher-order derivatives (recursive)
            dy_dx_sorted = y_sorted
            for _ in range(self.deriv):
                dy_dx_sorted = jnp.gradient(dy_dx_sorted, x_sorted)

        # Unsort back to the original x ordering.
        unsort_idx = jnp.argsort(sort_idx)
        return dy_dx_sorted[unsort_idx]

    def _spline_derivative(self, x: JaxArray, y: JaxArray) -> JaxArray:
        """Compute derivative using JIT-safe cubic splines.

        Parameters
        ----------
        x : jnp.ndarray
            Independent variable
        y : jnp.ndarray
            Dependent variable

        Returns
        -------
        jnp.ndarray
            Derivative dy/dx
        """
        from rheojax.utils.jax_cubic_spline import NotAKnotCubicSpline

        # Ensure JAX arrays
        x_jax = jnp.asarray(x)
        y_jax = jnp.asarray(y)

        # Sort data if needed (spline requires sorted x)
        sort_idx = jnp.argsort(x_jax)
        x_sorted = x_jax[sort_idx]
        y_sorted = y_jax[sort_idx]

        # R7-DERIV-006: Guard against duplicate/near-duplicate x (zero
        # spacing), matching _savgol_derivative/_finite_diff_derivative.
        # The spline's tridiagonal solve divides by spacing-derived terms
        # and would otherwise silently produce NaN/Inf.
        dx = np.diff(np.asarray(x_sorted))
        if dx.size and np.any(np.abs(dx) < 1e-30):
            raise ValueError(
                "SmoothDerivative: spline method requires distinct x "
                "values; data contains duplicate/near-duplicate x, which "
                "causes division by zero. Remove duplicates before "
                "computing derivatives."
            )

        # Fit cubic spline (JIT-compatible)
        spline = NotAKnotCubicSpline(x_sorted, y_sorted)

        # Compute derivative at original x points
        deriv_spline = spline.derivative(nu=self.deriv)
        dy_dx = deriv_spline(x_sorted)

        # Unsort if needed
        unsort_idx = jnp.argsort(sort_idx)
        dy_dx = dy_dx[unsort_idx]

        return dy_dx

    def _total_variation_derivative(self, x: JaxArray, y: JaxArray) -> JaxArray:
        """Compute derivative with total variation regularization.

        .. warning::
            Currently uses finite differences with smoothing as an
            approximation, not true TV-regularised differentiation. There is
            no regularization-strength parameter yet since none of the
            underlying computation is actually regularized; a real ``alpha``
            knob should be added alongside a real TV solver
            (:func:`_total_variation_derivative`'s TODO), not before.

        Parameters
        ----------
        x : jnp.ndarray
            Independent variable
        y : jnp.ndarray
            Dependent variable

        Returns
        -------
        jnp.ndarray
            Derivative dy/dx
        """
        # TODO: Implement proper TV-regularised differentiation (Chambolle's algorithm)
        warnings.warn(
            "The 'total_variation' method currently uses finite differences with "
            "smoothing as an approximation. For true TV-regularised differentiation, "
            "use an external solver.",
            stacklevel=2,
        )
        dy_dx = self._finite_diff_derivative(x, y)

        # Apply TV denoising to the derivative
        # (Requires convex optimization - use simple smoothing for now)
        dy_dx = self._smooth_data(dy_dx, self.smooth_window)

        return dy_dx

    def _transform(self, data: RheoData) -> RheoData:
        """Compute smooth derivative of data.

        Parameters
        ----------
        data : RheoData
            Input data

        Returns
        -------
        RheoData
            Derivative data
        """
        from rheojax.core.data import RheoData

        input_shape = (len(data.x),) if hasattr(data.x, "__len__") else (1,)  # type: ignore[arg-type]

        with log_transform(
            logger,
            "smooth_derivative",
            input_shape=input_shape,
            method=self.method,
            derivative_order=self.deriv,
            window_length=self.window_length,
        ) as ctx:
            # Get data
            x = data.x
            y = data.y

            # Convert to JAX arrays
            if not isinstance(x, jnp.ndarray):
                x = jnp.array(x)
            if not isinstance(y, jnp.ndarray):
                y = jnp.array(y)

            logger.debug(
                "Processing derivative input",
                n_points=len(x),
                dtype=str(y.dtype),
            )

            # Handle complex data
            if jnp.iscomplexobj(y):
                logger.debug("Taking real part of complex signal")
                y = jnp.real(y)

            # Smoothing and every derivative method act on neighbouring
            # samples, so work in x order and restore the caller's order once.
            sort_idx = jnp.argsort(x)
            x_in = x
            x = x[sort_idx]
            y = y[sort_idx]
            if x.shape[0] > 1 and np.any(np.abs(np.diff(np.asarray(x))) < 1e-30):
                raise ValueError(
                    "SmoothDerivative requires distinct x values; data contains "
                    "duplicate/near-duplicate x. Remove duplicates before "
                    "computing derivatives."
                )

            # Pre-smoothing if requested
            if self.smooth_before:
                logger.debug("Applying pre-smoothing", window=self.smooth_window)
                y = self._smooth_data(y, self.smooth_window)

            # Compute derivative based on method
            logger.debug("Computing derivative", method=self.method)
            if self.method == "savgol":
                dy_dx = self._savgol_derivative(x, y)
            elif self.method == "finite_diff":
                dy_dx = self._finite_diff_derivative(x, y)
            elif self.method == "spline":
                dy_dx = self._spline_derivative(x, y)
            elif self.method == "total_variation":
                dy_dx = self._total_variation_derivative(x, y)
            else:
                logger.error("Unknown differentiation method", method=self.method)  # type: ignore[unreachable]
                raise ValueError(f"Unknown method: {self.method}")

            # Post-smoothing if requested
            if self.smooth_after:
                logger.debug("Applying post-smoothing", window=self.smooth_window)
                dy_dx = self._smooth_data(dy_dx, self.smooth_window)

            # Restore the caller's sample order.
            x = x_in
            dy_dx = jnp.asarray(dy_dx)[jnp.argsort(sort_idx)]

            # Create new y_units
            if data.y_units and data.x_units:
                if self.deriv == 1:
                    new_y_units = f"d({data.y_units})/d({data.x_units})"
                else:
                    new_y_units = (
                        f"d^{self.deriv}({data.y_units})/d({data.x_units})^{self.deriv}"
                    )
            else:
                new_y_units = f"derivative_order_{self.deriv}"

            # Create metadata
            new_metadata = (data.metadata or {}).copy()
            new_metadata.update(
                {
                    "transform": "derivative",
                    "method": self.method,
                    "derivative_order": self.deriv,
                    "window_length": self.window_length,
                    "polyorder": self.polyorder,
                }
            )

            ctx["output_shape"] = (len(x),)

            return RheoData(
                x=x,
                y=dy_dx,
                x_units=data.x_units,
                y_units=new_y_units,
                domain=data.domain,
                metadata=new_metadata,
                validate=False,
            )

    def _inverse_transform(self, data: RheoData) -> RheoData:
        """Apply numerical integration (inverse of derivative).

        Parameters
        ----------
        data : RheoData
            Derivative data

        Returns
        -------
        RheoData
            Integrated data (approximation of original)
        """
        from scipy.integrate import cumulative_trapezoid as scipy_cumtrapz

        from rheojax.core.data import RheoData

        logger.debug("Starting numerical integration (inverse derivative)")

        # Get data
        x = data.x
        dy_dx = data.y

        # Convert to numpy for scipy
        x_np = np.array(x) if isinstance(x, jnp.ndarray) else x
        dy_dx_np = np.array(dy_dx) if isinstance(dy_dx, jnp.ndarray) else dy_dx

        # Integrate in x order (the forward transform returns dy/dx in the
        # caller's order), restore caller order, and keep the constant at
        # zero for the first sample of the input.
        x_np = np.asarray(x_np)
        dy_dx_np = np.asarray(dy_dx_np)
        if x_np.shape[0] > 1 and np.any(np.abs(np.diff(np.sort(x_np))) < 1e-30):
            raise ValueError(
                "SmoothDerivative inverse requires distinct x values; data "
                "contains duplicate/near-duplicate x, so the integral over "
                "them is ambiguous."
            )
        order = np.argsort(x_np, kind="stable")
        y_sorted = scipy_cumtrapz(dy_dx_np[order], x_np[order], initial=0)
        y_integrated = np.empty_like(y_sorted)
        y_integrated[order] = y_sorted
        y_integrated = y_integrated - y_integrated[0]

        logger.debug(
            "Integration completed",
            n_points=len(y_integrated),
        )

        # Create metadata
        new_metadata = (data.metadata or {}).copy()
        new_metadata.update(
            {"transform": "integral", "original_transform": "derivative"}
        )

        return RheoData(
            x=x,
            y=jnp.array(y_integrated),
            x_units=data.x_units,
            y_units="integrated",
            domain=data.domain,
            metadata=new_metadata,
            validate=False,
        )

    def estimate_noise_level(self, data: RheoData) -> float:
        """Estimate noise level in data.

        This uses the median absolute deviation (MAD) of the second finite
        difference of y (variance 6*sigma^2 for white noise) as a robust
        estimator, in the units of y and independent of the x spacing.
        Assumes locally smooth signal and white Gaussian noise.

        Parameters
        ----------
        data : RheoData
            Input data

        Returns
        -------
        float
            Estimated noise standard deviation
        """
        # Get data
        x = data.x
        y = data.y

        # Convert to arrays
        if not isinstance(x, jnp.ndarray):
            x = jnp.array(x)
        if not isinstance(y, jnp.ndarray):
            y = jnp.array(y)

        # R7-DERIV-001: Need at least 3 points for second derivative estimation
        if len(x) < 3:
            logger.warning(
                "estimate_noise_level: need at least 3 data points, got %d",
                len(x),
            )
            return 0.0

        # Second difference of white noise has variance 6*sigma^2 (weights
        # 1,-2,1) and is independent of the x spacing (unlike a derivative).
        d2 = jnp.diff(y, n=2)
        mad = jnp.median(jnp.abs(d2 - jnp.median(d2)))
        sigma = 1.4826 * mad / jnp.sqrt(6.0)

        return float(sigma)


__all__ = ["SmoothDerivative"]
