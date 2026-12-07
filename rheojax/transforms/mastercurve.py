"""Time-Temperature Superposition (TTS) mastercurve generation.

This module implements time-temperature superposition for creating mastercurves
from multi-temperature rheological data using WLF or Arrhenius shift factors,
or automatic shift factor calculation via power-law intersection (pyvisco algorithm).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from rheojax.core.base import BaseTransform
from rheojax.core.data import RheoData
from rheojax.core.inventory import TransformType
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.parameters import ParameterSet
from rheojax.core.registry import TransformRegistry
from rheojax.logging import get_logger, log_transform
from rheojax.transforms._units import require_common_x_units
from rheojax.utils.optimization import create_least_squares_objective, nlsq_optimize

# Module logger
logger = get_logger(__name__)

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()

if TYPE_CHECKING:
    import jax.numpy as jnp_typing
else:  # pragma: no cover - typing fallback
    jnp_typing = np

type JaxArray = jnp_typing.ndarray
type ScalarOrArray = float | JaxArray


ShiftMethod = Literal["wlf", "arrhenius", "manual"]

# Max |log10(model/data)| of a power-law fit still trusted for auto_shift
_POWER_LAW_MAX_MISFIT = 0.1


@TransformRegistry.register("mastercurve", type=TransformType.SUPERPOSITION)
class Mastercurve(BaseTransform):
    """Time-Temperature Superposition (TTS) mastercurve generation.

    This transform applies time-temperature superposition to create mastercurves
    from multi-temperature rheological data. Supports both WLF and Arrhenius
    shift factor models for horizontal shifting, with optional vertical shifting,
    or automatic shift factor calculation via power-law intersection method.

    The WLF equation is:
        log(a_T) = -C1 * (T - T_ref) / (C2 + (T - T_ref))

    The Arrhenius equation is:
        log(a_T) = (E_a / R) * (1/T - 1/T_ref)

    Automatic shift factors use power-law intersection (pyvisco algorithm):
        Fits each curve to y = a*x^b + e, then computes shift from intersection

    Parameters
    ----------
    reference_temp : float, default=298.15
        Reference temperature in Kelvin
    method : ShiftMethod, default='wlf'
        Shift factor method: 'wlf', 'arrhenius', or 'manual'
    C1 : float, optional
        WLF parameter C1 (dimensionless). Material- and reference-temperature
        specific, so there is no default: ``method='wlf'`` requires both C1 and
        C2 to be supplied, or fitted from the data with
        :meth:`optimize_wlf_parameters`, or use ``auto_shift=True``. The
        literature "universal" values (17.44, 51.6 K) refer to T_ref = T_g and
        are never applied silently.
    C2 : float, optional
        WLF parameter C2 in Kelvin (same rules as C1)
    E_a : float, optional
        Activation energy for Arrhenius (J/mol)
    vertical_shift : bool, default=False
        Whether to apply vertical shifting (for modulus scaling)
    optimize_shifts : bool, default=False
        Not implemented: automatic shift-factor optimization does not run
        inside create_mastercurve()/transform(). Passing True raises
        NotImplementedError; call optimize_wlf_parameters() manually instead.
    auto_shift : bool, default=False
        Whether to use automatic shift factor calculation via power-law intersection.
        If True, overrides manual WLF/Arrhenius calculations.

    Examples
    --------
    >>> from rheojax.core.data import RheoData
    >>> from rheojax.transforms.mastercurve import Mastercurve
    >>>
    >>> # Create multi-temperature frequency sweep data
    >>> # (In practice, this would come from experimental measurements)
    >>> temps = [273, 298, 323]  # K
    >>> freq = jnp.logspace(-2, 2, 50)
    >>> datasets = []
    >>> for T in temps:
    ...     G_prime = some_modulus_function(freq, T)
    ...     data = RheoData(x=freq, y=G_prime, domain='frequency',
    ...                     metadata={'temperature': T})
    ...     datasets.append(data)
    >>>
    >>> # Create mastercurve at reference temperature (two equivalent APIs);
    >>> # WLF constants are material-specific: supply them (or fit them with
    >>> # optimize_wlf_parameters, or use auto_shift=True)
    >>> mc = Mastercurve(reference_temp=298.15, method='wlf', C1=8.0, C2=90.0)
    >>>
    >>> # Option 1: Using create_mastercurve (explicit)
    >>> mastercurve = mc.create_mastercurve(datasets)
    >>>
    >>> # Option 2: Using transform with list (returns shift factors too)
    >>> mastercurve, shift_factors = mc.transform(datasets)
    >>> print(shift_factors)  # {273.0: 42.5, 298.15: 1.0, 323.0: 0.024}
    >>>
    >>> # Option 3: Automatic shift factor calculation
    >>> mc_auto = Mastercurve(reference_temp=298.15, auto_shift=True)
    >>> mastercurve_auto, shifts_auto = mc_auto.transform(datasets)
    """

    def __init__(
        self,
        reference_temp: float = 298.15,
        method: ShiftMethod = "wlf",
        C1: float | None = None,
        C2: float | None = None,
        E_a: float | None = None,
        vertical_shift: bool = False,
        optimize_shifts: bool = False,
        auto_shift: bool = False,
    ):
        """Initialize Mastercurve transform.

        Parameters
        ----------
        reference_temp : float
            Reference temperature in Kelvin
        method : ShiftMethod
            Shift factor method
        C1 : float, optional
            WLF parameter C1. Required for shifting with ``method='wlf'`` (set
            here or via :meth:`optimize_wlf_parameters`); ``None`` means unset.
        C2 : float, optional
            WLF parameter C2 (Kelvin); same rules as C1.
        E_a : float, optional
            Activation energy for Arrhenius (J/mol)
        vertical_shift : bool
            Apply vertical shifting
        optimize_shifts : bool
            Not implemented; passing True raises NotImplementedError.
        auto_shift : bool
            Use automatic power-law intersection for shift calculation

        Raises
        ------
        NotImplementedError
            If optimize_shifts=True (automatic shift-factor optimization is
            not implemented; call optimize_wlf_parameters() manually).
        """
        super().__init__()
        if optimize_shifts:
            raise NotImplementedError(
                "optimize_shifts=True is not implemented: Mastercurve does not "
                "automatically optimize shift factors inside "
                "create_mastercurve()/transform(). Call "
                "optimize_wlf_parameters(datasets) manually instead."
            )
        if method == "wlf" and not auto_shift and (C1 is None) != (C2 is None):
            raise ValueError(
                "Provide both WLF constants C1 and C2, or neither (fit them "
                "from the data with optimize_wlf_parameters)."
            )
        self.T_ref = reference_temp
        self.method = method
        self.C1 = C1
        self.C2 = C2
        self.E_a = E_a
        self.vertical_shift = vertical_shift
        self.optimize_shifts = optimize_shifts
        self._auto_shift = auto_shift

        # Store computed shift factors
        self.shift_factors_: dict[float, float] | None = None
        self.vertical_shifts_: dict[float, float] | None = None
        self._auto_shift_factors: np.ndarray | None = None

    def _calculate_wlf_shift(
        self, T: ScalarOrArray, T_ref: float, C1: float, C2: float
    ) -> ScalarOrArray:
        """Calculate WLF shift factor.

        Parameters
        ----------
        T : float or jnp.ndarray
            Temperature(s) in Kelvin
        T_ref : float
            Reference temperature in Kelvin
        C1 : float
            WLF parameter C1
        C2 : float
            WLF parameter C2 (Kelvin)

        Returns
        -------
        float or jnp.ndarray
            Shift factor a_T
        """
        # WLF equation: log(a_T) = -C1(T-T_ref)/(C2+(T-T_ref))
        denominator = C2 + (T - T_ref)
        # Pole validation only when the value is concrete: float(denominator)
        # fails both for vector T (multi-element array) and under jax.jit
        # (traced value, ConcretizationTypeError). Skip validation for those
        # cases rather than crash — the division below still handles them.
        try:
            denom_value = np.asarray(denominator, dtype=float)
        except Exception:
            denom_value = None
        if denom_value is not None and np.any(np.abs(denom_value) < 1e-12):
            raise ValueError(
                f"WLF shift factor is undefined at T={T} K: T - T_ref "
                f"coincides with the WLF pole (T_ref - C2 = {T_ref - C2} K)."
            )
        log_aT = -C1 * (T - T_ref) / denominator
        return jnp.power(10.0, log_aT)

    def _calculate_arrhenius_shift(
        self, T: ScalarOrArray, T_ref: float, E_a: float
    ) -> ScalarOrArray:
        """Calculate Arrhenius shift factor.

        Parameters
        ----------
        T : float or jnp.ndarray
            Temperature(s) in Kelvin
        T_ref : float
            Reference temperature in Kelvin
        E_a : float
            Activation energy (J/mol)

        Returns
        -------
        float or jnp.ndarray
            Shift factor a_T
        """
        R = 8.314  # Gas constant (J/(mol·K))

        # Arrhenius: log(a_T) = (E_a/R) * (1/T - 1/T_ref)
        log_aT = (E_a / R) * (1.0 / T - 1.0 / T_ref)
        return jnp.exp(log_aT)

    def _fit_power_law(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit power-law model: y = a*x^b + e using NLSQ.

        Parameters
        ----------
        x : ndarray
            X data (frequency or time)
        y : ndarray
            Y data (modulus or other response)

        Returns
        -------
        popt : ndarray
            Optimal parameters [a, b, e]
        perr : ndarray
            Parameter uncertainties (standard errors)
        """
        logger.debug(
            "Fitting power-law model",
            n_points=len(x),
            x_range=(float(x.min()), float(x.max())),
        )

        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        # Initialise from a log-log polyfit (y ~ a*x^b, e=0) so the start is on
        # the data scale; a fixed (a=1, b=-0.5) start can stall at b~0 for
        # small-magnitude data.
        a0, b0 = 1.0, -0.5
        pos = (x > 0) & (y > 0)
        if np.sum(pos) >= 2 and np.ptp(np.log10(x[pos])) > 0:
            b0, log_a0 = np.polyfit(np.log10(x[pos]), np.log10(y[pos]), 1)
            a0 = 10.0**log_a0
            b0 = float(np.clip(b0, -4.9, 4.9))
        y_scale = max(float(np.max(np.abs(y))), 1e-300)

        params = ParameterSet()
        params.add("a", value=a0, bounds=(a0 * 1e-6, a0 * 1e6))
        params.add("b", value=b0, bounds=(-5.0, 5.0))
        params.add("e", value=0.0, bounds=(-10.0 * y_scale, 10.0 * y_scale))

        # Define model function for power-law
        def power_law_model(x_data: np.ndarray, param_values: np.ndarray) -> np.ndarray:
            """Power-law model: y = a*x^b + e."""
            a, b, e = param_values
            return a * jnp.power(x_data, b) + e

        # Create least-squares objective
        objective = create_least_squares_objective(power_law_model, x, y)

        # Optimize using NLSQ
        result = nlsq_optimize(
            objective, params, use_jax=True, max_iter=1000, ftol=1e-8, xtol=1e-8
        )

        # Extract parameter uncertainties from the RSS/dof-scaled covariance
        # (result.pcov, computed by nlsq_optimize via the canonical
        # compute_covariance_from_jacobian helper) rather than an unscaled
        # inv(J^T J), so uncertainties from fits with different residual
        # magnitudes (e.g. full-data vs. outlier-removed in _detect_outliers)
        # are directly comparable.
        perr = result.get_parameter_uncertainties()
        if perr is None:
            logger.debug("Covariance unavailable, using large uncertainties")
            perr = np.full(3, 1e6)

        popt = np.asarray(result.x, dtype=np.float64)
        # Never return a fit worse than the polyfit start point.
        start = np.array([a0, b0, 0.0])
        if self._power_law_misfit(x, y, popt) > self._power_law_misfit(x, y, start):
            popt = start

        logger.debug(
            "Power-law fit completed",
            a=float(popt[0]),
            b=float(popt[1]),
            e=float(popt[2]),
        )

        return popt, perr

    @staticmethod
    def _power_law_misfit(x: np.ndarray, y: np.ndarray, popt: np.ndarray) -> float:
        """Max |log10(model/y)| of y = a*x^b + e (inf if model is non-positive)."""
        with np.errstate(all="ignore"):
            model = popt[0] * np.power(x, popt[1]) + popt[2]
            ok = (y > 0) & (model > 0)
            if not np.all(ok):
                return float("inf")
            return float(np.max(np.abs(np.log10(model / y))))

    def _detect_outliers(
        self,
        x: np.ndarray,
        y: np.ndarray,
        popt_full: np.ndarray,
        perr_full: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Detect and remove outliers (first point) if it improves fit.

        Following pyvisco algorithm: try removing first point, keep removal
        if exponent error improves.

        Parameters
        ----------
        x : ndarray
            X data
        y : ndarray
            Y data
        popt_full : ndarray
            Parameters from full fit [a, b, e]
        perr_full : ndarray
            Uncertainties from full fit

        Returns
        -------
        x_clean : ndarray
            Cleaned x data
        y_clean : ndarray
            Cleaned y data
        popt_clean : ndarray
            Parameters from cleaned fit
        perr_clean : ndarray
            Uncertainties from cleaned fit
        """
        # Need at least 2 points remaining after removing the first to attempt a fit.
        # With only 1 point we cannot improve the fit; return the full-data result.
        x_no_first = x[1:]
        y_no_first = y[1:]

        if len(x_no_first) < 3:
            # Too few points for 3-parameter power-law fit; keep full data
            logger.debug(
                "Too few points to attempt outlier removal (need >= 4 total)",
                n_points=len(x),
            )
            return x, y, popt_full, perr_full

        popt_no_first, perr_no_first = self._fit_power_law(x_no_first, y_no_first)

        # Compare exponent (b) uncertainty
        if perr_no_first[1] < perr_full[1]:
            # Removing first point improves fit — log truncation (T-006)
            logger.warning(
                "First data point removed during power-law fit "
                "(improved exponent uncertainty)",
                original_points=len(x),
                removed_x_value=float(x[0]),
                removed_y_value=float(y[0]),
            )
            return x_no_first, y_no_first, popt_no_first, perr_no_first
        else:
            # Keep all points
            return x, y, popt_full, perr_full

    def _compute_pairwise_shift(
        self,
        curve_top: np.ndarray,
        curve_bot: np.ndarray,
        popt_top: np.ndarray,
        popt_bot: np.ndarray,
    ) -> float:
        """Compute shift factor between two adjacent curves via intersection.

        Uses power-law intersection method: sample points in overlap/gap region,
        compute inverse power-law to find x-shift, average log(aT).

        Parameters
        ----------
        curve_top : ndarray
            Top curve data [x, y] with shape (N, 2)
        curve_bot : ndarray
            Bottom curve data [x, y] with shape (M, 2)
        popt_top : ndarray
            Power-law parameters [a, b, e] for top curve
        popt_bot : ndarray
            Power-law parameters [a, b, e] for bottom curve

        Returns
        -------
        log_aT : float
            Log10 shift factor
        """
        # Extract x and y ranges
        x_top, y_top = curve_top[:, 0], curve_top[:, 1]
        x_bot, y_bot = curve_bot[:, 0], curve_bot[:, 1]

        # Determine overlap or gap
        y_min_top, y_max_top = y_top.min(), y_top.max()
        y_min_bot, y_max_bot = y_bot.min(), y_bot.max()

        # Find y-range for intersection sampling
        if y_min_top < y_max_bot and y_max_bot < y_max_top:
            # Overlap case
            y_sample_min = max(y_min_top, y_min_bot)
            y_sample_max = min(y_max_top, y_max_bot)
        else:
            # Gap case: sample in gap region
            y_sample_min = min(y_max_bot, y_max_top)
            y_sample_max = max(y_min_bot, y_min_top)

        # Sample 10 points in y-range
        y_samples = np.linspace(y_sample_min, y_sample_max, 10)

        # Compute x from inverse power-law: x = ((y - e) / a)^(1/b)
        a_top, b_top, e_top = popt_top
        a_bot, b_bot, e_bot = popt_bot

        # Inverse power-law for top curve (guard against a≈0, negative base, b≈0)
        a_top_safe = np.sign(a_top) * max(abs(a_top), 1e-20)
        base_top = np.maximum((y_samples - e_top) / a_top_safe, 1e-20)
        b_top_safe = np.copysign(max(abs(b_top), 1e-10), b_top)
        x_top_inv = np.power(base_top, 1.0 / b_top_safe)

        # Inverse power-law for bottom curve (guard against a≈0, negative base, b≈0)
        a_bot_safe = np.sign(a_bot) * max(abs(a_bot), 1e-20)
        base_bot = np.maximum((y_samples - e_bot) / a_bot_safe, 1e-20)
        b_bot_safe = np.copysign(max(abs(b_bot), 1e-10), b_bot)
        x_bot_inv = np.power(base_bot, 1.0 / b_bot_safe)

        # Compute log shift factors and average
        log_shift_factors = np.log10(x_top_inv / x_bot_inv)

        # Handle infinities and NaNs
        valid = np.isfinite(log_shift_factors)
        if np.sum(valid) == 0:
            # Fallback: use geometric mean of x-ranges
            return float(np.log10(np.mean(x_top) / np.mean(x_bot)))

        log_aT = float(np.mean(log_shift_factors[valid]))

        return log_aT

    @staticmethod
    def _compute_overlap_shift(
        curve_ref: np.ndarray, curve_new: np.ndarray
    ) -> float | None:
        """Log10 shift s minimising the log-log overlap error of two curves.

        Finds s such that ``curve_new`` with x -> x * 10**s best overlays
        ``curve_ref`` (same convention as ``_compute_pairwise_shift``). Returns
        None when no sufficiently overlapping shift exists.
        """
        from scipy.optimize import minimize_scalar

        def _logs(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            ok = (c[:, 0] > 0) & (c[:, 1] > 0)
            lx, ly = np.log10(c[ok, 0]), np.log10(c[ok, 1])
            order = np.argsort(lx)
            return lx[order], ly[order]

        lx_r, ly_r = _logs(curve_ref)
        lx_n, ly_n = _logs(curve_new)
        if len(lx_r) < 2 or len(lx_n) < 2:
            return None
        min_pts = max(3, len(lx_n) // 4)

        def cost(s: float) -> float:
            lx = lx_n + s
            inside = (lx >= lx_r[0]) & (lx <= lx_r[-1])
            if np.sum(inside) < min_pts:
                return np.inf
            diff = np.interp(lx[inside], lx_r, ly_r) - ly_n[inside]
            return float(np.mean(diff**2))

        span = (max(lx_r[-1], lx_n[-1]) - min(lx_r[0], lx_n[0])) or 1.0
        grid = np.linspace(-span, span, 801)
        costs = np.array([cost(s) for s in grid])
        k = int(np.argmin(costs))
        if not np.isfinite(costs[k]):
            return None
        step = grid[1] - grid[0]
        res = minimize_scalar(
            cost,
            bounds=(grid[k] - step, grid[k] + step),
            method="bounded",
            options={"xatol": 1e-10},
        )
        return (
            float(res.x)
            if np.isfinite(res.fun) and res.fun <= costs[k]
            else float(grid[k])
        )

    def _compute_auto_shift_factors(
        self, datasets: list[RheoData], ref_temp_idx: int
    ) -> np.ndarray:
        """Compute automatic shift factors via sequential pairwise power-law intersection.

        Follows pyvisco algorithm:
        1. Fit power-law to each temperature curve
        2. Detect and remove outliers
        3. Compute pairwise shifts via intersection
        4. Accumulate shifts sequentially from reference temperature

        Parameters
        ----------
        datasets : list of RheoData
            Multi-temperature datasets (must be sorted by temperature)
        ref_temp_idx : int
            Index of reference temperature in datasets

        Returns
        -------
        log_aT_array : ndarray
            Cumulative log10 x-axis multipliers for all temperatures
            (multiplier = a_T on a frequency axis, 1/a_T on a time axis;
            :meth:`create_mastercurve` converts to physical a_T)
        """
        n_temps = len(datasets)
        logger.debug(
            "Computing automatic shift factors",
            n_temperatures=n_temps,
            ref_temp_idx=ref_temp_idx,
        )

        log_aT_array = np.zeros(n_temps)

        # Fit power-law to each curve with outlier detection
        power_law_params = []
        curves = []
        misfits: list[float] = []

        for i, data in enumerate(datasets):
            x = np.asarray(data.x, dtype=np.float64)
            y = np.asarray(data.y, dtype=np.float64)

            logger.debug(
                "Fitting power-law for temperature curve",
                curve_index=i,
                n_points=len(x),
            )

            # Fit power-law
            popt, perr = self._fit_power_law(x, y)

            # Detect outliers
            x_clean, y_clean, popt_clean, perr_clean = self._detect_outliers(
                x, y, popt, perr
            )

            power_law_params.append(popt_clean)
            curves.append(np.column_stack([x_clean, y_clean]))
            misfits.append(self._power_law_misfit(x_clean, y_clean, popt_clean))

        def pair_shift(ref: int, new: int) -> float:
            # A power law that does not describe the curve (e.g. a plateau or
            # crossover region) gives meaningless intersections; use the
            # overlap-minimisation shift for such pairs instead.
            if max(misfits[ref], misfits[new]) > _POWER_LAW_MAX_MISFIT:
                s = self._compute_overlap_shift(curves[ref], curves[new])
                if s is not None:
                    logger.warning(
                        "Power-law fit poor for auto_shift pair; using "
                        "overlap-minimisation shift",
                        ref_index=ref,
                        new_index=new,
                        max_log10_misfit=float(max(misfits[ref], misfits[new])),
                    )
                    return s
            return self._compute_pairwise_shift(
                curves[ref], curves[new], power_law_params[ref], power_law_params[new]
            )

        # Sequential cumulative shifting below reference temperature
        for i in range(ref_temp_idx - 1, -1, -1):
            # Shift from i+1 to i (going down in temperature)
            log_shift = pair_shift(i + 1, i)
            log_aT_array[i] = log_aT_array[i + 1] + log_shift
            logger.debug(
                "Pairwise shift computed",
                from_idx=i + 1,
                to_idx=i,
                log_shift=float(log_shift),
            )

        # Sequential cumulative shifting above reference temperature
        for i in range(ref_temp_idx + 1, n_temps):
            # Shift from i-1 to i (going up in temperature)
            log_shift = pair_shift(i - 1, i)
            log_aT_array[i] = log_aT_array[i - 1] + log_shift
            logger.debug(
                "Pairwise shift computed",
                from_idx=i - 1,
                to_idx=i,
                log_shift=float(log_shift),
            )

        # Store for later retrieval
        self._auto_shift_factors = log_aT_array

        logger.debug(
            "Auto shift factors computed",
            shift_factors=log_aT_array.tolist(),
        )

        return log_aT_array

    def get_auto_shift_factors(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Get automatic shift factors as arrays for plotting.

        Returns
        -------
        temperatures : ndarray or None
            Array of temperatures in Kelvin, or None if not computed
        log_aT : ndarray or None
            Array of log10 shift factors, or None if not computed
        """
        if self._auto_shift_factors is None:
            return None

        if self.shift_factors_ is None:
            return None

        temps = np.array(sorted(self.shift_factors_.keys()))
        return temps, self._auto_shift_factors

    def get_shift_factor(self, T: float) -> float:
        """Get shift factor for a given temperature.

        Parameters
        ----------
        T : float
            Temperature in Kelvin

        Returns
        -------
        float
            Horizontal shift factor a_T
        """
        if self._auto_shift:
            if not self.shift_factors_ or T not in self.shift_factors_:
                raise ValueError(
                    f"No auto-shift factor computed for temperature {T}; "
                    "call transform()/create_mastercurve() with the datasets first."
                )
            return float(self.shift_factors_[T])
        if self.method == "wlf":
            if self.C1 is None or self.C2 is None:
                raise ValueError(
                    "WLF shift requires material-specific C1 and C2 (K), which "
                    "were not provided; no universal default is applied. Pass "
                    "C1=/C2= to Mastercurve, call optimize_wlf_parameters(datasets) "
                    "to fit them from the data, or use auto_shift=True."
                )
            return float(self._calculate_wlf_shift(T, self.T_ref, self.C1, self.C2))
        elif self.method == "arrhenius":
            if self.E_a is None:
                raise ValueError("E_a must be provided for Arrhenius method")
            return float(self._calculate_arrhenius_shift(T, self.T_ref, self.E_a))
        elif self.method == "manual":
            if self.shift_factors_ is None:
                raise ValueError("Manual shift factors not set")
            if T not in self.shift_factors_:
                raise ValueError(
                    f"No manual shift factor set for temperature {T}. "
                    f"Available temperatures: {sorted(self.shift_factors_)}"
                )
            return self.shift_factors_[T]
        else:
            raise ValueError(f"Unknown shift method: {self.method}")

    def set_manual_shifts(self, shift_factors: dict[float, float]):
        """Set manual shift factors for each temperature.

        Parameters
        ----------
        shift_factors : dict
            Dictionary mapping temperature (K) to shift factor
        """
        self.method = "manual"
        self.shift_factors_ = shift_factors

    def get_wlf_parameters(self) -> dict[str, float]:
        """Get WLF parameters.

        Returns
        -------
        dict
            Dictionary with keys 'C1', 'C2', and 'T_ref' (reference temperature)

        Raises
        ------
        ValueError
            If method is not 'wlf'
        """
        if self.method != "wlf":
            raise ValueError(f"WLF parameters not available for method '{self.method}'")

        if self.C1 is None or self.C2 is None:
            raise ValueError(
                "WLF parameters C1/C2 are not set; provide them or call "
                "optimize_wlf_parameters(datasets)."
            )
        return {
            "C1": self.C1,
            "C2": self.C2,
            "T_ref": self.T_ref,
        }

    def get_arrhenius_parameters(self) -> dict[str, float]:
        """Get Arrhenius parameters.

        Returns
        -------
        dict
            Dictionary with keys 'E_a' (activation energy) and 'T_ref' (reference temperature)

        Raises
        ------
        ValueError
            If method is not 'arrhenius' or E_a is not set
        """
        if self.method != "arrhenius":
            raise ValueError(
                f"Arrhenius parameters not available for method '{self.method}'"
            )

        if self.E_a is None:
            raise ValueError("E_a (activation energy) not set")

        return {
            "E_a": self.E_a,
            "T_ref": self.T_ref,
        }

    def get_shift_factors_array(
        self, temperatures: list[float] | np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get shift factors as arrays for plotting and analysis.

        Parameters
        ----------
        temperatures : list or ndarray, optional
            Temperatures in Kelvin. If None, uses temperatures from the last
            mastercurve creation (stored in ``shift_factors_``).

        Returns
        -------
        temperatures : ndarray
            Array of temperatures in Kelvin (sorted)
        shift_factors : ndarray
            Array of shift factors corresponding to temperatures

        Raises
        ------
        ValueError
            If temperatures is None and no shift factors have been computed

        Examples
        --------
        >>> mc = Mastercurve(reference_temp=298.15, method='wlf', C1=8.0, C2=90.0)
        >>> temps, shifts = mc.get_shift_factors_array([273.15, 298.15, 323.15])
        >>> import matplotlib.pyplot as plt
        >>> plt.plot(temps - 273.15, np.log10(shifts))
        """
        if temperatures is None:
            # Use stored shift factors from last mastercurve creation
            if self.shift_factors_ is None:
                raise ValueError(
                    "No shift factors available. Either provide temperatures or "
                    "create a mastercurve first."
                )

            # Extract from stored shift factors
            temps_array = np.array(sorted(self.shift_factors_.keys()))
            shifts_array = np.array([self.shift_factors_[T] for T in temps_array])

        else:
            # Calculate shift factors for provided temperatures
            temps_array = np.array(temperatures)

            # Sort by temperature
            sort_idx = np.argsort(temps_array)
            temps_array = temps_array[sort_idx]

            # Calculate shift factors
            shifts_array = np.array(
                [self.get_shift_factor(float(T)) for T in temps_array]
            )

        return temps_array, shifts_array

    @staticmethod
    def _is_time_axis(data: RheoData) -> bool:
        """True if x is a time axis (shifted by x/a_T), False for frequency.

        An oscillation test has a frequency x-axis even when the RheoData
        ``domain`` was left at its default of "time".
        """
        mode = (data.metadata or {}).get("test_mode")
        if mode is not None and str(getattr(mode, "value", mode)) == "oscillation":
            return False
        return getattr(data, "domain", "frequency") == "time"

    def _transform_single(self, data: RheoData) -> RheoData:
        """Apply horizontal shift to single-temperature data.

        Parameters
        ----------
        data : RheoData
            Single-temperature data to shift

        Returns
        -------
        RheoData
            Shifted data

        Raises
        ------
        ValueError
            If temperature metadata is missing
        """
        # auto_shift computes a_T via power-law curve-intersection across
        # multiple datasets (see create_mastercurve); there is no single-curve
        # equivalent. get_shift_factor() has no auto_shift branch, so without
        # this guard a single-dataset transform() call would silently fall
        # through to a WLF/Arrhenius shift using whatever self.method/C1/C2
        # happen to be set (defaults if unspecified) instead of honoring
        # auto_shift or raising.
        if self._auto_shift:
            raise NotImplementedError(
                "Mastercurve auto_shift=True is not implemented for a single "
                "dataset: automatic shift factors require curve-intersection "
                "fitting across multiple temperatures. Pass a list of "
                "datasets to transform()/create_mastercurve() instead."
            )

        # Get temperature from metadata
        _meta_ts = data.metadata or {}
        if "temperature" not in _meta_ts:
            raise ValueError("Temperature must be in metadata for mastercurve shifting")

        T = _meta_ts["temperature"]

        # Get shift factor
        a_T = self.get_shift_factor(T)

        # Apply horizontal shift. Frequency and time are reciprocal domains:
        # reduced frequency is ω·a_T, but reduced time is t/a_T. Applying ×a_T
        # to a relaxation/creep time axis shifts it the wrong way (see
        # create_mastercurve, which already handles this correctly).
        if self._is_time_axis(data):
            x_shifted = data.x / a_T  # type: ignore[operator]
        else:
            x_shifted = data.x * a_T  # type: ignore[operator]

        # Apply vertical shift if requested
        y_shifted = data.y
        if self.vertical_shift:
            # For temperature-dependent modulus: G(T) ~ rho(T) * T
            # Vertical shift factor: b_T = rho(T) * T / (rho(T_ref) * T_ref)
            # Simplified: b_T = T / T_ref. To collapse G(T) onto the
            # reference curve, divide out the T-dependence (not multiply):
            # G_reduced = G(T) / b_T.
            b_T = T / self.T_ref
            y_shifted = y_shifted / b_T

        # Create metadata
        new_metadata = _meta_ts.copy()
        new_metadata.update(
            {
                "transform": "mastercurve",
                "reference_temperature": self.T_ref,
                "shift_method": self.method,
                "horizontal_shift": float(a_T),
                "vertical_shift": float(T / self.T_ref) if self.vertical_shift else 1.0,
            }
        )

        return RheoData(
            x=x_shifted,  # type: ignore[arg-type]
            y=y_shifted,
            x_units=data.x_units,
            y_units=data.y_units,
            domain=data.domain,
            metadata=new_metadata,
            validate=False,
        )

    def _transform(
        self, data: RheoData | list[RheoData]
    ) -> RheoData | list[RheoData] | tuple[RheoData, dict[float, float]]:
        """Apply horizontal shift to single-temperature data or create mastercurve.

        Parameters
        ----------
        data : RheoData or list of RheoData
            Single-temperature data to shift, or list of datasets for mastercurve

        Returns
        -------
        RheoData or tuple of (RheoData, dict)
            If data is a single RheoData: returns shifted data
            If data is a list: returns (mastercurve, ``shift_factors``)

        Raises
        ------
        ValueError
            If temperature metadata is missing
        """
        # Determine input shape for logging
        if isinstance(data, list):
            input_shape = (len(data),)
        else:
            input_shape = (len(data.x),) if hasattr(data.x, "__len__") else (1,)  # type: ignore[arg-type]

        with log_transform(
            logger,
            "mastercurve",
            input_shape=input_shape,
            method=self.method,
            reference_temp=self.T_ref,
            auto_shift=self._auto_shift,
        ) as ctx:
            # Handle list of datasets (create mastercurve)
            if isinstance(data, list):
                result = self.create_mastercurve(data, return_shifts=True)
                if isinstance(result, tuple):
                    mastercurve, shift_factors = result
                    ctx["output_shape"] = (len(mastercurve.x),)  # type: ignore[arg-type]
                    ctx["n_temperatures"] = len(shift_factors)
                return result

            # Handle single dataset
            result = self._transform_single(data)
            ctx["output_shape"] = (len(result.x),)  # type: ignore[arg-type]
            return result

    def create_mastercurve(
        self, datasets: list[RheoData], merge: bool = True, return_shifts: bool = False
    ) -> RheoData | list[RheoData] | tuple[RheoData, dict[float, float]]:
        """Create mastercurve from multiple temperature datasets.

        Parameters
        ----------
        datasets : list of RheoData
            List of datasets at different temperatures
        merge : bool, default=True
            If True, merge all shifted data into single RheoData.
            If False, return list of shifted datasets.
        return_shifts : bool, default=False
            If True, return tuple of (mastercurve, shift_factors).
            Only valid when merge=True.

        Returns
        -------
        RheoData or list of RheoData or tuple
            If merge=True and return_shifts=False: RheoData
            If merge=False: list of RheoData
            If merge=True and return_shifts=True: (RheoData, dict of shift factors)

        Raises
        ------
        ValueError
            If datasets don't have temperature metadata or if return_shifts=True with merge=False
        """
        from rheojax.core.data import RheoData

        logger.debug(
            "Creating mastercurve",
            n_datasets=len(datasets),
            merge=merge,
            return_shifts=return_shifts,
        )

        if not datasets:
            raise ValueError(
                "create_mastercurve requires at least one dataset. "
                "Received an empty list."
            )

        require_common_x_units(datasets, "Mastercurve.create_mastercurve")

        if return_shifts and not merge:
            logger.error(
                "Invalid configuration: return_shifts=True requires merge=True"
            )
            raise ValueError("return_shifts=True requires merge=True")

        # Extract temperatures and sort datasets
        temperatures = []
        for data in datasets:
            _dmeta = data.metadata or {}
            if "temperature" not in _dmeta:
                raise ValueError("All datasets must have 'temperature' in metadata")
            temperatures.append(_dmeta["temperature"])

        # Sort by temperature
        temp_indices = np.argsort(temperatures)
        datasets = [datasets[i] for i in temp_indices]
        temperatures = [temperatures[i] for i in temp_indices]

        # Find reference temperature index
        ref_temp_idx = np.argmin(np.abs(np.array(temperatures) - self.T_ref))

        # Compute shift factors
        if self._auto_shift:
            # Use automatic shift factor calculation
            log_aT_array = self._compute_auto_shift_factors(datasets, int(ref_temp_idx))
            # The fit returns an x-axis multiplier. a_T is defined physically
            # (reduced frequency = omega*a_T, reduced time = t/a_T), so on a
            # time axis the multiplier is 1/a_T.
            log_aT_array = np.array(
                [
                    -v if self._is_time_axis(d) else v
                    for v, d in zip(log_aT_array, datasets, strict=True)
                ]
            )
            self._auto_shift_factors = log_aT_array
            shift_factors = {
                T: 10.0**log_aT
                for T, log_aT in zip(temperatures, log_aT_array, strict=False)
            }
        else:
            # Use manual WLF/Arrhenius/manual method
            shift_factors = {}
            for T in temperatures:
                a_T = self.get_shift_factor(T)
                shift_factors[T] = float(a_T)

        # Store shift factors for later retrieval (also for merge=False)
        self.shift_factors_ = shift_factors

        # Shift all datasets
        shifted_datasets = []

        for data, T in zip(datasets, temperatures, strict=False):
            # Get shift factor
            a_T = shift_factors[T]

            # Apply horizontal shift. Frequency and time are reciprocal domains:
            # reduced frequency is ω·a_T, reduced time is t/a_T. This holds for
            # every method, auto_shift included (see above).
            if self._is_time_axis(data):
                x_shifted = data.x / a_T
            else:
                x_shifted = data.x * a_T

            # Apply vertical shift if requested
            y_shifted = data.y
            if self.vertical_shift:
                # Divide out the T-dependence to collapse onto the reference
                # curve (see single-dataset path above for the derivation).
                b_T = T / self.T_ref
                y_shifted = y_shifted / b_T

            # Create metadata — use THIS dataset's metadata (not the loop variable
            # _dmeta which leaks from the temperature-extraction loop above and
            # would give every shifted dataset the metadata of the last dataset).
            new_metadata = (data.metadata or {}).copy()
            new_metadata.update(
                {
                    "transform": "mastercurve",
                    "reference_temperature": self.T_ref,
                    "shift_method": "auto" if self._auto_shift else self.method,
                    "horizontal_shift": float(a_T),
                    "vertical_shift": (
                        float(T / self.T_ref) if self.vertical_shift else 1.0
                    ),
                }
            )

            shifted = RheoData(
                x=x_shifted,
                y=y_shifted,
                x_units=data.x_units,
                y_units=data.y_units,
                domain=data.domain,
                metadata=new_metadata,
                validate=False,
            )
            shifted_datasets.append(shifted)

        # If not merging, return list
        if not merge:
            return shifted_datasets

        # Merge all shifted data
        all_x = []
        all_y = []
        all_temps = []

        for data, T in zip(shifted_datasets, temperatures, strict=False):
            x_data = data.x if isinstance(data.x, np.ndarray) else np.array(data.x)
            y_data = data.y if isinstance(data.y, np.ndarray) else np.array(data.y)

            all_x.append(x_data)
            all_y.append(y_data)
            all_temps.extend([T] * len(x_data))

        # Concatenate
        merged_x = np.concatenate(all_x)
        merged_y = np.concatenate(all_y)
        merged_temps = np.array(all_temps)

        # Sort by x-axis
        sort_idx = np.argsort(merged_x)
        merged_x = merged_x[sort_idx]
        merged_y = merged_y[sort_idx]
        merged_temps = merged_temps[sort_idx]

        # Create merged metadata
        merged_metadata = {
            "transform": "mastercurve",
            "reference_temperature": self.T_ref,
            "shift_method": "auto" if self._auto_shift else self.method,
            "temperatures": temperatures,
            "n_datasets": len(datasets),
            "source_temperatures": merged_temps,
            "shift_factors": shift_factors,
        }

        mastercurve = RheoData(
            x=merged_x,
            y=merged_y,
            x_units=datasets[0].x_units if datasets else None,
            y_units=datasets[0].y_units if datasets else None,
            domain=datasets[0].domain if datasets else "frequency",
            metadata=merged_metadata,
            validate=False,
        )

        if return_shifts:
            return mastercurve, shift_factors
        return mastercurve

    def compute_overlap_error(
        self, datasets: list[RheoData], strict: bool = False
    ) -> float:
        """Compute overlap error for multi-temperature data.

        This metric quantifies how well the datasets collapse onto a
        mastercurve. Lower values indicate better superposition.

        Parameters
        ----------
        datasets : list of RheoData
            List of datasets at different temperatures
        strict : bool, default=False
            If True, return ``inf`` unless the shifted curves form a connected
            overlap graph (a pair overlaps when each curve has at least
            ``WLF_MIN_OVERLAP_POINTS`` points in the common range) (every curve overlaps at least one other and all are
            linked through overlaps), so a superposition that leaves a curve
            or a group of curves detached is never scored. If False, only the
            overlapping pairs are averaged.

        Returns
        -------
        float
            Mean RMSE over the overlapping pairs (in the units of ``y``),
            evaluated on a log-spaced grid of the common reduced-axis range.
        """
        shifted = self.create_mastercurve(datasets, merge=False)
        if not isinstance(shifted, list):
            shifted = [shifted]  # type: ignore[list-item]
        xs = [np.asarray(d.x, dtype=float) for d in shifted]
        ys = [np.asarray(d.y) for d in shifted]
        # The 3-point evidence threshold applies to strict scoring and WLF
        # fitting only; the default metric scores any common interval (0 points
        # needed: a curve may bracket it by interpolation alone).
        pairs = _overlap_pairs(xs, ys, WLF_MIN_OVERLAP_POINTS if strict else 0)
        if not pairs or (strict and not _overlap_connected(len(xs), pairs)):
            return float("inf")
        return float(np.mean([p[0] for p in pairs.values()]))

    def optimize_wlf_parameters(
        self,
        datasets: list[RheoData],
        initial_C1: float = 17.44,
        initial_C2: float = 51.6,
    ) -> tuple[float, float]:
        """Fit WLF parameters from the data by minimizing overlap error.

        The result (stored in ``self.C1``/``self.C2``) is determined by the
        data; ``initial_C1``/``initial_C2`` (default: literature values
        17.44 and 51.6 K) are only the Nelder-Mead starting point. A fit that
        ends at the starting point is accepted if it passes the checks below.

        Objective: sum over overlapping curve pairs of the relative RMS misfit
        (pair RMSE divided by the RMS magnitude of ``y`` in the overlap), on a
        log-spaced grid of the reduced axis. A pair overlaps when at least
        ``WLF_MIN_OVERLAP_POINTS`` measured points of each curve lie in the
        common range. Candidates whose overlap graph is not connected get a
        finite penalty (larger than any connected candidate) graded by the
        gaps, in decades, between the disconnected groups.

        Acceptance (otherwise ``ValueError`` and the previous constants are
        kept):

        1. converged with a connected overlap graph;
        2. goodness of fit: every overlapping pair's relative RMS misfit is at
           most ``WLF_MAX_RELATIVE_MISFIT``;
        3. informativeness (conservative: overlaps narrower than about twice
           ``WLF_SHIFT_PROBE_DECADES`` cannot be assessed and are rejected;
           pass C1 and C2 explicitly for such data): every perturbation of
           (C1, C2) that moves the
           curves relative to each other by ``WLF_SHIFT_PROBE_DECADES`` must
           raise chi^2 (pair misfits over the pooled residual variance, see
           ``_weakest_wlf_delta_chi2``) by at least
           ``WLF_MIN_DELTA_CHI2``, i.e. the relative shifts are resolved to a
           standard error of at most a third of the probe step. Flat or
           featureless curves, or a curve that overlaps the others only on a
           plateau (any overlapping shift fits equally well, or only noise
           distinguishes them), fail this check.
        4. identifiability of the constants: that shift standard error,
           propagated through the WLF Jacobian d log a_T / d(C1, C2), must give
           relative standard errors of at most ``WLF_MAX_RELATIVE_SE`` (shifts
           linear in T fix only C1/C2, not both).

        Parameters
        ----------
        datasets : list of RheoData
            Multi-temperature datasets (at least three distinct temperatures)
        initial_C1 : float
            Starting guess for C1
        initial_C2 : float
            Starting guess for C2 (K)

        Returns
        -------
        C1_opt : float
            Optimized C1 parameter
        C2_opt : float
            Optimized C2 parameter

        Note
        ----
        Uses scipy.optimize.minimize (Nelder-Mead) because the overlap
        objective uses NumPy interpolation which is not JAX-traceable. It is
        called once per fit, not in a hot path.
        """
        from scipy.optimize import minimize

        if self.method != "wlf" or self._auto_shift:
            raise ValueError(
                "optimize_wlf_parameters requires a Mastercurve configured with "
                "method='wlf' and auto_shift=False; other shift methods ignore "
                "C1/C2, so the fit would not depend on them."
            )
        check_wlf_fit_preconditions(datasets, self.T_ref)
        C1_prev, C2_prev = self.C1, self.C2

        def shifted_xy(params):
            self.C1, self.C2 = (float(v) for v in params)
            shifted = self.create_mastercurve(datasets, merge=False)
            return (
                [np.asarray(d.x, dtype=float) for d in shifted],
                [np.asarray(d.y) for d in shifted],
            )

        def objective(params):
            try:
                xs, ys = shifted_xy(params)
            except ValueError:  # simplex stepped onto the WLF pole
                return float("inf")
            return _wlf_fit_objective(xs, ys)[0]

        x0 = [float(initial_C1), float(initial_C2)]
        try:
            result = minimize(
                objective,
                x0=x0,
                method="Nelder-Mead",
                options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-10},
            )
            failure = None
            try:
                xs, ys = shifted_xy(result.x)
                pairs = _wlf_fit_objective(xs, ys)[1]
            except ValueError:
                pairs = None
            if pairs is None:
                failure = (
                    "the fitted curves do not form a connected overlap chain "
                    f"(at least {WLF_MIN_OVERLAP_POINTS} points of each curve "
                    "must overlap another curve)"
                )
            elif (worst := max(p[2] for p in pairs.values())) > (
                WLF_MAX_RELATIVE_MISFIT
            ):
                failure = (
                    f"poor fit: relative misfit {worst:.3g} in the overlap "
                    f"exceeds {WLF_MAX_RELATIVE_MISFIT}"
                )
            elif not result.success:
                failure = f"the optimiser did not converge ({result.message})"
            if failure is not None:
                raise ValueError(
                    f"WLF constants could not be fitted from the data: {failure}. "
                    "Supply C1 and C2 explicitly or check that the curves form a "
                    "connected overlap chain in their reduced axis."
                )
            temps = sorted(float(d.metadata["temperature"]) for d in datasets)
            dchi2 = _weakest_wlf_delta_chi2(
                xs, ys, pairs, temps, *result.x, T_ref=self.T_ref
            )
            if not dchi2 >= WLF_MIN_DELTA_CHI2:
                raise ValueError(
                    "WLF constants (C1, C2) are not identifiable: the data are "
                    "uninformative (a WLF-consistent relative shift of "
                    f"{WLF_SHIFT_PROBE_DECADES} decade changes the overlap chi^2 "
                    f"by only {dchi2:.3g} < {WLF_MIN_DELTA_CHI2} relative to the "
                    "residual scatter). Supply C1 and C2 explicitly."
                )
            # Shifts resolved; are the two constants? Propagate the weakest
            # shift standard error to (C1, C2) through the WLF Jacobian.
            sigma_shift = WLF_SHIFT_PROBE_DECADES / np.sqrt(dchi2)
            jac = _wlf_shift_jacobian(temps, *result.x, T_ref=self.T_ref)
            cov = sigma_shift**2 * np.linalg.pinv(jac.T @ jac)
            rel_se = np.sqrt(np.abs(np.diag(cov))) / np.abs(result.x)
            if not np.all(rel_se <= WLF_MAX_RELATIVE_SE):
                raise ValueError(
                    "WLF constants (C1, C2) are not identifiable: the fitted "
                    "shifts fix only a combination of C1 and C2 (relative "
                    f"standard errors {rel_se[0]:.3g}, {rel_se[1]:.3g} exceed "
                    f"{WLF_MAX_RELATIVE_SE}; e.g. shifts linear in T, or too "
                    "narrow a temperature range for the WLF curvature). Supply "
                    "C1 and C2 explicitly."
                )
        except BaseException:
            self.C1, self.C2 = C1_prev, C2_prev
            raise

        C1_opt, C2_opt = (float(v) for v in result.x)
        self.C1 = C1_opt
        self.C2 = C2_opt
        return C1_opt, C2_opt


# WLF fit acceptance criteria (see Mastercurve.optimize_wlf_parameters).
# A pair "overlaps" only with >= 3 measured points of each curve in common:
# a sliver where two curve ends touch carries no shape information.
WLF_MIN_OVERLAP_POINTS = 3
# Relative RMS misfit per overlapping pair. Pure noise of relative s.d. s gives
# about sqrt(2)*s, so 0.10 admits ~5-7% noise; misaligned superpositions of
# informative curves score well above it (0.2-2 in the test fixtures).
WLF_MAX_RELATIVE_MISFIT = 0.10
# Identifiability: a WLF-consistent change of the relative shifts by
# WLF_SHIFT_PROBE_DECADES must raise chi^2 (pair misfits weighted by their
# point count over the pooled residual variance) by WLF_MIN_DELTA_CHI2 in
# every direction, i.e. the shifts are resolved to a standard error of
# <= 0.1/3 decade (~8% in a_T).
WLF_SHIFT_PROBE_DECADES = 0.1
WLF_MIN_DELTA_CHI2 = 9.0
# Floor of the relative noise s.d. (noise-free synthetic data).
WLF_NOISE_FLOOR = 1e-3
# Identifiability of the constants themselves: the weakest shift standard
# error (WLF_SHIFT_PROBE_DECADES / sqrt(min dchi2)) propagated through the WLF
# Jacobian must give relative standard errors <= 50% for both C1 and C2.
WLF_MAX_RELATIVE_SE = 0.5


def _overlap_pairs(
    xs: list[np.ndarray],
    ys: list[np.ndarray],
    min_points: int,
    grid: int = 50,
) -> dict[tuple[int, int], tuple[float, float, float, int]]:
    """``(rmse, rms_y, rmse / rms_y, n)`` of every overlapping curve pair.

    ``n`` is the smaller number of measured points the two curves have in the
    overlap.

    Keyed by ``(i, j)``; a pair counts only if each curve has at least
    ``min_points`` measured points in the common x-range. Interpolation is in
    log10(x) when all x are positive (logarithmically sampled rheology data).
    """
    use_log = all(np.all(x > 0) for x in xs)
    tx = [np.log10(x) if use_log else x for x in xs]
    order = [np.argsort(t) for t in tx]
    out = {}
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            lo = max(tx[i].min(), tx[j].min())
            hi = min(tx[i].max(), tx[j].max())
            if hi <= lo:
                continue
            n_i = np.count_nonzero((tx[i] >= lo) & (tx[i] <= hi))
            n_j = np.count_nonzero((tx[j] >= lo) & (tx[j] <= hi))
            if min(n_i, n_j) < min_points:
                continue
            g = np.linspace(lo, hi, grid)
            sq_diff = np.zeros(grid)
            sq_mag = np.zeros(grid)
            # Complex G*: real and imaginary parts are compared separately.
            parts = (
                (np.real, np.imag)
                if (np.iscomplexobj(ys[i]) or np.iscomplexobj(ys[j]))
                else (np.real,)
            )
            for part in parts:
                yi = np.interp(g, tx[i][order[i]], part(ys[i])[order[i]])
                yj = np.interp(g, tx[j][order[j]], part(ys[j])[order[j]])
                sq_diff += (yi - yj) ** 2
                sq_mag += ((yi + yj) / 2) ** 2
            rmse = float(np.sqrt(np.mean(sq_diff) / len(parts)))
            rms_y = float(np.sqrt(np.mean(sq_mag) / len(parts)))
            rel = rmse / rms_y if rms_y > 0 else (0.0 if rmse == 0 else np.inf)
            out[(i, j)] = (rmse, rms_y, rel, int(min(n_i, n_j)))
    return out


def _overlap_components(n: int, pairs) -> list[int]:
    """Connected-component label of each curve in the overlap graph."""
    label = list(range(n))

    def root(k):
        while label[k] != k:
            label[k] = label[label[k]]
            k = label[k]
        return k

    for i, j in pairs:
        label[root(i)] = root(j)
    return [root(k) for k in range(n)]


def _overlap_connected(n: int, pairs) -> bool:
    return len(set(_overlap_components(n, pairs))) == 1


def _wlf_fit_objective(xs, ys):
    """(objective, pairs) for the WLF fit; ``pairs`` is None if disconnected.

    Connected: sum of relative pair misfits (each in [0, ~2]). Summing, rather
    than averaging, means an extra overlapping pair can never lower the score;
    it does not stop a candidate from shedding a hard pair (that lowers the
    sum too). Protection against that comes from the acceptance checks in
    ``optimize_wlf_parameters`` (connectivity, per-pair goodness of fit, shift
    informativeness), not from the objective itself.
    Disconnected: 1e3 * (1 + summed log10 gap between the components), so any
    connected candidate scores better and the simplex is pulled towards
    overlap.
    """
    pairs = _overlap_pairs(xs, ys, WLF_MIN_OVERLAP_POINTS)
    comps = _overlap_components(len(xs), pairs)
    if len(set(comps)) == 1:
        return float(sum(p[2] for p in pairs.values())), pairs
    # Span (in decades) of each component; gap = distance between neighbours.
    lx = [np.log10(np.abs(x[x != 0])) for x in xs]
    spans = {}
    for k, c in enumerate(comps):
        lo, hi = lx[k].min(), lx[k].max()
        a, b = spans.get(c, (lo, hi))
        spans[c] = (min(a, lo), max(b, hi))
    ordered = sorted(spans.values())
    gap = sum(
        max(0.0, nxt[0] - cur[1])
        for cur, nxt in zip(ordered[:-1], ordered[1:], strict=True)
    )
    return 1e3 * (1.0 + len(ordered) - 1 + gap), None


def _wlf_shift_jacobian(temps, C1: float, C2: float, T_ref: float) -> np.ndarray:
    """d log10 a_T(T_i) / d(C1, C2), mean-centred over the curves.

    Centring removes the common shift, which curve overlap cannot observe.
    """
    dT = np.asarray(temps, dtype=float) - T_ref
    jac = np.stack([-dT / (C2 + dT), C1 * dT / (C2 + dT) ** 2], axis=1)
    return jac - jac.mean(axis=0)


def _weakest_wlf_delta_chi2(xs, ys, pairs, temps, C1: float, C2: float, T_ref: float):
    """Smallest chi^2 rise over WLF-consistent probes of the optimum.

    chi^2 = sum over the optimum's overlapping pairs of n_p * r_p^2 / s^2,
    with r_p the relative RMS pair misfit, n_p the pair's point count and s^2
    the pooled residual variance at the optimum, SSR / (N - 2) (two fitted
    constants), floored at ``WLF_NOISE_FLOOR**2`` for noise-free data. The
    residual includes interpolation error, so it is the resolution the data
    actually support.

    The linearised map (dC1, dC2) -> d log a_T(T_i), with d log a_T = -dT/(C2+dT)
    dC1 + C1 dT/(C2+dT)^2 dC2, is mean-centred over the curves (a common shift
    is not observable) and orthonormalised by SVD. 360 unit directions spread
    uniformly over that 2-D subspace of *shift* space are probed, each scaled
    so the largest relative shift change between two curves is
    ``WLF_SHIFT_PROBE_DECADES``. Sampling in shift space (not raw (C1, C2),
    where shifts respond ~10x more to C1) covers every combination, including
    one that moves a single curve against the others. Probes re-score only the
    optimum's pairs (a pair that stops overlapping keeps its optimum misfit),
    so losing or gaining overlap is never counted as information. For each
    direction the smaller one-sided rise is used.
    """
    # Pooled residual variance at the optimum, with 2 degrees of freedom
    # removed for the fitted constants (the usual SSR / (N - k) estimate).
    n_tot = sum(p[3] for p in pairs.values())
    ssr = sum(p[3] * p[2] ** 2 for p in pairs.values())
    var = max(ssr / max(n_tot - 2, 1), WLF_NOISE_FLOOR**2)
    weight = {k: p[3] / var for k, p in pairs.items()}
    base = sum(weight[k] * p[2] ** 2 for k, p in pairs.items())
    jac = _wlf_shift_jacobian(temps, C1, C2, T_ref)
    basis = np.linalg.svd(jac, full_matrices=False)[0]
    rises = []
    for theta in np.linspace(0.0, np.pi, 360, endpoint=False):
        ds = basis @ np.array([np.cos(theta), np.sin(theta)])
        if np.ptp(ds) == 0:
            continue
        ds = ds * WLF_SHIFT_PROBE_DECADES / np.ptp(ds)
        sides = []
        for sign in (1.0, -1.0):
            moved = [x * 10.0 ** (sign * d) for x, d in zip(xs, ds, strict=True)]
            probe = _overlap_pairs(moved, ys, 1)
            sides.append(
                sum(w * probe.get(k, pairs[k])[2] ** 2 for k, w in weight.items())
            )
        rises.append(min(sides) - base)
    return float(min(rises)) if rises else 0.0


def check_wlf_fit_preconditions(datasets: list[RheoData], T_ref: float) -> None:
    """Raise ValueError unless (C1, C2) are identifiable from ``datasets``.

    Curve overlap is invariant to a common rescaling of all shift factors, so
    only ratios a_T(Ti)/a_T(Tj) are observable. Fitting the two constants needs
    two independent ratios, i.e. at least three distinct curve temperatures
    (with only the reference and one other temperature, a single shift
    C1*dT/(C2+dT) is known and many (C1, C2) pairs reproduce it).
    """
    temps = []
    for d in datasets:
        meta = d.metadata or {}
        if "temperature" not in meta:
            raise ValueError("All datasets must have 'temperature' in metadata")
        temps.append(float(meta["temperature"]))
    n_distinct = len({round(t, 9) for t in temps})
    if n_distinct < 3:
        raise ValueError(
            "WLF constants (C1, C2) are not identifiable: fitting two constants "
            "needs at least three distinct curve temperatures (two independent "
            f"relative shifts; the reference temperature {T_ref} K counts only if "
            f"a curve was measured there); got {n_distinct}. Supply C1 and C2 "
            "explicitly."
        )


__all__ = ["Mastercurve"]
