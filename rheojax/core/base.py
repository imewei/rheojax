"""Base classes for models and transforms with JAX support.

This module provides abstract base classes that define consistent interfaces
for all models and transforms in the rheojax package, with full JAX support.
"""

from __future__ import annotations

import copy
import warnings
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np

from rheojax.core._validation import reject_removed_options, validate_predict_input
from rheojax.core.bayesian import BayesianMixin, BayesianResult
from rheojax.core.fit_orchestrator import FitOrchestrator, _implied_flow_mode
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.parameters import Parameter, ParameterSet
from rheojax.core.test_modes import (
    check_test_mode_supported,
    declared_test_mode,
    drop_unknown_test_mode,
    heuristic_test_mode,
)
from rheojax.logging import get_logger

if TYPE_CHECKING:
    from rheojax.core.data import RheoData
    from rheojax.core.fit_check import FitReference

# Module-level logger
logger = get_logger(__name__)


def _as_complex_if_two_column(y: np.ndarray) -> np.ndarray:
    """Convert the (N, 2) ``[G', G'']`` convention to a complex (N,) array."""
    if not np.iscomplexobj(y) and y.ndim == 2 and y.shape[1] == 2:
        return y[:, 0] + 1j * y[:, 1]
    return y


# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()

# Type alias for arrays (accepts both NumPy and JAX arrays)
# Note: jnp.ndarray is dynamically imported, so we use np.ndarray for type checking
type ArrayLike = np.ndarray


def _angular_x(data: Any) -> np.ndarray:
    """Model-input x for a RheoData (Hz tags become rad/s); see core.data."""
    from rheojax.core.data import angular_frequency_x

    return angular_frequency_x(data)


class BaseModel(BayesianMixin, ABC):
    """Abstract base class for all rheological models.

    This class defines the standard interface that all models must implement,
    supporting JAX arrays, scikit-learn style APIs,
    and Bayesian inference via NumPyro NUTS.

    Every subclass must implement ``_fit()`` and ``_predict()``. All subclasses
    additionally inherit the Bayesian *methods* from BayesianMixin, including:
    - fit_bayesian(): Bayesian parameter estimation using NUTS
    - sample_prior(): Sample from prior distributions
    - get_credible_intervals(): Compute highest density intervals

    However, calling ``fit_bayesian()`` only works if the subclass *also*
    defines a ``model_function(X, params, **kwargs)`` method (not enforced as
    an abstractmethod here to avoid forcing every model, including ones that
    only ever do point-estimation, to implement it). Without ``model_function``,
    ``fit_bayesian()`` raises ``AttributeError`` at call time
    (see ``BayesianMixin._validate_bayesian_requirements``). Check
    ``hasattr(instance, 'model_function')`` — not ``hasattr(instance, 'fit_bayesian')``,
    which is always ``True`` — to determine whether a given model actually
    supports Bayesian fitting.

    The fit() method uses NLSQ optimization by default for fast point estimation,
    which can be used to warm-start Bayesian inference.
    """

    # Values and key of the last successful fit(), for the Bayesian fit check.
    _fit_reference: FitReference | None = None
    # Solver status published by the fit that just ran (None: the model did not
    # publish one); reset at the start of every fit(). The fit check trusts
    # nothing else as evidence of convergence.
    _fit_success: bool | None = None

    def __init__(self):
        """Initialize base model."""
        logger.debug("Initializing model", model=self.__class__.__name__)
        self.parameters = ParameterSet()
        self.fitted_ = False
        self._nlsq_result = None  # Store NLSQ optimization result
        self._bayesian_result = None  # Store Bayesian inference result
        self.X_data = None  # Store data for Bayesian inference
        self.y_data = None
        self._last_fit_kwargs: dict = {}  # Protocol state for Bayesian forwarding
        self._closure_cache: OrderedDict = OrderedDict()

    @abstractmethod
    def _fit(self, X: ArrayLike, y: ArrayLike, **kwargs) -> BaseModel:
        """Internal fit implementation to be overridden by subclasses.

        Args:
            X: Input features
            y: Target values
            **kwargs: Additional fitting options

        Returns:
            self for method chaining
        """
        pass

    @abstractmethod
    def _predict(self, X: ArrayLike, **kwargs) -> ArrayLike:
        """Internal predict implementation to be overridden by subclasses.

        Args:
            X: Input features
            **kwargs: Additional prediction options

        Returns:
            Predictions
        """
        pass

    def _standard_nlsq_fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        model_fn,
        *,
        test_mode=None,
        default_test_mode=None,
        normalize: bool = True,
        **kwargs,
    ) -> Self:
        """Standard NLSQ fitting pipeline for models with a stateless model_fn.

        Handles: RheoData unpacking, test_mode resolution/caching,
        objective creation, optimization, result validation, fitted_ flag.

        Args:
            X: Input array (or RheoData)
            y: Target array (or None if X is RheoData)
            model_fn: Stateless function(x, params) -> prediction.
                Called by the optimizer; must capture test_mode from enclosing scope.
            test_mode: Optional test mode override
            default_test_mode: Default test mode when not provided by data or kwargs.
                If None, defaults to 'relaxation'.
            normalize: Whether to normalize the objective (default True)
            **kwargs: Passed through to nlsq_optimize (use_jax, method, max_iter, etc.)

        Returns:
            self for method chaining
        """
        from rheojax.core.data import RheoData
        from rheojax.logging import log_fit
        from rheojax.utils.optimization import (
            create_least_squares_objective,
            nlsq_optimize,
        )

        # --- 1. Unpack RheoData vs raw arrays ---
        if isinstance(X, RheoData):
            rheo_data = X
            x_np = np.asarray(_angular_x(rheo_data), dtype=float)
            y_raw = _as_complex_if_two_column(np.asarray(rheo_data.y))
            if np.iscomplexobj(y_raw):
                y_np = y_raw.astype(np.complex128)
            else:
                y_np = y_raw.astype(float)
            supplied = test_mode if test_mode is not None else kwargs.get("test_mode")
            resolved_test_mode = (
                supplied if supplied is not None else rheo_data.test_mode
            )
        else:
            x_np = np.asarray(X, dtype=float)
            y_raw = _as_complex_if_two_column(np.asarray(y))
            if np.iscomplexobj(y_raw):
                y_np = y_raw.astype(np.complex128)
            else:
                y_np = y_raw.astype(float)
            supplied = test_mode if test_mode is not None else kwargs.get("test_mode")
            if supplied is not None:
                resolved_test_mode = supplied
            elif np.iscomplexobj(y_np):
                resolved_test_mode = "oscillation"
            else:
                resolved_test_mode = (
                    default_test_mode if default_test_mode is not None else "relaxation"
                )

        # --- 2. Cache test_mode for Bayesian pipeline ---
        self._test_mode = resolved_test_mode

        # Determine test_mode string for logging
        test_mode_str = (
            resolved_test_mode.name
            if hasattr(resolved_test_mode, "name")
            else str(resolved_test_mode)
        )
        # x_np is always an ndarray (np.asarray above), so hasattr(shape) is
        # always True; a 0-d array (scalar X) has shape == () and shape[0]
        # raises IndexError. Guard on ndim instead, matching the (1,)
        # scalar-fallback used by the sibling data_shape computations in
        # predict()/fit_predict()/fit_bayesian().
        data_shape = (int(x_np.shape[0]),) if x_np.ndim > 0 else (1,)

        x_data = jnp.array(x_np)
        y_data = jnp.array(y_np)

        # --- 3. Optimize ---
        with log_fit(
            logger,
            model=self.__class__.__name__,
            data_shape=data_shape,
            test_mode=test_mode_str,
        ):
            # Honor use_log_residuals from kwargs (set by BaseModel's auto-detect
            # in _detect_optimization_strategy or passed explicitly via fit()).
            # Without this the flag is silently dropped for every model that
            # routes through _standard_nlsq_fit (e.g. Zener, Jeffreys).
            use_log_residuals = kwargs.get("use_log_residuals", False)
            logger.debug(
                "Creating least squares objective",
                normalize=normalize,
                use_log_residuals=use_log_residuals,
            )
            objective = create_least_squares_objective(
                model_fn,
                x_data,
                y_data,
                normalize=normalize,
                use_log_residuals=use_log_residuals,
            )

            logger.debug(
                "Starting NLSQ optimization",
                use_jax=kwargs.get("use_jax", True),
                method=kwargs.get("method", "auto"),
                max_iter=kwargs.get("max_iter", 1000),
            )

            # Forward optimizer options the caller set explicitly; without this
            # workflow/tolerances were silently dropped for every model that
            # routes through _standard_nlsq_fit.
            opt_kwargs = {
                k: kwargs[k]
                for k in (
                    "ftol",
                    "xtol",
                    "gtol",
                    "workflow",
                    "auto_bounds",
                    "stability",
                    "fallback",
                    "compute_diagnostics",
                    "compute_covariance",
                    "callback",
                )
                if k in kwargs
            }
            n_starts = int(kwargs.get("n_starts", 5))
            try:
                if kwargs.get("use_multi_start") and n_starts > 1:
                    from rheojax.utils.optimization import nlsq_multistart_optimize

                    result = nlsq_multistart_optimize(
                        objective,
                        self.parameters,
                        n_starts=n_starts,
                        use_jax=kwargs.get("use_jax", True),
                        method=kwargs.get("method", "auto"),
                        perturb_factor=kwargs.get("perturb_factor", 0.3),
                        max_iter=kwargs.get("max_iter", 1000),
                        **opt_kwargs,
                    )
                else:
                    result = nlsq_optimize(
                        objective,
                        self.parameters,
                        use_jax=kwargs.get("use_jax", True),
                        method=kwargs.get("method", "auto"),
                        max_iter=kwargs.get("max_iter", 1000),
                        **opt_kwargs,
                    )
            except Exception as e:
                logger.error(
                    "NLSQ optimization raised exception",
                    error_type=type(e).__name__,
                    error_message=str(e),
                    exc_info=True,
                )
                raise

            # --- 4. Validate ---
            if not result.success:
                _n_points = int(x_np.shape[0]) if x_np.ndim > 0 else 1
                if not np.isfinite(result.fun) or result.fun > 1e6 * _n_points:
                    logger.error(
                        "Optimization failed",
                        message=result.message,
                        iterations=getattr(result, "nit", None),
                    )
                    raise RuntimeError(
                        f"Optimization failed: {result.message}. "
                        f"Try adjusting initial values, bounds, or max_iter."
                    )
                else:
                    logger.warning(
                        "Optimization did not fully converge",
                        message=result.message,
                        model=self.__class__.__name__,
                    )

            self._nlsq_result = result
            self._fit_success = bool(result.success)
            self.fitted_ = True

            logger.debug(
                "Optimization completed successfully",
                iterations=getattr(result, "nit", None),
                final_cost=getattr(result, "fun", None),
            )

        return self

    def _detect_optimization_strategy(
        self,
        X: ArrayLike,
        use_log_residuals: bool | None,
        use_multi_start: bool | None,
        n_starts: int,
    ) -> tuple[bool, bool]:
        """Auto-detect optimization strategy based on data range.

        Args:
            X: Input data
            use_log_residuals: User-specified setting or None for auto-detect
            use_multi_start: User-specified setting or None for auto-detect
            n_starts: Number of starts for multi-start optimization

        Returns:
            Tuple of (use_log_residuals, use_multi_start) with defaults applied
        """
        if use_log_residuals is not None and use_multi_start is not None:
            return use_log_residuals, use_multi_start

        try:
            from rheojax.core.data import RheoData
            from rheojax.utils.data_quality import detect_data_range_decades

            x_array = X.x if isinstance(X, RheoData) else X
            if x_array is None:
                raise ValueError("RheoData.x is None; cannot detect data range")
            decades = detect_data_range_decades(np.asarray(x_array))

            if use_log_residuals is None:
                if decades > 8.0:
                    use_log_residuals = True
                    logger.info(
                        "Auto-enabling log-residuals for wide range",
                        model=self.__class__.__name__,
                        decades=f"{decades:.1f}",
                    )
                else:
                    use_log_residuals = False

            if use_multi_start is None:
                if decades > 10.0:
                    use_multi_start = True
                    logger.info(
                        "Auto-enabling multi-start optimization for very wide range",
                        model=self.__class__.__name__,
                        decades=f"{decades:.1f}",
                        n_starts=n_starts,
                    )
                else:
                    use_multi_start = False

        except Exception as e:
            logger.debug(
                "Range detection failed",
                model=self.__class__.__name__,
                error=str(e),
            )
            use_log_residuals = (
                use_log_residuals if use_log_residuals is not None else False
            )
            use_multi_start = use_multi_start if use_multi_start is not None else False

        return use_log_residuals, use_multi_start

    def _check_compatibility(
        self,
        X: ArrayLike,
        y: ArrayLike,
        test_mode: str | None,
    ) -> dict | None:
        """Check model-data compatibility and return result.

        Args:
            X: Input data
            y: Target data
            test_mode: Test mode ('relaxation', 'oscillation', etc.)

        Returns:
            Compatibility dict if check succeeds, None otherwise
        """
        try:
            from rheojax.utils.compatibility import check_model_compatibility

            return check_model_compatibility(
                model=self,
                t=X if test_mode == "relaxation" else None,
                G_t=y if test_mode == "relaxation" else None,
                omega=X if test_mode == "oscillation" else None,
                G_star=y if test_mode == "oscillation" else None,
                test_mode=test_mode,
            )
        except Exception as exc:
            logger.debug(
                "Compatibility check failed",
                model=self.__class__.__name__,
                error=str(exc),
            )
            return None

    def _make_error_result(self, test_mode: str | None, error: Exception):
        """Build a :class:`FitResult` that records a failed fit attempt."""
        from rheojax.core.fit_result import FitResult

        return FitResult(
            model_name=getattr(self, "_registry_name", self.__class__.__name__),
            model_class_name=self.__class__.__name__,
            protocol=test_mode,
            params={
                name: (
                    v
                    if (v := self.parameters.get_value(name)) is not None
                    else float("nan")
                )
                for name in self.parameters.keys()
            },
            params_units={
                name: getattr(self.parameters[name], "units", "") or ""
                for name in self.parameters.keys()
            },
            n_params=len(list(self.parameters.keys())),
            optimization_result=None,
            metadata={
                "error": str(error),
                "error_type": type(error).__name__,
            },
        )

    def _enhance_error_with_compatibility(
        self,
        error: RuntimeError,
        X: ArrayLike,
        y: ArrayLike,
        test_mode: str | None,
    ) -> RuntimeError:
        """Enhance optimization error with compatibility information.

        Args:
            error: Original RuntimeError
            X: Input data
            y: Target data
            test_mode: Test mode

        Returns:
            Enhanced RuntimeError or original if enhancement fails
        """
        error_msg = str(error)

        if (
            "Optimization failed" not in error_msg
            and "did not converge" not in error_msg
        ):
            return error

        compatibility = self._check_compatibility(X, y, test_mode)
        if compatibility is None or compatibility.get("compatible", True):
            return error

        try:
            from rheojax.utils.compatibility import format_compatibility_message

            compat_msg = format_compatibility_message(compatibility)
            enhanced_msg = (
                f"{error_msg}\n\n"
                f"Model-data compatibility issue detected:\n"
                f"{compat_msg}\n\n"
                f"Note: This model may not be appropriate for your data. "
                f"In model comparison pipelines, it's normal for some models "
                f"to fail when their underlying physics doesn't match the material behavior."
            )
            return RuntimeError(enhanced_msg)
        except Exception as exc:
            logger.debug(
                "Failed to enhance error with compatibility info",
                error=str(exc),
            )
            return error

    # ------------------------------------------------------------------
    # Passive-domain flag (coupled parameter constraints)
    # ------------------------------------------------------------------
    # A model whose box bounds cannot express its passive domain (e.g. the
    # order coupling beta <= alpha) overrides both members. The domain is
    # flagged, not enforced: a stored fit outside it stays loadable.
    _passive_domain: str | None = None
    _passive_quiet: bool = False

    def _admissible_mask(self, p: dict[str, Any]) -> Any:
        """True where the parameters ``p`` (scalars or draws) are passive."""
        return True

    def _warn_if_inadmissible(self, draws: dict[str, Any] | None = None) -> None:
        """Emit ``RheoJaxPhysicsWarning`` when parameters leave the passive domain.

        With ``draws`` (posterior samples) the warning reports the fraction of
        draws outside the domain; otherwise the current parameter values are
        checked. Call only from public entry points, never from jitted kernels.
        """
        if self._passive_domain is None or self._passive_quiet:
            return
        import warnings

        from rheojax.io._exceptions import RheoJaxPhysicsWarning

        if draws is None:
            p = {
                k: float(v)
                for k in self.parameters.keys()
                if (v := self.parameters.get_value(k)) is not None
            }
            where = "parameters"
        else:
            p = {k: np.asarray(v) for k, v in draws.items()}
            where = "posterior draws"
        bad = 1.0 - float(np.mean(np.asarray(self._admissible_mask(p), dtype=float)))
        if bad > 0.0:
            share = "" if draws is None else f" ({bad:.0%} of the draws)"
            warnings.warn(
                f"{type(self).__name__} {where} are outside the passive domain "
                f"{self._passive_domain}{share}; the predicted storage or loss "
                "modulus can be negative.",
                RheoJaxPhysicsWarning,
                stacklevel=3,
            )

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike | None = None,
        method: str = "nlsq",
        check_compatibility: bool = False,
        use_log_residuals: bool | None = None,
        use_multi_start: bool | None = None,
        n_starts: int = 5,
        perturb_factor: float = 0.3,
        auto_init: bool = False,
        return_result: bool = False,
        check_physics: bool = False,
        uncertainty: str | None = None,
        **kwargs,
    ) -> BaseModel | Any:
        """Fit the model to data using NLSQ optimization.

        This method uses NLSQ (GPU-accelerated nonlinear least squares) by default
        for fast point estimation. The optimization result is stored for potential
        warm-starting of Bayesian inference.

        For very wide frequency ranges (>10 decades), multi-start optimization is
        automatically enabled to escape local minima.

        Args:
            X: Input features
            y: Target values
            method: Optimization method ('nlsq' by default for compatibility)
            check_compatibility: Whether to check model-data compatibility before
                fitting. If True, warns when model may not be appropriate for data.
                Default is False for backward compatibility.
            use_log_residuals: Whether to use log-space residuals for fitting.
                Recommended for wide frequency ranges (>8 decades) to prevent
                optimizer bias. If None (default), automatically detected based
                on data range. Explicit True/False overrides auto-detection.
            use_multi_start: Whether to use multi-start optimization to escape
                local minima. Recommended for very wide ranges (>10 decades).
                If None (default), automatically enabled for >10 decades.
            n_starts: Number of random starts for multi-start optimization (default: 5)
            perturb_factor: Perturbation magnitude for multi-start random starts (default: 0.3).
                Parameters are perturbed by ± perturb_factor * (value or range).
                Larger values (0.7-0.9) explore wider parameter space.
            auto_init: If True, calls ``auto_p0()`` to estimate initial parameters
                from data before running the optimizer (default: False).
            return_result: If True, returns a ``FitResult`` instead of ``self``.
                This intentionally breaks method chaining for workflows that need
                structured result objects (default: False).
            check_physics: If True, runs post-fit physics validation and emits
                ``RheoJaxPhysicsWarning`` for any violations (default: False).
            uncertainty: Post-fit uncertainty method. ``"hessian"`` for fast
                Cramér-Rao bounds, ``"bootstrap"`` for residual bootstrap CIs,
                or ``None`` to skip (default: None).
            **kwargs: Additional fitting options passed to _fit()

        Returns:
            ``self`` for method chaining (default), or ``FitResult`` if
            ``return_result=True``.

        Example:
            >>> model = Maxwell()
            >>> model.fit(t, G_data)  # Uses NLSQ by default
            >>> model.fit(t, G_data, method='nlsq', max_iter=1000)
            >>> model.fit(t, G_data, check_compatibility=True)  # Check compatibility
            >>> model.fit(omega, G_star, use_log_residuals=True)  # Force log-residuals
            >>> model.fit(mastercurve, None, use_multi_start=True, n_starts=10)  # Multi-start
            >>> result = model.fit(t, G_data, return_result=True)  # Structured result
            >>> result = model.fit(t, G_data, auto_init=True, check_physics=True,
            ...                    return_result=True)  # Full pipeline
        """
        reject_removed_options(kwargs)
        drop_unknown_test_mode(kwargs)
        _tm = kwargs.get("test_mode")
        _explicit = _tm is not None
        if _tm is None:
            _tm = declared_test_mode(X, confident_only=True)
        check_test_mode_supported(type(self), _tm, strict=_explicit)
        # The orchestrator calls predict() to build a FitResult; silence the
        # advisory there so a fit reports the domain once.
        was_quiet, self._passive_quiet = self._passive_quiet, True
        self._fit_success = None
        nlsq_before = self._nlsq_result
        from rheojax.core.data import RheoData

        # Source labels of the RheoData passed (before any frequency conversion);
        # an explicit ``y`` replaces the RheoData's own, so its label is unknown.
        units = (
            (X.x_units, X.y_units if y is None else None)
            if isinstance(X, RheoData)
            else None
        )
        try:
            fitted = FitOrchestrator().execute(
                self,
                X,
                y,
                method=method,
                check_compatibility=check_compatibility,
                use_log_residuals=use_log_residuals,
                use_multi_start=use_multi_start,
                n_starts=n_starts,
                perturb_factor=perturb_factor,
                auto_init=auto_init,
                return_result=return_result,
                check_physics=check_physics,
                uncertainty=uncertainty,
                **kwargs,
            )
        finally:
            self._passive_quiet = was_quiet
        self._store_fit_reference(fitted, nlsq_before, units)
        if not check_physics:  # check_fit_physics reports the same domain
            self._warn_if_inadmissible()
        return fitted

    def _store_fit_reference(
        self, fitted: Any, nlsq_before: Any, units: tuple | None
    ) -> None:
        """Snapshot the fitted values for the Bayesian fit check.

        Runs after every ``fit()`` that returned (not after a failed one that
        ``return_result=True`` turned into an error result) and never raises:
        without a snapshot the check simply fits a copy.
        """
        meta = getattr(fitted, "metadata", None)
        if fitted is not self and isinstance(meta, dict) and "error" in meta:
            return
        try:
            from rheojax.core.fit_check import snapshot_after_fit

            # Evidence of convergence: the status the model published during
            # this fit, else the success flag of a solver result this fit
            # stored (a different object from the one present before it).
            # A FitResult rebuilt from predict() or an older _nlsq_result says
            # nothing about this solve.
            flag = self._fit_success
            result = self._nlsq_result
            if flag is None and result is not nlsq_before:
                flag = getattr(result, "success", None)
                if not isinstance(flag, (bool, np.bool_)):
                    flag = None
            self._fit_reference = snapshot_after_fit(
                self, converged=None if flag is None else bool(flag), units=units
            )
        except Exception:
            logger.warning(
                "Could not record the fit reference; fit_bayesian will fit a copy",
                model=self.__class__.__name__,
                exc_info=True,
            )
            self._fit_reference = None

    def _fit_check_context(self, protocol_kwargs: dict) -> dict:
        """Forward-protocol kwargs for ``model_function`` and ``plan``.

        The kwargs ``fit()`` must receive so that its forward model equals the
        sampler's ``model_function``. Models whose forward model depends on
        state beyond the call kwargs (cached protocol inputs, a stored
        ``yield_type``) add it here. The reference snapshot and the later
        ``plan`` are keyed on this one resolved context.
        """
        return dict(protocol_kwargs)

    def _fit_check_reference_fit_kwargs(self) -> dict:
        """Extra ``fit`` options for the fit check's internal reference fit only.

        Never passed to the public fit or to NUTS. Default: none.
        """
        return {}

    # Attribute names of constructor settings, outside the parameters, that
    # shape the forward (grid sizes, solver discretisation, variants).
    _fit_check_settings: tuple[str, ...] = ()

    def _fit_check_identity(self) -> dict:
        """Constructor settings, outside the parameters, that shape the forward.

        Part of the fit reference's key, so a snapshot of one configuration is
        not taken as the reference for another. Default: the values of
        ``_fit_check_settings`` (none unless a model declares them). A declared
        name that is not an attribute raises ``AttributeError``, so a typo
        shows up as a flagged check failure, not as a key built from ``None``.
        """
        return {
            name.lstrip("_"): getattr(self, name) for name in self._fit_check_settings
        }

    def _fit_check_unavailable(
        self, X: Any, test_mode: Any, sampler_options: dict
    ) -> str | None:
        """Reason the fit check cannot score this call, or ``None`` (default).

        Models whose forward model, as the sampler traces it, can differ from
        the one the check evaluates on the concrete data override this.
        ``sampler_options`` holds the call's ``jit_model_args``.
        """
        return None

    def _fit_check_clone(self) -> BaseModel:
        """Independent copy for the fit check: the model, minus sampler state.

        Parameters, bounds, fixed flags, priors and protocol state are copied;
        the Bayesian result, the sampler closure cache and the fit reference
        are not (the memo hands them to ``deepcopy`` pre-resolved), so fitting
        the copy cannot touch the original.
        """
        from rheojax.core.fit_check import FitCheckUnavailable

        memo: dict[int, Any] = {}
        for name, empty in (
            ("_bayesian_result", None),
            ("_closure_cache", OrderedDict()),
            ("_fit_reference", None),
        ):
            held = getattr(self, name, None)
            if held is not None:
                memo[id(held)] = empty
        try:
            clone = copy.deepcopy(self, memo)
        except Exception as exc:
            raise FitCheckUnavailable("model cannot be copied") from exc
        # A copy hook may hand back the model itself or a shell over the same
        # parameter objects; clearing or fitting that would change this model.
        own = {id(p) for p in self.parameters.values()}
        if (
            clone is self
            or clone.parameters is self.parameters
            or any(id(p) in own for p in clone.parameters.values())
        ):
            raise FitCheckUnavailable("model copy is not independent")
        clone._bayesian_result = None
        clone._closure_cache = OrderedDict()
        clone._fit_reference = None
        return clone

    def precompile(
        self,
        test_mode: str = "relaxation",
        X: ArrayLike | None = None,
        y: ArrayLike | None = None,
    ) -> float:
        """Precompile NLSQ residual functions to eliminate JIT cold-start.

        Triggers JIT compilation by running a minimal fit (``max_iter=1``)
        with dummy data. The model parameters are reset afterwards so
        the model is left in its original state.

        This is useful for interactive sessions or benchmarks where the
        ~870ms first-fit JIT overhead should be excluded.

        Args:
            test_mode: Test mode to precompile for (default: 'relaxation').
            X: Optional input data for shape inference. If None, uses a
                10-point logspace array.
            y: Optional output data. If None, generates ones matching X.

        Returns:
            Compilation time in seconds.

        Example:
            >>> model = Maxwell()
            >>> t = model.precompile(test_mode='relaxation')
            >>> print(f"Compiled in {t:.2f}s")
            >>> model.fit(X, y)  # No JIT overhead
        """
        import time

        logger.info("Starting NLSQ precompilation", model=self.__class__.__name__)

        # Save current state (params, fitted, test_mode, fit kwargs)
        saved_params = {
            name: self.parameters.get_value(name) for name in self.parameters
        }
        saved_fitted = self.fitted_
        saved_nlsq_result = self._nlsq_result
        _had_test_mode = hasattr(self, "_test_mode")  # BASE-003: track if attr existed
        saved_test_mode = getattr(self, "_test_mode", None)
        _raw = getattr(self, "_last_fit_kwargs", None)
        saved_last_fit_kwargs: dict = copy.deepcopy(_raw) if _raw is not None else {}

        # Generate dummy data if not provided
        if X is None:
            X = np.logspace(-2, 2, 10, dtype=np.float64)
        X_arr = np.asarray(X, dtype=np.float64)
        if y is None:
            y = np.ones_like(X_arr, dtype=np.float64)

        start_time = time.perf_counter()

        try:
            with self.parameters.hold_fixed():
                self._fit(X_arr, y, test_mode=test_mode, max_iter=1)
        except Exception as e:
            logger.warning(
                "NLSQ precompilation fit failed — JIT may still have compiled",
                error=str(e),
            )

        compile_time = time.perf_counter() - start_time

        # Restore original state
        for name, value in saved_params.items():
            if value is not None:
                self.parameters.set_value(name, value)
            else:
                self.parameters._parameters[name].value = None
        self.fitted_ = saved_fitted
        self._nlsq_result = saved_nlsq_result
        # BASE-003: only restore _test_mode if the attribute existed before
        if _had_test_mode:
            self._test_mode = saved_test_mode
        elif hasattr(self, "_test_mode"):
            del self._test_mode
        # Restore original _last_fit_kwargs (empty dict if it didn't exist before)
        self._last_fit_kwargs = saved_last_fit_kwargs

        logger.info(
            "NLSQ precompilation completed",
            compile_time_seconds=compile_time,
            model=self.__class__.__name__,
        )

        return compile_time

    def fit_bayesian(  # extends BayesianMixin signature
        self,
        X: ArrayLike | RheoData,
        y: ArrayLike | None = None,
        num_warmup: int = 1000,
        num_samples: int = 2000,
        num_chains: int = 4,
        initial_values: dict[str, float] | None = None,
        test_mode: str | None = None,
        seed: int | None = None,
        fit_check: Literal["warn", "raise", "off"] = "off",
        warm_start: bool = False,
        **nuts_kwargs,
    ) -> BayesianResult:
        """Perform Bayesian inference using NumPyro NUTS sampler.

        This method delegates to BayesianMixin.fit_bayesian() to run NUTS sampling
        for Bayesian parameter estimation. If initial_values is not provided and
        the model has been previously fitted with fit(), the NLSQ point estimates
        are automatically used for warm-starting.

        Multi-chain sampling is enabled by default (num_chains=4) to provide
        reliable convergence diagnostics (R-hat, ESS) and parallel execution
        on multi-GPU systems.

        Args:
            X: Independent variable data (input features) or RheoData object
            y: Dependent variable data (observations to fit). If X is RheoData,
                y is ignored and extracted from X.
            num_warmup: Number of warmup/burn-in iterations (default: 1000)
            num_samples: Number of posterior samples per chain (default: 2000)
            num_chains: Number of MCMC chains (default: 4). Multiple chains
                enable proper R-hat computation and parallel execution.
                Chain method is auto-selected: 'parallel' on multi-GPU,
                'vectorized' on single GPU/CPU.
            initial_values: Optional dict of initial parameter values for
                warm-start. If None and model is fitted, uses NLSQ estimates.
            test_mode: Explicit test mode (e.g., 'relaxation', 'creep', 'oscillation').
                If None, inferred from RheoData.metadata['test_mode'] or defaults
                to 'relaxation'. Overrides RheoData metadata if provided.
            seed: Random seed for reproducibility. If None, uses seed=0 for
                deterministic results. Set to different values for independent runs.
            fit_check: ``"off"`` (default), ``"warn"`` or ``"raise"``; any other
                value is a ``ValueError`` before sampling. With ``"warn"`` or
                ``"raise"`` every posterior draw is scored against a
                least-squares reference, in sample, through the sampler's own
                forward model (``likelihood_space`` included). The verdict is
                ``result.fit_check.status``:

                * ``"ok"``: at most 2% of the draws are bad.
                * ``"suspect"``: more than 2% of the draws fit the data much
                  worse than the reference (an F-test cut on the excess squared
                  error, level 0.9999 jointly over the real and imaginary
                  parts) or have a non-finite prediction. ``"warn"`` issues a
                  ``FitCheckWarning`` (a ``RuntimeWarning``); ``"raise"``
                  raises ``FitCheckError``. Strong priors that disagree with
                  the data can trigger it when enough draws miss the
                  reference.
                * ``"not_checked"``: no verdict, with the reason in
                  ``result.fit_check.reason``: fewer than 4 distinct
                  abscissae per free parameter (real and imaginary parts each
                  count for complex data), abscissae repeated unequally, all-zero
                  data, no free parameter, a reference fit that failed, did not
                  converge, changed the parameter set or lies outside the
                  sampler's support, a matching fit snapshot that did not
                  converge or lies outside the sampler's support, a
                  model-specific guard, or an error inside the check. These
                  abstentions neither warn nor raise, so ``"raise"`` fails on
                  ``suspect`` only. An unexpected failure of the check itself
                  is also ``not_checked``, with ``result.fit_check.error``
                  ``True``; it issues a ``FitCheckWarning`` under ``"warn"``
                  and ``"raise"`` (after the result is stored) and never
                  raises.
                * ``"off"``: the check was not requested.

                The reference is the model's own fit values, with no extra
                fit, when the snapshot recorded by ``fit()`` matches this call
                (same data, test mode, protocol inputs, likelihood space and
                units, and each parameter's bounds, fixed flag, prior and
                units) and the parameters still hold those values
                (``reference_source`` is ``"fitted"``, or ``"caller_values"``
                when the app wrote them). A matching snapshot that did not
                converge, or a guard (no free parameter, all-zero data, a
                model-specific guard), gives ``not_checked`` without a
                reference-only copy; a requested, eligible warm start can
                still fit a copy for initialization in the guard case.
                Otherwise, when the check is enabled and eligible, one
                ``fit()`` of a copy supplies the reference (``"copy_fit"``),
                which costs one extra least-squares fit per call, plus one
                forward evaluation per draw for scoring. Each
                part (real, imaginary, log) is judged against its own
                reference error: for fixed draws a larger reference RMS in a
                part raises that part's cutoff, so a poor reference lowers
                sensitivity within the part and does not create alarms there,
                but a reference that is worse overall and better in one part
                lowers that part's cutoff. The check measures the curve fit
                in sample only: not predictive adequacy, noise parameters,
                identification or global exploration. In linear space it is
                an absolute-error check dominated by the large points, like
                the likelihood; use ``likelihood_space="log"`` (positive data)
                for a relative check. The result is stored on the model
                before the fit-check warning or error is issued, and
                ``FitCheckError`` carries it as ``error.result`` (rebuilt from
                plain data, with ``mcmc=None``). The sampler's own convergence
                notices are issued earlier; a caller that turns them into
                errors can stop before a result exists.
            warm_start: If True, fit a copy of the model (same data, test mode
                and protocol inputs) and start NUTS from its parameter values.
                The copy leaves the model's parameters and fitted flag
                unchanged (the sampling call still updates its state as usual)
                and its fit is shared with the reference of ``fit_check``.
                Skipped, with the reason in ``result.fit_check.init.note``,
                when the model is already fitted or the app wrote start values
                onto it. A non-empty ``initial_values`` wins (the copy then
                serves the reference only); an empty ``{}`` counts as not
                given. When planning reaches that branch the note reads
                ``initial_values given`` on an unfitted model and is the
                fitted or app note on a fitted or app-started model. These
                early returns set no note: no free parameter, a matching
                snapshot that did not converge, has non-finite values or lies
                outside the sampler's support, an unsupported
                ``likelihood_space``, and a guard (all-zero data, a
                model-specific guard) with ``warm_start=False``. With
                ``warm_start=True`` a guard does not stop planning: it runs
                with checking off, so the early returns above apply except
                the outside-support one, which needs checking on (a snapshot
                outside the support keeps its provenance note under a guard);
                a guarded run with no free parameter has no note either.
                Only a plan that gets past them sets the notes above. If
                the copy cannot be made or fitted, does
                not converge, has non-finite values or lies outside the
                sampler's support, or its fit changes the parameter set
                (``GeneralizedMaxwell`` drops modes), sampling starts cold and
                a ``RuntimeWarning`` says so, even if the status ends
                ``not_checked``. Like ``fit()`` followed by ``fit_bayesian()``,
                it samples with the warm-start NUTS defaults
                (``target_accept_prob=0.90``, ``max_tree_depth=8``) when the
                sampler recognizes a start (non-empty ``initial_values``,
                including the copy's values, or a fitted model) and you did
                not set those options; a cold start after a failed copy is
                not that case. Whether it was applied is in
                ``result.fit_check.init`` (also with ``fit_check="off"``);
                ``applied`` is ``False`` in the skipped cases above, when the
                copy's values were moved into the sampler's safe interval
                and when NumPyro fell back to uniform initialisation.
            **nuts_kwargs: Additional arguments passed to NUTS sampler
                (e.g., target_accept_prob, chain_method)

        Returns:
            BayesianResult containing posterior samples, summary statistics,
            and convergence diagnostics (R-hat, ESS, divergences)

        Raises:
            FitCheckError: ``fit_check="raise"`` and the check is ``suspect``;
                the finished result is ``error.result``. ``not_checked`` never
                raises (an internal failure of the check only warns).
            ValueError: ``fit_check`` is not ``"warn"``, ``"raise"`` or
                ``"off"``, or ``warm_start`` is not a bool.

        Example:
            >>> model = Maxwell()
            >>> # Warm-start from NLSQ with explicit mode
            >>> model.fit(t, G_data, test_mode='relaxation')  # NLSQ optimization
            >>> result = model.fit_bayesian(t, G_data, test_mode='relaxation')
            >>>
            >>> # RheoData with embedded mode (recommended)
            >>> rheo_data = RheoData(x=omega, y=G_star, metadata={'test_mode': 'oscillation'})
            >>> result = model.fit_bayesian(rheo_data)
            >>>
            >>> # Or provide explicit initial values
            >>> result = model.fit_bayesian(
            ...     t, G_data,
            ...     initial_values={'G0': 1e5, 'eta': 1e3},
            ...     test_mode='creep'
            ... )
            >>>
            >>> # Unfitted model: start from a least-squares fit of a copy and
            >>> # compare the sampled curves with it
            >>> result = Maxwell().fit_bayesian(
            ...     t, G_data, test_mode='relaxation',
            ...     warm_start=True, fit_check='warn',
            ... )
            >>> result.fit_check.status  # 'ok', 'suspect' or 'not_checked'
        """
        reject_removed_options(nuts_kwargs)
        from rheojax.core.fit_check import validate_options

        validate_options(fit_check, warm_start)
        # Get data shape for logging
        _shape = getattr(X, "shape", None)
        data_shape = (
            _shape
            if _shape is not None
            else (len(X) if hasattr(X, "__len__") else (1,))
        )
        logger.debug(
            "Entering fit_bayesian",
            model=self.__class__.__name__,
            data_shape=data_shape,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            test_mode=test_mode,
        )

        # --- RheoData unpacking ---
        from rheojax.core.data import RheoData

        if str(getattr(test_mode, "value", test_mode)).lower() == "unknown":
            test_mode = None  # "not declared"
        _explicit = test_mode is not None
        # Source unit labels (before any conversion), as ``fit`` records them.
        units = (
            (X.x_units, X.y_units if y is None else None)
            if isinstance(X, RheoData)
            else None
        )
        if isinstance(X, RheoData):
            if y is None:
                if X.y is None:
                    raise ValueError("RheoData.y is None; cannot use as fit target")
                y = np.asarray(X.y)
            # Judge the quantity on the caller's mode only: a heuristic guess
            # resolved below must not stand in for a declared protocol.
            FitOrchestrator._check_flow_quantity(self, X, test_mode)
            if test_mode is None:
                # Confident evidence, then a flow-only model's own protocol,
                # then the shape heuristic.
                test_mode = declared_test_mode(
                    X, confident_only=True
                ) or _implied_flow_mode(self, X)
                if test_mode is None:
                    test_mode = declared_test_mode(X)
                    self._warn_if_heuristic_mode(X, "fit_bayesian")
            if X.x is None:
                raise ValueError("RheoData.x is None; cannot use as fit input")
            X = jnp.array(_angular_x(X))

        check_test_mode_supported(type(self), test_mode, strict=_explicit)

        # Same fallback order as BayesianMixin; checked before X_data is replaced.
        FitOrchestrator._check_relaxation_origin(
            self,
            X,
            getattr(y, "y", y),
            test_mode
            or getattr(self, "_test_mode", None)
            or (getattr(self, "_last_fit_kwargs", None) or {}).get("test_mode"),
        )

        # Store data for model_function access
        self.X_data = X
        self.y_data = y
        from rheojax.core.data import RheoData as _RheoData

        if isinstance(self.X_data, _RheoData):
            self.X_data = self.X_data.x
        if isinstance(self.y_data, _RheoData):
            self.y_data = self.y_data.y

        # Fit check and optional warm start: plan, then fit a copy if needed.
        # Runs before the auto warm start so a successful copy fit replaces the
        # cold-start warning below.
        from rheojax.core.bayesian import PROTOCOL_KEYS
        from rheojax.core.fit_check import (
            FitCheckError,
            FitCheckWarning,
            error_message,
            finish_check,
            prepare,
            suspect_message,
        )

        prep = prepare(
            self,
            X=X,
            y=y,
            test_mode=test_mode,
            protocol_kwargs={
                k: v for k, v in nuts_kwargs.items() if k in PROTOCOL_KEYS
            },
            likelihood_space=nuts_kwargs.get("likelihood_space", "linear"),
            units=units,
            initial_values=initial_values,
            warm_start=warm_start,
            fit_check=fit_check,
            sampler_options={"jit_model_args": nuts_kwargs.get("jit_model_args")},
        )
        initial_values = prep.initial_values

        # Auto warm-start from NLSQ if available and no explicit initial values
        if initial_values is None and self.fitted_:
            # Extract current parameter values as initial values, filtering out None
            initial_values = {
                name: v
                for name in self.parameters
                if (v := self.parameters.get_value(name)) is not None
            }
            logger.debug(
                "Using NLSQ warm-start for Bayesian inference",
                model=self.__class__.__name__,
                initial_values=initial_values,
            )
        elif (
            not initial_values
            and not self.fitted_
            # set by callers that write start values onto the parameters
            and not getattr(self, "_warm_start_applied", False)
            # a dropped warm start is explained by its own (deferred) notice
            and not prep.warnings
        ):
            warnings.warn(
                "NUTS is starting without an NLSQ warm start. With wide priors it "
                "can settle in a flat region far from the data and still report "
                "good R-hat; call fit() first or pass initial_values.",
                RuntimeWarning,
                stacklevel=2,
            )

        # Call BayesianMixin implementation with multi-chain parallelization
        try:
            result = super().fit_bayesian(
                X,
                y,
                num_warmup=num_warmup,
                num_samples=num_samples,
                num_chains=num_chains,
                initial_values=initial_values,
                test_mode=test_mode,
                seed=seed,
                **nuts_kwargs,
            )

            # Store result for later access (before any fit-check warning or
            # error, so the draws survive them)
            self._bayesian_result = result
            result.fit_check = finish_check(
                self,
                result,
                prep,
                fit_check=fit_check,
                X=X,
                y=y,
                test_mode=self._test_mode,
            )
            # Notices from the setup (a dropped warm start) wait until the
            # result is stored, so promoting them to errors cannot lose it.
            for message in prep.warnings:
                warnings.warn(message, RuntimeWarning, stacklevel=2)
            self._warn_if_inadmissible(result.posterior_samples)

            # Log completion with diagnostics
            r_hat = result.diagnostics.get("r_hat") if result.diagnostics else None
            ess = result.diagnostics.get("ess") if result.diagnostics else None
            logger.info(
                "Bayesian fit completed",
                model=self.__class__.__name__,
                num_warmup=num_warmup,
                num_samples=num_samples,
                num_chains=num_chains,
                r_hat=r_hat,
                ess=ess,
            )
            logger.debug(
                "Exiting fit_bayesian",
                model=self.__class__.__name__,
                diagnostics=result.diagnostics,
            )

            if result.fit_check.status == "suspect":
                message = suspect_message(result.fit_check)
                if fit_check == "raise":
                    raise FitCheckError(
                        message, result.fit_check, result.to_transport()
                    )
                warnings.warn(message, FitCheckWarning, stacklevel=2)
            elif result.fit_check.error and fit_check != "off":
                # An internal failure of the check: visible under "warn" and
                # "raise" alike (only "suspect" raises), result already stored.
                warnings.warn(
                    error_message(result.fit_check), FitCheckWarning, stacklevel=2
                )

            return result

        except (FitCheckError, FitCheckWarning):
            raise
        except Exception as e:
            logger.error(
                "Bayesian fit failed",
                model=self.__class__.__name__,
                error=str(e),
                exc_info=True,
            )
            raise

    def predict(
        self,
        X: ArrayLike,
        test_mode: str | None = None,
        **kwargs,
    ) -> ArrayLike:
        """Make predictions.

        Args:
            X: Input features
            test_mode: Optional test mode ('oscillation', 'relaxation', 'creep', 'flow').
                      If provided, sets model's test_mode before prediction.
                      Useful for data generation without fitting.
            **kwargs: Additional arguments passed to the internal _predict method.

        Returns:
            Model predictions
        """
        reject_removed_options(kwargs)
        _shape = getattr(X, "shape", None)
        x_shape = (
            _shape
            if _shape is not None
            else (len(X) if hasattr(X, "__len__") else (1,))
        )
        logger.debug(
            "Predict called",
            model=self.__class__.__name__,
            x_shape=x_shape,
            test_mode=test_mode,
            kwargs=kwargs,
        )

        # Preserve the test mode declared on a RheoData container. predict()
        # unpacks X.x below, which strips the metadata that _predict() relies
        # on to dispatch — without this, RheoData(metadata={'test_mode':'creep'})
        # silently fell back to self._test_mode (RELAXATION) and returned the
        # wrong response. Only fills in when the caller did not pass test_mode.
        _explicit = test_mode is not None
        if test_mode is None:
            from rheojax.core.data import RheoData as _RheoData

            if isinstance(X, _RheoData):
                test_mode = declared_test_mode(X)
                self._warn_if_heuristic_mode(X, "predict")

        # Reject an explicit protocol the model does not declare (see
        # check_test_mode_supported); only an explicit or RheoData-declared mode
        # is checked, never the mode stored by fit().
        check_test_mode_supported(type(self), test_mode, strict=_explicit)
        self._warn_if_inadmissible()
        # Set test_mode if provided (for data generation without fitting)
        _had_test_mode = hasattr(self, "_test_mode")
        _old_test_mode = getattr(self, "_test_mode", None)
        if test_mode is not None:
            if hasattr(self, "_test_mode"):
                self._test_mode = test_mode
            # Pass test_mode via kwargs for models that read it from kwargs
            kwargs["test_mode"] = test_mode

        try:
            # Unpack RheoData: _predict() expects raw arrays, not the container.
            from rheojax.core.data import RheoData as _RheoData

            if isinstance(X, _RheoData):
                # Keep protocol metadata available after unwrapping the public
                # container.  Models that need inputs such as step strain or
                # target stress can consume this internal mapping in _predict.
                kwargs["_rheo_metadata"] = dict(X.metadata)
                if X.x is None:
                    raise ValueError("RheoData.x is None; cannot use as predict input")
                X = _angular_x(X)

            # I/O boundary validation (CLAUDE.md #3): catch NaN/non-monotonic
            # input here, eagerly on the host, before it reaches _predict()'s
            # ODE solvers where it would otherwise silently produce garbage.
            # Monotonicity only applies to a true time/frequency axis. For
            # ROTATION/FLOW_CURVE, X is shear rate: real rheometer sweeps
            # (up/down hysteresis loops, unsorted rate lists) are legitimately
            # non-monotonic there, so the check must not reject them.
            #
            # Deliberately NOT falling back to self._test_mode here (unlike
            # _predict()'s own dispatch below): self._test_mode is persistent
            # instance state set by a prior fit()/predict(test_mode=...) call
            # and is never scoped to a single predict() call. Trusting it for
            # this decision let any later predict() call on an already-fitted
            # multi-protocol model -- with X of any meaning, not just shear
            # rate -- silently skip the monotonicity guard. Only an explicit
            # test_mode resolved for *this* call (kwarg or RheoData-declared,
            # already captured in `test_mode` above) or the closed flow-only
            # family below may skip it.
            _effective_mode_value = getattr(test_mode, "value", test_mode)
            _effective_mode_str = (
                str(_effective_mode_value).lower() if test_mode is not None else ""
            )
            # rheojax.models.flow.* is a dedicated shear-rate-only family
            # (Bingham, Cross, Carreau, CarreauYasuda, HerschelBulkley,
            # PowerLaw) whose _predict() never reads test_mode at all, so a
            # never-fitted instance (predict() called before fit(), no
            # test_mode kwarg) has no _test_mode to resolve above. Their
            # module boundary is the reliable signal there, not instance
            # state — this is a small, closed family (see rheojax/models/CLAUDE.md).
            _is_flow_only_model = type(self).__module__.startswith(
                "rheojax.models.flow."
            )
            validate_predict_input(
                X,
                name="X",
                check_monotonic=(
                    _effective_mode_str not in ("rotation", "flow_curve")
                    and not _is_flow_only_model
                ),
            )

            # ADR-004: All _predict() signatures now accept **kwargs,
            # so we can call directly without try/except/retry.
            result = self._predict(X, **kwargs)

            logger.debug(
                "Predict completed",
                model=self.__class__.__name__,
                output_shape=getattr(result, "shape", None),
            )
            return result
        except Exception as e:
            logger.error(
                "Predict failed",
                model=self.__class__.__name__,
                error=str(e),
                exc_info=True,
            )
            raise
        finally:
            # R10-BASE-002: Restore original _test_mode to avoid side effects.
            # If _test_mode was created as a side effect during _predict(), delete it.
            if test_mode is not None:
                if _had_test_mode:
                    self._test_mode = _old_test_mode
                elif hasattr(self, "_test_mode"):
                    del self._test_mode

    def fit_predict(self, X: ArrayLike, y: ArrayLike, **kwargs) -> ArrayLike:
        """Fit model and return predictions.

        Args:
            X: Input features
            y: Target values
            **kwargs: Additional fitting options

        Returns:
            Model predictions on training data
        """
        _shape = getattr(X, "shape", None)
        data_shape = (
            _shape
            if _shape is not None
            else (len(X) if hasattr(X, "__len__") else (1,))
        )
        logger.debug(
            "fit_predict called",
            model=self.__class__.__name__,
            data_shape=data_shape,
        )
        self.fit(X, y, **kwargs)
        return self._predict_in_fit_order(X, test_mode=kwargs.get("test_mode"))

    def _warn_if_heuristic_mode(self, X: Any, entry: str) -> None:
        """Warn when ``entry`` applies a test mode that fit() would not.

        fit() forwards only declared or conclusively detected modes; predict()
        and fit_bayesian() also accept a mode guessed from y-monotonicity.
        """
        mode = heuristic_test_mode(X)
        if mode is not None:
            logger.warning(
                f"{entry}() is using test_mode {mode!r}, auto-detected from "
                "y-monotonicity only; fit() does not apply such a guess, so the "
                "fit and this call can disagree. Pass test_mode explicitly.",
                model=self.__class__.__name__,
                detected_test_mode=str(mode),
            )

    def _predict_in_fit_order(self, X: ArrayLike, **kwargs) -> ArrayLike:
        """Predict on ``X`` in the ascending order fit() uses, in caller order.

        fit() sorts a non-ascending 1-D axis (e.g. a descending frequency
        sweep) while predict() rejects it, so evaluate on the sorted axis and
        invert the permutation on the returned values.
        """
        from rheojax.core.data import RheoData as _RheoData

        is_rheo = isinstance(X, _RheoData)
        x_np = np.asarray(X.x if is_rheo else X)
        if (
            x_np.ndim != 1
            or len(x_np) < 2
            or np.all(np.diff(x_np) > 0)
            or (is_rheo and X.y is None)
        ):
            return self.predict(X, **kwargs)

        order = np.argsort(x_np, kind="stable")
        if is_rheo:
            # Resolve the protocol on the caller's container: auto-detection
            # on the sorted copy could differ from the one fit() used.
            if kwargs.get("test_mode") is None:
                kwargs["test_mode"] = declared_test_mode(X)
                self._warn_if_heuristic_mode(X, "predict")
            X_sorted = X.copy()
            X_sorted.x = x_np[order]
            X_sorted.y = np.asarray(X.y)[order]
        else:
            X_sorted = x_np[order]
        result = self.predict(X_sorted, **kwargs)
        if np.ndim(result) == 0 or np.shape(result)[0] != len(order):
            return result
        return result[np.argsort(order)]

    def get_nlsq_result(self):
        """Get stored NLSQ optimization result.

        Returns:
            OptimizationResult from NLSQ fit, or None if not fitted

        Example:
            >>> model.fit(t, G_data)
            >>> result = model.get_nlsq_result()
            >>> if result:
            ...     print(f"Converged: {result.success}")
        """
        return self._nlsq_result

    @property
    def pcov_(self):
        """Parameter covariance matrix from NLSQ fit.

        Returns:
            ndarray of shape (n_params, n_params), or None if not fitted
        """
        return self._nlsq_result.pcov if self._nlsq_result else None

    @property
    def popt_(self):
        """Optimal parameter values from NLSQ fit.

        Returns:
            ndarray of shape (n_params,), or None if not fitted
        """
        return self._nlsq_result.x if self._nlsq_result else None

    def get_parameter_uncertainties(self):
        """Get standard errors for fitted parameters from NLSQ covariance.

        Returns:
            dict of {param_name: std_error}, or None if covariance unavailable
        """
        if self._nlsq_result is None or self._nlsq_result.pcov is None:
            return None
        std_errors = self._nlsq_result.get_parameter_uncertainties()
        if std_errors is None:
            return None
        param_names = list(self.parameters.keys())
        return dict(zip(param_names, std_errors, strict=True))

    def get_bayesian_result(self) -> BayesianResult | None:
        """Get stored Bayesian inference result.

        Returns:
            BayesianResult from fit_bayesian(), or None if not run

        Example:
            >>> model.fit_bayesian(t, G_data)
            >>> result = model.get_bayesian_result()
            >>> print(result.diagnostics['r_hat'])
        """
        return self._bayesian_result

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Get model parameters.

        Args:
            deep: If True, return parameters of sub-objects

        Returns:
            Dictionary of parameter names and values
        """
        if hasattr(self, "parameters") and len(self.parameters) > 0:
            return {
                name: self.parameters[name].value for name in self.parameters.keys()
            }
        return {}

    def set_params(self, **params) -> BaseModel:
        """Set model parameters.

        Args:
            **params: Parameter names and values

        Returns:
            self for method chaining
        """
        logger.debug(
            "set_params called",
            model=self.__class__.__name__,
            params=params,
        )
        if hasattr(self, "parameters"):
            for name, value in params.items():
                if name in self.parameters:
                    self.parameters.set_value(name, value)
        return self

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Compute model score (R² by default).

        Args:
            X: Input features
            y: True target values

        Returns:
            Model score (R² coefficient)
        """
        predictions = self._predict_in_fit_order(X)

        # Convert to numpy for scoring
        if isinstance(predictions, jnp.ndarray):
            predictions = np.array(predictions)
        if isinstance(y, jnp.ndarray):
            y = np.array(y)
        y = np.asarray(y)
        if np.ndim(predictions) == 1:
            y = _as_complex_if_two_column(y)

        # Compute R² score
        # For complex data (e.g., oscillatory shear), use magnitude of residuals
        if np.iscomplexobj(y) or np.iscomplexobj(predictions):
            ss_res = np.sum(np.abs(y - predictions) ** 2)
            ss_tot = np.sum(np.abs(y - np.mean(y)) ** 2)
        else:
            ss_res = np.sum((y - predictions) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)

        # Handle edge cases
        eps = np.finfo(float).eps
        scale = max(1.0, np.max(np.abs(y)))
        if ss_tot == 0 or abs(ss_tot) < eps * scale**2:
            # All y values are (effectively) constant — R² is undefined
            logger.warning("R² undefined for constant data (ss_tot=0)")
            return np.nan

        # Handle NaN case (e.g. predictions contain NaN/Inf)
        r2 = 1 - (ss_res / ss_tot)
        if np.isnan(r2):
            logger.warning(
                "R² is NaN — predictions may contain NaN/Inf values",
                model=self.__class__.__name__,
            )
            return np.nan

        return float(np.real(r2))

    def to_dict(self) -> dict[str, Any]:
        """Serialize model to dictionary.

        Returns:
            Dictionary representation of model
        """
        return {
            "class": self.__class__.__name__,
            "parameters": (
                self.parameters.to_dict()
                if hasattr(self, "parameters") and len(self.parameters) > 0
                else {}
            ),
            "fitted": self.fitted_,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaseModel:
        """Create model from dictionary.

        Args:
            data: Dictionary representation

        Returns:
            Model instance
        """
        model = cls()
        if "parameters" in data:
            model.parameters = ParameterSet.from_dict(data["parameters"])
        model.fitted_ = data.get("fitted", False)
        logger.debug(
            "Model created from dict",
            model=cls.__name__,
            fitted=model.fitted_,
        )
        return model

    def __repr__(self) -> str:
        """String representation of model."""
        params = self.get_params()
        param_str = ", ".join(f"{k}={v}" for k, v in params.items())
        return f"{self.__class__.__name__}({param_str})"


class BaseTransform(ABC):
    """Abstract base class for all data transforms.

    This class defines the standard interface that all transforms must implement,
    supporting JAX arrays and composable transformations.
    """

    def __init__(self):
        """Initialize base transform."""
        logger.debug("Initializing transform", transform=self.__class__.__name__)
        self.fitted_ = False

    @abstractmethod
    def _transform(self, data):
        """Internal transform implementation to be overridden by subclasses.

        Args:
            data: Input data (RheoData or list[RheoData])

        Returns:
            Transformed data (RheoData or tuple[RheoData, dict])
        """
        pass

    def _inverse_transform(self, data):
        """Internal inverse transform implementation.

        Args:
            data: Transformed data (RheoData)

        Returns:
            Original data (RheoData)

        Raises:
            NotImplementedError: If inverse transform not available
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support inverse transform"
        )

    def transform(self, data):
        """Transform the data.

        Args:
            data: Input data (RheoData or list[RheoData])

        Returns:
            Transformed data (RheoData or tuple[RheoData, dict])
        """
        input_shape = getattr(data, "shape", None)
        logger.debug(
            "Entering transform",
            transform=self.__class__.__name__,
            input_shape=input_shape,
        )
        try:
            result = self._transform(data)
            output_shape = getattr(result, "shape", None)
            logger.info(
                "Transform completed",
                transform=self.__class__.__name__,
                input_shape=input_shape,
                output_shape=output_shape,
            )
            logger.debug(
                "Exiting transform",
                transform=self.__class__.__name__,
                output_shape=output_shape,
            )
            return result
        except Exception as e:
            logger.error(
                f"Transform failed: {e}",
                transform=self.__class__.__name__,
                input_shape=input_shape,
                error=str(e),
                exc_info=True,
            )
            raise

    def inverse_transform(self, data):
        """Apply inverse transformation.

        Args:
            data: Transformed data (RheoData)

        Returns:
            Original data (RheoData)
        """
        input_shape = getattr(data, "shape", None)
        logger.debug(
            "Entering inverse_transform",
            transform=self.__class__.__name__,
            input_shape=input_shape,
        )
        try:
            result = self._inverse_transform(data)
            output_shape = getattr(result, "shape", None)
            logger.info(
                "Inverse transform completed",
                transform=self.__class__.__name__,
                input_shape=input_shape,
                output_shape=output_shape,
            )
            logger.debug(
                "Exiting inverse_transform",
                transform=self.__class__.__name__,
                output_shape=output_shape,
            )
            return result
        except Exception as e:
            logger.error(
                f"Inverse transform failed: {e}",
                transform=self.__class__.__name__,
                input_shape=input_shape,
                error=str(e),
                exc_info=True,
            )
            raise

    def fit(self, data) -> BaseTransform:
        """Fit the transform to data (learn parameters if needed).

        Args:
            data: Training data (RheoData or list[RheoData])

        Returns:
            self for method chaining
        """
        input_shape = getattr(data, "shape", None)
        logger.debug(
            "Entering fit",
            transform=self.__class__.__name__,
            input_shape=input_shape,
        )
        # Default implementation does nothing (stateless transform)
        self.fitted_ = True
        logger.info(
            "Transform fit completed",
            transform=self.__class__.__name__,
            input_shape=input_shape,
        )
        logger.debug(
            "Exiting fit",
            transform=self.__class__.__name__,
            fitted=self.fitted_,
        )
        return self

    def fit_transform(self, data):
        """Fit to data and transform it.

        Args:
            data: Input data (RheoData or list[RheoData])

        Returns:
            Transformed data (RheoData or tuple[RheoData, dict])
        """
        input_shape = getattr(data, "shape", None)
        logger.debug(
            "Entering fit_transform",
            transform=self.__class__.__name__,
            input_shape=input_shape,
        )
        self.fit(data)
        result = self.transform(data)
        output_shape = getattr(result, "shape", None)
        logger.info(
            "Fit and transform completed",
            transform=self.__class__.__name__,
            input_shape=input_shape,
            output_shape=output_shape,
        )
        logger.debug(
            "Exiting fit_transform",
            transform=self.__class__.__name__,
            output_shape=output_shape,
        )
        return result

    def __add__(self, other: BaseTransform) -> TransformPipeline:
        """Compose transforms using + operator.

        Args:
            other: Another transform to compose

        Returns:
            Pipeline of transforms
        """
        if isinstance(other, TransformPipeline):
            return TransformPipeline([self] + list(other.transforms))
        elif isinstance(other, BaseTransform):
            return TransformPipeline([self, other])
        else:
            raise TypeError(f"Cannot compose with {type(other)}")

    def batch_transform(self, datasets: list) -> list:
        """Transform multiple datasets sequentially.

        Applies the transform to each dataset in order. Sequential execution
        is required because JAX JIT compilation is not thread-safe.

        Parameters
        ----------
        datasets : list of RheoData
            Input datasets to transform.

        Returns
        -------
        list of RheoData
            Transformed datasets, one per input.
        """
        if not datasets:
            return []
        return [self.transform(d) for d in datasets]

    def __repr__(self) -> str:
        """String representation of transform."""
        return f"{self.__class__.__name__}()"


class TransformPipeline(BaseTransform):
    """Pipeline of multiple transforms applied sequentially."""

    def __init__(self, transforms: list[BaseTransform]):
        """Initialize transform pipeline.

        Args:
            transforms: List of transforms to apply in order
        """
        super().__init__()
        self.transforms = transforms
        logger.debug(
            "Initializing TransformPipeline",
            transform="TransformPipeline",
            n_transforms=len(transforms),
            transform_names=[t.__class__.__name__ for t in transforms],
        )

    def _transform(self, data):
        """Apply all transforms in sequence.

        Args:
            data: Input data (RheoData)

        Returns:
            Transformed data after all transforms
        """
        result = data
        n_steps = len(self.transforms)
        for i, transform in enumerate(self.transforms):
            logger.debug(
                f"Pipeline step {i + 1}/{n_steps}",
                transform="TransformPipeline",
                step=i + 1,
                total_steps=n_steps,
                current_transform=transform.__class__.__name__,
            )
            step_result = transform.transform(result)
            is_last = i == n_steps - 1
            # Mid-pipeline steps must unwrap (data, extras) tuples since the
            # next step's .transform() expects only the data. The final
            # step's extras are propagated to the caller instead of dropped.
            if is_last:
                result = step_result
            else:
                result = (
                    step_result[0] if isinstance(step_result, tuple) else step_result
                )
        return result

    def _inverse_transform(self, data):
        """Apply inverse transforms in reverse order.

        Args:
            data: Transformed data (RheoData)

        Returns:
            Original data (RheoData)
        """
        result = data
        for i, transform in enumerate(reversed(self.transforms)):
            logger.debug(
                f"Pipeline inverse step {i + 1}/{len(self.transforms)}",
                transform="TransformPipeline",
                step=i + 1,
                total_steps=len(self.transforms),
                current_transform=transform.__class__.__name__,
            )
            step_result = transform.inverse_transform(result)
            # Mid-pipeline steps unwrap (data, extras) tuples; the final
            # step's extras are propagated to the caller.
            if i == len(self.transforms) - 1:
                result = step_result
            else:
                result = (
                    step_result[0] if isinstance(step_result, tuple) else step_result
                )
        return result

    def fit(self, data: ArrayLike) -> TransformPipeline:
        """Fit all transforms in the pipeline.

        Args:
            data: Training data

        Returns:
            self for method chaining
        """
        input_shape = getattr(data, "shape", None)
        logger.debug(
            "Entering pipeline fit",
            transform="TransformPipeline",
            input_shape=input_shape,
            n_transforms=len(self.transforms),
        )
        try:
            current_data = data
            for i, transform in enumerate(self.transforms):
                logger.debug(
                    f"Fitting pipeline step {i + 1}/{len(self.transforms)}",
                    transform="TransformPipeline",
                    step=i + 1,
                    total_steps=len(self.transforms),
                    current_transform=transform.__class__.__name__,
                )
                step_result = transform.fit_transform(current_data)
                # Intermediate (data, extras) tuples must be unwrapped, as in
                # _transform(); the last step's output is not used.
                current_data = (
                    step_result[0] if isinstance(step_result, tuple) else step_result
                )
            self.fitted_ = True
            logger.info(
                "Pipeline fit completed",
                transform="TransformPipeline",
                input_shape=input_shape,
                n_transforms=len(self.transforms),
            )
            logger.debug(
                "Exiting pipeline fit",
                transform="TransformPipeline",
                fitted=self.fitted_,
            )
            return self
        except Exception as e:
            logger.error(
                f"Pipeline fit failed: {e}",
                transform="TransformPipeline",
                input_shape=input_shape,
                n_transforms=len(self.transforms),
                error=str(e),
                exc_info=True,
            )
            raise

    def __repr__(self) -> str:
        """String representation of pipeline."""
        transform_names = " -> ".join(t.__class__.__name__ for t in self.transforms)
        return f"TransformPipeline([{transform_names}])"


__all__ = [
    "BaseModel",
    "BaseTransform",
    "TransformPipeline",
    "Parameter",
    "ParameterSet",
]
