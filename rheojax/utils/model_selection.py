"""Model selection and comparison utilities for RheoJAX.

Provides :func:`compare_models` to fit multiple models to the same rheological
dataset and rank them by an information criterion (AIC, BIC, or AICc).

Example::

    from rheojax.utils.model_selection import compare_models

    comparison = compare_models(
        t, G_data,
        models=["maxwell", "zener", "springpot"],
        test_mode="relaxation",
        criterion="aic",
    )
    print(comparison.summary())

The :func:`build_fit_result` helper is designed to be reusable from
``BaseModel.fit()`` in a future phase so that every fit automatically
produces a structured :class:`~rheojax.core.fit_result.FitResult`.
"""

from __future__ import annotations

import dataclasses
import signal
import threading
import time
from typing import Any

import numpy as np

from rheojax.core.base import _as_complex_if_two_column
from rheojax.core.fit_result import FitResult, ModelComparison
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.registry import ModelRegistry
from rheojax.logging import get_logger

jax, jnp = safe_import_jax()

logger = get_logger(__name__)

__all__ = [
    "build_fit_result",
    "compare_models",
]


# ---------------------------------------------------------------------------
# build_fit_result
# ---------------------------------------------------------------------------


def build_fit_result(
    model: Any,
    X: Any,
    y: Any,
    test_mode: str | None = None,
    model_name: str | None = None,
) -> FitResult:
    """Build a :class:`~rheojax.core.fit_result.FitResult` from a fitted model.

    Reads parameter values and units directly from the model's
    :class:`~rheojax.core.parameters.ParameterSet`, then generates the fitted
    curve via ``model.predict(X)``.  ``test_mode`` is resolved for the result's
    ``protocol`` label only and is **not** forwarded to ``predict``, so a model
    whose default protocol differs from the fitted one (for example DMT fitted
    on start-up data, whose default is ``flow_curve``) gets a ``fitted_curve``
    for the wrong protocol.  The underlying ``OptimizationResult``
    (stored as ``model._nlsq_result``) is attached when available so that AIC,
    BIC, confidence intervals, and prediction intervals are fully functional.

    This helper is intentionally stateless with respect to the model — it
    reads public attributes only and does not mutate the model instance.

    Args:
        model: A fitted ``BaseModel`` instance.
        X: Input array used for fitting (passed through to ``FitResult.X``).
        y: Target array used for fitting (passed through to ``FitResult.Y``).
        test_mode: Protocol string (e.g. ``"relaxation"``).  When ``None`` the
            function tries to read ``model._test_mode`` as a fallback.
        model_name: Registry name override.  When ``None`` the function probes
            ``ModelRegistry`` by class name to locate the canonical name, then
            falls back to the lower-cased class name.

    Returns:
        Populated :class:`~rheojax.core.fit_result.FitResult`.
    """
    # ------------------------------------------------------------------
    # Resolve model_name
    # ------------------------------------------------------------------
    if model_name is None:
        # Try to find the registry name for this class.
        cls_name = model.__class__.__name__
        try:
            # Scan the live registry for a matching plugin class
            from rheojax.core.registry import Registry

            reg = Registry.get_instance()
            found_name: str | None = None
            for rname, info in reg._models.items():
                if info.plugin_class is model.__class__:
                    found_name = rname
                    break
            model_name = found_name if found_name is not None else cls_name.lower()
        except Exception:
            model_name = model.__class__.__name__.lower()

    model_class_name: str = model.__class__.__name__

    # ------------------------------------------------------------------
    # Resolve test_mode
    # ------------------------------------------------------------------
    if test_mode is None:
        # Try the attribute stored by BaseModel.fit()
        _raw_tm = getattr(model, "_test_mode", None)
        test_mode = str(_raw_tm) if _raw_tm is not None else None

    # ------------------------------------------------------------------
    # Extract parameter values and units
    # ------------------------------------------------------------------
    try:
        param_names: list[str] = list(model.parameters.keys())
    except Exception:
        param_names = []

    params: dict[str, float] = {}
    params_units: dict[str, str] = {}
    for pname in param_names:
        try:
            params[pname] = float(model.parameters.get_value(pname))
        except Exception:
            params[pname] = float("nan")
        try:
            unit = getattr(model.parameters[pname], "units", "") or ""
            params_units[pname] = str(unit)
        except Exception:
            params_units[pname] = ""

    # Fixed parameters were not estimated and do not count in AIC/BIC
    fixed = [n for n in param_names if getattr(model.parameters.get(n), "fixed", False)]
    n_params: int = len(param_names) - len(fixed)

    # ------------------------------------------------------------------
    # Attached OptimizationResult + Fitted curve
    # (single predict() call to avoid redundant ODE solves)
    # ------------------------------------------------------------------
    opt_result = getattr(model, "_nlsq_result", None)
    fitted_curve: np.ndarray | None = None
    _cached_pred: np.ndarray | None = None

    # Get prediction once — reused for both opt_result and fitted_curve
    if getattr(model, "fitted_", False):
        try:
            pred = model.predict(X)
            _cached_pred = np.asarray(pred)
            fitted_curve = _cached_pred
        except Exception as exc:
            logger.warning(
                "build_fit_result: predict() failed — fitted_curve omitted",
                model=model_class_name,
                error=str(exc),
            )

    # Same (N, 2) [G', G''] -> complex conversion as BaseModel.fit, so real
    # two-column input is scored exactly like complex input (n = 2N, R2).
    y_arr_all = _as_complex_if_two_column(np.asarray(y)) if y is not None else None
    # Complex data: every model path is put on ONE convention, computed
    # independently of how the model weighted/stacked its own residuals
    # (GMM uses scale-normalised stacked residuals, Maxwell-type models use
    # complex point counts).  Residuals are the 2N real elements
    # [Re, Im] of y - predict(X) and n = 2N, so RSS and n count the same
    # Gaussian observations and AIC/BIC are comparable across models.
    _cplx_res: np.ndarray | None = None
    # Real (N, 2) [G', G''] predictions (fractional models) -> complex (N,)
    if (
        _cached_pred is not None
        and y_arr_all is not None
        and np.iscomplexobj(y_arr_all)
        and not np.iscomplexobj(_cached_pred)
        and _cached_pred.ndim == 2
        and _cached_pred.shape[-1] == 2
    ):
        _cached_pred = _cached_pred[..., 0] + 1j * _cached_pred[..., 1]
    if (
        _cached_pred is not None
        and y_arr_all is not None
        and np.iscomplexobj(y_arr_all)
        and np.iscomplexobj(_cached_pred)
        and _cached_pred.shape == y_arr_all.shape
    ):
        _cplx_res = np.concatenate(
            [
                (y_arr_all.real - _cached_pred.real).ravel(),
                (y_arr_all.imag - _cached_pred.imag).ravel(),
            ]
        )

    if _cplx_res is not None and opt_result is not None:
        # Copy: keep fit stats (pcov, jac, ...) but never mutate the model's
        # own result.  Raw residuals => drop normalisation / log flags.
        opt_result = dataclasses.replace(
            opt_result,
            fun=float(np.sum(_cplx_res**2)),
            residuals=_cplx_res,
            y_data=y_arr_all,
            n_data=_cplx_res.size,
            _is_complex_split=True,
            _normalization_weights=None,
            _use_log_residuals=False,
        )

    # Backfill y_data on the real OptimizationResult when missing, so that
    # R² and other statistical properties can be computed.
    if opt_result is not None and opt_result.y_data is None and y is not None:
        opt_result.y_data = y_arr_all
        if opt_result.n_data is None:
            opt_result.n_data = len(opt_result.y_data)

    # Many models (e.g. classical family) don't store _nlsq_result.
    # Build a minimal OptimizationResult from cached prediction residuals
    # so that AIC/BIC/R² are always available in the FitResult.
    if opt_result is None and _cached_pred is not None and y is not None:
        try:
            from rheojax.utils.optimization import OptimizationResult

            y_arr = y_arr_all
            if _cplx_res is not None:
                residuals = _cplx_res
                _is_complex = True
            else:
                residuals = y_arr - _cached_pred
                _is_complex = False

            rss = float(np.sum(residuals**2))
            opt_result = OptimizationResult(
                x=np.array(list(params.values())),
                fun=rss,
                success=True,
                message="Reconstructed from predict()",
                residuals=residuals,
                y_data=y_arr,
                n_data=residuals.size,
                _is_complex_split=_is_complex,
                n_free_params=n_params if fixed else None,
            )
        except Exception as exc:
            logger.debug(
                "build_fit_result: could not reconstruct OptimizationResult",
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # Assemble FitResult
    # ------------------------------------------------------------------
    return FitResult(
        model_name=model_name,
        model_class_name=model_class_name,
        protocol=test_mode,
        params=params,
        params_units=params_units,
        n_params=n_params,
        optimization_result=opt_result,
        fitted_curve=fitted_curve,
        X=np.asarray(X) if X is not None else None,
        y=y_arr_all,
    )


# ---------------------------------------------------------------------------
# compare_models
# ---------------------------------------------------------------------------


def compare_models(
    X: Any,
    y: Any,
    models: list[str | Any] | None = None,
    test_mode: str | None = None,
    criterion: str = "aic",
    per_model_timeout: float | None = 300.0,
    **fit_kwargs: Any,
) -> ModelComparison:
    """Fit multiple models to the same data and rank them by an information criterion.

    Each model is fitted sequentially (parallel vmap is not feasible because
    models have different parameter counts).  Failed fits are logged as warnings
    and skipped rather than raising.

    Args:
        X: Input array (e.g. time, frequency, shear rate). A raw array carries no
            units: oscillation frequency must already be **angular frequency in
            rad/s**. Pass a ``RheoData`` with ``x_units`` set to Hz to a model's
            ``fit`` (or use the pipeline) if you need automatic Hz to rad/s conversion.
        y: Target array (e.g. G(t), G*, viscosity).
        models: List of model identifiers.  Each entry is either a registry
            name string (e.g. ``"maxwell"``) or an already-instantiated
            ``BaseModel`` instance.  String entries are created via
            :meth:`~rheojax.core.registry.ModelRegistry.create`.
            When ``None``, auto-discovers all models registered for
            *test_mode* via :meth:`ModelRegistry.find`.
        test_mode: Protocol string forwarded to ``model.fit()``.  Pass ``None``
            to let each model auto-detect the protocol from the data shape.
        criterion: Information criterion used for ranking.  One of ``"aic"``,
            ``"bic"``, or ``"aicc"``.  Defaults to ``"aic"``.
        per_model_timeout: Maximum wall-clock seconds per model fit. ``None``
            disables the timeout.  Defaults to 300 s (5 min).
        **fit_kwargs: Additional keyword arguments forwarded to every
            ``model.fit()`` call (e.g. ``max_iter``, ``workflow``).

    Returns:
        :class:`~rheojax.core.fit_result.ModelComparison` with rankings,
        Δ-criterion values, and Akaike weights.

    Raises:
        ValueError: If ``criterion`` is not one of the supported values, or
            if ``models`` is ``None`` and ``test_mode`` is also ``None``.

    Example::

        comparison = compare_models(
            t, G_data,
            models=["maxwell", "zener", "springpot"],
            test_mode="relaxation",
            criterion="aicc",
            max_iter=2000,
        )
        print(comparison.summary())
        fig = comparison.plot()

        # Auto-discover all models for a protocol:
        comparison = compare_models(t, G_data, test_mode="relaxation")
    """
    _valid_criteria = {"aic", "bic", "aicc"}
    if criterion not in _valid_criteria:
        raise ValueError(
            f"criterion must be one of {sorted(_valid_criteria)!r}, got {criterion!r}"
        )

    # Auto-discover models from registry when not explicitly provided
    if models is None:
        if test_mode is None:
            raise ValueError(
                "test_mode is required when models is None "
                "(needed for auto-discovery via ModelRegistry.find)"
            )
        models = ModelRegistry.find(protocol=test_mode)
        logger.info(
            "compare_models: auto-discovered models from registry",
            protocol=test_mode,
            n_models=len(models),
            models=models,
        )

    fit_results: list[FitResult] = []

    # signal.signal() only works on the main thread; elsewhere run un-timed.
    use_alarm = (
        per_model_timeout is not None
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    if per_model_timeout is not None and hasattr(signal, "SIGALRM") and not use_alarm:
        logger.warning(
            "compare_models: per_model_timeout ignored (not on the main thread)"
        )

    for idx, model_entry in enumerate(models):
        # ------------------------------------------------------------------
        # Resolve model instance
        # ------------------------------------------------------------------
        resolved_name: str | None = None

        if isinstance(model_entry, str):
            resolved_name = model_entry
            logger.debug(
                "compare_models: creating model from registry",
                name=resolved_name,
                index=idx,
            )
            try:
                model = ModelRegistry.create(resolved_name)
            except Exception as exc:
                logger.warning(
                    "compare_models: could not create model — skipping",
                    name=resolved_name,
                    error=str(exc),
                )
                continue
        else:
            model = model_entry
            resolved_name = None  # will be resolved inside build_fit_result

        model_label: str = resolved_name or model.__class__.__name__

        # ------------------------------------------------------------------
        # Fit
        # ------------------------------------------------------------------
        logger.info(
            "compare_models: fitting model",
            model=model_label,
            progress=f"{idx + 1}/{len(models)}",
        )

        fit_kwargs_with_mode: dict[str, Any] = dict(fit_kwargs)
        if test_mode is not None:
            fit_kwargs_with_mode["test_mode"] = test_mode

        t0 = time.monotonic()
        try:
            # Use SIGALRM-based timeout on Unix; wall-clock fallback elsewhere
            if use_alarm:

                def _timeout_handler(
                    _signum: int,
                    _frame: Any,
                    _label: str = model_label,
                    _t: float = per_model_timeout,  # type: ignore[assignment]
                ) -> None:
                    raise TimeoutError(f"Model '{_label}' exceeded {_t}s timeout")

                old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
                signal.alarm(max(1, int(per_model_timeout)))  # type: ignore[arg-type]
                try:
                    model.fit(X, y, **fit_kwargs_with_mode)
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, old_handler)
            else:
                model.fit(X, y, **fit_kwargs_with_mode)
        except Exception as exc:
            elapsed = time.monotonic() - t0
            logger.warning(
                "compare_models: fit failed — skipping model",
                model=model_label,
                elapsed_s=round(elapsed, 1),
                error=str(exc),
            )
            continue

        # ------------------------------------------------------------------
        # Build FitResult
        # ------------------------------------------------------------------
        try:
            fr = build_fit_result(
                model=model,
                X=X,
                y=y,
                test_mode=test_mode,
                model_name=resolved_name,
            )
        except Exception as exc:
            logger.warning(
                "compare_models: build_fit_result failed — skipping model",
                model=model_label,
                error=str(exc),
            )
            continue

        # Attach the fitted model instance so callers (e.g. Pipeline) can
        # reuse it without re-fitting.
        fr._fitted_model = model

        fit_results.append(fr)
        logger.debug(
            "compare_models: collected result",
            model=fr.model_name,
            criterion=criterion,
            value=getattr(fr, criterion, None),
        )

    if not fit_results:
        logger.warning(
            "compare_models: no models fitted successfully — returning empty comparison"
        )

    return ModelComparison(results=fit_results, criterion=criterion)
