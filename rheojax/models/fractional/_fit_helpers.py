"""Shared NLSQ fit path for the fractional models.

One objective is built and used both to choose the start vector and to
optimise, so start selection scores candidates in exactly the residual space
(normalisation, log residuals) the fit minimises. The optimiser options that
``BaseModel.fit`` / ``FitOrchestrator`` place in kwargs (``use_log_residuals``,
``use_multi_start``, ``n_starts``, ``perturb_factor`` and the tolerances) are
honoured here instead of being dropped by the model-specific ``_fit`` methods.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from rheojax.core.jax_config import safe_import_jax
from rheojax.logging import get_logger

jax, jnp = safe_import_jax()

logger = get_logger(__name__)

# Fractional orders stay linear (bounded in [0, 1], may sit at 0).
_ORDERS = ("alpha", "beta", "gamma")

# Same pass-through set as BaseModel._standard_nlsq_fit.
_OPT_KEYS = (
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


def resolve_test_mode(test_mode: Any, mode_map: dict, default):
    """Map a test-mode string/enum to the model's enum; reject unknown modes.

    ``None`` gives ``default``; an unsupported mode raises instead of silently
    falling back (a flow-curve fit used to run the relaxation function).
    """
    if test_mode is None:
        return default
    if isinstance(test_mode, str):
        if test_mode not in mode_map:
            raise ValueError(
                f"Unsupported test mode {test_mode!r}; supported: {sorted(mode_map)}"
            )
        return mode_map[test_mode]
    if test_mode not in mode_map.values():
        raise ValueError(
            f"Unsupported test mode {test_mode!r}; supported: {sorted(mode_map)}"
        )
    return test_mode


def _cost(objective, values: np.ndarray, to_obj=None) -> float:
    try:
        v = values if to_obj is None else to_obj(values)
        r = np.asarray(objective(jnp.asarray(v, dtype=jnp.float64)))
    except Exception:  # an initializer may propose an unevaluable vector
        return float("inf")
    c = float(np.sum(np.abs(r) ** 2))
    return c if np.isfinite(c) else float("inf")


def select_start(
    parameters,
    objective,
    initializers: Iterable[Callable[[], Any]],
    to_obj: Callable[[np.ndarray], np.ndarray] | None = None,
) -> str:
    """Keep the lowest-cost start among the incoming vector and each estimate.

    Each initializer writes its estimate into ``parameters`` (returning truthy
    on success). Every candidate is scored with the fit objective itself; ties
    and non-finite costs keep the incoming vector, so explicit warm starts and
    defaults are never replaced by a worse heuristic estimate. ``to_obj`` maps
    parameter values to the objective's coordinates (log-parameter fits).
    """
    incoming = np.asarray(parameters.get_values(), dtype=float).copy()
    best_values, best_name = incoming, "incoming"
    best_cost = _cost(objective, incoming, to_obj)
    for k, init in enumerate(initializers):
        parameters.set_values(incoming)
        try:
            ok = init()
        except Exception as exc:  # heuristic estimators are best-effort
            logger.debug("Initializer failed", error=str(exc))
            ok = False
        if not ok:
            continue
        cand = np.asarray(parameters.get_values(), dtype=float).copy()
        c = _cost(objective, cand, to_obj)
        if c < best_cost:
            best_values, best_cost, best_name = cand, c, f"initializer[{k}]"
    parameters.set_values(best_values)
    logger.debug("Fit start selected", start=best_name, cost=best_cost)
    return best_name


def fractional_nlsq_fit(
    model,
    X,
    y,
    model_fn: Callable,
    kwargs: dict,
    initializers: Iterable[Callable[[], Any]] = (),
    log_params: tuple[str, ...] | None = None,
):
    """Build the objective, select the start, and run single/multi-start NLSQ.

    ``log_params`` names strictly positive parameters optimised as their
    natural log; by default every non-order parameter whose lower bound is
    positive (moduli, compliances, viscosities, times). This keeps the
    trust-region step and the xtol test balanced when the parameters span
    many decades (Burgers: compliances ~1e-6 next to a viscosity ~1e3). Values, ``jac``, ``grad`` and ``pcov`` on the returned
    result are mapped back to the model's own parameters.

    Raises RuntimeError when the optimiser reports failure (the fractional
    models' existing contract). Stores the result on ``model._nlsq_result``.
    """
    from rheojax.core.parameters import ParameterSet
    from rheojax.utils.optimization import (
        _extract_bounds,
        create_least_squares_objective,
        nlsq_multistart_optimize,
        nlsq_optimize,
    )

    params = model.parameters
    names = list(params.keys())
    # None / half-open bounds become -inf / +inf (shared NLSQ normaliser).
    _, (lower, upper) = _extract_bounds(params)
    if log_params is None:
        # Only parameters with a finite positive lower bound are log-scaled;
        # bounds-free parameters stay linear (they may legitimately be <= 0).
        log_params = tuple(
            n
            for k, n in enumerate(names)
            if n not in _ORDERS and np.isfinite(lower[k]) and lower[k] > 0
        )
    idx = np.array([names.index(n) for n in log_params], dtype=int)

    if idx.size:
        jidx = jnp.asarray(idx)

        def to_obj(v):
            z = np.array(v, dtype=float)
            z[idx] = np.log(z[idx])
            return z

        def fit_fn(x, z):
            return model_fn(x, z.at[jidx].set(jnp.exp(z[jidx])))

        work = ParameterSet()
        for k, n in enumerate(names):
            if k in idx:
                hi = float(np.log(upper[k])) if np.isfinite(upper[k]) else None
                work.add(n, value=1.0, bounds=(float(np.log(lower[k])), hi))
            else:
                work.add(n, value=1.0, bounds=params[n].bounds)
            work[n].fixed = params[n].fixed
    else:
        to_obj, fit_fn, work = None, model_fn, params

    use_log_residuals = bool(kwargs.get("use_log_residuals", False))
    objective = create_least_squares_objective(
        fit_fn,
        jnp.asarray(X),
        jnp.asarray(y),
        normalize=True,
        use_log_residuals=use_log_residuals,
    )
    select_start(params, objective, initializers, to_obj)
    if idx.size:
        work.set_values(to_obj(params.get_values()))

    opt_kwargs = {k: kwargs[k] for k in _OPT_KEYS if k in kwargs}
    common = dict(
        use_jax=kwargs.get("use_jax", True),
        method=kwargs.get("method", "auto"),
        max_iter=kwargs.get("max_iter", 1000),
        **opt_kwargs,
    )
    n_starts = int(kwargs.get("n_starts", 5))
    if kwargs.get("use_multi_start") and n_starts > 1:
        result = nlsq_multistart_optimize(
            objective,
            work,
            n_starts=n_starts,
            perturb_factor=kwargs.get("perturb_factor", 0.3),
            verbose=kwargs.get("verbose", False),
            **common,
        )
    else:
        result = nlsq_optimize(objective, work, **common)

    if idx.size:
        x = np.asarray(result.x, dtype=float).copy()
        x[idx] = np.exp(x[idx])
        x = np.clip(x, lower, upper)  # exp(log(bound)) can round past the bound
        d = np.ones_like(x)
        d[idx] = x[idx]  # dx/dz for x = exp(z)
        result.x = x
        if result.pcov is not None:
            result.pcov = np.asarray(result.pcov) * np.outer(d, d)
        if result.jac is not None:
            result.jac = np.asarray(result.jac) / d
        if result.grad is not None:
            result.grad = np.asarray(result.grad) / d
        params.set_values(x)

    if not result.success:
        logger.error(
            "Optimization failed",
            model=type(model).__name__,
            message=result.message,
            final_params=params.to_dict(),
        )
        raise RuntimeError(
            f"Optimization failed: {result.message}. "
            f"Try adjusting initial values, bounds, or max_iter."
        )
    model._nlsq_result = result
    return result
