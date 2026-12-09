"""
Subprocess Fit
=============

Pure function for NLSQ fitting in a child process.
No Qt dependencies — all communication via mp.Queue and mp.Event.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from datetime import datetime
from typing import Any

import numpy as np

from rheojax.gui.foundation.metrics import (
    param_uncertainties as _param_uncertainties,
)
from rheojax.gui.foundation.metrics import (
    reduced_chi_squared as _reduced_chi_squared,
)
from rheojax.gui.jobs.cancellation import CancellationError
from rheojax.logging import get_logger

logger = get_logger(__name__)


def _stop_optimization_base() -> type[Exception]:
    try:
        from nlsq.callbacks import StopOptimization
    except ImportError:  # pragma: no cover - older NLSQ without callbacks
        return Exception
    return StopOptimization


class _FitCancelled(CancellationError, _stop_optimization_base()):  # type: ignore[misc]
    """Raised by the fit progress callback when the user cancels."""


def run_fit_isolated(
    model_name: str,
    x_data: np.ndarray,
    y_data: np.ndarray,
    test_mode: str,
    initial_params: dict[str, float],
    options: dict[str, Any],
    progress_queue: mp.Queue,
    cancel_event: mp.Event,
    y2_data: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
    dataset_id: str = "",
    model_config: dict | None = None,
) -> dict[str, Any]:
    """Run NLSQ fitting in an isolated subprocess.

    Returns a serializable dict with all arrays as NumPy.
    """
    from rheojax.core.jax_config import safe_import_jax

    jax, jnp = safe_import_jax()

    from rheojax.core.data import RheoData
    from rheojax.gui.services.model_service import ModelService

    # Ensure models are registered in this (sub)process.
    # In a subprocess the @ModelRegistry.register decorators haven't fired yet
    # because the model modules use lazy __getattr__ imports.
    # Scanning via inspect.getmembers()/dir() cannot trigger __getattr__
    # (lazy names aren't listed), so we must eagerly import all submodules
    # to fire the decorators.
    from rheojax.models import _ensure_all_registered

    _ensure_all_registered()

    # RheoData stores complex modulus as y = G' + i*G'' (no separate y2 field)
    if y2_data is not None:
        y_combined = y_data + 1j * y2_data
    else:
        y_combined = y_data

    rheo_data = RheoData(
        x=x_data,
        y=y_combined,
        initial_test_mode=test_mode,
        metadata=metadata or {},
    )

    start_time = time.perf_counter()
    fit_kwargs = options.copy()
    max_iter = int(fit_kwargs.get("max_iter", 100)) or 100

    last_iteration = 0
    last_loss = float("inf")

    # NLSQ calls this with keywords iteration/cost/params/info; the extras must
    # be accepted or NLSQ swallows the TypeError and no progress ever flows.
    def progress_callback(iteration: int, cost: float, **_nlsq_extras: Any):
        nonlocal last_iteration, last_loss
        if cancel_event.is_set():
            # NLSQ swallows every callback exception except StopOptimization
            # (it only warns and keeps iterating), so the raised type must be
            # both: StopOptimization halts NLSQ, CancellationError is what
            # ModelService/FitWorker/HL-style callers handle.
            raise _FitCancelled("Operation cancelled by user")
        last_iteration = iteration
        last_loss = cost
        percent = min(int(iteration / max_iter * 100), 100)
        message = f"Iteration {iteration}: loss = {cost:.6e}"
        progress_queue.put(
            {
                "type": "progress",
                "percent": percent,
                "total": 100,
                "message": message,
            }
        )

    service = ModelService()
    service_result = service.fit(
        model_name,
        rheo_data,
        params=initial_params,
        progress_callback=progress_callback,
        model_config=model_config,
        **fit_kwargs,
    )

    # NLSQ treats StopOptimization as a normal early termination and returns a
    # partial fit rather than raising; surface it as a cancellation.
    if cancel_event.is_set():
        raise _FitCancelled("Operation cancelled by user")

    fit_time = time.perf_counter() - start_time

    if not getattr(service_result, "success", True):
        error_msg = getattr(service_result, "message", "Fit failed")
        return {
            "success": False,
            "error": error_msg,
            "message": error_msg,
            "model_name": model_name,
            "timestamp": datetime.now().isoformat(),
        }

    def _to_numpy(arr):
        if arr is None:
            return None
        if hasattr(arr, "device"):  # JAX array
            return np.asarray(arr)
        return np.asarray(arr) if not isinstance(arr, np.ndarray) else arr

    svc_metadata = getattr(service_result, "metadata", {}) or {}

    return {
        "success": getattr(service_result, "success", False),
        "model_name": model_name,
        "parameters": dict(service_result.parameters),
        "r_squared": float(svc_metadata.get("r_squared", 0.0)),
        "mpe": float(svc_metadata.get("mpe", 0.0)),
        "chi_squared": float(getattr(service_result, "chi_squared", 0.0)),
        "fit_time": fit_time,
        "timestamp": datetime.now().isoformat(),
        # dict.get()'s default only applies when the key is ABSENT --
        # ModelService.fit() always inserts "n_iterations" (possibly None,
        # since no model actually sets _n_iterations today), so `.get(...,
        # last_iteration)` never fell back to the real iteration count
        # tracked from progress_callback. `or` falls back on None too.
        "num_iterations": svc_metadata.get("n_iterations") or last_iteration,
        "message": getattr(service_result, "message", ""),
        "dataset_id": dataset_id,
        "x_fit": _to_numpy(getattr(service_result, "x_fit", None)),
        "y_fit": _to_numpy(getattr(service_result, "y_fit", None)),
        "residuals": _to_numpy(getattr(service_result, "residuals", None)),
        "pcov": _to_numpy(getattr(service_result, "pcov", None)),
        "reduced_chi_squared": _reduced_chi_squared(
            float(getattr(service_result, "chi_squared", 0.0)),
            len(x_data),
            len(service_result.parameters),
            sigma2=svc_metadata.get("sigma2", 1.0),
        ),
        "uncertainties": (
            _param_uncertainties(_to_numpy(getattr(service_result, "pcov", None)))
            if getattr(service_result, "pcov", None) is not None
            else None
        ),
        "rmse": (
            float(svc_metadata["rmse"])
            if svc_metadata.get("rmse") is not None
            else None
        ),
        "mae": (
            float(svc_metadata["mae"]) if svc_metadata.get("mae") is not None else None
        ),
        "aic": (
            float(svc_metadata["aic"]) if svc_metadata.get("aic") is not None else None
        ),
        "bic": (
            float(svc_metadata["bic"]) if svc_metadata.get("bic") is not None else None
        ),
        "metadata": {k: v for k, v in svc_metadata.items() if _is_serializable(v)},
        # NUTS needs the fitted model's protocol state (HL/DMT/ITT-MCT/STZ/IKH/
        # SGR/VLB/HVM/GMM); the metadata filter above drops it (a dict holding
        # arrays), so surface it top-level as NumPy.
        "fitted_model_state": _state_to_numpy(svc_metadata.get("fitted_model_state")),
        # Core fit-time snapshot for the NUTS fit check (plain data).
        "fit_reference": svc_metadata.get("fit_reference"),
    }


_DROP = object()


def _sanitize_state(value: Any, path: str, dropped: list[str]) -> Any:
    """Return ``value`` as queue-safe data, or ``_DROP`` if it has no safe form.

    Array-likes (JAX etc.) become NumPy at any depth. Inside a dict only the
    offending entries are dropped and recorded in ``dropped``; a list/tuple is
    kept whole or not at all, since dropping an element would shift the rest.
    """
    if hasattr(value, "__array__") and not isinstance(value, np.ndarray | np.generic):
        value = np.asarray(value)
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for k, v in value.items():
            clean = _sanitize_state(v, f"{path}.{k}", dropped)
            if clean is _DROP:
                dropped.append(f"{path}.{k}")
            else:
                out[k] = clean
        return out
    if isinstance(value, (list, tuple)):
        items = [
            _sanitize_state(v, f"{path}[{i}]", dropped) for i, v in enumerate(value)
        ]
        if any(i is _DROP for i in items):
            return _DROP
        return type(value)(items) if isinstance(value, tuple) else items
    return value if _is_serializable(value) else _DROP


def _state_to_numpy(state: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert fitted_model_state to picklable NumPy-backed data.

    Entries that cannot cross the process boundary (e.g. a progress callback
    held in a model's ``_last_fit_kwargs``) are dropped individually and
    logged; the serializable protocol state around them is preserved.
    """
    if not state:
        return None
    dropped: list[str] = []
    clean = _sanitize_state(state, "fitted_model_state", dropped)
    if dropped:
        logger.warning(
            "Dropped non-serializable fitted_model_state entries",
            entries=dropped,
        )
    return clean or None


def _is_serializable(value: Any) -> bool:
    """Check if a value can be safely sent through mp.Queue."""
    if isinstance(value, (str, int, float, bool, type(None))):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_serializable(v) for v in value)
    if isinstance(value, dict):
        return all(_is_serializable(v) for v in value.values())
    if isinstance(value, np.ndarray | np.generic):
        return True
    return False
