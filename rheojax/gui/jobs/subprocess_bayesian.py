"""
Subprocess Bayesian
==================

Pure function for NUTS Bayesian sampling in a child process.
No Qt dependencies -- all communication via mp.Queue and mp.Event.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from datetime import datetime
from typing import Any

import numpy as np

from rheojax.logging import get_logger

logger = get_logger(__name__)


def _posterior_draw_indices(
    posterior_samples: dict[str, Any], max_draws: int
) -> np.ndarray:
    """Select evenly spaced draw indices, consistent across parameters."""
    lengths = []
    for samples in (posterior_samples or {}).values():
        arr = np.asarray(samples).reshape(-1)
        if arr.size:
            lengths.append(int(arr.size))
    if not lengths:
        return np.array([], dtype=int)
    total = int(min(lengths))
    if total <= 0:
        return np.array([], dtype=int)
    n = int(min(max_draws, total))
    if n <= 1:
        return np.array([0], dtype=int)
    idx = np.linspace(0, total - 1, num=n)
    return np.unique(idx.astype(int))


def _posterior_params_at_index(
    posterior_samples: dict[str, Any], index: int
) -> dict[str, float]:
    """Extract a single posterior draw as a parameter dict."""
    params: dict[str, float] = {}
    for name, samples in (posterior_samples or {}).items():
        arr = np.asarray(samples).reshape(-1)
        if arr.size == 0 or index >= arr.size:
            continue
        value = float(arr[index])
        if np.isfinite(value):
            params[name] = value
    return params


def _compute_y_band(
    model_name: str,
    posterior_samples_np: dict[str, np.ndarray],
    x_data: np.ndarray,
    test_mode: str,
    model_config: dict[str, Any] | None,
    fitted_model_state: dict[str, Any] | None,
    hdi_prob: float = 0.94,
    max_draws: int = 50,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Posterior-predictive credible band (lo, hi) at each x, or None on failure.

    Mirrors bayesian_page.py's _update_fit_plot_from_posterior band math
    (same draw-sampling/quantile logic), minus the Qt-specific plotting so
    the workspace wizard's step5_visualize.py can render the same band the
    legacy page already computes.
    """
    from rheojax.gui.services.model_service import ModelService, infer_model_kwargs

    draw_indices = _posterior_draw_indices(posterior_samples_np, max_draws=max_draws)
    if draw_indices.size == 0:
        return None

    model_kwargs = dict(model_config or {}) or infer_model_kwargs(
        model_name, list(posterior_samples_np.keys())
    )
    if fitted_model_state:
        model_kwargs = dict(model_kwargs)
        model_kwargs["fitted_model_state"] = fitted_model_state

    model_service = ModelService()
    x = np.asarray(x_data)
    y_draws: list[np.ndarray] = []
    for idx in draw_indices:
        params = _posterior_params_at_index(posterior_samples_np, int(idx))
        if not params:
            continue
        try:
            y_pred = np.asarray(
                model_service.predict(
                    model_name,
                    params,
                    x,
                    test_mode=test_mode,
                    model_kwargs=model_kwargs,
                )
            )
        except Exception as exc:
            logger.debug(
                "Posterior-predictive draw dropped from HDI band",
                model=model_name,
                draw_index=int(idx),
                error=str(exc),
            )
            continue
        if y_pred.ndim == 2 and y_pred.shape[1] == 2 and y_pred.shape[0] == len(x):
            y_pred = y_pred[:, 0] + 1j * y_pred[:, 1]
        if y_pred.shape == x.shape:
            y_draws.append(y_pred)

    if not y_draws:
        return None

    y_stack = np.stack(y_draws, axis=0)
    alpha = (1.0 - float(hdi_prob)) / 2.0
    q_lo, q_hi = float(alpha), float(1.0 - alpha)

    is_oscillation = (test_mode or "") == "oscillation"
    if is_oscillation and np.iscomplexobj(y_stack):
        y_re, y_im = np.real(y_stack), np.imag(y_stack)
        lo = np.nanquantile(y_re, q_lo, axis=0) + 1j * np.nanquantile(
            y_im, q_lo, axis=0
        )
        hi = np.nanquantile(y_re, q_hi, axis=0) + 1j * np.nanquantile(
            y_im, q_hi, axis=0
        )
    else:
        y_scalar = np.abs(y_stack) if np.iscomplexobj(y_stack) else y_stack
        lo = np.nanquantile(y_scalar, q_lo, axis=0)
        hi = np.nanquantile(y_scalar, q_hi, axis=0)
    return lo, hi


def _run_bayesian_body(
    model_name: str,
    x_data: np.ndarray,
    y_data: np.ndarray,
    test_mode: str,
    num_warmup: int,
    num_samples: int,
    num_chains: int,
    warm_start: dict[str, float] | None,
    priors: dict[str, Any],
    seed: int,
    progress_queue: mp.Queue,
    cancel_event: mp.Event | None,
    y2_data: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
    fitted_model_state: dict[str, Any] | None = None,
    dataset_id: str = "",
    target_accept: float = 0.8,
    model_config: dict[str, Any] | None = None,
    max_tree_depth: int | None = None,
    param_bounds: dict[str, tuple[float, float]] | None = None,
    fit_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run NUTS Bayesian sampling (in the calling process).

    Returns a serializable dict with all arrays as NumPy.
    The ``inference_data`` field is always ``None`` because ArviZ
    InferenceData objects are not picklable and too large for mp.Queue.

    Parameters
    ----------
    model_name : str
        Registered model name (e.g., "maxwell").
    x_data, y_data : np.ndarray
        Independent and dependent variables.
    test_mode : str
        Rheological test mode (relaxation, oscillation, creep, ...).
    num_warmup, num_samples, num_chains : int
        NUTS sampling parameters.
    warm_start : dict or None
        Initial parameter values from NLSQ fit.
    priors : dict
        Custom prior specifications per parameter.
    seed : int
        PRNG seed for reproducibility.
    progress_queue : mp.Queue
        Queue for progress messages back to parent.
    cancel_event : mp.Event or None
        Polled by the progress callback only (fires before/after the single
        blocking MCMC call, never inside it); run_bayesian_isolated() stops
        sampling by terminating the child instead and passes None.
    y2_data : np.ndarray or None
        Imaginary part for complex modulus (oscillation).
    metadata : dict or None
        Additional metadata for RheoData.

    fitted_model_state : dict or None
        Fitted model instance variables to transfer.
    dataset_id : str
        Identifier for the dataset being analysed.
    fit_reference : dict or None
        Fit-time snapshot (values, key, source, converged) from the NLSQ step,
        for the fit check (see ``BayesianService.run_mcmc``).
    model_config : dict or None
        Constructor kwargs for the model (n_modes/variant/kinetics/...), same
        shape as ModelService.fit()'s model_config -- overrides the
        warm-start-name inference heuristic in BayesianService.run_mcmc().

    Returns
    -------
    dict
        Serializable result dict with posterior_samples as NumPy arrays.
    """
    from rheojax.core.jax_config import safe_import_jax

    jax, jnp = safe_import_jax()

    from rheojax.core.data import RheoData
    from rheojax.gui.services.bayesian_service import BayesianService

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

    def progress_callback(
        stage: str,
        chain: int,
        iteration: int,
        total: int,
    ):
        if cancel_event is not None and cancel_event.is_set():
            from rheojax.gui.jobs.cancellation import CancellationError

            raise CancellationError("Operation cancelled by user")
        percent = min(int(iteration / total * 100), 100) if total > 0 else 0
        message = f"{stage}: chain {chain}, iteration {iteration}/{total}"
        progress_queue.put(
            {
                "type": "progress",
                "percent": percent,
                "total": 100,
                "message": message,
            }
        )

    # Build kwargs for BayesianService.run_mcmc()
    mcmc_kwargs: dict[str, Any] = {
        "seed": seed,
        "target_accept_prob": target_accept,
    }

    if priors:
        mcmc_kwargs["custom_priors"] = priors
    if fitted_model_state is not None:
        mcmc_kwargs["fitted_model_state"] = fitted_model_state
    if model_config:
        mcmc_kwargs["model_config"] = model_config
    if param_bounds:
        mcmc_kwargs["param_bounds"] = param_bounds
    if fit_reference is not None:
        mcmc_kwargs["fit_reference"] = fit_reference
    if max_tree_depth is not None:
        mcmc_kwargs["max_tree_depth"] = max_tree_depth

    service = BayesianService()
    bayesian_result = service.run_mcmc(
        model_name=model_name,
        data=rheo_data,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        warm_start=warm_start,
        test_mode=test_mode,
        progress_callback=progress_callback,
        **mcmc_kwargs,
    )

    mcmc_time = time.perf_counter() - start_time

    # Convert ALL posterior samples from JAX arrays to NumPy
    posterior_samples_np: dict[str, np.ndarray] = {}
    if bayesian_result.posterior_samples:
        for name, samples in bayesian_result.posterior_samples.items():
            posterior_samples_np[name] = np.asarray(samples)

    # Compute credible intervals (uses NumPy internally)
    credible_intervals: dict[str, tuple[float, float, float]] = {}
    try:
        credible_intervals = service.get_credible_intervals(bayesian_result)
    except Exception as exc:
        logger.error(
            "Credible interval computation failed; returning empty intervals",
            model_name=model_name,
            error=str(exc),
            exc_info=True,
        )

    # Extract sample_stats arrays for energy/divergence plots.
    # Full InferenceData is not picklable, but raw NumPy arrays are.
    sample_stats_np: dict[str, np.ndarray] = {}
    idata = getattr(bayesian_result, "inference_data", None)
    if idata is not None:
        ss = getattr(idata, "sample_stats", None)
        if ss is not None:
            for var_name in ("energy", "diverging"):
                if var_name in ss:
                    sample_stats_np[var_name] = np.asarray(ss[var_name].values)

    from rheojax.gui.foundation.metrics import worst_chain_bfmi

    energy_arr = sample_stats_np.get("energy")
    # Worst chain (as core's compute_bfmi): a stuck chain must not be averaged
    # away by healthy ones.
    bfmi_val = (
        worst_chain_bfmi(energy_arr, num_chains)
        if energy_arr is not None
        else float("nan")
    )

    # Computed eagerly (up to 50 extra model.predict() calls) rather than
    # lazily from step5_visualize.py on first view: this already runs in the
    # isolated subprocess (off the GUI thread), and NutsStep.finished ->
    # VisualizeStep.refresh() means the Fit overlay tab -- where this band
    # renders -- is shown immediately after every run anyway, so the eager
    # cost is rarely wasted work in practice.
    y_band = None
    try:
        y_band = _compute_y_band(
            model_name,
            posterior_samples_np,
            x_data,
            test_mode,
            model_config,
            fitted_model_state,
        )
    except Exception as exc:
        logger.error(
            "Posterior-predictive band computation failed; overlay will skip it",
            model_name=model_name,
            error=str(exc),
            exc_info=True,
        )

    return {
        "model_name": model_name,
        "dataset_id": dataset_id,
        "posterior_samples": posterior_samples_np,
        "summary": bayesian_result.summary,
        "r_hat": _nan_to_none(bayesian_result.r_hat),
        "ess": _nan_to_none(bayesian_result.ess),
        "divergences": int(bayesian_result.divergences),
        "credible_intervals": credible_intervals,
        "mcmc_time": mcmc_time,
        "timestamp": datetime.now().isoformat(),
        "num_warmup": num_warmup,
        "num_samples": num_samples,
        "num_chains": num_chains,
        "inference_data": None,  # Not picklable, too large for mp.Queue
        "sample_stats": sample_stats_np,  # Raw arrays for energy plot
        "bfmi": bfmi_val,
        "diagnostics_valid": bayesian_result.diagnostics_valid,
        "fit_check": bayesian_result.fit_check,
        "y_band": y_band,
    }


def _nan_to_none(values) -> dict:
    """Per-parameter diagnostics with non-finite entries replaced by None.

    Finite values are kept as computed; None marks "unavailable" and survives
    strict JSON, where NaN does not.
    """
    out: dict = {}
    for name, v in (values or {}).items():
        try:
            out[name] = float(v) if np.isfinite(v) else None
        except (TypeError, ValueError):
            out[name] = None
    return out


def _child_main(result_q, progress_q, kwargs) -> None:
    """Child-process entry (module-level so the spawn start method can pickle it)."""
    try:
        result_q.put(
            (
                "ok",
                _run_bayesian_body(
                    progress_queue=progress_q, cancel_event=None, **kwargs
                ),
            )
        )
    except BaseException as exc:  # noqa: BLE001 - reported to the parent
        result_q.put(("err", f"{type(exc).__name__}: {exc}"))


def run_bayesian_isolated(
    model_name: str,
    x_data: np.ndarray,
    y_data: np.ndarray,
    test_mode: str,
    num_warmup: int,
    num_samples: int,
    num_chains: int,
    warm_start: dict[str, float] | None,
    priors: dict[str, Any],
    seed: int,
    progress_queue: Any,
    cancel_event: Any,
    y2_data: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
    fitted_model_state: dict[str, Any] | None = None,
    dataset_id: str = "",
    target_accept: float = 0.8,
    model_config: dict[str, Any] | None = None,
    max_tree_depth: int | None = None,
    param_bounds: dict[str, tuple[float, float]] | None = None,
    fit_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run :func:`_run_bayesian_body` in a spawned child process.

    NumPyro's ``MCMC.run`` is one blocking call that cannot be interrupted
    from Python, so the only way a Cancel request can stop sampling is to
    kill the process running it. The parent polls *cancel_event* and, once it
    is set, terminates (then kills) the child and raises
    :class:`CancellationError`; the partial run is discarded. Parameters are
    those of :func:`_run_bayesian_body`. Not usable from a daemonic process
    (which cannot have children): ``ProcessWorkerAdapter`` calls the body
    directly instead.
    """
    kwargs = {
        k: v for k, v in locals().items() if k not in ("progress_queue", "cancel_event")
    }
    import queue as _queue

    from rheojax.gui.jobs.cancellation import CancellationError

    ctx = mp.get_context("spawn")  # JAX is not fork-safe
    result_q, progress_q = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(
        target=_child_main, args=(result_q, progress_q, kwargs), daemon=True
    )
    proc.start()

    def _forward_progress() -> None:
        while True:
            try:
                progress_queue.put(progress_q.get_nowait())
            except _queue.Empty:
                return

    got_result = False
    try:
        while True:
            if cancel_event.is_set():
                raise CancellationError("Operation cancelled by user")
            try:
                kind, payload = result_q.get(timeout=0.1)
                break
            except _queue.Empty:
                _forward_progress()
                if not proc.is_alive():
                    try:  # result may land between the get() and the liveness check
                        kind, payload = result_q.get(timeout=1.0)
                        break
                    except _queue.Empty:
                        raise RuntimeError(
                            f"NUTS subprocess died (exit code {proc.exitcode})"
                        ) from None
        got_result = True
        _forward_progress()
        # A result racing with Cancel is discarded, never applied.
        if cancel_event.is_set():
            raise CancellationError("Operation cancelled by user")
    finally:
        if got_result:  # let a finished child exit on its own
            proc.join(5.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(2.0)
            if proc.is_alive():
                proc.kill()
        proc.join()
        for q in (result_q, progress_q):
            q.close()
            q.cancel_join_thread()

    # Cancel may land during the graceful-exit join above; never return the payload.
    if cancel_event.is_set():
        raise CancellationError("Operation cancelled by user")
    if kind == "err":
        raise RuntimeError(payload)
    return payload
