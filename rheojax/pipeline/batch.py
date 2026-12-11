"""Batch processing pipeline for multiple datasets.

This module provides utilities for applying the same pipeline to
multiple datasets efficiently, with parallel processing support.

Example:
    >>> from rheojax.pipeline import Pipeline, BatchPipeline
    >>> template = Pipeline().fit('maxwell').plot()
    >>> batch = BatchPipeline(template)
    >>> batch.process_directory('data/', pattern='*.csv')
    >>> batch.export_summary('summary.xlsx')
"""

from __future__ import annotations

import copy
import hashlib
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rheojax.core._validation import reject_removed_options
from rheojax.core.base import _as_complex_if_two_column
from rheojax.core.data import RheoData, angular_frequency_x
from rheojax.core.fit_check import FitCheckError
from rheojax.io.writers.excel_writer import sanitize_excel_cell
from rheojax.logging import get_logger, log_fit, log_pipeline_stage
from rheojax.pipeline.base import (
    BAYESIAN_REPLAY_KEYS,
    BayesianStepOptions,
    Pipeline,
    _snapshot,
    apply_warm_start_policy,
    check_flow_quantity,
    resolve_data_test_mode,
)

logger = get_logger(__name__)


# The only fit options an implicit replay copies from the template's saved fit
# kwargs: solver and numerics settings, none of which describes an experiment
# (surveyed from the ``fit`` kwargs read across rheojax.models and rheojax.core).
# Everything else the template's fit was given (stress, rate, amplitude,
# frequency and their aliases, fit-derived ``_*`` entries) belongs to the last
# file it saw. The replay takes experiment inputs from the step's own record
# and the new file instead, so a new alias cannot leak by being missing here.
_SOLVER_OPTION_KEYS = frozenset(
    {
        "method", "max_iter", "xtol", "ftol", "gtol",
        "use_log_residuals", "use_jax", "smart_init",
        "use_multi_start", "n_starts", "perturb_factor",
        "seed", "verbose", "yield_type", "fit_N_y", "n_particles", "use_pde",
        "use_local_approximation", "smooth", "skip_init",
        "compatibility_guard", "compatibility_confidence_threshold",
        "workflow", "auto_bounds", "stability", "fallback",
        "compute_diagnostics", "compute_covariance",
        "optimization_factor", "use_diffrax", "mikh_warmstart",
    }
)  # fmt: skip


# Experiment inputs a two-item (pre-options) fit step never replayed.
# NOTE: "method" is intentionally absent — ODE models that require
# method="scipy" must keep it.
_LEGACY_STRIP_KEYS = frozenset(
    {
        "gamma_dot", "sigma_init", "lam_init", "sigma_0", "lam_0",
        "gamma_0", "omega_laos", "n_cycles", "points_per_cycle",
    }
)  # fmt: skip


# Attributes a model's fit assigns from the experiment it was given (stress,
# rate, amplitude, frequency, start states, the remembered oscillation law and
# the like), surveyed over the fit bodies in rheojax.models. A copy that fits
# another file starts them from their constructor defaults.
_FIT_PROTOCOL_STATE = frozenset(
    {
        "_gamma_0", "_omega_laos", "_omega", "_sigma_0", "_sigma_applied",
        "_gamma_dot_applied", "_gamma_step_applied", "_t_wait",
        "_fit_gamma_0", "_fit_gamma_dot", "_fit_n_cycles", "_fit_sigma_0",
        "_fit_sigma_applied", "_fit_data_metadata",
        "_creep_lam_init", "_laos_lam_init", "_relax_lam_init",
        "_relax_sigma_init", "_startup_lam_init", "_saos_lam_0",
        "_laos_f_init", "_laos_gamma_0", "_laos_omega", "_laos_mc_cfg",
        "_startup_gamma_dot", "_startup_is_stress", "_relaxation_sigma_0",
        "_sigma_0_modes", "_oscillation_domain", "_last_protocol",
        "_relaxation_offset", "_bayes_protocol_kwargs",
    }
)  # fmt: skip


def _without_protocol(model: Any) -> Any:
    """The configured copy minus the experiment its last fit saw.

    Parameter values (the replay fit's start) and configuration stay; the test
    mode, recorded fit kwargs, fitted data, ``_cached_*`` inputs and the
    fit-derived protocol attributes (``_FIT_PROTOCOL_STATE``) go back to what
    a freshly built model has, so the replay resolves its protocol from the
    file and the step, never from the template's previous file.
    shortcut: the attribute list is a survey; a model assigning a new
    fit-derived protocol attribute under another name needs adding there
    (tests/pipeline guards the survey).
    """
    for name in [n for n in vars(model) if n.startswith("_cached_")]:
        delattr(model, name)
    try:
        fresh = vars(type(model)())
    except Exception:  # noqa: BLE001 - no default construction: drop the state
        fresh = {}
    for name in _FIT_PROTOCOL_STATE & vars(model).keys():
        if name in fresh:
            setattr(model, name, copy.deepcopy(fresh[name]))
        else:
            delattr(model, name)
    model._test_mode = None
    model._last_fit_kwargs = {}
    model.X_data = model.y_data = None
    model._nlsq_result = None
    return model


class BatchPipeline:
    """Apply pipeline to multiple datasets.

    This class enables batch processing of multiple data files with
    the same pipeline configuration, collecting results for analysis.

    Attributes:
        template_pipeline: Template Pipeline to apply to each dataset
        results: List of (file_path, result, metrics) tuples

    Example:
        >>> template = Pipeline().fit('maxwell')
        >>> batch = BatchPipeline(template)
        >>> batch.process_files(['data1.csv', 'data2.csv'])
    """

    def __init__(self, template_pipeline: Pipeline | None = None):
        """Initialize batch pipeline.

        Args:
            template_pipeline: Template Pipeline to clone for each file.
                If None, must be set before processing.
        """
        self.template_pipeline = template_pipeline
        self.results: list[tuple[Path, RheoData, dict[str, Any]]] = []
        self.errors: list[tuple[Path, Exception]] = []
        logger.debug(
            "BatchPipeline initialized",
            has_template=template_pipeline is not None,
        )

    def set_template(self, pipeline: Pipeline) -> BatchPipeline:
        """Set template pipeline.

        Args:
            pipeline: Pipeline to use as template

        Returns:
            self for method chaining
        """
        self.template_pipeline = pipeline
        logger.debug("Template pipeline set", pipeline_type=type(pipeline).__name__)
        return self

    def process_files(
        self,
        file_paths: Iterable[str | Path],
        format: str = "auto",
        parallel: bool = False,
        parallel_io: bool = True,
        n_workers: int | None = None,
        **load_kwargs,
    ) -> BatchPipeline:
        """Process multiple files with the pipeline.

        Args:
            file_paths: List of file paths to process
            format: File format for loading
            parallel: Whether to use parallel processing for the full pipeline.
                Default False: JAX JIT cache is not thread-safe with concurrent
                ThreadPoolExecutor. Set True only for I/O-bound pipelines without
                JAX JIT calls (e.g., loading + simple numpy transforms).
            parallel_io: Whether to load files in parallel using threads.
                Default True: file I/O is thread-safe and benefits from
                parallelism. Loading phase runs in threads, pipeline replay
                runs sequentially.
            n_workers: Number of parallel workers (default: min(4, cpu_count))
            **load_kwargs: Additional arguments for data loading

        Returns:
            self for method chaining

        Note:
            During replay, protocol-specific kwargs (gamma_dot, sigma_init,
            lam_init, sigma_0, lam_0, gamma_0, omega_laos, n_cycles,
            points_per_cycle) are stripped from the template's fit kwargs
            because they are data-dependent and should not be reused
            across datasets. Solver settings (method) are preserved.

        Example:
            >>> batch.process_files(['data1.csv', 'data2.csv'])
            >>> # Parallel mode (use with caution — JAX JIT not thread-safe):
            >>> batch.process_files(['data1.csv', 'data2.csv'], parallel=True)
        """
        import os
        from concurrent.futures import ThreadPoolExecutor, as_completed

        if self.template_pipeline is None:
            logger.error("No template pipeline set")
            raise ValueError("No template pipeline set. Call set_template() first.")

        normalized_paths = [Path(p) for p in file_paths]

        if not normalized_paths:
            logger.debug("No files to process")
            return self

        logger.info(
            "Starting batch processing",
            n_files=len(normalized_paths),
            parallel=parallel,
            n_workers=n_workers if parallel else 1,
        )

        if parallel:
            if parallel_io:
                logger.debug(
                    "parallel_io is ignored when parallel=True "
                    "(full pipeline runs in threads, including I/O)"
                )
            import warnings as _batch_warnings

            has_fit_steps = any(
                step[0] in ("fit", "fit_nlsq", "compare_models")
                for step in self.template_pipeline.steps
            )
            if has_fit_steps:
                _batch_warnings.warn(
                    "parallel=True with a fitting pipeline may cause JAX JIT compilation "
                    "races between threads. Set parallel=False for pipelines that call "
                    "model.fit().",
                    UserWarning,
                    stacklevel=2,
                )

            # Parallel processing with ThreadPoolExecutor
            if n_workers is None:
                n_workers = min(4, os.cpu_count() or 1)

            def process_one(file_path):
                try:
                    logger.debug("Processing file", filepath=str(file_path))
                    result, metrics = self._process_file(
                        file_path, format=format, **load_kwargs
                    )
                    logger.debug(
                        "File processed successfully",
                        filepath=str(file_path),
                        n_points=len(result.x) if result else 0,
                    )
                    return (file_path, result, metrics, None)
                except Exception as e:
                    logger.error(
                        "Failed to process file",
                        filepath=str(file_path),
                        error_type=type(e).__name__,
                        error_message=str(e),
                        exc_info=True,
                    )
                    return (file_path, None, None, e)

            # NOTE: This uses concurrent.futures.ThreadPoolExecutor (not Qt threads).
            # Designed for headless/pipeline use only. If called from the GUI,
            # the calling thread blocks at as_completed(). Use WorkerPool for
            # GUI integration.
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                # Map each future to its input index so results can be restored to
                # input-file order — as_completed() yields in completion order, which
                # would otherwise make self.results non-deterministic vs the
                # sequential path.
                futures = {
                    executor.submit(process_one, fp): i
                    for i, fp in enumerate(normalized_paths)
                }

                indexed_results: dict[int, tuple] = {}
                for future in as_completed(futures):
                    idx = futures[future]
                    file_path, result, metrics, error = future.result()
                    if error is None:
                        indexed_results[idx] = (file_path, result, metrics)
                    else:
                        self.errors.append((file_path, error))
                        warnings.warn(
                            f"Failed to process {file_path}: {error}", stacklevel=2
                        )

                for idx in sorted(indexed_results):
                    self.results.append(indexed_results[idx])
        else:
            # Phase 1: Optionally pre-load files in parallel (I/O only, thread-safe)
            preloaded: dict[Path, RheoData] = {}
            if parallel_io and len(normalized_paths) > 1:
                io_workers = n_workers or min(len(normalized_paths), 8)
                preloaded = self._parallel_preload(
                    normalized_paths,
                    format=format,
                    n_workers=io_workers,
                    **load_kwargs,
                )

            # Phase 2: Sequential pipeline replay (JAX-safe)
            for file_path in normalized_paths:
                try:
                    logger.debug("Processing file", filepath=str(file_path))
                    result, metrics = self._process_file(
                        file_path,
                        format=format,
                        preloaded_data=preloaded.get(file_path),
                        **load_kwargs,
                    )
                    self.results.append((file_path, result, metrics))
                    logger.debug(
                        "File processed successfully",
                        filepath=str(file_path),
                        n_points=len(result.x) if result.x is not None else 0,
                    )
                except Exception as e:
                    self.errors.append((file_path, e))
                    logger.error(
                        "Failed to process file",
                        filepath=str(file_path),
                        error_type=type(e).__name__,
                        error_message=str(e),
                        exc_info=True,
                    )
                    warnings.warn(f"Failed to process {file_path}: {e}", stacklevel=2)

        logger.info(
            "Batch processing completed",
            n_success=len(self.results),
            n_errors=len(self.errors),
        )
        return self

    def process_directory(
        self,
        directory: str | Path,
        pattern: str = "*.csv",
        recursive: bool = False,
        **kwargs,
    ) -> BatchPipeline:
        """Process all files in directory matching pattern.

        Args:
            directory: Directory path
            pattern: File pattern (e.g., '*.csv', '*.xlsx')
            recursive: Whether to search recursively
            **kwargs: Additional arguments passed to process_files

        Returns:
            self for method chaining

        Example:
            >>> batch.process_directory('data/', pattern='*.csv')
        """
        directory_path = Path(directory)
        logger.debug(
            "Scanning directory",
            directory=str(directory_path),
            pattern=pattern,
            recursive=recursive,
        )

        if not directory_path.exists():
            logger.error("Directory not found", directory=str(directory))
            raise FileNotFoundError(f"Directory not found: {directory}")

        if recursive:
            file_paths = list(directory_path.rglob(pattern))
        else:
            file_paths = list(directory_path.glob(pattern))

        logger.debug(
            "Directory scan completed",
            directory=str(directory_path),
            n_files_found=len(file_paths),
        )

        if not file_paths:
            logger.warning(
                "No files matching pattern found",
                directory=str(directory),
                pattern=pattern,
            )
            warnings.warn(
                f"No files matching '{pattern}' found in {directory}", stacklevel=2
            )
            return self

        return self.process_files(file_paths, **kwargs)

    def _parallel_preload(
        self,
        file_paths: list[Path],
        format: str = "auto",
        n_workers: int = 8,
        **load_kwargs,
    ) -> dict[Path, RheoData]:
        """Pre-load files in parallel using threads (I/O only, thread-safe).

        Returns a dict mapping file_path -> RheoData for successfully loaded files.
        Failures are logged but do not raise (handled later in _process_file).
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        from rheojax.io import auto_load

        loaded: dict[Path, RheoData] = {}

        def _load_one(
            fp: Path,
        ) -> tuple[Path, RheoData | list[RheoData] | None, Exception | None]:
            try:
                data = auto_load(fp, format=format, **load_kwargs)
                return (fp, data, None)
            except Exception as e:
                return (fp, None, e)

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_load_one, fp): fp for fp in file_paths}
            for future in as_completed(futures):
                fp, data, err = future.result()
                if err is None and data is not None:
                    if isinstance(data, list):
                        # auto_load may return multiple segments; the batch
                        # pipeline expects a single RheoData per file.
                        if len(data) > 1:
                            # Same user-visible warning as Pipeline.load().
                            warnings.warn(
                                f"Loaded {len(data)} segments from {fp}. "
                                "Using first segment.",
                                UserWarning,
                                stacklevel=2,
                            )
                        # Skip empty segment lists rather than storing None —
                        # preloaded.get(file_path) already returns None for a
                        # missing key, so _process_file falls back to a real
                        # load() either way.
                        if data:
                            loaded[fp] = data[0]
                    else:
                        loaded[fp] = data
                elif err is not None:
                    logger.debug(
                        "Parallel preload failed for file",
                        filepath=str(fp),
                        error=str(err),
                    )

        logger.debug(
            "Parallel preload completed",
            n_loaded=len(loaded),
            n_total=len(file_paths),
        )
        return loaded

    def _process_file(
        self,
        file_path: Path,
        format: str = "auto",
        preloaded_data: RheoData | None = None,
        **load_kwargs,
    ) -> tuple[RheoData, dict[str, Any]]:
        """Process single file with pipeline.

        Args:
            file_path: Path to file
            format: File format
            preloaded_data: Pre-loaded RheoData (skips I/O if provided)
            **load_kwargs: Additional load arguments

        Returns:
            Tuple of (result_data, metrics)
        """
        # _process_file is only ever called from process_files() (both the
        # sequential and threaded branches), which already validates
        # self.template_pipeline is set. Guard here too so the invariant is
        # enforced even if this private method is ever called directly.
        if self.template_pipeline is None:
            raise ValueError("No template pipeline set. Call set_template() first.")

        # Clone template pipeline
        pipeline = self._clone_pipeline(self.template_pipeline)
        path = Path(file_path)

        # R11-BATCH-001: Clear template-copied steps before load+replay to avoid
        # duplicates.  Reset before load() so the load step itself is not mixed
        # with stale template steps.
        pipeline.steps = []
        pipeline._last_model = None

        # Load data — use preloaded_data if available (from parallel I/O phase)
        if preloaded_data is not None:
            pipeline.data = preloaded_data
        else:
            with log_pipeline_stage(logger, "load", filepath=str(path)):
                pipeline.load(path, format=format, **load_kwargs)

        if pipeline.data is None:
            raise ValueError(f"Failed to load data for {path}")

        # R12-E-006: pre-initialize metrics so transform replay errors can be
        # recorded inside the loop below before fit metrics are appended.
        metrics: dict[str, Any] = {}
        _fit_X = None
        _fit_y = None

        # R10-BATCH-001: Replay template steps on the newly loaded data.
        # Steps are recorded as ("fit", model_obj) or ("transform", transform_obj)
        # tuples. For each step we create a fresh model/transform of the same class
        # and re-fit/re-transform on the new dataset, preserving fit kwargs that were
        # stored in _last_fit_kwargs by the model itself.
        fit_kwargs_replay: dict[str, Any] = {}
        # Template model (by identity) -> the model replayed for it on this file.
        replayed: dict[int, Any] = {}
        # Models the replay fitted implicitly (for a Bayesian-only step): they
        # keep the file-first mode precedence however many steps reuse them.
        implicit_models: set[int] = set()
        for _step in self.template_pipeline.steps:
            # Steps are (action, obj) tuples; tolerate extra trailing elements.
            step_action, step_obj = _step[0], _step[1]
            # compare_models records the already-selected best model; replay it
            # as a plain fit of that model class on the new dataset.
            if step_action in ("fit", "fit_nlsq", "compare_models"):
                if metrics.get("transform_replay_failed"):
                    # A prior transform step failed and left pipeline.data
                    # unprocessed; fitting against it would silently produce
                    # fit-quality metrics for the wrong data. Skip instead.
                    logger.warning(
                        "Skipping fit step — prior transform replay failed",
                        filepath=str(path),
                    )
                    continue
                # The configured template model (grid size, variant, ...) minus
                # the protocol of its last file; the step's own recorded fit
                # kwargs still apply. Not a default-constructed model.
                try:
                    _new_model = (
                        _without_protocol(step_obj._fit_check_clone())
                        if hasattr(step_obj, "_fit_check_clone")
                        else type(step_obj)()  # duck-typed model, not a BaseModel
                    )
                except Exception as _ce:
                    raise RuntimeError(
                        f"Fit replay failed for {path}: the configured "
                        f"{type(step_obj).__name__} cannot be reconstructed: {_ce}"
                    ) from _ce
                fit_kwargs_replay, _fit_X, _fit_y = self._replay_fit(
                    pipeline,
                    step_action,
                    step_obj,
                    _new_model,
                    path,
                    metrics,
                    # a step recorded before per-step options has none
                    step_options=_step[2] if len(_step) > 2 else None,
                )
                replayed[id(step_obj)] = pipeline._last_model
            elif step_action == "transform":
                # Re-apply the transform to the pipeline's current data.
                # SYS-08: use shallow copy for stateless transforms to avoid
                # cloning large internal buffers.  Stateless transforms expose a
                # `stateless` class attribute (or instance attribute) set to True.
                # Transforms with fitted state (e.g. Mastercurve shift_factors)
                # keep deepcopy to preserve template params across datasets.
                try:
                    transform_cls = type(step_obj)
                    if getattr(step_obj, "stateless", False):
                        new_transform = copy.copy(step_obj)
                    else:
                        new_transform = copy.deepcopy(step_obj)
                    transform_result = new_transform.transform(pipeline.data)
                    # Handle transforms that return (data, extra) tuples
                    if isinstance(transform_result, tuple):
                        pipeline.data = transform_result[0]
                    else:
                        pipeline.data = transform_result
                    # Propagate test_mode from data metadata into replay kwargs
                    # so that a subsequent fit step picks it up correctly.
                    if (
                        pipeline.data is not None
                        and "test_mode" not in fit_kwargs_replay
                    ):
                        _tm = resolve_data_test_mode(pipeline.data, "batch replay")
                        if _tm is not None:
                            fit_kwargs_replay["test_mode"] = _tm
                    pipeline.steps.append((step_action, new_transform))
                    logger.debug(
                        "Replayed transform step",
                        transform=transform_cls.__name__,
                        filepath=str(path),
                    )
                except Exception as _te:
                    # R12-E-006: elevate to ERROR — downstream fit uses unprocessed data
                    logger.error(
                        "Transform replay failed; skipping — downstream fit uses unprocessed data",
                        transform=type(step_obj).__name__,
                        error=str(_te),
                    )
                    metrics["transform_replay_failed"] = True
                    # Fail the file: counting it as a success would report
                    # results for unprocessed data.
                    raise RuntimeError(
                        f"Transform replay failed for {path}: "
                        f"{type(step_obj).__name__}: {_te}"
                    ) from _te

            elif step_action == "fit_bayesian":
                if metrics.get("transform_replay_failed"):
                    # Same reasoning as the fit/fit_nlsq guard above: a
                    # prior transform failure left pipeline.data unprocessed,
                    # so running NUTS against it would silently produce a
                    # posterior labeled as if it came from transformed data.
                    logger.warning(
                        "Skipping fit_bayesian step — prior transform replay failed",
                        filepath=str(path),
                    )
                    continue
                # The step's own recorded options; a 2-tuple step (recorded
                # before per-step options) falls back to the model's copy.
                _template_bayes: BayesianStepOptions | None = (
                    _step[2]
                    if len(_step) > 2
                    else getattr(step_obj, "_last_bayesian_kwargs", None)
                )
                if _template_bayes is not None:
                    reject_removed_options(dict(_template_bayes))
                # An earlier Bayesian step's result and verdict must not
                # outlive this step if it fails.
                for _stale in (
                    "bayesian_completed",
                    "fit_check_status",
                    "fit_check_reason",
                ):
                    metrics.pop(_stale, None)
                pipeline._last_bayesian_result = None
                # No model replayed for this template model (named-only
                # template, or an explicit switch to another instance): copy
                # the configured template model and replay an implicit NLSQ fit
                # of it first, so NUTS starts from a fit.  It runs outside the
                # sampler's catch, so a rejected or failing fit, or a model
                # that cannot be copied, fails the file.
                _target = replayed.get(id(step_obj))
                if (
                    _target is None or _target is not pipeline._last_model
                ) and pipeline.data.y is not None:
                    try:
                        _new_model = _without_protocol(step_obj._fit_check_clone())
                    except Exception as _ce:
                        metrics["bayesian_replay_failed"] = True
                        raise RuntimeError(
                            f"Bayesian replay failed for {path}: the configured "
                            f"{type(step_obj).__name__} cannot be reconstructed: "
                            f"{_ce}"
                        ) from _ce
                    fit_kwargs_replay, _fit_X, _fit_y = self._replay_fit(
                        pipeline,
                        "fit_nlsq",
                        step_obj,
                        _new_model,
                        path,
                        metrics,
                        data_mode_first=True,
                        recorded_mode=(_template_bayes or {}).get("test_mode"),
                        inputs=(_template_bayes or {}).get("inputs"),
                    )
                    implicit_models.add(id(pipeline._last_model))
                    replayed[id(step_obj)] = pipeline._last_model
                try:
                    X = angular_frequency_x(pipeline.data)
                    if pipeline.data.y is None:
                        raise ValueError(
                            f"Cannot replay fit_bayesian: data.y is None for {path}"
                        )
                    y = np.asarray(pipeline.data.y)
                    _bayes_kwargs: dict[str, Any] = {}
                    # Forward test_mode from fit replay; after an explicit fit
                    # step the Bayesian step's own recorded mode wins, as it did
                    # in the direct call.
                    if "test_mode" in fit_kwargs_replay:
                        _bayes_kwargs["test_mode"] = fit_kwargs_replay["test_mode"]
                    if (
                        id(pipeline._last_model) not in implicit_models
                        and _template_bayes is not None
                        and _template_bayes.get("test_mode") is not None
                    ):
                        _bayes_kwargs["test_mode"] = _template_bayes["test_mode"]
                    if _template_bayes is not None and _template_bayes.get("inputs"):
                        _bayes_kwargs.update(_snapshot(_template_bayes["inputs"]))
                    # Carry the step's recorded sampling options (read from
                    # _template_bayes above). The model's _last_bayesian_kwargs
                    # is only the fallback for legacy 2-item steps.
                    if _template_bayes is not None:
                        for _bk in BAYESIAN_REPLAY_KEYS:
                            if _bk in _template_bayes:
                                _bayes_kwargs.setdefault(_bk, _template_bayes[_bk])
                    _bayes_model = pipeline._last_model
                    if (
                        _template_bayes is not None
                        and "initial_values" in _template_bayes
                    ):
                        # The step's explicit start values win over any default.
                        _iv = _template_bayes["initial_values"]
                        _bayes_kwargs["initial_values"] = (
                            None if _iv is None else _snapshot(dict(_iv))
                        )
                    if (
                        _template_bayes is not None
                        and "model_warm_start" in _template_bayes
                    ):
                        _bayes_kwargs["warm_start"] = _template_bayes[
                            "model_warm_start"
                        ]
                    if _template_bayes is not None and "warm_start" in _template_bayes:
                        # Pipeline.fit_bayesian's warm-start policy, resolved
                        # against this file's model (midpoint start if False).
                        apply_warm_start_policy(
                            _bayes_model, _template_bayes["warm_start"], _bayes_kwargs
                        )
                    reject_removed_options(_bayes_kwargs)
                    bayes_result = _bayes_model.fit_bayesian(X, y, **_bayes_kwargs)
                    pipeline._last_bayesian_result = bayes_result
                    pipeline.steps.append((step_action, _bayes_model))
                    metrics["bayesian_completed"] = True
                    # The verdict, so an abstained check (not_checked) is
                    # distinguishable from ok without an export.
                    _check = getattr(bayes_result, "fit_check", None)
                    if _check is not None:
                        metrics["fit_check_status"] = _check.status
                        metrics["fit_check_reason"] = _check.reason
                    logger.debug(
                        "Replayed fit_bayesian step",
                        model=type(_bayes_model).__name__,
                        filepath=str(path),
                    )
                except FitCheckError as _fe:
                    # Strict check: the file fails (raising routes it to
                    # BatchPipeline.errors), but its sampled result stays
                    # reachable on the replay pipeline for diagnosis.
                    pipeline._last_bayesian_result = _fe.result
                    metrics["bayesian_replay_failed"] = True
                    raise
                except Exception as _be:
                    logger.error(
                        "Bayesian replay failed; skipping",
                        model=type(step_obj).__name__,
                        error=str(_be),
                    )
                    metrics["bayesian_replay_failed"] = True

            elif step_action == "export":
                if metrics.get("transform_replay_failed"):
                    # Writing an export file that looks successful (with a
                    # populated metrics["export_path"]) while pipeline.data
                    # is still pre-transform would be the same silent
                    # wrong-data bug the fit/fit_bayesian guards close,
                    # except landing on disk instead of only in memory.
                    logger.warning(
                        "Skipping export step — prior transform replay failed",
                        filepath=str(path),
                    )
                    continue
                # Replay export step for each processed file.
                export_config = step_obj if isinstance(step_obj, dict) else {}
                reject_removed_options(export_config)
                try:
                    _out_path = export_config.get("output_path", "")
                    _fmt = export_config.get("format", "directory")
                    per_file_out = None
                    if _out_path:
                        # Per-file output subdirectory keyed on stem + a hash of
                        # the path as given (not the bare stem) -- two input
                        # files with the same basename in different directories
                        # (e.g. recursive process_directory()) would otherwise
                        # collide and silently overwrite each other's export.
                        # Hash str(path), not path.resolve(): resolving to an
                        # absolute path would bake this machine's directory
                        # structure into the export name, so the same batch
                        # run on a different checkout/mount/CI runner would
                        # produce different (non-reproducible) output paths.
                        _path_hash = hashlib.sha256(str(path).encode()).hexdigest()[:8]
                        per_file_out = Path(_out_path) / f"{path.stem}_{_path_hash}"
                        pipeline.export(
                            str(per_file_out),
                            format=_fmt,
                        )
                        metrics["export_path"] = str(per_file_out)
                    logger.debug(
                        "Replayed export step",
                        filepath=str(path),
                        output=str(per_file_out) if _out_path else "(no output path)",
                    )
                except Exception as _ee:
                    logger.error(
                        "Export replay failed; skipping",
                        error=str(_ee),
                    )
                    metrics["export_replay_failed"] = True

            else:
                logger.warning(
                    "Unknown step action in batch replay; skipping",
                    step_action=step_action,
                    filepath=str(path),
                )
                metrics.setdefault("unknown_steps_skipped", []).append(step_action)

        result = pipeline.get_result()

        # Compute metrics if model was fitted
        if pipeline._last_model is not None:
            model = pipeline._last_model
            if _fit_X is not None and _fit_y is not None:
                X = _fit_X
                y = _fit_y
            else:
                X = angular_frequency_x(result)
                y = np.asarray(result.y)

            with log_fit(
                logger,
                model=model.__class__.__name__,
                data_shape=X.shape,
            ) as ctx:
                # Predict once and derive R²/RMSE from it (avoid calling
                # model.score(), which would re-run predict() a second
                # time), matching BaseModel.score()'s formula and
                # degeneracy guard exactly (rheojax/core/base.py:1047).
                # (N, 2) [G', G''] data / predictions -> complex (N,), as in
                # BaseModel.score(); otherwise (N,2) - (N,) fails to broadcast.
                y_arr = _as_complex_if_two_column(np.asarray(y))
                y_pred = _as_complex_if_two_column(np.asarray(model.predict(X)))
                residuals = y_arr - y_pred
                ss_res = float(np.sum(np.abs(residuals) ** 2))
                ss_tot = float(np.sum(np.abs(y_arr - np.mean(y_arr)) ** 2))
                eps = np.finfo(float).eps
                scale = max(1.0, float(np.max(np.abs(y_arr))))
                if ss_tot == 0 or abs(ss_tot) < eps * scale**2:
                    metrics["r_squared"] = float("nan")
                else:
                    r2 = 1 - (ss_res / ss_tot)
                    metrics["r_squared"] = float("nan") if np.isnan(r2) else r2
                metrics["parameters"] = model.get_params()
                metrics["model"] = model.__class__.__name__

                # Calculate RMSE
                # R8-PIPE-005: handle complex oscillation data in RMSE
                metrics["rmse"] = float(np.sqrt(np.mean(np.abs(residuals) ** 2)))

                ctx["r_squared"] = metrics["r_squared"]
                ctx["rmse"] = metrics["rmse"]

        return result, metrics

    def _replay_fit(
        self,
        pipeline: Pipeline,
        step_action: str,
        step_obj: Any,
        new_model: Any,
        path: Path,
        metrics: dict[str, Any],
        data_mode_first: bool = False,
        recorded_mode: str | None = None,
        step_options: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        """Fit ``new_model`` (fresh, of ``step_obj``'s class) on ``pipeline.data``.

        The caller constructs ``new_model`` once; it is used as given. The
        replaced model drops the previous posterior, so ``metrics``
        loses ``bayesian_completed`` and the fit-check verdict too.

        Used for a template fit step and for the implicit fit a Bayesian-only
        step needs. Sets ``pipeline._last_model`` and records the step; returns
        the fit kwargs (protocol drives the later Bayesian step) and the fitted
        arrays.

        ``data_mode_first`` (the implicit fit): the file's resolved mode, else
        ``recorded_mode`` (a mode given explicitly to the Bayesian step); the
        template's own fit mode is never used, so an ambiguous file fails as
        it would for a freshly built model.
        """
        model_cls = type(step_obj)
        X = angular_frequency_x(pipeline.data)
        y = np.asarray(pipeline.data.y)
        _lfk = getattr(step_obj, "_last_fit_kwargs", None) or {}
        if data_mode_first:
            # The copy fits a file the template never saw: only solver options
            # carry over; experiment inputs come from the step and the file.
            fit_kwargs_replay = {
                k: v for k, v in _lfk.items() if k in _SOLVER_OPTION_KEYS
            }
        elif step_options is not None:
            # An explicit fit step replays the arguments its caller passed,
            # not what a later call left in the model's _last_fit_kwargs.
            fit_kwargs_replay = _snapshot(dict(step_options))
            # the file's own protocol wins; the recorded mode only fills a gap
            recorded_mode = fit_kwargs_replay.pop("test_mode", None)
        else:
            # A step recorded before per-step options: the model's saved kwargs,
            # minus the experiment inputs the old replay already dropped.
            fit_kwargs_replay = {
                k: v for k, v in _lfk.items() if k not in _LEGACY_STRIP_KEYS
            }
        reject_removed_options(fit_kwargs_replay)
        # The new file's own protocol (not the template's) must drive
        # the fit; otherwise creep/oscillation files fit as relaxation.
        _tm_new = (getattr(pipeline.data, "metadata", None) or {}).get("test_mode")
        if data_mode_first:
            _tm_data = resolve_data_test_mode(pipeline.data, "batch replay")
            if _tm_data is None:
                _tm_data = recorded_mode
            if _tm_data is not None:
                fit_kwargs_replay["test_mode"] = _tm_data
            else:
                fit_kwargs_replay.pop("test_mode", None)
        elif _tm_new is not None:
            fit_kwargs_replay.setdefault("test_mode", _tm_new)
        elif recorded_mode is not None and "test_mode" not in fit_kwargs_replay:
            fit_kwargs_replay["test_mode"] = recorded_mode
        if inputs:  # the Bayesian step's own explicit experiment inputs
            fit_kwargs_replay.update(_snapshot(inputs))
        check_flow_quantity(
            new_model, pipeline.data, fit_kwargs_replay.get("test_mode")
        )
        new_model.fit(X, y, **fit_kwargs_replay)
        pipeline._last_model = new_model
        pipeline._last_bayesian_result = None
        for _stale in ("bayesian_completed", "fit_check_status", "fit_check_reason"):
            metrics.pop(_stale, None)
        pipeline.steps.append((step_action, new_model))
        logger.debug(
            "Replayed fit step",
            model=model_cls.__name__,
            filepath=str(path),
        )
        return fit_kwargs_replay, np.asarray(X), np.asarray(y)

    def _clone_pipeline(self, pipeline: Pipeline) -> Pipeline:
        """Clone pipeline for independent execution.

        SYS-07: Lightweight structural clone — calls Pipeline.__init__ (so new
        fields added to __init__ are automatically included) then copies only
        the history list from the template.  _process_file immediately resets
        pipeline.steps, pipeline._last_model, and pipeline.data, so only a
        valid fresh Pipeline instance with inherited history is needed.

        Args:
            pipeline: Pipeline to clone

        Returns:
            New Pipeline instance with a clean state (no data, no model)
        """
        clone = Pipeline()  # uses __init__ defaults — future-proof
        clone.history = list(pipeline.history)
        return clone

    def get_results(self) -> list[tuple[Path, RheoData, dict[str, Any]]]:
        """Get all processing results.

        Returns:
            List of (file_path, result_data, metrics) tuples

        Example:
            >>> results = batch.get_results()
            >>> for path, data, metrics in results:
            ...     print(f"{path}: R²={metrics.get('r_squared', 0):.4f}")
        """
        return self.results.copy()

    def get_errors(self) -> list[tuple[Path, Exception]]:
        """Get processing errors.

        Returns:
            List of (file_path, exception) tuples

        Example:
            >>> errors = batch.get_errors()
            >>> for path, error in errors:
            ...     print(f"Error in {path}: {error}")
        """
        return self.errors.copy()

    def get_summary_dataframe(self) -> pd.DataFrame:
        """Get summary DataFrame of all results.

        Returns:
            DataFrame with file paths and metrics

        Example:
            >>> df = batch.get_summary_dataframe()
            >>> print(df)
        """
        if not self.results:
            return pd.DataFrame()

        summary_data: list[dict[str, Any]] = []
        for file_path, result, metrics in self.results:
            path_obj = Path(file_path)
            row = {
                "file_path": str(path_obj),
                "file_name": path_obj.name,
                "n_points": len(result.x) if result.x is not None else 0,
            }
            row.update(metrics)
            summary_data.append(row)

        return pd.DataFrame(summary_data)

    def export_summary(
        self, output_path: str | Path, format: str = "excel"
    ) -> BatchPipeline:
        """Export summary of batch results.

        Args:
            output_path: Output file path
            format: Output format ('excel', 'csv')

        Returns:
            self for method chaining

        Example:
            >>> batch.export_summary('summary.xlsx')
        """
        df = self.get_summary_dataframe()

        if df.empty:
            logger.warning("No results to export")
            warnings.warn("No results to export", stacklevel=2)
            return self

        output_path = Path(output_path)

        logger.info(
            "Exporting batch summary",
            output_path=str(output_path),
            format=format,
            n_results=len(df),
        )

        # File paths/names and metric values are file-derived and
        # attacker-controllable; neutralize CSV/formula-injection triggers
        # (CWE-1236) before they reach Excel or CSV — both are formula-
        # injection vectors when opened in a spreadsheet application.
        sanitized = df.map(sanitize_excel_cell)

        if format == "excel":
            sanitized.to_excel(output_path, index=False)
        elif format == "csv":
            sanitized.to_csv(output_path, index=False)
        else:
            logger.error("Unknown export format", format=format)
            raise ValueError(f"Unknown format: {format}")

        logger.debug("Export completed", output_path=str(output_path))
        return self

    def apply_filter(
        self, filter_fn: Callable[[Path, RheoData, dict[str, Any]], bool]
    ) -> BatchPipeline:
        """Filter results based on custom criteria.

        Args:
            filter_fn: Function that takes (file_path, data, metrics) and
                returns True to keep the result

        Returns:
            self for method chaining

        Example:
            >>> # Keep only results with R² > 0.9
            >>> batch.apply_filter(lambda p, d, m: m.get('r_squared', 0) > 0.9)
        """
        original_count = len(self.results)
        self.results = [
            (path, data, metrics)
            for path, data, metrics in self.results
            if filter_fn(path, data, metrics)
        ]
        logger.debug(
            "Filter applied",
            original_count=original_count,
            filtered_count=len(self.results),
            removed_count=original_count - len(self.results),
        )
        return self

    def get_statistics(self) -> dict[str, Any]:
        """Get statistics across all results.

        Returns:
            Dictionary with summary statistics

        Example:
            >>> stats = batch.get_statistics()
            >>> print(f"Mean R²: {stats['mean_r_squared']:.4f}")
        """
        if not self.results:
            return {}

        # Collect metrics
        r_squared_values = []
        rmse_values = []

        for _, _, metrics in self.results:
            if "r_squared" in metrics:
                r_squared_values.append(metrics["r_squared"])
            if "rmse" in metrics:
                rmse_values.append(metrics["rmse"])

        # One degenerate fit (NaN/inf r_squared or rmse, e.g. from a divergent
        # model) would otherwise poison the whole batch's mean/std/min/max
        # with NaN. Filter and log how many were excluded rather than
        # silently aggregating garbage.
        n_r_squared_total = len(r_squared_values)
        r_squared_values = [v for v in r_squared_values if np.isfinite(v)]
        n_r_squared_excluded = n_r_squared_total - len(r_squared_values)
        if n_r_squared_excluded:
            logger.warning(
                "Excluding non-finite r_squared values from statistics",
                n_excluded=n_r_squared_excluded,
                n_total=n_r_squared_total,
            )

        n_rmse_total = len(rmse_values)
        rmse_values = [v for v in rmse_values if np.isfinite(v)]
        n_rmse_excluded = n_rmse_total - len(rmse_values)
        if n_rmse_excluded:
            logger.warning(
                "Excluding non-finite rmse values from statistics",
                n_excluded=n_rmse_excluded,
                n_total=n_rmse_total,
            )

        stats = {
            "total_files": len(self.results),
            "total_errors": len(self.errors),
            "success_rate": (
                len(self.results) / (len(self.results) + len(self.errors))
                if (len(self.results) + len(self.errors)) > 0
                else 0
            ),
        }

        if r_squared_values:
            stats.update(
                {
                    "mean_r_squared": float(np.mean(r_squared_values)),
                    "std_r_squared": float(np.std(r_squared_values)),
                    "min_r_squared": float(np.min(r_squared_values)),
                    "max_r_squared": float(np.max(r_squared_values)),
                }
            )

        if rmse_values:
            stats.update(
                {
                    "mean_rmse": float(np.mean(rmse_values)),
                    "std_rmse": float(np.std(rmse_values)),
                    "min_rmse": float(np.min(rmse_values)),
                    "max_rmse": float(np.max(rmse_values)),
                }
            )

        return stats

    def clear(self) -> BatchPipeline:
        """Clear all results and errors.

        Returns:
            self for method chaining
        """
        n_results = len(self.results)
        n_errors = len(self.errors)
        self.results.clear()
        self.errors.clear()
        logger.debug(
            "BatchPipeline cleared",
            cleared_results=n_results,
            cleared_errors=n_errors,
        )
        return self

    def __len__(self) -> int:
        """Get number of processed results."""
        return len(self.results)

    def __repr__(self) -> str:
        """String representation."""
        return f"BatchPipeline(results={len(self.results)}, errors={len(self.errors)})"


__all__ = ["BatchPipeline"]
