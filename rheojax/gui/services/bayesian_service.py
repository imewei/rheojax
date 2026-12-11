"""
Bayesian Service
===============

Service for Bayesian inference with NumPyro and ArviZ diagnostics.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

import numpy as np

from rheojax.core.arviz_utils import inference_data_from_dict
from rheojax.core.data import RheoData
from rheojax.core.registry import Registry
from rheojax.gui.foundation.state import BayesianResult, DatasetState
from rheojax.gui.jobs.cancellation import CancellationError
from rheojax.gui.services.model_service import (
    SAMPLING_PROTOCOL_KWARGS,
    normalize_model_name,
)
from rheojax.gui.utils.rheodata import rheodata_from_dataset_state
from rheojax.logging import get_logger

logger = get_logger(__name__)


def _fit_check_dict(core_result: Any) -> dict[str, Any] | None:
    """Core ``FitCheck`` of a sampled result as plain data, or None if absent."""
    check = getattr(core_result, "fit_check", None)
    return dataclasses.asdict(check) if dataclasses.is_dataclass(check) else None


def _valid_reference_payload(payload: Any, names: Any) -> str | None:
    """Why ``payload`` is not a fit-time snapshot, or None when it is one.

    The shape ModelService exports: a mapping with ``values`` mapping ``str`` to
    finite real numbers and ``converged`` exactly a ``bool`` or ``None`` (no
    coercion here, unlike ``FitReference``, which also accepts ``np.bool_``:
    the payload crossed a process or file boundary, and ``"false"``, ``0`` or
    an array must not become a trusted convergence flag). ``values`` must name
    exactly the model's parameters (``names``): the core acts on a failure flag
    before it compares names, so an incomplete map would read as
    ``not_checked`` instead of leading to a copy fit. ``key`` is checked by
    ``FitReference`` itself (a non-empty ``str``).
    """
    if not isinstance(payload, Mapping):
        return "not a mapping"
    values = payload.get("values")
    if not isinstance(values, Mapping):
        return "values is not a mapping"
    for name, value in values.items():
        if (
            not isinstance(name, str)
            or isinstance(value, bool | np.bool_)
            or not isinstance(value, int | float | np.integer | np.floating)
            or not np.isfinite(value)
        ):
            return f"value for {name!r} is not a finite number"
    if set(values) != set(names):
        return "values do not name exactly the model's parameters"
    if "converged" not in payload:
        return "converged is missing"
    converged = payload["converged"]
    if converged is not None and not isinstance(converged, bool):
        return "converged is not a bool or None"
    return None


def _reference_from_payload(payload: Any, names: Any) -> Any:
    """``FitReference`` from the NLSQ step's fit-time snapshot, or None.

    ``payload`` is the plain dict the fit step exported (values, key, converged
    flag as the core recorded them). The key is the fit's own and is compared by
    the core against the sampler's resolved inputs; it is never recomputed here,
    so values from another dataset, other bounds or another protocol stay
    start values only and the core fits a copy for the reference. The source is
    ``caller_values`` because the app writes these values onto the model as the
    sampler's start. A missing or malformed payload gives None (core fits a
    copy); this never raises.
    """
    if payload is None:
        return None
    try:
        problem = _valid_reference_payload(payload, names)
        if problem is not None:
            logger.warning(
                "Ignoring malformed fit reference; the fit check will fit a copy",
                reason=problem,
            )
            return None
        from rheojax.core.fit_check import FitReference

        return FitReference(
            values={n: float(v) for n, v in payload["values"].items()},
            key=payload["key"],
            source="caller_values",
            converged=payload["converged"],
        )
    except Exception:
        logger.warning(
            "Ignoring unreadable fit reference; the fit check will fit a copy",
            exc_info=True,
        )
        return None


class BayesianService:
    """Service for Bayesian inference operations.

    Features:
        - NUTS sampling with NumPyro
        - NLSQ warm-start initialization
        - ArviZ diagnostic integration
        - Credible intervals and posterior analysis
        - Prior specification and validation

    Example
    -------
    >>> service = BayesianService()
    >>> result = service.run_mcmc('maxwell', data, num_warmup=1000, num_samples=2000)
    >>> intervals = service.get_credible_intervals(result, prob=0.95)
    """

    def __init__(self) -> None:
        """Initialize Bayesian service."""
        logger.debug("Initializing BayesianService")
        self._registry = Registry.get_instance()
        logger.debug("BayesianService initialized successfully")

    def get_default_priors(self, model_name: str) -> dict[str, dict]:
        """Get default prior distributions for model.

        Parameters
        ----------
        model_name : str
            Name of the model

        Returns
        -------
        dict
            Prior specifications for each parameter
            Format: {'param_name': {'dist': 'uniform', 'args': [lower, upper]}}
        """
        logger.debug("Entering get_default_priors", model=model_name)
        try:
            model_name = normalize_model_name(model_name)
            model = self._registry.create_instance(model_name, plugin_type="model")

            priors = {}
            for param_name, param in model.parameters.items():
                lower, upper = param.bounds
                # Default to uniform priors over parameter bounds
                priors[param_name] = {
                    "distribution": "uniform",
                    "lower": float(lower),
                    "upper": float(upper),
                }

            logger.debug(
                "Exiting get_default_priors",
                model=model_name,
                num_priors=len(priors),
            )
            return priors

        except Exception as e:
            logger.error(
                f"Failed to get priors for {model_name}: {e}",
                exc_info=True,
            )
            return {}

    def run_mcmc(
        self,
        model_name: str,
        data: RheoData | DatasetState,
        num_warmup: int = 1000,
        num_samples: int = 2000,
        num_chains: int = 4,
        warm_start: dict[str, float] | None = None,
        test_mode: str | None = None,
        progress_callback: Callable[[str, int, int, int], None] | None = None,
        **kwargs: Any,
    ) -> BayesianResult:
        """Run NUTS sampling for Bayesian inference.

        Parameters
        ----------
        model_name : str
            Name of the model
        data : RheoData
            Rheological data
        num_warmup : int, default=1000
            Number of warmup/burn-in iterations
        num_samples : int, default=2000
            Number of posterior samples per chain
        num_chains : int, default=4
            Number of MCMC chains
        warm_start : dict, optional
            Initial parameter values (e.g., from NLSQ fit)
        test_mode : str, optional
            Test mode (relaxation, creep, oscillation)
        progress_callback : Callable[[str, int, int, int], None], optional
            Progress callback: callback(stage, chain, iteration, total_iterations)
        **kwargs
            Additional NumPyro MCMC options

        Returns
        -------
        BayesianResult
            Posterior samples and diagnostics
        """
        logger.debug(
            "Entering run_mcmc",
            model=model_name,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            warm_start_provided=warm_start is not None,
            test_mode=test_mode,
        )
        try:
            model_name = normalize_model_name(model_name)
            # F-GMM-001: Infer model kwargs (e.g., n_modes) from warm-start
            from rheojax.gui.services.model_service import (
                infer_model_kwargs,
            )

            model_kwargs = (
                infer_model_kwargs(model_name, list(warm_start.keys()))
                if warm_start
                else {}
            )
            # The caller's explicit model_config (e.g. Fit Step 1's
            # constructor-config UI: n_modes/variant/kinetics/...) takes
            # priority over the warm-start-name heuristic above, mirroring
            # ModelService.fit()'s model_config passthrough (model_service.py
            # around line 748) so NUTS sees the same model construction NLSQ
            # did instead of silently falling back to constructor defaults.
            model_config = kwargs.pop("model_config", None)
            # Fit-time snapshot from the NLSQ step (see _reference_from_payload).
            fit_reference = kwargs.pop("fit_reference", None)
            if model_config:
                model_kwargs = {**model_kwargs, **model_config}
            # Create model instance
            model = self._registry.create_instance(
                model_name, plugin_type="model", **model_kwargs
            )

            # Normalize DatasetState -> RheoData
            if isinstance(data, DatasetState):
                data = rheodata_from_dataset_state(data)
                metadata = dict(data.metadata or {})
                test_mode = (
                    test_mode if test_mode is not None else metadata.get("test_mode")
                )

            # User-edited NLSQ bounds (fixed params arrive as (v, v)) must reach
            # NUTS, and be applied BEFORE warm-start values so a value legal
            # under widened bounds is not rejected by the model defaults.
            param_bounds = kwargs.pop("param_bounds", None) or {}
            for name, bnds in param_bounds.items():
                if name in model.parameters:
                    model.parameters[name].bounds = (float(bnds[0]), float(bnds[1]))

            # Set initial values if provided
            if warm_start:
                for name, value in warm_start.items():
                    if name in model.parameters:
                        model.parameters[name].value = value
                # An NLSQ warm start covers every parameter; a partial set
                # leaves the rest cold, so fit_bayesian should still warn.
                model._warm_start_applied = set(model.parameters) <= set(warm_start)

            # GUI-004 fix: Apply custom priors to fresh model.
            # Core BayesianMixin._build_numpyro_model() reads param.prior
            # dicts at bayesian.py:1425-1433.
            custom_priors = kwargs.pop("custom_priors", None)
            if custom_priors and isinstance(custom_priors, dict):
                for name, prior_spec in custom_priors.items():
                    # A fixed parameter (equal bounds) is a constant; a prior
                    # would override the deterministic branch and sample it.
                    if (
                        name in param_bounds
                        and param_bounds[name][0] == (param_bounds[name][1])
                    ):
                        continue
                    if name in model.parameters:
                        model.parameters[name].prior = prior_spec
                logger.info(
                    "Applied custom priors to fresh model",
                    parameters=list(custom_priors.keys()),
                )

            # F-HL-005 fix: Transfer fitted state for stateful models (HL, DMT,
            # ITT-MCT, Fluidity-Saramito, VLB, STZ, HVM, HVNM, IKH, SGR,
            # SPP, GMM) that cache protocol kwargs and grid settings in
            # instance variables during _fit(). Without this, the fresh
            # model uses fallback defaults in model_function().
            # NOTE: JAX arrays in fitted_model_state are shared by reference
            # (no deep copy). The risk of mutation is mitigated by the UI
            # disabling re-fit while NUTS is running, so the main thread
            # will not modify the fitted model's state during NUTS.
            fitted_state = kwargs.pop("fitted_model_state", None)
            if fitted_state and isinstance(fitted_state, dict):
                for attr in (
                    "_last_fit_kwargs",
                    "_fit_data_metadata",
                    "_use_forward_mode_ad",
                    # HVNM/HVM/VLB/STZ protocol state for model_function
                    "_gamma_dot_applied",
                    "_sigma_applied",
                    "_sigma_0",
                    "_gamma_0",
                    "_omega_laos",
                    # SGR MC-LAOS solver settings: predict() must reuse the fit's trajectory
                    "_laos_mc_cfg",
                    # IKH/ML-IKH protocol state for model_function
                    "_fit_gamma_dot",
                    "_fit_sigma_applied",
                    "_fit_sigma_0",
                    # SGR startup protocol state for model_function
                    "_startup_gamma_dot",
                    # SPP protocol state for model_function
                    "_yield_type",
                    "_omega",
                    # GMM protocol state for startup/LAOS model_function
                    "_laos_omega",
                    "_laos_gamma_0",
                    "_n_modes",
                    # ITT-MCT Prony decomposition state
                    "_prony_amplitudes",
                    "_prony_times",
                    "_memory_form",
                    "_use_lorentzian",
                    "n_prony_modes",
                ):
                    if attr in fitted_state:
                        setattr(model, attr, fitted_state[attr])
            # Always set _test_mode on the fresh model so model_function()
            # and _predict() don't raise ValueError.
            if hasattr(model, "_test_mode"):
                model._test_mode = test_mode

            # Extract data
            x = np.asarray(data.x)
            y = np.asarray(data.y)

            # Determine test mode
            if test_mode is None:
                test_mode = (data.metadata or {}).get("test_mode", "oscillation")

            # F-GMM-003: Extract protocol kwargs from data metadata
            # (same shared list as ModelService.fit())
            if hasattr(data, "metadata") and data.metadata:
                for key in SAMPLING_PROTOCOL_KWARGS:
                    if key not in kwargs and key in data.metadata:
                        kwargs[key] = data.metadata[key]

            logger.info(
                "Starting Bayesian inference",
                model=model_name,
                num_warmup=num_warmup,
                num_samples=num_samples,
                num_chains=num_chains,
                test_mode=test_mode,
                data_points=len(x),
                warm_start_used=warm_start is not None,
            )

            # Run Bayesian inference
            # Wrap progress callback to NumPyro/worker signature (stage, chain, iteration, total)
            if progress_callback:
                total_iterations = max(num_chains * (num_warmup + num_samples), 1)

                def _wrapped_callback(
                    stage: str, chain: int, iteration: int, total: int
                ):
                    progress_callback(stage, chain, iteration, total)

                progress_callback("warmup", 1, 0, total_iterations)
                # NumPyro NUTS does not accept a progress_callback arg; keep it GUI-side only.

            # The app reports the fit check but never stops on it ("raise"
            # would discard the draws); a caller cannot opt out of it here.
            kwargs["fit_check"] = "warn"
            # Only start values the app wrote onto the model can be the
            # reference, and only with the snapshot of the fit that made them.
            if getattr(model, "_warm_start_applied", False):
                model._fit_reference = _reference_from_payload(
                    fit_reference, model.parameters
                )

            from rheojax.core.fit_check import FitCheckWarning

            try:
                result = model.fit_bayesian(
                    x,
                    y,
                    test_mode=test_mode,
                    num_warmup=num_warmup,
                    num_samples=num_samples,
                    num_chains=num_chains,
                    **kwargs,
                )
            except FitCheckWarning:
                # The caller's warning filters promoted the suspect verdict to
                # an exception. Core stores the finished result (with
                # ``fit_check`` set) before issuing it, so the job still
                # returns it; no warning state is touched here.
                result = getattr(model, "_bayesian_result", None)
                if result is None or getattr(result, "fit_check", None) is None:
                    raise

            if progress_callback:
                progress_callback(
                    "sampling",
                    num_chains,
                    num_samples,
                    max(num_chains * (num_warmup + num_samples), 1),
                )

            # Extract posterior samples
            posterior_samples = result.posterior_samples

            # Calculate diagnostics
            diagnostics = self.get_diagnostics(result)

            # Get full InferenceData with sample_stats for energy plots
            inference_data = None
            try:
                inference_data = result.to_inference_data()
            except Exception as e:
                logger.warning(f"Could not get InferenceData: {e}")

            # Extract summary diagnostics for logging
            max_r_hat = diagnostics.get("max_r_hat")
            min_ess = diagnostics.get("min_ess")
            divergences = diagnostics.get("divergences", 0)

            logger.info(
                "Bayesian inference complete",
                model=model_name,
                warm_start_used=warm_start is not None,
                r_hat=max_r_hat,
                ess=min_ess,
                divergences=divergences,
                num_parameters=len(posterior_samples),
            )

            logger.debug(
                "Exiting run_mcmc",
                model=model_name,
                success=True,
            )

            # dataset_id is intentionally empty here: BayesianService operates at
            # model scope and has no knowledge of which dataset is being analysed.
            # This BayesianResult is not the one that reaches callers -- BayesianWorker
            # .run() (jobs/bayesian_worker.py) constructs its own BayesianResult with
            # the real dataset_id=self._dataset_id directly, rather than mutating or
            # forwarding this one.
            return BayesianResult(
                model_name=model_name,
                dataset_id="",
                posterior_samples=posterior_samples,
                summary=result.summary,
                r_hat=diagnostics.get("r_hat", {}),
                ess=diagnostics.get("ess", {}),
                divergences=int(diagnostics.get("divergences", 0) or 0),
                credible_intervals={},  # Computed by worker
                mcmc_time=0.0,  # Measured by worker
                timestamp=datetime.now(),
                num_warmup=num_warmup,
                num_samples=num_samples,
                num_chains=num_chains,
                inference_data=inference_data,
                # R6-BSVC-001: Propagate diagnostics_valid from get_diagnostics()
                # so callers (e.g. step4_nuts.py's diagnostics display) can detect
                # NaN-fallback diagnostics instead of always defaulting to True.
                diagnostics_valid=bool(diagnostics.get("diagnostics_valid", True)),
                fit_check=_fit_check_dict(result),
            )

        except CancellationError:
            # Re-raise instead of wrapping into RuntimeError below: the
            # caller (run_bayesian_isolated/step4_nuts) needs to distinguish
            # "the user cancelled" from "sampling errored out".
            raise
        except Exception as e:
            logger.error(
                f"MCMC failed for {model_name}: {e}",
                exc_info=True,
            )
            raise RuntimeError(f"MCMC failed: {e}") from e

    def get_diagnostics(self, result: BayesianResult | Any) -> dict[str, Any]:
        """Calculate MCMC diagnostics using ArviZ.

        If the core BayesianResult already contains validated diagnostics
        (diagnostics_valid=True), those are reused to avoid redundant
        ArviZ computation.

        Parameters
        ----------
        result : BayesianResult or MCMC result
            Bayesian inference result

        Returns
        -------
        dict
            Diagnostics including R-hat, ESS, divergences
        """
        logger.debug("Entering get_diagnostics")

        # Reuse validated core diagnostics when available
        core_diag = getattr(result, "diagnostics", None)
        if isinstance(core_diag, dict) and core_diag.get("diagnostics_valid"):
            logger.debug("Reusing validated core diagnostics")
            r_hat = core_diag.get("r_hat", {})
            ess = core_diag.get("ess", {})
            divergences = int(core_diag.get("divergences", 0))
            return {
                "r_hat": r_hat,
                "ess": ess,
                "divergences": divergences,
                "max_r_hat": max(r_hat.values()) if r_hat else None,
                "min_ess": min(ess.values()) if ess else None,
                "warnings": [],
            }

        try:
            import arviz as az

            # Convert to ArviZ InferenceData if needed
            if isinstance(result, BayesianResult):
                posterior_samples = result.posterior_samples
            elif hasattr(result, "posterior_samples"):
                posterior_samples = result.posterior_samples
            else:
                logger.warning("Unable to extract posterior samples for diagnostics")
                return {}

            # BSVC-002: Guard against None/empty posterior_samples before
            # iterating — mirrors the guard added to get_credible_intervals().
            if not posterior_samples:
                logger.warning(
                    "get_diagnostics: posterior_samples is empty or None; "
                    "cannot compute ArviZ diagnostics"
                )
                return {"diagnostics_valid": False}

            # Convert to ArviZ format
            # Reshape samples: (n_chains, n_draws)
            idata_dict = {}
            # Try to infer chain count from result
            num_chains = None
            if hasattr(result, "metadata") and isinstance(result.metadata, dict):
                num_chains = result.metadata.get("num_chains")

            # Fall back to num_chains attribute (canonical BayesianResult or core)
            if num_chains is None and hasattr(result, "num_chains"):
                try:
                    num_chains = int(result.num_chains)
                except Exception:
                    num_chains = None

            for param_name, samples in posterior_samples.items():
                arr = np.asarray(samples)
                if arr.ndim == 1 and num_chains and arr.size % num_chains == 0:
                    idata_dict[param_name] = arr.reshape(num_chains, -1)
                elif arr.ndim == 1:
                    # Fallback: assume single chain
                    idata_dict[param_name] = arr.reshape(1, -1)
                else:
                    idata_dict[param_name] = arr

            idata = inference_data_from_dict({"posterior": idata_dict})

            # Calculate R-hat (Gelman-Rubin statistic)
            rhat = az.rhat(idata)
            rhat_dict = {k: float(v.values) for k, v in rhat.data_vars.items()}

            # Calculate ESS (Effective Sample Size)
            ess = az.ess(idata)
            ess_dict = {k: float(v.values) for k, v in ess.data_vars.items()}

            # Check for divergences (if available)
            divergences = 0
            if hasattr(result, "diagnostics") and "divergences" in result.diagnostics:
                divergences = int(result.diagnostics["divergences"])

            diagnostics = {
                "r_hat": rhat_dict,
                "ess": ess_dict,
                "divergences": divergences,
                "max_r_hat": max(rhat_dict.values()) if rhat_dict else None,
                "min_ess": min(ess_dict.values()) if ess_dict else None,
            }
            diagnostics["diagnostics_valid"] = (
                core_diag.get("diagnostics_valid", True)
                if isinstance(core_diag, dict)
                else True
            )

            # Add warnings
            warnings = []
            if diagnostics["max_r_hat"] and diagnostics["max_r_hat"] > 1.1:
                warnings.append(
                    f"High R-hat detected: {diagnostics['max_r_hat']:.3f} > 1.1"
                )
            if diagnostics["min_ess"] and diagnostics["min_ess"] < 400:
                warnings.append(f"Low ESS detected: {diagnostics['min_ess']:.0f} < 400")
            if divergences > 0:
                warnings.append(f"{divergences} divergent transitions detected")

            diagnostics["warnings"] = warnings

            logger.debug(
                "Exiting get_diagnostics",
                max_rhat=diagnostics["max_r_hat"],
                min_ess=diagnostics["min_ess"],
                divergences=divergences,
                num_warnings=len(warnings),
            )

            return diagnostics

        except ImportError:
            from rheojax.gui.utils._dependency_guard import require_dependency

            require_dependency("arviz", "Bayesian diagnostics", "pip install arviz")
            # G-010 fix: always return a valid dict so callers are never left
            # with an implicit None return when arviz is absent.
            return {"error": "arviz not installed", "diagnostics_valid": False}
        except Exception as e:
            logger.error(f"Diagnostic calculation failed: {e}", exc_info=True)
            return {"error": str(e), "diagnostics_valid": False}

    def get_credible_intervals(
        self,
        result: BayesianResult,
        prob: float = 0.95,
    ) -> dict[str, tuple[float, float, float]]:
        """Get credible intervals from posterior.

        Parameters
        ----------
        result : BayesianResult
            Bayesian inference result
        prob : float, default=0.95
            Credibility level (0-1)

        Returns
        -------
        dict
            Credible intervals for each parameter
            Format: {'param': (lower, median, upper)}
        """
        logger.debug(
            "Entering get_credible_intervals",
            model=result.model_name,
            prob=prob,
        )
        intervals = {}

        # BSVC-001: posterior_samples can be None when BayesianResult is
        # constructed without samples (e.g. partial failure path).  Guard
        # before iterating to avoid AttributeError on .items().
        posterior_samples = result.posterior_samples
        if not posterior_samples:
            logger.warning(
                "get_credible_intervals: posterior_samples is empty or None",
                model=result.model_name,
            )
            return intervals

        alpha = 1 - prob
        lower_percentile = 100 * alpha / 2
        upper_percentile = 100 * (1 - alpha / 2)

        for param_name, samples in posterior_samples.items():
            # Flatten samples across chains if needed
            samples_flat = samples.flatten() if samples.ndim > 1 else samples

            lower = float(np.percentile(samples_flat, lower_percentile))
            median = float(np.percentile(samples_flat, 50))
            upper = float(np.percentile(samples_flat, upper_percentile))

            intervals[param_name] = (lower, median, upper)

        logger.debug(
            "Exiting get_credible_intervals",
            num_parameters=len(intervals),
        )
        return intervals

    def get_posterior_means(self, result: BayesianResult) -> dict[str, float]:
        """Get posterior mean for each parameter.

        Parameters
        ----------
        result : BayesianResult
            Bayesian inference result

        Returns
        -------
        dict
            Posterior means
        """
        logger.debug("Entering get_posterior_means", model=result.model_name)
        means = {}

        # BSVC-001: posterior_samples can be None when BayesianResult is
        # constructed without samples (e.g. partial failure path).  Guard
        # before iterating to avoid AttributeError on .items().
        posterior_samples = result.posterior_samples
        if not posterior_samples:
            logger.warning(
                "get_posterior_means: posterior_samples is empty or None",
                model=result.model_name,
            )
            return means

        for param_name, samples in posterior_samples.items():
            means[param_name] = float(np.mean(samples))
        logger.debug("Exiting get_posterior_means", num_parameters=len(means))
        return means

    def compare_models(
        self,
        results: list[BayesianResult],
        criterion: str = "loo",
    ) -> dict[str, float]:
        """Compare models using information criteria.

        Parameters
        ----------
        results : list[BayesianResult]
            List of Bayesian results to compare
        criterion : str, default='loo'
            Information criterion. Only 'loo' is supported -- ArviZ 1.x has
            no WAIC implementation (upstream dropped it in favor of PSIS-LOO).

        Returns
        -------
        dict
            Model comparison scores

        Raises
        ------
        ValueError
            If criterion is 'waic' (removed in ArviZ 1.x; use 'loo').
        """
        if criterion.lower() == "waic":
            raise ValueError("WAIC removed in arviz>=1.0; use criterion='loo'")

        logger.debug(
            "Entering compare_models",
            num_models=len(results),
            criterion=criterion,
        )
        try:
            import arviz as az
        except ImportError:
            from rheojax.gui.utils._dependency_guard import require_dependency

            require_dependency(
                "arviz", "Bayesian model comparison", "pip install arviz"
            )
        try:
            comparison = {}

            for result in results:
                model_name = result.model_name

                # Use full InferenceData if available (includes log_likelihood)
                idata = getattr(result, "inference_data", None)
                if idata is None:
                    # Fallback: construct from posterior samples only
                    posterior_samples = result.posterior_samples
                    if not posterior_samples:
                        logger.warning(
                            "Skipping model comparison — no posterior_samples",
                            model=model_name,
                            criterion=criterion,
                        )
                        continue
                    idata_dict = {
                        k: v.reshape(1, -1) if v.ndim == 1 else v
                        for k, v in posterior_samples.items()
                    }
                    idata = inference_data_from_dict({"posterior": idata_dict})

                # LOO requires log_likelihood group
                if not hasattr(idata, "log_likelihood"):
                    logger.warning(
                        "Skipping model comparison — no log_likelihood",
                        model=model_name,
                        criterion=criterion,
                    )
                    continue

                # Calculate criterion
                if criterion.lower() == "loo":
                    score = az.loo(idata)
                    comparison[model_name] = float(score.elpd)
                else:
                    logger.warning(f"Unknown criterion: {criterion}")

            logger.debug(
                "Exiting compare_models",
                num_models=len(comparison),
                criterion=criterion,
            )
            return comparison

        except Exception as e:
            logger.error(f"Model comparison failed: {e}", exc_info=True)
            return {}

    def validate_priors(
        self,
        model_name: str,
        priors: dict[str, dict],
    ) -> list[str]:
        """Validate prior specifications.

        Parameters
        ----------
        model_name : str
            Name of the model
        priors : dict
            Prior specifications

        Returns
        -------
        list[str]
            Validation warnings
        """
        logger.debug(
            "Entering validate_priors",
            model=model_name,
            num_priors=len(priors),
        )
        warnings = []

        try:
            model_name = normalize_model_name(model_name)
            model = self._registry.create_instance(model_name, plugin_type="model")

            for param_name in model.parameters:
                if param_name not in priors:
                    warnings.append(f"No prior specified for {param_name}")
                    continue

                prior = priors[param_name]
                dist = prior.get("distribution", "").lower()

                if dist not in ["uniform", "normal", "lognormal", "gamma", "beta"]:
                    warnings.append(f"Unknown distribution for {param_name}: {dist}")

                # Check bounds
                if dist == "uniform":
                    lower = prior.get("lower")
                    upper = prior.get("upper")
                    if lower is None or upper is None:
                        warnings.append(
                            f"Uniform prior for {param_name} missing bounds"
                        )
                    elif lower >= upper:
                        warnings.append(
                            f"Invalid bounds for {param_name}: {lower} >= {upper}"
                        )

        except Exception as e:
            logger.error(f"Prior validation failed: {e}", exc_info=True)
            warnings.append(f"Prior validation failed: {e}")

        logger.debug(
            "Exiting validate_priors",
            num_warnings=len(warnings),
        )
        return warnings
