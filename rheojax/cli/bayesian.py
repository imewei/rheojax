"""CLI subcommand for Bayesian inference with NUTS sampling.

Usage:
    rheojax bayesian data.csv --model maxwell --x-col time --y-col modulus
    rheojax bayesian data.csv --model maxwell --warmup 1000 --samples 2000 --chains 4
    rheojax bayesian data.trios --model springpot --warm-start
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for bayesian subcommand."""
    from rheojax.cli._globals import create_global_parser
    from rheojax.cli._test_mode import parse_test_mode

    parser = argparse.ArgumentParser(
        prog="rheojax bayesian",
        description="Bayesian inference (NUTS) for rheological models",
        parents=[create_global_parser()],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Bayesian inference (NLSQ warm-start is on by default)
  rheojax bayesian data.csv --model maxwell --x-col time --y-col G_t

  # Cold start from prior-derived initial values
  rheojax bayesian data.csv --model maxwell --x-col time --y-col G_t --no-warm-start

  # Quick demo (1 chain, fewer samples)
  rheojax bayesian data.csv --model maxwell --x-col time --y-col G_t --chains 1 --samples 500

  # Full production run
  rheojax bayesian data.csv --model springpot --x-col freq --y-cols "G_prime,G_double_prime" \\
      --test-mode oscillation --warmup 1000 --samples 2000 --chains 4

  # Output as JSON
  rheojax bayesian data.csv --model maxwell --x-col time --y-col G_t --json

        """,
    )

    parser.add_argument(
        "input_file",
        type=Path,
        help="Input data file (CSV, Excel, or TRIOS format)",
    )
    parser.add_argument(
        "--model",
        "-m",
        required=True,
        help="Model name (e.g., maxwell, springpot, fractional_zener_solid_solid)",
    )
    parser.add_argument(
        "--test-mode",
        "-t",
        type=parse_test_mode,
        default=None,
        help="Test mode (oscillation, relaxation, creep, flow_curve, startup, laos)",
    )
    parser.add_argument(
        "--x-col",
        type=str,
        default=None,
        help="X column name or index (for CSV/Excel)",
    )
    parser.add_argument(
        "--y-col",
        type=str,
        default=None,
        help="Y column name or index (for CSV/Excel, single-column data)",
    )
    parser.add_argument(
        "--y-cols",
        type=str,
        default=None,
        help="Comma-separated Y column names (for complex data like G',G'')",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1000,
        help="Number of warmup iterations per chain (default: 1000)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=2000,
        help="Number of posterior samples per chain (default: 2000)",
    )
    parser.add_argument(
        "--chains",
        type=int,
        default=4,
        help="Number of MCMC chains (default: 4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility (default: 0)",
    )
    parser.add_argument(
        "--warm-start",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run NLSQ first and use results to warm-start NUTS (default: on; "
        "use --no-warm-start for a cold start)",
    )
    parser.add_argument(
        "--fit-check",
        choices=("warn", "raise", "off"),
        # None: not given, so fit_bayesian is called without it (models with
        # the previous keyword set keep working); reported as off.
        default=None,
        help="Check the posterior curves against the data: 'warn' reports a "
        "suspect fit, 'raise' also exits 1 after writing the output "
        "(default: off). The raw draws are not part of that output; "
        "use a YAML directory export to keep them",
    )
    from rheojax.cli._common import add_magnitude_arg

    add_magnitude_arg(parser)
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output results as JSON",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output file for results (default: stdout)",
    )

    return parser


def _fit_check_lines(check: dict) -> list[str]:
    """Text rendering of the verdict dict: every populated field."""
    lines = [f"Fit check: {check['status']}"]
    if check["status"] == "off":
        return lines
    if check.get("reason"):
        lines.append(f"  Reason: {check['reason']}")
    if check.get("error"):
        lines.append(
            "  Error: the check itself failed; this is not a verdict on the fit"
        )
    if check.get("bad_fraction") is not None:
        lines.append(
            f"  Bad draw fraction: {check['bad_fraction']:.4g} "
            f"({check['draws_scored']} draws scored)"
        )
    for label, key in (
        ("Sample error (median RMS)", "sample_error"),
        ("Reference error (RMS)", "reference_error"),
    ):
        if check.get(key):
            parts = ", ".join(f"{k}={v:.4g}" for k, v in check[key].items())
            lines.append(f"  {label}: {parts}")
    if check.get("reference_source"):
        lines.append(f"  Reference source: {check['reference_source']}")
    init = check.get("init") or {}
    lines.append(
        "  Warm start: "
        + ", ".join(f"{k}={init[k]}" for k in ("requested", "attempted", "applied"))
    )
    if init.get("note"):
        lines.append(f"  Warm start note: {init['note']}")
    return lines


def main(args: list[str] | None = None) -> int:
    """Run Bayesian inference from CLI."""
    parser = create_parser()
    parsed = parser.parse_args(args)

    import numpy as np

    from rheojax.cli._globals import apply_globals
    from rheojax.core.jax_config import safe_import_jax
    from rheojax.logging import get_logger

    apply_globals(parsed)
    jax, jnp = safe_import_jax()
    logger = get_logger(__name__)

    logger.info(
        "CLI bayesian command",
        model=parsed.model,
        input_file=str(parsed.input_file),
    )

    # Validate input file
    if not parsed.input_file.exists():
        print(f"Error: File not found: {parsed.input_file}", file=sys.stderr)
        return 1

    # Validate sampling parameters
    if parsed.warmup < 1:
        print(f"Error: --warmup must be >= 1, got {parsed.warmup}", file=sys.stderr)
        return 1
    if parsed.samples < 1:
        print(f"Error: --samples must be >= 1, got {parsed.samples}", file=sys.stderr)
        return 1
    if parsed.chains < 1:
        print(f"Error: --chains must be >= 1, got {parsed.chains}", file=sys.stderr)
        return 1

    # Load data
    try:
        # CLI-BAY-NOTE-001: load_and_flatten() prints its multi-segment note
        # to stderr so that stdout contains only the result output (JSON or
        # table). Printing to stdout would corrupt JSON output when parsed
        # programmatically.
        from rheojax.cli._common import load_and_flatten, model_flow_quantity

        data = load_and_flatten(
            str(parsed.input_file),
            x_col=parsed.x_col,
            y_col=parsed.y_col,
            y_cols=parsed.y_cols,
            quantity=model_flow_quantity(parsed.model),
        )

        logger.debug("Data loaded", shape=str(data.x.shape))

    except Exception as e:
        print(f"Error loading data: {e}", file=sys.stderr)
        return 1

    # Validate loaded data
    x_arr = np.asarray(data.x)
    y_arr = np.asarray(data.y)
    if np.any(~np.isfinite(x_arr)):
        print("Error: Data contains NaN/Inf values in x column", file=sys.stderr)
        return 1
    # CLI-BAY-001: also guard complex y arrays — check magnitude for NaN/Inf
    if np.iscomplexobj(y_arr):
        if np.any(~np.isfinite(np.abs(y_arr))):
            print(
                "Error: Data contains NaN/Inf values in complex y column",
                file=sys.stderr,
            )
            return 1
    elif np.any(~np.isfinite(y_arr)):
        print("Error: Data contains NaN/Inf values in y column", file=sys.stderr)
        return 1

    # Create model
    try:
        import rheojax.models  # noqa: F401 — trigger registration
        from rheojax.core.registry import ModelRegistry

        model = ModelRegistry.create(parsed.model)
        logger.debug("Model created", model=parsed.model)

    except (KeyError, ValueError, TypeError, RuntimeError) as e:
        print(f"Error: Could not create model '{parsed.model}': {e}", file=sys.stderr)
        print("Use 'rheojax inventory' to see available models", file=sys.stderr)
        return 1

    # Determine test mode
    from rheojax.cli._common import (
        NO_TEST_MODE_MSG,
        oscillation_shape_error,
        resolve_test_mode,
    )

    test_mode, inferred = resolve_test_mode(parsed.test_mode, data)
    if test_mode is None:
        print(f"Error: {NO_TEST_MODE_MSG}", file=sys.stderr)
        return 1
    if inferred:
        print(f"Note: test mode inferred as '{test_mode}'", file=sys.stderr)

    shape_error = oscillation_shape_error(
        y_arr, test_mode, parsed.magnitude, x_arr, parsed.model
    )
    if shape_error:
        print(f"Error: {shape_error}", file=sys.stderr)
        return 1

    from rheojax.cli._common import flow_quantity_error

    quantity_error = flow_quantity_error(model, data, test_mode)
    if quantity_error:
        print(f"Error: {quantity_error}", file=sys.stderr)
        return 1

    # Optional NLSQ warm-start
    if parsed.warm_start:
        print("Running NLSQ warm-start...", file=sys.stderr)
        try:
            model.fit(data.x, data.y, test_mode=test_mode)
            print("  NLSQ warm-start complete", file=sys.stderr)
            logger.info("NLSQ warm-start complete", model=parsed.model)
        except Exception as e:
            # Reset partially-mutated state from failed fit to avoid
            # leaking stale kwargs/test_mode into subsequent Bayesian inference
            model._last_fit_kwargs = {}
            model._test_mode = None
            model.fitted_ = False
            print(
                f"  Warning: NLSQ warm-start failed ({e}), continuing with defaults",
                file=sys.stderr,
            )
            logger.warning("NLSQ warm-start failed", error=str(e))

    # Run Bayesian inference
    from rheojax.core.fit_check import FitCheckError, FitCheckWarning

    check_error: Exception | None = None
    try:
        start_time = time.perf_counter()

        print(
            f"Running NUTS ({parsed.warmup} warmup, "
            f"{parsed.samples} samples, {parsed.chains} chains)...",
            file=sys.stderr,
        )

        check_kwargs = (
            {} if parsed.fit_check is None else {"fit_check": parsed.fit_check}
        )
        result = model.fit_bayesian(
            data.x,
            data.y,
            test_mode=test_mode,
            num_warmup=parsed.warmup,
            num_samples=parsed.samples,
            num_chains=parsed.chains,
            seed=parsed.seed,
            **check_kwargs,
        )

        sampling_time = time.perf_counter() - start_time

        logger.info(
            "Bayesian inference complete",
            model=parsed.model,
            time=f"{sampling_time:.2f}s",
        )

    except FitCheckError as e:
        # The draws are still worth writing; the exit code carries the verdict.
        sampling_time = time.perf_counter() - start_time
        result = e.result
        check_error = e
        print(f"Error: {e}", file=sys.stderr)
        logger.error("Fit check failed", model=parsed.model, error=str(e))

    except FitCheckWarning as w:
        # Warnings were promoted to errors (-W error, simplefilter("error")).
        # Core stored the finished result before warning; keep it and write it.
        # A suspect verdict still fails the command (as under "raise"); an
        # internal failure of the check does not, as when it is not promoted.
        sampling_time = time.perf_counter() - start_time
        result = getattr(model, "_bayesian_result", None)
        if result is None or getattr(result, "fit_check", None) is None:
            print(f"Error during Bayesian inference: {w}", file=sys.stderr)
            logger.error("Bayesian inference failed", model=parsed.model, error=str(w))
            return 1
        print(f"Warning: {w}", file=sys.stderr)
        if result.fit_check.status == "suspect":
            check_error = w
        logger.warning("Fit check warning promoted", model=parsed.model, error=str(w))

    except Exception as e:
        print(f"Error during Bayesian inference: {e}", file=sys.stderr)
        logger.error("Bayesian inference failed", model=parsed.model, error=str(e))
        logger.debug("Bayesian inference traceback", exc_info=True)
        return 1

    # Extract diagnostics
    diagnostics = result.diagnostics

    # Build output dict
    output = {
        "model": parsed.model,
        "test_mode": test_mode,
        "num_warmup": parsed.warmup,
        "num_samples": parsed.samples,
        "num_chains": parsed.chains,
        "seed": parsed.seed,
        "sampling_time_seconds": round(sampling_time, 3),
        "diagnostics": {
            "divergences": diagnostics.get("divergences", 0),
            "r_hat": {},
            "ess": {},
        },
        "summary": {},
    }

    rhat_dict = diagnostics.get("r_hat")
    if rhat_dict is None:
        rhat_dict = diagnostics.get("rhat")
    if rhat_dict is None:
        rhat_dict = {}
    ess_dict = diagnostics.get("ess", {})

    for param_name in result.posterior_samples:
        samples = result.posterior_samples[param_name]
        output["summary"][param_name] = {
            "mean": float(jnp.mean(samples)),
            "std": float(jnp.std(samples)),
            "q2.5": float(jnp.percentile(samples, 2.5)),
            "q50": float(jnp.percentile(samples, 50.0)),
            "q97.5": float(jnp.percentile(samples, 97.5)),
        }
        if param_name in rhat_dict:
            output["diagnostics"]["r_hat"][param_name] = float(rhat_dict[param_name])
        if param_name in ess_dict:
            output["diagnostics"]["ess"][param_name] = float(ess_dict[param_name])

    # Convergence verdict with the same thresholds as the core warning, so a
    # JSON consumer sees what the stderr RuntimeWarning reports.
    from rheojax.core.bayesian import ESS_THRESHOLD, R_HAT_THRESHOLD

    r_hats = [v for v in output["diagnostics"]["r_hat"].values() if np.isfinite(v)]
    ess_vals = [v for v in output["diagnostics"]["ess"].values() if np.isfinite(v)]
    max_r_hat = max(r_hats) if r_hats else None
    min_ess = min(ess_vals) if ess_vals else None
    output["diagnostics"]["max_r_hat"] = max_r_hat
    output["diagnostics"]["min_ess"] = min_ess
    output["diagnostics"]["converged"] = bool(
        diagnostics.get("diagnostics_valid", True)
        and diagnostics.get("divergences", 0) == 0
        and (max_r_hat is None or max_r_hat <= R_HAT_THRESHOLD)
        and (min_ess is None or min_ess >= ESS_THRESHOLD)
    )
    output["diagnostics"]["warm_start"] = bool(parsed.warm_start)
    # Results of models outside the core may not carry the field.
    check = getattr(result, "fit_check", None)
    output["fit_check"] = (
        {"status": "off"} if check is None else dataclasses.asdict(check)
    )
    if not output["diagnostics"]["converged"]:
        print(
            "Warning: convergence diagnostics are questionable "
            f"(max R-hat={max_r_hat}, min ESS={min_ess}, "
            f"divergences={diagnostics.get('divergences', 0)}); "
            "inspect before trusting the posterior.",
            file=sys.stderr,
        )

    # Format output
    if parsed.json_output:
        output_text = json.dumps(output, indent=2)
    else:
        lines = [
            f"Model: {parsed.model}",
            f"Test mode: {test_mode}",
            f"Sampling: {parsed.warmup} warmup, {parsed.samples} samples, "
            f"{parsed.chains} chains",
            f"Time: {sampling_time:.3f}s",
            f"Divergences: {diagnostics.get('divergences', 0)}",
            f"Converged: {output['diagnostics']['converged']}",
            *_fit_check_lines(output["fit_check"]),
            "",
            "Posterior Summary:",
            f"{'Parameter':20s} {'Mean':>12s} {'Std':>12s} "
            f"{'2.5%':>12s} {'97.5%':>12s} {'R-hat':>8s} {'ESS':>8s}",
            "-" * 88,
        ]

        for param_name, stats in output["summary"].items():
            r_hat = output["diagnostics"]["r_hat"].get(param_name, float("nan"))
            ess = output["diagnostics"]["ess"].get(param_name, float("nan"))
            lines.append(
                f"  {param_name:18s} {stats['mean']:12.6g} {stats['std']:12.6g} "
                f"{stats['q2.5']:12.6g} {stats['q97.5']:12.6g} "
                f"{r_hat:8.4f} {ess:8.0f}"
            )

        lines.append("-" * 88)
        output_text = "\n".join(lines)

    # Write output
    if parsed.output:
        try:
            parsed.output.write_text(output_text)
        except OSError as e:
            print(f"Error writing to {parsed.output}: {e}", file=sys.stderr)
            return 1
        print(f"Results written to {parsed.output}", file=sys.stderr)
    else:
        print(output_text)
        sys.stdout.flush()

    return 1 if check_error is not None else 0
