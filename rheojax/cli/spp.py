"""SPP (Sequence of Physical Processes) CLI commands.

This module provides command-line tools for SPP analysis of LAOS data.

Example usage:
    rheojax spp analyze data.csv --omega 1.0 --gamma-0 0.5 --output results.csv
    rheojax spp batch data_dir/ --omega 1.0 --output-dir results/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from argparse import Namespace


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for SPP CLI commands."""
    from rheojax.cli._globals import create_global_parser

    parser = argparse.ArgumentParser(
        prog="rheojax spp",
        description="SPP (Sequence of Physical Processes) analysis for LAOS data",
        parents=[create_global_parser()],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze single file
  rheojax spp analyze data.csv --omega 1.0 --gamma-0 0.5

  # Analyze with Bayesian inference
  rheojax spp analyze data.csv --omega 1.0 --gamma-0 0.5 --bayesian

  # Batch processing
  rheojax spp batch data_dir/ --omega 1.0 --output-dir results/

  # Export MATLAB-compatible format
  rheojax spp analyze data.csv --omega 1.0 --gamma-0 0.5 --export-matlab
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="SPP commands")

    # Analyze command
    # Do not redeclare -v/--verbose on the subparsers: argparse's subparser
    # dispatch parses subcommand args in a fresh namespace and then copies
    # every key back into the parent namespace (Python 3.13+), so a
    # subparser-local verbose action would unconditionally clobber whatever
    # count the global -vv/-vvv (passed before the subcommand) produced.
    # Global flags must be passed before the subcommand name, e.g.
    # `rheojax spp -vv analyze ...`.
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Analyze single LAOS dataset with SPP",
    )
    _add_analyze_args(analyze_parser)

    # Batch command
    batch_parser = subparsers.add_parser(
        "batch",
        help="Batch process multiple LAOS datasets",
    )
    _add_batch_args(batch_parser)

    return parser


def _add_analyze_args(parser: argparse.ArgumentParser) -> None:
    """Add arguments for analyze command."""
    parser.add_argument(
        "input_file",
        type=Path,
        help="Input data file (CSV, Excel, or TRIOS format)",
    )
    parser.add_argument(
        "--omega",
        type=float,
        required=True,
        help="Angular frequency (rad/s)",
    )
    parser.add_argument(
        "--gamma-0",
        type=float,
        required=True,
        help="Strain amplitude (dimensionless)",
    )
    parser.add_argument(
        "--n-harmonics",
        type=int,
        default=39,
        help="Number of harmonics for analysis (default: 39)",
    )
    parser.add_argument(
        "--step-size",
        type=int,
        default=8,
        help="Differentiation step size (default: 8)",
    )
    parser.add_argument(
        "--numerical",
        action="store_true",
        help="Use numerical differentiation method",
    )
    parser.add_argument(
        "--bayesian",
        action="store_true",
        help="Run Bayesian inference on SPP parameters",
    )
    parser.add_argument(
        "--num-warmup",
        type=int,
        default=1000,
        help="NUTS warmup samples (default: 1000)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=2000,
        help="NUTS posterior samples (default: 2000)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help="Output file path (default: input_spp.csv)",
    )
    parser.add_argument(
        "--export-matlab",
        action="store_true",
        help="Export MATLAB-compatible spp_data_out format",
    )
    parser.add_argument(
        "--x-col",
        type=str,
        default=None,
        help="Column name for time/x data (auto-detected if not specified)",
    )
    parser.add_argument(
        "--y-col",
        type=str,
        default=None,
        help="Column name for stress/y data (auto-detected if not specified)",
    )
    parser.add_argument(
        "--strain-col",
        type=str,
        help="Column name for strain data (optional)",
    )


def _add_batch_args(parser: argparse.ArgumentParser) -> None:
    """Add arguments for batch command."""
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing input data files",
    )
    parser.add_argument(
        "--omega",
        type=float,
        required=True,
        help="Angular frequency (rad/s)",
    )
    parser.add_argument(
        "--gamma-0",
        type=float,
        default=None,
        help="Strain amplitude (dimensionless); overrides per-file metadata. "
        "Required unless every file carries gamma_0 metadata.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        help="Output directory (default: input_dir/spp_results)",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.csv",
        help="File pattern to match (default: *.csv)",
    )
    parser.add_argument(
        "--n-harmonics",
        type=int,
        default=39,
        help="Number of harmonics for analysis (default: 39)",
    )
    parser.add_argument(
        "--step-size",
        type=int,
        default=8,
        help="Differentiation step size (default: 8)",
    )


def _check_decomposer_args(args: Namespace) -> str | None:
    """Return an error message if SPPDecomposer sizing args are degenerate.

    SPPDecomposer accepts these unguarded, and zero/negative values produce
    silently meaningless moduli rather than an error.
    """
    if args.n_harmonics < 1:
        return f"Error: --n-harmonics must be >= 1, got {args.n_harmonics}"
    if args.step_size < 1:
        return f"Error: --step-size must be >= 1, got {args.step_size}"
    return None


def run_analyze(args: Namespace) -> int:
    """Run SPP analysis on a single file."""
    import numpy as np

    from rheojax.logging import get_logger
    from rheojax.transforms.spp_decomposer import SPPDecomposer

    logger = get_logger(__name__)

    if args.omega <= 0:
        print("Error: --omega must be positive", file=sys.stderr)
        return 1
    if args.gamma_0 <= 0:
        print("Error: --gamma-0 must be positive", file=sys.stderr)
        return 1
    if err := _check_decomposer_args(args):
        print(err, file=sys.stderr)
        return 1

    logger.info(
        "Running SPP analyze command",
        command="spp analyze",
        input_file=str(args.input_file),
    )
    logger.debug(
        "SPP analyze parameters",
        omega=args.omega,
        gamma_0=args.gamma_0,
        n_harmonics=args.n_harmonics,
        step_size=args.step_size,
        numerical=args.numerical,
        bayesian=args.bayesian,
        x_col=args.x_col,
        y_col=args.y_col,
    )

    if args.verbose:
        print(f"Loading data from {args.input_file}...")

    # Load data
    try:
        logger.debug("Loading data file", file=str(args.input_file))
        from rheojax.cli._common import load_and_flatten

        rheo_data = load_and_flatten(
            str(args.input_file),
            x_col=args.x_col,
            y_col=args.y_col,
            warn_on_multi_segment=False,
        )
        logger.debug("Data loaded successfully", data_points=len(rheo_data.x))

        if args.strain_col is not None:
            strain_data = load_and_flatten(
                str(args.input_file),
                x_col=args.x_col,
                y_col=args.strain_col,
                warn_on_multi_segment=False,
            )
            rheo_data.metadata["strain"] = np.asarray(strain_data.y)
    except Exception as e:
        logger.error("Failed to load data", file=str(args.input_file), exc_info=True)
        print(f"Error loading data: {e}", file=sys.stderr)
        return 1

    # Add metadata
    rheo_data.metadata["omega"] = args.omega
    rheo_data.metadata["gamma_0"] = args.gamma_0
    rheo_data.metadata["test_mode"] = "oscillation"

    if args.verbose:
        print(f"  Data points: {len(rheo_data.x)}")
        print(f"  Omega: {args.omega} rad/s")
        print(f"  Gamma_0: {args.gamma_0}")

    # Create SPP decomposer
    spp = SPPDecomposer(
        omega=args.omega,
        gamma_0=args.gamma_0,
        n_harmonics=args.n_harmonics,
        step_size=args.step_size,
        use_numerical_method=args.numerical,
    )

    # Run analysis
    if args.verbose:
        print("Running SPP analysis...")

    try:
        logger.debug("Starting SPP transform")
        spp.transform(rheo_data)
        results = spp.get_results()
        logger.debug(
            "SPP analysis completed",
            sigma_sy=results.get("sigma_sy"),
            sigma_dy=results.get("sigma_dy"),
            G_cage_mean=results.get("G_cage_mean"),
        )
    except Exception as e:
        logger.error("SPP analysis failed", exc_info=True)
        print(f"Error in SPP analysis: {e}", file=sys.stderr)
        return 1

    # Print summary
    print("\n=== SPP Analysis Results ===")
    sigma_sy = results.get("sigma_sy")
    sigma_dy = results.get("sigma_dy")
    G_cage = results.get("G_cage_mean")
    if sigma_sy is not None:
        print(f"Static yield stress (σ_sy):  {float(sigma_sy):.2f} Pa")
    if sigma_dy is not None:
        print(f"Dynamic yield stress (σ_dy): {float(sigma_dy):.2f} Pa")
    if G_cage is not None:
        print(f"Cage modulus (G_cage):       {float(G_cage):.2f} Pa")
    if "I3_I1_ratio" in results:
        print(f"I3/I1 ratio:                 {float(results['I3_I1_ratio']):.4f}")

    # Output file
    if args.output:
        output_path = args.output
    else:
        output_path = args.input_file.with_suffix("").with_name(
            f"{args.input_file.stem}_spp.csv"
        )

    # Save results
    if args.verbose:
        print(f"\nSaving results to {output_path}...")

    try:
        logger.debug(
            "Saving results",
            output_path=str(output_path),
            matlab_format=args.export_matlab,
        )
        _save_results(results, output_path, args.export_matlab, omega=args.omega)
        logger.info("Results saved successfully", output_path=str(output_path))
    except Exception as e:
        logger.error(
            "Failed to save results", output_path=str(output_path), exc_info=True
        )
        print(f"Error saving results: {e}", file=sys.stderr)
        return 1

    print(f"\nResults saved to: {output_path}")

    # Bayesian inference (optional)
    if args.bayesian:
        if args.verbose:
            print("\nRunning Bayesian inference...")

        logger.info(
            "Starting Bayesian inference",
            num_warmup=args.num_warmup,
            num_samples=args.num_samples,
        )

        try:
            from rheojax.models.spp.spp_yield_stress import SPPYieldStress

            # CLI-SPP-001: Guard sigma_sy before Bayesian — results["sigma_sy"]
            # may be absent (KeyError) or None (no yield stress detected).
            # Using a hard key access would crash with a confusing error;
            # instead, skip Bayesian inference and inform the user.
            _sigma_sy = results.get("sigma_sy")
            if _sigma_sy is None:
                print(
                    "Warning: sigma_sy not detected in SPP results; "
                    "skipping Bayesian inference.",
                    file=sys.stderr,
                )
                logger.warning(
                    "sigma_sy not available from SPP analysis; Bayesian step skipped"
                )
                return 0

            model = SPPYieldStress()
            gamma_0_array = np.array([args.gamma_0])
            sigma_sy_array = np.array([float(_sigma_sy)])

            model.fit(gamma_0_array, sigma_sy_array, test_mode="oscillation")
            bayes_result = model.fit_bayesian(
                gamma_0_array,
                sigma_sy_array,
                test_mode="oscillation",
                num_warmup=args.num_warmup,
                num_samples=args.num_samples,
            )

            logger.debug("Bayesian inference completed successfully")

            print("\n=== Bayesian Inference Results ===")
            print(f"Posterior samples: {args.num_samples}")
            if hasattr(bayes_result, "summary"):
                print(bayes_result.summary)

        except Exception as e:
            logger.error("Bayesian inference failed", exc_info=True)
            print(f"Bayesian inference failed: {e}", file=sys.stderr)
            return 1

    return 0


def run_batch(args: Namespace) -> int:
    """Run SPP analysis on multiple files."""
    from rheojax.io import auto_load as load_data
    from rheojax.logging import get_logger
    from rheojax.transforms.spp_decomposer import SPPDecomposer

    logger = get_logger(__name__)

    if args.omega <= 0:
        print("Error: --omega must be positive", file=sys.stderr)
        return 1
    if err := _check_decomposer_args(args):
        print(err, file=sys.stderr)
        return 1
    if args.gamma_0 is not None and args.gamma_0 <= 0:
        print("Error: --gamma-0 must be positive", file=sys.stderr)
        return 1

    input_dir = args.input_dir
    if not input_dir.is_dir():
        print(f"Error: {input_dir} is not a directory", file=sys.stderr)
        return 1

    # Find files
    files = list(input_dir.glob(args.pattern))
    if not files:
        print(f"No files matching {args.pattern} in {input_dir}", file=sys.stderr)
        return 1

    print(f"Found {len(files)} files to process")

    # Output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = input_dir / "spp_results"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Process each file
    success_count = 0
    for i, file_path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] Processing {file_path.name}...", end=" ")

        try:
            loaded = load_data(str(file_path))
            # Handle potential list return (take first dataset if list)
            if isinstance(loaded, list):
                if not loaded:
                    raise ValueError("File was parsed but returned no datasets")
                rheo_data = loaded[0]
            else:
                rheo_data = loaded
            rheo_data.metadata["omega"] = args.omega
            rheo_data.metadata["test_mode"] = "oscillation"

            # --gamma-0 wins; else per-file metadata. A guessed amplitude would
            # silently mis-scale every modulus, so fail the file instead.
            gamma_0 = (
                args.gamma_0
                if args.gamma_0 is not None
                else rheo_data.metadata.get("gamma_0")
            )
            if gamma_0 is None:
                raise ValueError(
                    "strain amplitude unknown: pass --gamma-0 (no gamma_0 in file metadata)"
                )

            spp = SPPDecomposer(
                omega=args.omega,
                gamma_0=gamma_0,
                n_harmonics=args.n_harmonics,
                step_size=args.step_size,
            )
            spp.transform(rheo_data)
            results = spp.get_results()

            output_path = output_dir / f"{file_path.stem}_spp.csv"
            _save_results(results, output_path, matlab_format=False, omega=args.omega)

            sigma_sy = results.get("sigma_sy")
            print(f"σ_sy={float(sigma_sy):.1f} Pa" if sigma_sy is not None else "Done")
            success_count += 1

        except Exception as e:
            logger.error(
                "Batch file processing failed", file=str(file_path), exc_info=True
            )
            print(f"FAILED: {e}")

    print(f"\nCompleted: {success_count}/{len(files)} files processed successfully")
    print(f"Results saved to: {output_dir}")

    return 0 if success_count == len(files) else 1


def _save_results(
    results: dict,
    output_path: Path,
    matlab_format: bool = False,
    omega: float = 1.0,
) -> None:
    """Save SPP results to file."""
    import numpy as np
    import pandas as pd

    if matlab_format:
        # MATLAB-compatible spp_data_out format
        from rheojax.io.spp_export import export_spp_txt

        export_spp_txt(str(output_path), results, omega)
    else:
        # Standard CSV format
        # Extract scalar metrics (convert JAX arrays to Python floats)
        def _to_float(v):
            if v is None:
                return np.nan
            return float(np.asarray(v))

        metrics = {
            "sigma_sy": _to_float(results.get("sigma_sy")),
            "sigma_dy": _to_float(results.get("sigma_dy")),
            "G_cage_mean": _to_float(results.get("G_cage_mean")),
            "Gp_t_mean": _to_float(results.get("Gp_t_mean")),
            "Gpp_t_mean": _to_float(results.get("Gpp_t_mean")),
            "I3_I1_ratio": _to_float(results.get("I3_I1_ratio")),
            "S_factor": _to_float(results.get("S_factor")),
            "T_factor": _to_float(results.get("T_factor")),
        }

        df = pd.DataFrame([metrics])
        df.to_csv(output_path, index=False)


def main(args: list[str] | None = None) -> int:
    """Main entry point for SPP CLI."""
    parser = create_parser()
    parsed_args = parser.parse_args(args)

    from rheojax.cli._globals import apply_globals

    apply_globals(parsed_args)

    if parsed_args.command is None:
        parser.print_help()
        return 0

    if parsed_args.command == "analyze":
        return run_analyze(parsed_args)
    elif parsed_args.command == "batch":
        return run_batch(parsed_args)
    else:
        print(f"Unknown command: {parsed_args.command}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
