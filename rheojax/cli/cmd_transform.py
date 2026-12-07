"""CLI subcommand for applying rheological transforms.

Wraps TransformRegistry to apply any registered transform to data loaded from
a file or piped in as a JSON envelope from another command.

Usage:
    rheojax transform fft_analysis --input data.csv --param window=hamming
    rheojax load data.csv --json | rheojax transform mastercurve --json
    rheojax transform owchirp --input sweep.trios --output result.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from rheojax.logging import get_logger

if TYPE_CHECKING:
    pass

logger = get_logger(__name__)


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for transform subcommand."""
    from rheojax.cli._globals import create_global_parser

    parser = argparse.ArgumentParser(
        prog="rheojax transform",
        description="Apply a registered transform to rheological data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        parents=[create_global_parser()],
        epilog="""
Examples:
  # Apply FFT transform to a CSV file
  rheojax transform fft_analysis --input data.csv

  # Pipe data from load command
  rheojax load data.trios --json | rheojax transform mastercurve --json

  # Pass transform parameters
  rheojax transform owchirp --input sweep.csv --param frequency_range=0.1,10 --param n_frequencies=50

  # Write output to a file
  rheojax transform fft_analysis --input data.csv --output fft_result.csv

  # List available transforms
  rheojax inventory
        """,
    )

    parser.add_argument(
        "transform_name",
        type=str,
        help="Name of the registered transform (e.g., fft_analysis, mastercurve)",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        metavar="FILE|-",
        help="Input data file or '-' to read JSON envelope from stdin",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        metavar="FILE|-",
        help="Output file or '-' for stdout JSON envelope (default: stdout summary)",
    )
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Transform parameter as key=value pair (repeatable)",
    )
    parser.add_argument(
        "--x-col",
        type=str,
        default=None,
        help="X column name (when loading from file)",
    )
    parser.add_argument(
        "--y-col",
        type=str,
        default=None,
        help="Y column name (when loading from file, single-column data)",
    )
    parser.add_argument(
        "--y-cols",
        type=str,
        default=None,
        help="Comma-separated Y column names (when loading from file)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output result as JSON envelope to stdout",
    )

    return parser


def _parse_params(param_list: list[str]) -> dict:
    """Parse a list of 'key=value' strings into a dict with numeric conversion."""
    params: dict = {}
    for item in param_list:
        if "=" not in item:
            raise ValueError(f"Invalid parameter format '{item}': expected key=value")
        key, _, raw_val = item.partition("=")
        key = key.strip()
        raw_val = raw_val.strip()
        # Coercion: bool (true/false, case-insensitive) → int → float → str
        if raw_val.lower() in ("true", "false"):
            params[key] = raw_val.lower() == "true"
            continue
        try:
            params[key] = int(raw_val)
        except ValueError:
            try:
                params[key] = float(raw_val)
            except ValueError:
                params[key] = raw_val
    return params


def _parse_frequency_range(value: object) -> tuple[float, float]:
    """Parse OWChirp's 'MIN,MAX' frequency range (Hz)."""
    try:
        f_min, f_max = (float(v) for v in str(value).split(","))
    except ValueError:
        f_min = f_max = float("nan")
    if not 0 < f_min < f_max < float("inf"):
        raise ValueError(
            "frequency_range must be MIN,MAX in Hz with finite 0 < MIN < MAX, "
            f"got '{value}'"
        )
    return f_min, f_max


def _load_from_envelope(text: str):
    """Reconstruct a RheoData object from a JSON envelope."""
    from rheojax.cli._envelope import decode_rheodata

    try:
        envelope = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid envelope JSON: {exc}") from exc

    return decode_rheodata(envelope)


def main(args: list[str] | None = None) -> int:
    """Apply a transform to data and print results or a JSON envelope."""
    parser = create_parser()
    parsed = parser.parse_args(args)

    from rheojax.cli._globals import apply_globals

    apply_globals(parsed)

    logger.info("CLI transform command", transform=parsed.transform_name)

    # Parse transform parameters
    try:
        transform_params = _parse_params(parsed.param)
        # Only this parameter: generic comma splitting would break string values.
        if parsed.transform_name == "owchirp" and "frequency_range" in transform_params:
            transform_params["frequency_range"] = _parse_frequency_range(
                transform_params["frequency_range"]
            )
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    # Determine data source: stdin envelope vs. file
    reading_stdin = parsed.input == "-" or (
        parsed.input is None and not sys.stdin.isatty()
    )

    if reading_stdin:
        try:
            from rheojax.cli._envelope import MAX_STDIN_BYTES

            raw = sys.stdin.read(MAX_STDIN_BYTES)
            data = _load_from_envelope(raw)
            logger.debug("Loaded data from stdin envelope")
        except Exception as e:
            print(f"Error reading envelope from stdin: {e}", file=sys.stderr)
            return 1
    elif parsed.input is not None:
        try:
            from rheojax.cli._common import load_and_flatten

            data = load_and_flatten(
                parsed.input,
                x_col=parsed.x_col,
                y_col=parsed.y_col,
                y_cols=parsed.y_cols,
            )
            logger.debug("Loaded data from file", input=parsed.input)
        except Exception as e:
            print(f"Error loading data from '{parsed.input}': {e}", file=sys.stderr)
            return 1
    else:
        print(
            "Error: No input specified. Use --input FILE or pipe a JSON envelope via stdin.",
            file=sys.stderr,
        )
        return 1

    # Create and apply the transform
    try:
        import rheojax.transforms  # noqa: F401 — trigger registration
        from rheojax.core.registry import TransformRegistry

        transform = TransformRegistry.create(parsed.transform_name, **transform_params)
        logger.debug(
            "Transform created", name=parsed.transform_name, params=transform_params
        )
    except (KeyError, ValueError, TypeError) as e:
        print(
            f"Error: Could not create transform '{parsed.transform_name}': {e}",
            file=sys.stderr,
        )
        print("Use 'rheojax inventory' to see available transforms", file=sys.stderr)
        return 1

    in_shape = np.asarray(data.x).shape
    try:
        result = transform.transform(data)
        # Some transforms (prony_conversion, spectrum_inversion) return
        # (RheoData, extras_dict); take the RheoData for x/y/metadata output.
        if isinstance(result, tuple):
            result = result[0]
        logger.info("Transform applied", name=parsed.transform_name)
    except Exception as e:
        print(
            f"Error applying transform '{parsed.transform_name}': {e}", file=sys.stderr
        )
        if parsed.transform_name == "mastercurve" and "C1" in str(e):
            print(
                "Hint: WLF constants are material-specific and have no default. "
                "Pass --param C1=<value> --param C2=<value> (K), or use "
                "--param auto_shift=true.",
                file=sys.stderr,
            )
        logger.error("Transform failed", name=parsed.transform_name)
        logger.debug("Transform traceback", exc_info=True)
        return 1

    # Decide output mode
    writing_json = parsed.json_output or parsed.output == "-"

    if writing_json:
        from rheojax.cli._envelope import create_data_envelope

        result_x = np.asarray(result.x) if hasattr(result, "x") else np.array([])
        result_y = np.asarray(result.y) if hasattr(result, "y") else np.array([])
        metadata = dict(result.metadata) if hasattr(result, "metadata") else {}
        metadata["transform"] = parsed.transform_name
        metadata["source"] = parsed.input or "stdin"
        envelope = create_data_envelope(
            result_x,
            result_y,
            metadata=metadata,
            domain=getattr(result, "domain", None),
            x_units=getattr(result, "x_units", None),
            y_units=getattr(result, "y_units", None),
        )

        if parsed.output and parsed.output != "-":
            try:
                Path(parsed.output).write_text(envelope.to_json())
                print(f"JSON envelope written to: {parsed.output}")
            except OSError as e:
                print(f"Error writing output: {e}", file=sys.stderr)
                return 1
        else:
            envelope.write_stdout()
    else:
        # Human-readable summary
        out_shape = np.asarray(result.x).shape if hasattr(result, "x") else "(unknown)"
        lines = [
            f"Transform: {parsed.transform_name}",
            f"Input shape:  x{in_shape}",
            f"Output shape: x{out_shape}",
        ]
        if transform_params:
            lines.append(f"Parameters: {transform_params}")
        print("\n".join(lines))

        if parsed.output and parsed.output != "-":
            # Attempt to save via pandas if result has x/y
            try:
                import pandas as pd

                res_x = np.asarray(result.x)
                res_y = np.asarray(result.y)
                if np.iscomplexobj(res_y):
                    df = pd.DataFrame(
                        {"x": res_x, "y_real": res_y.real, "y_imag": res_y.imag}
                    )
                elif res_y.ndim == 2:
                    df = pd.DataFrame(np.column_stack([res_x, res_y]))
                else:
                    df = pd.DataFrame({"x": res_x, "y": res_y})
                df.to_csv(parsed.output, index=False)
                print(f"Results written to: {parsed.output}")
            except Exception as e:
                print(f"Error writing output: {e}", file=sys.stderr)
                return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
