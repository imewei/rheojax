"""Shared helpers for CLI subcommands.

load_and_flatten() was independently reimplemented (with small wording and
behavior drift) in fit.py, bayesian.py, cmd_load.py, cmd_transform.py,
spp.py, and cmd_batch.py. This module is the single copy the single-file
subcommands (including spp.py's two auto_load call sites) route through;
cmd_batch.py keeps its own variant since batch processing needs per-file
logging rather than a printed stderr note.
"""

from __future__ import annotations

import sys

import numpy as np

from rheojax.core.data import RheoData
from rheojax.logging import get_logger

logger = get_logger(__name__)


def load_and_flatten(
    input_path: str,
    x_col: str | None = None,
    y_col: str | None = None,
    y_cols: str | None = None,
    file_format: str | None = None,
    warn_on_multi_segment: bool = True,
) -> RheoData:
    """Load a file via auto_load() and flatten multi-segment results.

    Args:
        input_path: Path to the data file.
        x_col: X column name (for CSV/Excel).
        y_col: Y column name (for CSV/Excel, single-column data).
        y_cols: Comma-separated Y column names (for oscillation data).
        file_format: Explicit format override for auto_load (e.g. "csv",
            "trios"). None lets auto_load detect it.
        warn_on_multi_segment: Print a stderr note when a multi-segment file
            is flattened to its first segment.

    Returns:
        The loaded RheoData (first segment, if the file contained several).

    Raises:
        ValueError: If the file contains zero data segments.
    """
    from rheojax.io import auto_load

    load_kwargs: dict = {}
    if x_col is not None:
        load_kwargs["x_col"] = x_col
    if y_col is not None:
        load_kwargs["y_col"] = y_col
    if y_cols is not None:
        load_kwargs["y_cols"] = [c.strip() for c in y_cols.split(",")]
    if file_format is not None:
        load_kwargs["format"] = file_format

    data = auto_load(input_path, **load_kwargs)

    if isinstance(data, list):
        if not data:
            raise ValueError("File contained no data segments")
        if len(data) > 1:
            if warn_on_multi_segment:
                print(
                    f"Note: File contains {len(data)} segments, using first segment",
                    file=sys.stderr,
                )
            logger.warning(
                "Multi-segment file: using first segment",
                input_file=input_path,
                n_segments=len(data),
            )
        data = data[0]

    return data


NO_TEST_MODE_MSG = (
    "Could not auto-detect test mode. Use --test-mode to specify "
    "(oscillation, relaxation, creep, flow_curve, startup, laos)."
)

OSCILLATION_SHAPE_MSG = (
    "Oscillation test mode requires complex y data (G' + iG'') or two-column "
    "real data [G', G'']. Use --y-cols to specify storage and loss modulus "
    "columns; a single real column is ambiguous (|G*| vs G') and is rejected unless "
    "--magnitude (YAML: 'magnitude: true') declares it to be |G*|."
)


def resolve_test_mode(explicit: str | None, data) -> tuple[str | None, bool]:
    """Resolve the test mode for fit/batch/bayesian.

    Returns ``(mode, inferred)``. ``mode`` is None when no mode was given and
    none could be detected: ``RheoData.test_mode`` reports undetectable data as
    ``"unknown"`` rather than None, so both count as undetected.
    """
    if explicit is not None:
        return str(explicit), False
    mode = getattr(data, "test_mode", None)
    if mode is None and hasattr(data, "metadata"):
        mode = data.metadata.get("test_mode")
    if mode is None or str(mode).lower() == "unknown":
        return None, True
    return str(mode), True


def add_magnitude_arg(parser) -> None:
    """Add the shared ``--magnitude`` opt-in (fit, batch, bayesian)."""
    parser.add_argument(
        "--magnitude",
        action="store_true",
        help="Oscillation only: treat the single real y column (--y-col) as the "
        "modulus magnitude |G*| instead of rejecting it as ambiguous",
    )


# Models that read a real 1-D oscillation y as stacked [G'; G''] and therefore
# cannot take a single |G*| column.
_NO_MAGNITUDE_MODELS = frozenset({"generalized_maxwell", "generalizedmaxwell"})


def oscillation_shape_error(
    y,
    test_mode: str | None,
    magnitude: bool = False,
    x=None,
    model=None,
) -> str | None:
    """Return an error message when ``y`` is not a valid oscillation observable.

    Accepted: complex G*, real (N, 2) [G', G''], or (with ``x`` given) the
    stacked real 1-D [G'; G''] of length 2N. A real (N,) column is rejected by
    default because it cannot be told apart from G' alone, and fitting G' as
    |G*| gives a silently wrong result. With ``magnitude=True`` the caller
    declares the column to be |G*| and only a real (N,) column is accepted;
    models that cannot take a magnitude column (``model``) are rejected.
    """
    if test_mode is None or str(test_mode).lower() != "oscillation":
        return None
    y_arr = np.asarray(y)
    if magnitude:
        name = model if isinstance(model, str) else type(model).__name__
        if model is not None and name.lower() in _NO_MAGNITUDE_MODELS:
            return (
                f"model '{name}' cannot fit a single |G*| column; provide "
                "complex G* or two columns [G', G''] instead."
            )
        if y_arr.ndim == 1 and not np.iscomplexobj(y_arr):
            return None
        return (
            "--magnitude (YAML: 'magnitude: true') expects a single real "
            "column holding |G*|; got complex or multi-column data."
        )
    if np.iscomplexobj(y_arr) or (y_arr.ndim == 2 and y_arr.shape[1] == 2):
        return None
    if x is not None and y_arr.ndim == 1 and len(y_arr) == 2 * len(np.asarray(x)):
        return None
    return OSCILLATION_SHAPE_MSG
