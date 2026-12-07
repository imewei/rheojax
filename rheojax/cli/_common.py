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
    quantity: str | None = None,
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
        quantity: ``"stress"`` or ``"viscosity"``, the flow-curve quantity the
            model fits. When the file loads as the other quantity and no
            explicit column is given, a reader that offers both (TRIOS)
            is asked for this one; otherwise the data is returned unchanged.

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

    data = first_segment(
        auto_load(input_path, **load_kwargs), input_path, warn_on_multi_segment
    )
    data = reload_for_quantity(
        data, input_path, load_kwargs, wanted_quantity(quantity, y_col, y_cols)
    )
    return data


def first_segment(loaded, input_path: str, warn: bool = True) -> RheoData:
    """First RheoData of an ``auto_load`` result, noting a multi-segment file."""
    if not isinstance(loaded, list):
        return loaded
    if not loaded:
        raise ValueError("File contained no data segments")
    if len(loaded) > 1:
        if warn:
            print(
                f"Note: File contains {len(loaded)} segments, using first segment",
                file=sys.stderr,
            )
        logger.warning(
            "Multi-segment file: using first segment",
            input_file=input_path,
            n_segments=len(loaded),
        )
    return loaded[0]


def wanted_quantity(
    model_quantity: str | None, y_col: str | None, y_cols: object = None
) -> str | None:
    """Flow quantity to load: the named ``y_col``'s, else the model's.

    ``auto_load`` does not forward a generic ``y_col`` to the TRIOS readers, so
    a column named "Shear Stress" is honoured by asking for its quantity.
    """
    if y_cols:
        return None
    if y_col:
        from rheojax.io.readers.trios.common import flow_quantity_from_column

        return flow_quantity_from_column(y_col)
    return model_quantity


def reload_for_quantity(
    data: RheoData, input_path: str, load_kwargs: dict, quantity: str | None
) -> RheoData:
    """Reload a flow curve as the ``quantity`` the model fits, when offered.

    Only a reader that tags ``metadata['y_quantity']`` and can supply the other
    column (TRIOS) is re-asked; any other data is returned unchanged, and the
    fit-boundary quantity check then reports a genuine mismatch.
    """
    from rheojax.io import auto_load

    held = (getattr(data, "metadata", None) or {}).get("y_quantity")
    if quantity not in ("stress", "viscosity") or held in (None, quantity):
        return data
    try:
        reloaded = auto_load(input_path, **load_kwargs, quantity=quantity)
    except ValueError:
        return data  # no such column
    return first_segment(reloaded, input_path, warn=False)


def model_flow_quantity(model_name: str) -> str | None:
    """Flow-curve quantity (``"stress"``/``"viscosity"``) a model fits, if any."""
    try:
        import rheojax.models  # noqa: F401 - trigger registration
        from rheojax.core.registry import ModelRegistry

        return getattr(ModelRegistry.create(model_name), "flow_quantity", None)
    except Exception:  # noqa: BLE001 - unknown model: reported by the caller
        return None


def flow_quantity_error(model, data, test_mode) -> str | None:
    """Message when ``data``'s flow-curve quantity is not the one ``model`` fits."""
    from rheojax.pipeline.base import check_flow_quantity

    try:
        check_flow_quantity(model, data, test_mode)
    except ValueError as exc:
        return str(exc)
    return None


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
