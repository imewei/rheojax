"""Auto-detection wrapper for file readers."""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

from rheojax.core.data import RheoData
from rheojax.io._exceptions import UnsupportedDataError
from rheojax.io.readers._utils import (
    check_file_for_unsupported_data,
    find_column_by_pattern,
)
from rheojax.io.readers.anton_paar import load_anton_paar
from rheojax.io.readers.csv_reader import _read_csv_dataframe, load_csv
from rheojax.io.readers.excel_reader import load_excel
from rheojax.io.readers.trios import load_trios
from rheojax.logging import get_logger, log_io

logger = get_logger(__name__)

# Exceptions that indicate a real system-level failure, NOT a format mismatch.
# These must never be caught by the reader cascade.
_FATAL_EXCEPTIONS = (
    KeyboardInterrupt,
    SystemExit,
    MemoryError,
    PermissionError,
    OSError,
    UnsupportedDataError,
)


# File size threshold for warning (100 MB)
_FILE_SIZE_WARNING_BYTES = 100 * 1024 * 1024

# kwargs accepted by each reader family, used to prevent pollution warnings
_TRIOS_KWARGS = {
    "return_all_segments",
    "test_mode",
    "encoding",
    "decimal_separator",
    "validate",
    "auto_chunk",
    "progress_callback",
    "sheet_name",
    "validate_schema",
    "result_index",
    "read_only",
    # "quantity" is TRIOS-only; the generic "y_col" is not forwarded to TRIOS
    "quantity",
}
_Y_PATTERNS = [
    "stress",
    "strain",
    "modulus",
    "viscosity",
    "compliance",
    "creep",
    "j",
]
_CREEP_Y_RE = re.compile(r"(?<![a-z0-9])(compliance|creep|j)(?![a-z0-9])")

_CSV_KWARGS = {
    "x_col",
    "y_col",
    "y_cols",
    "test_mode",
    "delimiter",
    "encoding",
    "decimal",
    "thousands",
    # R13-AUTO-001: "validate" removed — load_csv does not accept it as a
    # named parameter, so it would leak through **kwargs to pd.read_csv()
    # and cause a TypeError.
    # R6-AUTO-001: Include commonly-used load_csv kwargs so they are not
    # silently dropped when users pass them through auto_load().
    "x_units",
    "y_units",
    "domain",
    "temperature",
    "metadata",
    "intended_transform",
    "header",
    # Phase 2: protocol metadata kwargs
    "column_mapping",
    "strain_amplitude",
    "angular_frequency",
    "applied_stress",
    "shear_rate",
    "reference_gamma_dot",
}
_EXCEL_KWARGS = {
    "x_col",
    "y_col",
    "y_cols",
    "test_mode",
    "sheet",  # was "sheet_name" — must match load_excel() param name
    "decimal",
    "thousands",
    # R13-AUTO-001: "validate" removed — load_excel does not accept it as a
    # named parameter, so it would leak through **kwargs to pd.read_excel()
    # and cause a TypeError.
    # R6-AUTO-002: Include commonly-used load_excel kwargs so they are not
    # silently dropped when users pass them through auto_load().
    "x_units",
    "y_units",
    "domain",
    "temperature",
    "metadata",
    "intended_transform",
    "header",
    # Phase 2: protocol metadata kwargs
    "column_mapping",
    "strain_amplitude",
    "angular_frequency",
    "applied_stress",
    "shear_rate",
    "reference_gamma_dot",
}
_ANTON_PAAR_KWARGS = {
    "test_mode",
    "encoding",
    "x_col",
    "y_col",
    "interval",
    "return_all",
    "progress_callback",
}


def _filter_kwargs(kwargs: dict[str, Any], accepted: set[str]) -> dict[str, Any]:
    """Filter kwargs to only those accepted by a specific reader."""
    return {k: v for k, v in kwargs.items() if k in accepted}


def _translate_y2_col(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Translate GUI-layer ``y2_col`` to reader-layer ``y_cols``.

    The GUI passes ``y2_col`` (loss modulus column) as a separate kwarg,
    but the generic CSV/Excel readers expect ``y_cols=[storage, loss]``.
    This function bridges the two conventions.
    """
    kw = dict(kwargs)  # shallow copy — never mutate caller's dict
    y2_col = kw.pop("y2_col", None)
    if y2_col is not None and "y_cols" not in kw and "y_col" in kw:
        kw["y_cols"] = [kw.pop("y_col"), y2_col]
    return kw


def _has_trios_metadata(result: RheoData | list[RheoData]) -> bool:
    """Check if TRIOS parse result contains TRIOS-specific metadata.

    A plain CSV/Excel file with columns like 'time' and 'stress' can be
    parsed by the TRIOS reader, but won't have TRIOS-specific metadata
    (Filename, Instrument serial number, etc.).  This guard prevents
    auto_load from misclassifying generic files as TRIOS.
    """
    targets = result if isinstance(result, list) else [result]
    trios_keys = {
        "filename",
        "instrument_serial_number",
        "instrument_name",
        "sample_name",
        "geometry",
        "geometry_type",
        "operator",
        "run_date",
    }
    for r in targets:
        md = getattr(r, "metadata", None) or {}
        if trios_keys & set(md.keys()):
            return True
    return False


def _inject_provenance(
    result: RheoData | list[RheoData],
    format_detected: str,
    readers_attempted: list[str],
) -> None:
    """Inject format provenance metadata into parse results."""
    targets = result if isinstance(result, list) else [result]
    for r in targets:
        if hasattr(r, "metadata") and isinstance(r.metadata, dict):
            r.metadata["format_detected"] = format_detected
            if len(readers_attempted) > 1:
                r.metadata["readers_attempted"] = list(
                    readers_attempted
                )  # store a copy


def auto_load(
    filepath: str | Path, *, format: str | None = None, **kwargs
) -> RheoData | list[RheoData]:
    """Automatically detect file format and load data.

    This function attempts to determine the file format based on:
    1. The ``format`` argument (if provided — skips auto-detection cascade)
    2. File extension
    3. File content inspection
    4. Sequential reader attempts

    Args:
        filepath: Path to data file
        format: Optional format hint. Valid values: ``'trios'``,
            ``'anton_paar'``, ``'csv'``, ``'excel'``. When supplied the
            auto-detection cascade is skipped and the chosen reader is called
            directly.  Case-insensitive.
        **kwargs: Additional arguments passed to specific readers
            - x_col, y_col: Required for CSV/Excel if auto-detection fails
            - return_all_segments: For TRIOS files with multiple segments
            - column_mapping: dict mapping canonical names to column names
            - strain_amplitude, angular_frequency: oscillation metadata
            - applied_stress, shear_rate, reference_gamma_dot: flow metadata

    Returns:
        RheoData object or list of RheoData objects

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If no reader can parse the file or ``format`` is unknown
    """
    filepath = Path(filepath)

    if not filepath.exists():
        logger.error("File not found", filepath=str(filepath))
        raise FileNotFoundError(f"File not found: {filepath}")

    if filepath.is_dir():
        raise IsADirectoryError(f"Expected a file, got a directory: {filepath}")

    # Pre-scan file for unsupported tensile/E* data
    check_file_for_unsupported_data(filepath)

    # Warn about large files that may consume significant memory
    file_size = filepath.stat().st_size
    if file_size > _FILE_SIZE_WARNING_BYTES:
        size_mb = file_size / (1024 * 1024)
        logger.warning(
            "Large file detected — loading may consume significant memory",
            filepath=str(filepath),
            size_mb=f"{size_mb:.1f}",
        )
        warnings.warn(
            f"File is {size_mb:.0f} MB. Loading may consume significant memory. "
            f"Consider using chunked reading if available.",
            ResourceWarning,
            stacklevel=2,
        )

    extension = filepath.suffix.lower()

    # Translate GUI-layer y2_col → reader-layer y_cols BEFORE format dispatch.
    # This must happen here (once) so that per-reader _filter_kwargs doesn't
    # strip y2_col before _translate_y2_col can act on it.  F-IO-R4-001.
    kwargs = _translate_y2_col(kwargs)

    with log_io(logger, "read", filepath=str(filepath)) as io_ctx:
        io_ctx["extension"] = extension

        # Direct format dispatch (skips auto-detection cascade)
        if format is not None:
            format_lower = format.lower()
            logger.debug("Format hint provided", format=format_lower)
            if format_lower == "trios":
                result = load_trios(filepath, **_filter_kwargs(kwargs, _TRIOS_KWARGS))
                _inject_provenance(result, "trios", ["trios"])
            elif format_lower == "anton_paar":
                result = load_anton_paar(
                    filepath, **_filter_kwargs(kwargs, _ANTON_PAAR_KWARGS)
                )
                _inject_provenance(result, "anton_paar", ["anton_paar"])
            elif format_lower == "csv":
                result = _try_csv(filepath, **kwargs)
            elif format_lower == "excel":
                result = _try_excel(filepath, **_filter_kwargs(kwargs, _EXCEL_KWARGS))
            else:
                from rheojax.io._exceptions import RheoJaxFormatError

                raise RheoJaxFormatError(
                    f"Unknown format '{format}'. "
                    f"Valid options: 'trios', 'anton_paar', 'csv', 'excel'"
                )
            # Add record count to context
            if isinstance(result, list):
                io_ctx["records"] = sum(len(r.x) for r in result)  # type: ignore[arg-type, misc]
                io_ctx["segments"] = len(result)
            else:
                io_ctx["records"] = len(result.x)  # type: ignore[arg-type]
            return result

        logger.debug("Detecting format from extension", extension=extension)

        # Try based on file extension first
        if extension == ".txt":
            result = _try_trios_then_anton_then_csv(filepath, **kwargs)
        elif extension == ".csv":
            # TRIOS CSV exports use .csv extension — try TRIOS first, then
            # fall back to generic CSV reader for non-TRIOS CSV files.
            result = _try_trios_then_csv(filepath, **kwargs)
        elif extension in [".xlsx", ".xls"]:
            # Try TRIOS Excel first, then generic Excel.
            # Suppress warnings during speculative TRIOS parsing.
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = load_trios(
                        filepath, **_filter_kwargs(kwargs, _TRIOS_KWARGS)
                    )
                if not _has_trios_metadata(result):
                    raise ValueError("No TRIOS metadata found")
                for w in caught:
                    warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
                _inject_provenance(result, "trios", ["trios"])
            except _FATAL_EXCEPTIONS:
                raise
            except Exception:
                result = _try_excel(filepath, **_filter_kwargs(kwargs, _EXCEL_KWARGS))
        elif extension == ".json":
            # TRIOS JSON export — delegate to TRIOS reader (with fallback)
            try:
                result = load_trios(filepath, **_filter_kwargs(kwargs, _TRIOS_KWARGS))
                _inject_provenance(result, "trios", ["trios"])
            except _FATAL_EXCEPTIONS:
                raise
            except Exception as e:
                logger.error(
                    "Could not parse JSON file as TRIOS",
                    filepath=str(filepath),
                    error=str(e),
                )
                raise ValueError(
                    f"Could not parse JSON file as TRIOS: {e}. "
                    f"Only TRIOS JSON exports are supported."
                ) from e
        elif extension == ".tsv":
            kwargs["delimiter"] = "\t"
            result = _try_csv(filepath, **kwargs)
        else:
            # Unknown extension - try readers in sequence (CSV then Excel)
            logger.debug("Unknown extension, trying all readers")
            result = _try_all_readers(filepath, **kwargs)

        # Add record count to context
        if isinstance(result, list):
            io_ctx["records"] = sum(len(r.x) for r in result)  # type: ignore[arg-type, misc]
            io_ctx["segments"] = len(result)
        else:
            io_ctx["records"] = len(result.x)  # type: ignore[arg-type]

        return result


def _try_trios_then_anton_then_csv(
    filepath: Path, **kwargs
) -> RheoData | list[RheoData]:
    """Try TRIOS first, then Anton Paar, then CSV.

    Args:
        filepath: File path
        **kwargs: Additional arguments

    Returns:
        RheoData object(s)
    """
    attempted: list[str] = []

    # Try TRIOS first (filter kwargs to prevent unexpected keyword warnings).
    # Suppress warnings during speculative parsing — if the reader fails,
    # its warnings (e.g. "could not determine x/y columns") are noise.
    try:
        attempted.append("trios")
        logger.debug("Trying TRIOS reader", filepath=str(filepath))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = load_trios(filepath, **_filter_kwargs(kwargs, _TRIOS_KWARGS))
        for w in caught:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        logger.debug("TRIOS reader succeeded", filepath=str(filepath))
        _inject_provenance(result, "trios", attempted)
        return result
    except _FATAL_EXCEPTIONS:
        raise
    except Exception as e:
        logger.debug("TRIOS reader failed", filepath=str(filepath), error=str(e))

    # NOTE: .txt dispatch tries TRIOS → Anton Paar → CSV. If a TRIOS file
    # fails the TRIOS reader (encoding/format issue), Anton Paar may succeed
    # on tab-separated numeric data with incorrect column mapping.
    try:
        attempted.append("anton_paar")
        logger.debug("Trying Anton Paar reader", filepath=str(filepath))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = load_anton_paar(
                filepath, **_filter_kwargs(kwargs, _ANTON_PAAR_KWARGS)
            )
        for w in caught:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        logger.debug("Anton Paar reader succeeded", filepath=str(filepath))
        _inject_provenance(result, "anton_paar", attempted)
        return result
    except _FATAL_EXCEPTIONS:
        raise
    except Exception as e:
        logger.debug("Anton Paar reader failed", filepath=str(filepath), error=str(e))

    # Try CSV as fallback
    try:
        attempted.append("csv")
        logger.debug("Trying CSV reader", filepath=str(filepath))
        result = _try_csv(filepath, **kwargs)
        logger.debug("CSV reader succeeded", filepath=str(filepath))
        _inject_provenance(result, "csv", attempted)
        return result
    except _FATAL_EXCEPTIONS:
        raise
    except Exception as e:
        logger.error(
            "Could not parse file with any reader",
            filepath=str(filepath),
            exc_info=True,
        )
        raise ValueError(
            f"Could not parse file as TRIOS, Anton Paar, or CSV: {e}"
        ) from e


def _try_trios_then_csv(filepath: Path, **kwargs) -> RheoData | list[RheoData]:
    """Try TRIOS CSV reader first, then fall back to generic CSV.

    Args:
        filepath: File path
        **kwargs: Additional arguments

    Returns:
        RheoData object(s)
    """
    attempted: list[str] = []

    # Try TRIOS first (handles TRIOS-exported CSV files).
    # Suppress warnings during speculative parsing — if the reader fails,
    # its warnings (e.g. "could not determine x/y columns") are noise.
    try:
        attempted.append("trios")
        logger.debug("Trying TRIOS reader for CSV", filepath=str(filepath))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = load_trios(filepath, **_filter_kwargs(kwargs, _TRIOS_KWARGS))
        # Guard: only accept as TRIOS if TRIOS-specific metadata was found.
        # A plain CSV with common column names (time, stress) can be parsed
        # by the TRIOS reader but isn't a real TRIOS file.
        if not _has_trios_metadata(result):
            logger.debug("TRIOS parse succeeded but no TRIOS metadata — falling back")
            raise ValueError("No TRIOS metadata found")
        # Reader succeeded — re-emit its warnings
        for w in caught:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        logger.debug("TRIOS reader succeeded for CSV", filepath=str(filepath))
        _inject_provenance(result, "trios", attempted)
        return result
    except _FATAL_EXCEPTIONS:
        raise
    except Exception as e:
        # Reader failed — its captured warnings are discarded
        logger.debug(
            "TRIOS reader failed for CSV, trying generic CSV",
            filepath=str(filepath),
            error=str(e),
        )

    # RheoCompass/Anton Paar CSV exports (strict: requires interval blocks, so
    # plain CSVs fail fast and fall through to the generic reader).
    try:
        attempted.append("anton_paar")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = load_anton_paar(
                filepath, **_filter_kwargs(kwargs, _ANTON_PAAR_KWARGS)
            )
        for w in caught:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        _inject_provenance(result, "anton_paar", attempted)
        return result
    except _FATAL_EXCEPTIONS:
        raise
    except Exception as e:
        logger.debug("Anton Paar reader failed", filepath=str(filepath), error=str(e))

    # Fall back to generic CSV reader
    try:
        attempted.append("csv")
        result = _try_csv(filepath, **kwargs)
        _inject_provenance(result, "csv", attempted)
        return result
    except _FATAL_EXCEPTIONS:
        raise
    except Exception as e:
        logger.error(
            "Could not parse CSV file with any reader",
            filepath=str(filepath),
            exc_info=True,
        )
        raise ValueError(f"Could not parse CSV as TRIOS or generic CSV: {e}") from e


def _looks_numeric(value: Any) -> bool:
    """Check whether a value parses as a float (used to detect a missing header row)."""
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def _try_csv(filepath: Path, **kwargs) -> RheoData:
    """Try CSV reader with auto-detection.

    Args:
        filepath: File path
        **kwargs: Additional arguments

    Returns:
        RheoData object
    """
    # Check if x_col and y_col/y_cols are specified
    # IO-R6-011: Also check y_cols (plural) — _translate_y2_col sets y_cols for
    # modulus pairs. Without this guard, auto-detection overwrites the intended
    # y_cols with a spurious y_col from heuristic column scanning.
    if "x_col" not in kwargs or ("y_col" not in kwargs and "y_cols" not in kwargs):
        # Try to auto-detect common column names
        try:
            logger.debug("Auto-detecting columns for CSV", filepath=str(filepath))
            # Same read path as load_csv (delimiter/BOM/UTF-16/'#' comments)
            df, _, _ = _read_csv_dataframe(
                filepath,
                x_col=0,
                y_col=None,
                y_cols=None,
                column_mapping=None,
                delimiter=kwargs.get("delimiter"),
                encoding=kwargs.get("encoding"),
                header=0,
                nrows=5,
            )
            columns_lower = [c.lower() for c in df.columns]
            logger.debug(
                "CSV columns detected",
                filepath=str(filepath),
                columns=list(df.columns),
            )

            # Headerless numeric data: pandas silently misreads the first
            # data row as column names when there's no real header. For the
            # unambiguous 2-column case, re-read positionally instead of
            # failing (or worse, letting a manual column-mapping retry
            # consume that first row as a header and silently drop it).
            # Files with >2 columns and no header still fall through to
            # "could not auto-detect" below rather than guessing which pair
            # of columns the user wants — avoids silently discarding the
            # other columns' data.
            # Only applies when the caller supplied NEITHER x_col nor y_col/
            # y_cols -- same VIS-AUTO-001 rule as below: a caller-supplied
            # column specifier must never be silently overwritten by a guess.
            headerless_2col = (
                "x_col" not in kwargs
                and "y_col" not in kwargs
                and "y_cols" not in kwargs
                and len(df.columns) == 2
                and all(_looks_numeric(c) for c in df.columns)
            )
            if headerless_2col:
                kwargs["x_col"] = 0
                kwargs["y_col"] = 1
                kwargs["header"] = None
                logger.debug(
                    "Headerless 2-column CSV detected — using positional columns",
                    filepath=str(filepath),
                )
                # Explicit union annotation: this local can hold either a
                # positional int (headerless case, this branch) or a str
                # column name / "FOUND_PAIR" sentinel (else branch below).
                # Without it, mypy infers the type from this first
                # assignment (`int`) and flags the else-branch's str
                # assignments as incompatible.
                x_col: int | str | None = 0
                y_col: int | str | None = 1
            else:
                # Try to find time/frequency/shear-rate column
                x_col = find_column_by_pattern(
                    df.columns,
                    columns_lower,
                    [
                        "time",
                        "frequency",
                        "angular frequency",
                        "t",
                        "f",
                        "omega",
                        "shear rate",
                        "shear_rate",
                    ],
                )

                # Try to find complex modulus pair (E'/E'' or G'/G'')
                y_cols_pair = _detect_modulus_pair(df.columns, columns_lower)
                if y_cols_pair is not None:
                    kwargs["y_cols"] = y_cols_pair
                    kwargs.pop("y_col", None)
                    y_col = "FOUND_PAIR"
                else:
                    # Try to find stress/modulus column (single y)
                    y_col = find_column_by_pattern(
                        df.columns,
                        columns_lower,
                        _Y_PATTERNS,
                    )
                    # A compliance column means creep data (J(t) = strain/stress).
                    if (
                        y_col is not None
                        and "test_mode" not in kwargs
                        and _CREEP_Y_RE.search(str(y_col).lower())
                    ):
                        kwargs["test_mode"] = "creep"

            # VIS-AUTO-001 corollary: the heuristic re-detects x_col/y_col
            # from a fixed pattern list even when the caller already supplied
            # a valid value that simply doesn't match those patterns (e.g.
            # x_col="ElapsedDuration"). Fall back to the caller's value
            # before treating a None heuristic result as a real failure —
            # otherwise a perfectly valid caller-supplied column gets
            # rejected just because it isn't a recognized keyword.
            if x_col is None and "x_col" in kwargs:
                x_col = kwargs["x_col"]
            if y_col is None and "y_col" in kwargs:
                y_col = kwargs["y_col"]

            if x_col is None or y_col is None:
                logger.error(
                    "Could not auto-detect x and y columns",
                    filepath=str(filepath),
                    available_columns=list(df.columns),
                )
                raise ValueError(
                    "Could not auto-detect x and y columns. "
                    "Please specify x_col and y_col."
                )

            # VIS-AUTO-001: Only set x_col when the caller did NOT supply one.
            # The entry condition (line 366) allows auto-detect when y is
            # missing even if x_col was already provided; unconditionally
            # overwriting x_col would silently replace the caller's column
            # specifier with a heuristic guess.
            if "x_col" not in kwargs:
                kwargs["x_col"] = x_col
            if y_col != "FOUND_PAIR":
                kwargs["y_col"] = y_col
            logger.debug(
                "Auto-detected columns",
                filepath=str(filepath),
                x_col=kwargs.get("x_col"),
                y_col=y_col if y_col != "FOUND_PAIR" else kwargs.get("y_cols"),
            )

        except Exception as e:
            logger.error(
                "Could not auto-detect columns",
                filepath=str(filepath),
                exc_info=True,
            )
            raise ValueError(
                f"Could not auto-detect columns: {e}. Please specify x_col and y_col."
            ) from e

    # R6-IO-003: _translate_y2_col is applied in auto_load() before _try_csv,
    # but warn if a future direct caller passes y2_col here unexpectedly.
    if "y2_col" in kwargs:
        logger.warning(
            "y2_col passed to _try_csv — should have been translated by auto_load"
        )
    result = load_csv(filepath, **_filter_kwargs(kwargs, _CSV_KWARGS))
    _inject_provenance(result, "csv", ["csv"])
    return result


def _try_excel(filepath: Path, **kwargs) -> RheoData:
    """Try Excel reader with auto-detection.

    Args:
        filepath: File path
        **kwargs: Additional arguments

    Returns:
        RheoData object
    """
    logger.debug("Trying Excel reader", filepath=str(filepath))

    # Auto-detect columns if not specified.
    # IO-R6-008: Also check for y_cols — after _translate_y2_col() in auto_load(),
    # y_col is removed and y_cols is set instead.  Without this guard, the
    # auto-detection branch runs and may overwrite the caller-specified columns.
    if "x_col" not in kwargs or ("y_col" not in kwargs and "y_cols" not in kwargs):
        import pandas as pd

        try:
            df = pd.read_excel(filepath, nrows=5)
            columns_lower = [c.lower() for c in df.columns]
            logger.debug(
                "Excel columns detected",
                filepath=str(filepath),
                columns=list(df.columns),
            )

            x_col = find_column_by_pattern(
                df.columns,
                columns_lower,
                [
                    "time",
                    "frequency",
                    "angular frequency",
                    "t",
                    "f",
                    "omega",
                    "shear rate",
                    "shear_rate",
                ],
            )

            y_cols_pair = _detect_modulus_pair(df.columns, columns_lower)
            # Explicit annotation (see _try_csv for why): otherwise mypy
            # locks the type to the non-Optional "FOUND_PAIR" literal from
            # this branch and flags the else-branch's `str | None` result.
            y_col: str | None
            if y_cols_pair is not None:
                kwargs["y_cols"] = y_cols_pair
                kwargs.pop("y_col", None)
                y_col = "FOUND_PAIR"
            else:
                y_col = find_column_by_pattern(
                    df.columns,
                    columns_lower,
                    _Y_PATTERNS,
                )
                if (
                    y_col is not None
                    and "test_mode" not in kwargs
                    and _CREEP_Y_RE.search(str(y_col).lower())
                ):
                    kwargs["test_mode"] = "creep"

            # Same fallback as _try_csv() — see VIS-AUTO-001 corollary above:
            # prefer a caller-supplied column over a None heuristic result.
            if x_col is None and "x_col" in kwargs:
                x_col = kwargs["x_col"]
            if y_col is None and "y_col" in kwargs:
                y_col = kwargs["y_col"]

            if x_col is None or y_col is None:
                raise ValueError(
                    "Could not auto-detect x and y columns for Excel file. "
                    "Please specify x_col and y_col."
                )

            # R11-AUTO-001: Only set x_col when the caller did NOT supply one.
            # Same guard as _try_csv() — see VIS-AUTO-001.
            if "x_col" not in kwargs:
                kwargs["x_col"] = x_col
            if y_col != "FOUND_PAIR":
                kwargs["y_col"] = y_col

        except Exception as e:
            raise ValueError(
                f"Could not auto-detect columns for Excel: {e}. "
                "Please specify x_col and y_col."
            ) from e

    # IO-R6-008: _translate_y2_col is already called at auto_load() entry —
    # calling it again here is a no-op but misleading.  Use kwargs directly.
    result = load_excel(filepath, **_filter_kwargs(kwargs, _EXCEL_KWARGS))
    _inject_provenance(result, "excel", ["excel"])
    return result


def _try_all_readers(filepath: Path, **kwargs) -> RheoData | list[RheoData]:
    """Try all available readers in sequence.

    Args:
        filepath: File path
        **kwargs: Additional arguments

    Returns:
        RheoData object(s)

    Raises:
        ValueError: If no reader can parse the file
    """
    readers = [
        (
            "trios",
            lambda: load_trios(filepath, **_filter_kwargs(kwargs, _TRIOS_KWARGS)),
        ),
        (
            "anton_paar",
            lambda: load_anton_paar(
                filepath, **_filter_kwargs(kwargs, _ANTON_PAAR_KWARGS)
            ),
        ),
        ("csv", lambda: _try_csv(filepath, **kwargs)),
        (
            "excel",
            lambda: _try_excel(filepath, **_filter_kwargs(kwargs, _EXCEL_KWARGS)),
        ),
    ]

    errors = []
    attempted: list[str] = []
    for reader_name, reader_func in readers:
        try:
            attempted.append(reader_name)
            logger.debug("Trying reader", filepath=str(filepath), reader=reader_name)
            # Capture warnings during speculative parsing — re-emit only
            # if this reader succeeds (failed readers' warnings are noise).
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = reader_func()
            # Reader succeeded — re-emit its warnings
            for w in caught:
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
            logger.debug("Reader succeeded", filepath=str(filepath), reader=reader_name)
            _inject_provenance(result, reader_name, attempted)
            return result
        except _FATAL_EXCEPTIONS:
            raise
        except Exception as e:
            # Reader failed — its captured warnings are discarded
            logger.debug(
                "Reader failed",
                filepath=str(filepath),
                reader=reader_name,
                error=str(e),
            )
            errors.append(f"{reader_name}: {e}")

    # All readers failed — chain the last error for traceback context
    error_msg = "Could not parse file with any available reader:\n" + "\n".join(errors)
    logger.error(
        "All readers failed",
        filepath=str(filepath),
        tried_readers=[r[0] for r in readers],
    )
    raise ValueError(error_msg)


def _detect_modulus_pair(
    columns: list[str], columns_lower: list[str]
) -> list[str] | None:
    """Detect E'/E'' or G'/G'' column pairs for complex modulus construction.

    Searches for common DMTA (E'/E'') and shear (G'/G'') column patterns.

    Args:
        columns: Original column names
        columns_lower: Lowercased column names

    Returns:
        List of [storage, loss] column names, or None if no pair found
    """
    import re

    # Patterns for storage/loss modulus pairs: (storage_pattern, loss_pattern)
    #
    # Loss patterns must be checked BEFORE storage patterns within each
    # family because E'' (two ASCII single-quotes) would otherwise match
    # the storage pattern E'.  Loss patterns therefore use a two-char
    # lookahead for '' / "" / ″ (U+2033).  F-IO-R4-002.
    pair_patterns = [
        # E'/E'' (DMTA) — loss checked first via ordering below
        (
            re.compile(r"^e['\u2032](?!['\u2032])", re.IGNORECASE),
            re.compile(r"^e(?:[" "'" r'\u2032]{2}|["\u201d\u2033])', re.IGNORECASE),
        ),
        # E_stor/E_loss (pyvisco style)
        (
            re.compile(r"^e[-_]?stor", re.IGNORECASE),
            re.compile(r"^e[-_]?loss", re.IGNORECASE),
        ),
        # G'/G'' (shear)
        (
            re.compile(r"^g['\u2032](?!['\u2032])", re.IGNORECASE),
            re.compile(r"^g(?:[" "'" r'\u2032]{2}|["\u201d\u2033])', re.IGNORECASE),
        ),
        # G_stor/G_loss
        (
            re.compile(r"^g[-_]?stor", re.IGNORECASE),
            re.compile(r"^g[-_]?loss", re.IGNORECASE),
        ),
        # Storage Modulus / Loss Modulus (generic)
        (
            re.compile(r"storage\s+modulus", re.IGNORECASE),
            re.compile(r"loss\s+modulus", re.IGNORECASE),
        ),
    ]

    # tan(delta) / loss factor is a dimensionless ratio, never a modulus
    ratio_pat = re.compile(
        r"(?<![a-z])tan[\s_().\[\]-]*(?:delta|\u03b4|d(?![a-z]))"
        r"|loss[\s_-]*(?:factor|tangent)",
        re.IGNORECASE,
    )
    # "G''/G'" is also a ratio; "G'' / Pa" and "G''/GPa" are units
    quotient_pat = re.compile(
        r"/\s*[(\[|\s]*(?:[ge](?:['\"*\u2032\u2033\u201d]|[-_]?(?:stor|loss))"
        r"|(?:storage|loss)(?![a-z]))",
        re.IGNORECASE,
    )
    columns = [
        col
        for col in columns
        if not (ratio_pat.search(col) or quotient_pat.search(col))
    ]

    for stor_pat, loss_pat in pair_patterns:
        stor_col = None
        loss_col = None
        for _i, col in enumerate(columns):
            # Check loss FIRST — E'' also matches E' without the
            # negative lookahead, so a loss match takes priority.
            if loss_pat.search(col):
                loss_col = col
            elif stor_pat.search(col):
                stor_col = col
        if stor_col is not None and loss_col is not None:
            logger.debug(
                "Detected modulus pair",
                storage=stor_col,
                loss=loss_col,
            )
            return [stor_col, loss_col]

    return None
