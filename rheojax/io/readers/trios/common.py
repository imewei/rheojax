"""Common utilities for TRIOS file parsers.

This module provides shared data structures, column mappings, unit conversions,
and utility functions used by all TRIOS format parsers (TXT, CSV, Excel, JSON).

The design follows patterns established in anton_paar.py (IntervalBlock) and
trios.py (chunked reading), adapted for the multi-format package structure.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from rheojax.core.data import RheoData
from rheojax.io.readers._utils import check_tensile_guard, normalize_temperature
from rheojax.logging import get_logger

logger = get_logger(__name__)

# Type aliases
FilePath = str | Path
TestMode = Literal["creep", "relaxation", "oscillation", "rotation", "unknown"]
TRIOSFormat = Literal["csv", "excel", "json", "txt"]
DecimalSeparator = Literal[".", ","]


# =============================================================================
# Data Classes (T006-T009)
# =============================================================================


@dataclass
class TRIOSTable:
    """A single data table from a TRIOS file.

    TRIOS CSV files may contain multiple tables when:
    - Headers repeat (multi-step experiments exported separately)
    - Step column indicates different test phases

    Attributes:
        table_index: 0-based index of this table in the file
        header: Column names as they appear in file
        units: Column name to unit string mapping
        df: Parsed data as DataFrame with original column names
        step_values: Unique step/segment values if step column detected
    """

    table_index: int
    header: list[str]
    units: dict[str, str]
    df: pd.DataFrame
    step_values: list[int] | None = None
    sheet_name: str = "Sheet1"


@dataclass
class TRIOSFile:
    """Complete parsed TRIOS file.

    Contains global metadata extracted from file header and one or more
    data tables. For single-table files, tables will have exactly one entry.

    Attributes:
        filepath: Original file path
        format: Detected format ("csv", "excel", "json", "txt")
        metadata: Global metadata from file header
        tables: List of parsed data tables
        encoding: Detected or specified encoding
        decimal_separator: Detected decimal separator ("." or ",")
    """

    filepath: str
    format: str
    metadata: dict[str, Any]
    tables: list[TRIOSTable]
    encoding: str = "utf-8"
    decimal_separator: str = "."

    @property
    def has_multiple_tables(self) -> bool:
        """Check if file contains multiple data tables."""
        return len(self.tables) > 1

    @property
    def primary_table(self) -> TRIOSTable:
        """Get the primary (first) data table."""
        return self.tables[0]


@dataclass
class DataSegment:
    """Processed data segment ready for RheoData conversion.

    Represents data after column mapping and unit normalization.
    Multiple segments may exist for multi-step experiments.

    Attributes:
        segment_index: 0-based segment index
        test_mode: Detected or specified test mode
        x_data: Independent variable data (time, frequency, shear rate)
        y_data: Dependent variable data (modulus, compliance, viscosity)
        x_column: Canonical x column name
        y_column: Canonical y column name
        x_units: SI units for x data
        y_units: SI units for y data
        is_complex: Whether y data is complex (G* = G' + iG'')
        metadata: Segment-specific metadata
        auxiliary_columns: Additional columns preserved in metadata
    """

    segment_index: int
    test_mode: str
    x_data: np.ndarray
    y_data: np.ndarray  # May be complex for oscillation data
    x_column: str
    y_column: str
    x_units: str
    y_units: str
    is_complex: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    auxiliary_columns: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class ColumnMapping:
    """Column mapping configuration.

    Defines how a TRIOS column name maps to a canonical RheoJAX name
    with unit conversion rules.

    Attributes:
        canonical_name: RheoJAX canonical column name
        patterns: Regex patterns matching TRIOS column names
        si_unit: Target SI unit after conversion
        applicable_modes: Test modes where this column is relevant
        is_x_candidate: Whether this column can be x-axis
        is_y_candidate: Whether this column can be y-axis
        priority: Selection priority (lower = higher priority)
    """

    canonical_name: str
    patterns: list[str]
    si_unit: str
    applicable_modes: list[str]
    is_x_candidate: bool = False
    is_y_candidate: bool = False
    priority: int = 100


# =============================================================================
# Constants (T010-T012)
# =============================================================================

TRIOS_COLUMN_MAPPINGS: dict[str, ColumnMapping] = {
    # Time/Frequency (x-axis)
    "time": ColumnMapping(
        canonical_name="time",
        patterns=[r"^time$", r"^t$", r"^step\s*time$"],
        si_unit="s",
        applicable_modes=["creep", "relaxation", "rotation"],
        is_x_candidate=True,
        priority=10,
    ),
    "angular_frequency": ColumnMapping(
        canonical_name="angular_frequency",
        patterns=[r"^angular[\s_]?frequency$", r"^frequency$", r"^omega$", r"^ω$"],
        si_unit="rad/s",
        applicable_modes=["oscillation"],
        is_x_candidate=True,
        priority=5,  # Prefer over time for oscillation
    ),
    "shear_rate": ColumnMapping(
        canonical_name="shear_rate",
        patterns=[r"^shear[\s_]?rate$", r"^γ̇$", r"^gamma[\s_]?dot$"],
        si_unit="1/s",
        applicable_modes=["rotation"],
        is_x_candidate=True,
        priority=5,
    ),
    # Moduli (y-axis for oscillation)
    "storage_modulus": ColumnMapping(
        canonical_name="storage_modulus",
        patterns=[r"^storage[\s_]?modulus$", r"^g'$", r"^g_prime$"],
        si_unit="Pa",
        applicable_modes=["oscillation"],
        is_y_candidate=True,
        priority=5,
    ),
    "loss_modulus": ColumnMapping(
        canonical_name="loss_modulus",
        patterns=[r"^loss[\s_]?modulus$", r"^g''$", r'^g"$'],
        si_unit="Pa",
        applicable_modes=["oscillation"],
        is_y_candidate=True,
        priority=5,
    ),
    # Stress/Strain (y-axis for creep/relaxation)
    "compliance": ColumnMapping(
        canonical_name="compliance",
        patterns=[r"^compliance$", r"^j\(?t\)?$"],
        si_unit="1/Pa",
        applicable_modes=["creep"],
        is_y_candidate=True,
        priority=5,
    ),
    "relaxation_modulus": ColumnMapping(
        canonical_name="relaxation_modulus",
        patterns=[r"^relaxation[\s_]?modulus$", r"^g\(?t\)?$"],
        si_unit="Pa",
        applicable_modes=["relaxation"],
        is_y_candidate=True,
        priority=5,
    ),
    # Flow (y-axis for rotation)
    "viscosity": ColumnMapping(
        canonical_name="viscosity",
        patterns=[r"^viscosity$", r"^η$", r"^eta$"],
        si_unit="Pa.s",
        applicable_modes=["rotation"],
        is_y_candidate=True,
        priority=5,
    ),
    # Auxiliary columns
    "shear_stress": ColumnMapping(
        canonical_name="shear_stress",
        patterns=[r"^shear[\s_]?stress$", r"^stress$", r"^τ$"],
        si_unit="Pa",
        applicable_modes=["creep", "relaxation", "rotation"],
        is_y_candidate=True,
        priority=20,  # Fallback y-axis
    ),
    "shear_strain": ColumnMapping(
        canonical_name="shear_strain",
        patterns=[r"^shear[\s_]?strain$", r"^strain$", r"^γ$"],
        si_unit="dimensionless",
        applicable_modes=["creep", "relaxation"],
        is_y_candidate=True,
        priority=20,
    ),
    "temperature": ColumnMapping(
        canonical_name="temperature",
        patterns=[r"^temperature$", r"^temp$"],
        si_unit="°C",
        applicable_modes=["creep", "relaxation", "oscillation", "rotation"],
        is_x_candidate=False,
        is_y_candidate=False,
        priority=100,
    ),
    "torque": ColumnMapping(
        canonical_name="torque",
        patterns=[r"^torque$"],
        si_unit="N.m",
        applicable_modes=["rotation"],
        is_x_candidate=False,
        is_y_candidate=False,
        priority=100,
    ),
}

TRIOS_UNIT_CONVERSIONS: dict[str, tuple[str, float]] = {
    # Frequency
    "hz": ("rad/s", 2 * math.pi),
    "Hz": ("rad/s", 2 * math.pi),
    # "1/hz" denotes a period (1/frequency), i.e. seconds — not a frequency
    # itself. Converting it to rad/s would be dimensionally wrong.
    "1/hz": ("s", 1.0),
    "1/Hz": ("s", 1.0),
    "Rad/s": ("rad/s", 1.0),
    "rad/S": ("rad/s", 1.0),
    # Time
    "ms": ("s", 0.001),
    "min": ("s", 60.0),
    "mins": ("s", 60.0),
    # Pressure/Modulus
    "kPa": ("Pa", 1000.0),
    "kpa": ("Pa", 1000.0),
    "MPa": ("Pa", 1e6),
    "mPa": ("Pa", 0.001),
    # Viscosity
    "mPa·s": ("Pa.s", 0.001),
    "mPa.s": ("Pa.s", 0.001),
    # Rotation / shear rate
    "rpm": ("1/s", 1.0 / 60.0),
    "RPM": ("1/s", 1.0 / 60.0),
    "rev/min": ("1/s", 1.0 / 60.0),
    "rev/s": ("1/s", 1.0),
    # Dimensionless
    "%": ("dimensionless", 0.01),
}

STEP_COLUMN_CANDIDATES: list[str] = [
    "step",
    "segment",
    "step_number",
    "segment_number",
    "procedure step",
    "step index",
]


# =============================================================================
# Utility Functions (T013-T020)
# =============================================================================


def detect_test_type(
    df: pd.DataFrame,
    column_mappings: dict[str, ColumnMapping] | None = None,
) -> str:
    """Detect test type from DataFrame columns and data.

    Detection priority:
    1. Oscillation: angular_frequency + (storage_modulus OR loss_modulus)
    2. Creep: time + (compliance OR constant stress with strain)
    3. Relaxation: time + (relaxation_modulus OR constant strain with stress)
    4. Rotation: shear_rate + (viscosity OR shear_stress)
    5. Unknown: Fallback

    Args:
        df: DataFrame with data columns
        column_mappings: Override default column mappings

    Returns:
        Test mode string: "oscillation", "creep", "relaxation", "rotation", "unknown"
    """
    logger.debug(
        "Detecting test type from columns",
        columns=list(df.columns),
        n_rows=len(df),
    )

    if column_mappings is None:
        column_mappings = TRIOS_COLUMN_MAPPINGS

    columns_lower = [c.lower().strip() for c in df.columns]

    def has_column(canonical_name: str) -> bool:
        """Check if a canonical column exists in the DataFrame."""
        if canonical_name not in column_mappings:
            return False
        mapping = column_mappings[canonical_name]
        for pattern in mapping.patterns:
            for col in columns_lower:
                if re.match(pattern, col, re.IGNORECASE):
                    return True
        return False

    # Check for oscillation (highest priority)
    has_shear_moduli = has_column("storage_modulus") or has_column("loss_modulus")
    if has_column("angular_frequency") and has_shear_moduli:
        logger.debug("Detected test type: oscillation")
        return "oscillation"

    # Check for creep
    if has_column("time") and has_column("compliance"):
        logger.debug("Detected test type: creep")
        return "creep"

    # Check for relaxation
    if has_column("time") and has_column("relaxation_modulus"):
        logger.debug("Detected test type: relaxation")
        return "relaxation"

    # Check for rotation/flow
    if has_column("shear_rate") and (
        has_column("viscosity") or has_column("shear_stress")
    ):
        logger.debug("Detected test type: rotation")
        return "rotation"

    # Fallback: check for modulus with time (relaxation) or stress/strain
    if has_column("time"):
        if has_column("shear_stress") and has_column("shear_strain"):
            # Could be creep or relaxation - check for constant values
            # For now, default to creep if strain is the dependent variable
            logger.debug("Detected test type: creep (fallback from stress/strain)")
            return "creep"
        if has_column("shear_stress"):
            # Time + stress without strain → default to relaxation
            logger.debug("Detected test type: relaxation (fallback from time+stress)")
            return "relaxation"
        if has_column("shear_strain"):
            # Time + strain without stress → default to creep
            logger.debug("Detected test type: creep (fallback from time+strain)")
            return "creep"

    logger.debug("Could not detect test type, returning unknown")
    return "unknown"


def map_columns_to_canonical(
    df: pd.DataFrame,
    units: dict[str, str],
    column_mappings: dict[str, ColumnMapping] | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Map DataFrame columns to canonical names with SI units.

    Args:
        df: Original DataFrame
        units: Column name to unit mapping
        column_mappings: Override default column mappings

    Returns:
        Tuple of (mapped DataFrame, canonical units dict)
    """
    if column_mappings is None:
        column_mappings = TRIOS_COLUMN_MAPPINGS

    new_columns = {}
    new_units = {}

    for col in df.columns:
        col_lower = col.lower().strip()
        matched = False

        for canonical_name, mapping in column_mappings.items():
            for pattern in mapping.patterns:
                if re.match(pattern, col_lower, re.IGNORECASE):
                    new_columns[col] = canonical_name
                    new_units[canonical_name] = units.get(col, mapping.si_unit)
                    matched = True
                    break
            if matched:
                break

        if not matched:
            # Keep original column name if no mapping found
            new_columns[col] = col
            new_units[col] = units.get(col, "")

    # Rename columns
    mapped_df = df.rename(columns=new_columns)

    return mapped_df, new_units


class YSelectionError(ValueError):
    """An explicit ``y_col``/``quantity`` selection cannot be honoured."""


def flow_quantity_from_column(name: str | None) -> str | None:
    """Return "viscosity" or "stress" for a flow-curve column name, else None.

    Complex viscosity/stress and normal stress are different quantities.
    """
    if not name:
        return None
    low = str(name).strip().lower()
    if "complex" in low or "normal" in low:
        return None
    if "viscosity" in low:
        return "viscosity"
    if "stress" in low:
        return "stress"
    return None


def resolve_y_selection(
    columns: list[str],
    y_col: str | None = None,
    quantity: str | None = None,
    *,
    rotation: bool = True,
) -> str | None:
    """Resolve an explicit y selection to a column name (None = use default).

    Args:
        columns: Available column names.
        y_col: Explicit column name (case-insensitive exact match).
        quantity: ``"stress"`` or ``"viscosity"``; picks the flow-curve column
            of that quantity. Only applied to rotation (flow) data.
        rotation: Whether the data is a steady-shear flow curve.

    Raises:
        ValueError: Unknown quantity, or the requested column does not exist.
    """
    if quantity is not None and str(quantity).lower() not in ("stress", "viscosity"):
        raise YSelectionError(
            f"quantity must be 'stress' or 'viscosity', got {quantity!r}"
        )
    if y_col is not None:
        wanted = str(y_col).strip().lower()
        for col in columns:
            if str(col).strip().lower() == wanted:
                return col
        raise YSelectionError(
            f"y_col {y_col!r} not found; available columns: {columns}"
        )
    if quantity is None or not rotation:
        return None
    wanted = str(quantity).lower()
    for col in columns:
        if flow_quantity_from_column(col) == wanted:
            return col
    raise YSelectionError(f"No {wanted} column found; available columns: {columns}")


def select_xy_columns(
    df: pd.DataFrame,
    test_mode: str,
    column_mappings: dict[str, ColumnMapping] | None = None,
    *,
    y_col: str | None = None,
    quantity: str | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Select x, y and optional y2 columns, honouring an explicit y selection.

    See :func:`_select_xy_columns_default` for the automatic choice;
    ``y_col``/``quantity`` (see :func:`resolve_y_selection`) override its y
    column and disable complex-modulus pairing.
    """
    x_sel, y_sel, y2_sel = _select_xy_columns_default(df, test_mode, column_mappings)
    chosen = resolve_y_selection(
        [str(c) for c in df.columns], y_col, quantity, rotation=test_mode == "rotation"
    )
    if chosen is not None:
        return x_sel, chosen, None
    return x_sel, y_sel, y2_sel


def _select_xy_columns_default(
    df: pd.DataFrame,
    test_mode: str,
    column_mappings: dict[str, ColumnMapping] | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Select x, y, and optional y2 columns for given test mode.

    For oscillation data with both G' and G'', returns both y columns
    for complex modulus construction.

    Args:
        df: DataFrame with canonical column names
        test_mode: Test mode for column selection
        column_mappings: Override default column mappings

    Returns:
        Tuple of (x_col, y_col, y2_col) where y2_col is None for non-complex data
    """
    logger.debug(
        "Selecting x/y columns",
        test_mode=test_mode,
        available_columns=list(df.columns),
    )

    if column_mappings is None:
        column_mappings = TRIOS_COLUMN_MAPPINGS

    columns = list(df.columns)
    columns_lower = [c.lower() for c in columns]

    # Get x candidates for this test mode
    x_candidates = []
    for _name, mapping in column_mappings.items():
        if mapping.is_x_candidate and test_mode in mapping.applicable_modes:
            for pattern in mapping.patterns:
                for i, col in enumerate(columns_lower):
                    if re.match(pattern, col, re.IGNORECASE):
                        x_candidates.append((mapping.priority, columns[i]))

    # Get y candidates for this test mode
    y_candidates = []
    for name, mapping in column_mappings.items():
        if mapping.is_y_candidate and test_mode in mapping.applicable_modes:
            for pattern in mapping.patterns:
                for i, col in enumerate(columns_lower):
                    if re.match(pattern, col, re.IGNORECASE):
                        y_candidates.append((mapping.priority, columns[i], name))

    # Sort by priority
    x_candidates.sort(key=lambda x: x[0])
    y_candidates.sort(key=lambda x: x[0])

    x_col = x_candidates[0][1] if x_candidates else None
    y_col = y_candidates[0][1] if y_candidates else None

    # Check for complex modulus case (oscillation with both G'/G'' or E'/E'')
    y2_col = None
    if test_mode == "oscillation":
        storage_col = None
        loss_col = None
        for _, col, name in y_candidates:
            if name == "storage_modulus":
                storage_col = col
            elif name == "loss_modulus":
                loss_col = col

        # Prefer shear (G'/G'')
        if storage_col and loss_col:
            y_col = storage_col
            y2_col = loss_col

        if y2_col is not None:
            logger.debug(
                "Selected complex modulus columns",
                x_col=x_col,
                y_col=y_col,
                y2_col=y2_col,
            )

    # Fallback: if test_mode didn't produce matches, try all modes
    if (x_col is None or y_col is None) and test_mode == "unknown":
        logger.debug("Trying all modes as fallback for unknown test_mode")
        for fallback_mode in ["relaxation", "creep", "oscillation", "rotation"]:
            fb_x = []
            for _name, mapping in column_mappings.items():
                if mapping.is_x_candidate and fallback_mode in mapping.applicable_modes:
                    for pattern in mapping.patterns:
                        for i, col in enumerate(columns_lower):
                            if re.match(pattern, col, re.IGNORECASE):
                                fb_x.append((mapping.priority, columns[i]))
            fb_y = []
            for _name, mapping in column_mappings.items():
                if mapping.is_y_candidate and fallback_mode in mapping.applicable_modes:
                    for pattern in mapping.patterns:
                        for i, col in enumerate(columns_lower):
                            if re.match(pattern, col, re.IGNORECASE):
                                fb_y.append((mapping.priority, columns[i], _name))
            fb_x.sort(key=lambda x: x[0])
            fb_y.sort(key=lambda x: x[0])
            if fb_x and fb_y:
                x_col = fb_x[0][1]
                y_col = fb_y[0][1]
                logger.debug(
                    "Fallback mode matched",
                    fallback_mode=fallback_mode,
                    x_col=x_col,
                    y_col=y_col,
                )
                break

    if x_col is None or y_col is None:
        logger.warning(
            f"Could not determine x/y columns for test mode '{test_mode}'. "
            f"Available columns: {columns}"
        )
    else:
        logger.debug(
            "Selected columns",
            x_col=x_col,
            y_col=y_col,
            y2_col=y2_col,
        )

    return x_col, y_col, y2_col


def convert_unit(
    values: np.ndarray,
    source_unit: str | None,
    target_unit: str,
    conversions: dict[str, tuple[str, float]] | None = None,
) -> tuple[np.ndarray, str]:
    """Convert values from source unit to target SI unit.

    Args:
        values: Array of values
        source_unit: Source unit string (may be None)
        target_unit: Target SI unit
        conversions: Override default unit conversions

    Returns:
        Tuple of (converted_values, actual_unit)
    """
    if conversions is None:
        conversions = TRIOS_UNIT_CONVERSIONS

    if source_unit is None or source_unit == "" or source_unit == target_unit:
        return values, target_unit

    # Look up conversion
    # IO-R6-004: Case-insensitive lookup to handle "HZ", "Rad/s", etc.
    source_key = source_unit.strip()
    if source_key not in conversions:
        # Try case-insensitive match
        source_lower = source_key.lower()
        for key in conversions:
            if key.lower() == source_lower:
                source_key = key
                break
    if source_key in conversions:
        converted_target, factor = conversions[source_key]
        # R6-IO-005: Strict equality (not `in`) — avoids "Pa" matching "Pa.s".
        # Case-insensitive source lookup above handles casing; target must match exactly.
        if converted_target == target_unit:
            logger.debug(
                "Converting units",
                source_unit=source_unit,
                target_unit=target_unit,
                factor=factor,
            )
            return values * factor, target_unit

    # No conversion found, return original
    logger.debug(
        "No unit conversion found",
        source_unit=source_unit,
        target_unit=target_unit,
    )
    return values, source_unit or target_unit


_COMMA_DECIMAL_RE = re.compile(r"^[+-]?\d+(?:\.\d{3})*,\d+(?:[eE][+-]?\d+)?$")
_DOT_DECIMAL_RE = re.compile(r"^[+-]?\d*\.\d+(?:[eE][+-]?\d+)?$")
_INT_RE = re.compile(r"^[+-]?\d+$")


def detect_decimal_separator(lines, delimiters: tuple[str, ...] = ("\t",)) -> str:
    """Return "," when numeric data rows use decimal commas and none use dots.

    Only rows with at least two numeric fields (split on a delimiter other
    than a comma) are considered, so metadata lines such as
    ``Fluid density<TAB>0.000`` cannot decide the locale. A comma delimiter
    cannot be told apart from a decimal comma and always gives ".".
    """
    n_comma = n_dot = 0
    for line in lines:
        for delim in delimiters:
            if delim == "," or delim not in line:
                continue
            fields = [f.strip() for f in line.split(delim)]
            c = sum(1 for f in fields if _COMMA_DECIMAL_RE.match(f))
            d = sum(1 for f in fields if _DOT_DECIMAL_RE.match(f))
            i = sum(1 for f in fields if _INT_RE.match(f))
            if c + d + i >= 2:
                n_comma += c
                n_dot += d
            break
    return "," if n_comma and not n_dot else "."


def to_si(values: np.ndarray, unit: str | None) -> tuple[np.ndarray, str | None]:
    """Convert *values* to the SI unit registered in TRIOS_UNIT_CONVERSIONS.

    Unknown or empty units are returned unchanged. Shared by every TRIOS reader
    so that equivalent exports (TXT, CSV, JSON, Excel) load the same SI values.
    """
    u = (unit or "").strip()
    entry = TRIOS_UNIT_CONVERSIONS.get(u) or next(
        (v for k, v in TRIOS_UNIT_CONVERSIONS.items() if k.lower() == u.lower()),
        None,
    )
    if entry is None:
        return values, unit
    return convert_unit(values, u, entry[0])


_STEP_NAME_PATTERN = re.compile(
    r"step|segment|interval|block|run|sequence", re.IGNORECASE
)


def detect_step_column(
    df: pd.DataFrame,
    candidates: list[str] | None = None,
) -> str | None:
    """Find step/segment column in DataFrame.

    Args:
        df: DataFrame to search
        candidates: Override default step column candidates

    Returns:
        Column name if found, None otherwise
    """
    if candidates is None:
        candidates = STEP_COLUMN_CANDIDATES

    # Priority 1: exact candidate name match + integer-dtype check
    for col in df.columns:
        col_lower = col.lower().strip()
        for candidate in candidates:
            if candidate in col_lower:
                if pd.api.types.is_integer_dtype(df[col]):
                    return col

    # Priority 2: name-pattern guard to prevent false positives from the
    # broad `nunique() < 20` heuristic on arbitrary low-cardinality columns.
    for col in df.columns:
        if _STEP_NAME_PATTERN.search(str(col)) and df[col].nunique() < 20:
            return col

    return None


def split_by_step(
    df: pd.DataFrame,
    step_col: str,
) -> list[pd.DataFrame]:
    """Split DataFrame into per-step DataFrames.

    Args:
        df: DataFrame with step column
        step_col: Name of step column

    Returns:
        List of DataFrames, one per step value
    """
    return [group.copy() for _, group in df.groupby(step_col, sort=False)]


def construct_complex_modulus(
    g_prime: np.ndarray,
    g_double_prime: np.ndarray,
) -> np.ndarray:
    """Construct complex modulus G* = G' + i*G''.

    Args:
        g_prime: Storage modulus array
        g_double_prime: Loss modulus array

    Returns:
        Complex array representing G*

    Raises:
        ValueError: If arrays have different shapes
    """
    g_prime = np.asarray(g_prime, dtype=np.float64)
    g_double_prime = np.asarray(g_double_prime, dtype=np.float64)

    if g_prime.shape != g_double_prime.shape:
        raise ValueError(
            f"G' and G'' arrays must have the same shape. "
            f"Got G'.shape={g_prime.shape}, G''.shape={g_double_prime.shape}"
        )

    return g_prime + 1j * g_double_prime


def segment_to_rheodata(
    segment: DataSegment,
    validate: bool = True,
) -> RheoData:
    """Convert DataSegment to RheoData.

    Args:
        segment: Processed data segment
        validate: Validate RheoData on creation

    Returns:
        RheoData object ready for analysis
    """
    # Determine domain from test mode
    domain_map = {
        "oscillation": "frequency",
        "creep": "time",
        "relaxation": "time",
        "rotation": "time",
        "unknown": "time",
    }
    domain = domain_map.get(segment.test_mode, "time")

    # Build metadata
    metadata = segment.metadata.copy()
    metadata["test_mode"] = segment.test_mode
    metadata["x_column"] = segment.x_column
    metadata["y_column"] = segment.y_column
    metadata["is_complex"] = segment.is_complex

    # Guard: TRIOS metadata headers ("Geometry name"/"Geometry type") are
    # extracted by the format-specific parsers but the generic column-name
    # patterns in TRIOS_COLUMN_MAPPINGS can't see them, so a tensile/bending/
    # compression DMA run would otherwise pass through undetected. Reuse the
    # same guard the generic csv_reader.py/excel_reader.py path applies.
    geometry_text = " ".join(
        str(metadata[key]) for key in ("geometry", "geometry_type") if metadata.get(key)
    )
    if geometry_text:
        check_tensile_guard([geometry_text], source="TRIOS geometry metadata")

    # Normalize temperature metadata to Kelvin (preserve original as temperature_celsius)
    if "temperature" in metadata:
        raw_temp = metadata["temperature"]
        # May be a string like "25.0 °C", "25.0", or already a float in K
        if isinstance(raw_temp, str):
            # Try to extract numeric value and unit. Accept both '.' and ','
            # as the decimal separator -- EU-locale TRIOS exports (see
            # TRIOSFile.decimal_separator) write e.g. "25,0 °C".
            temp_match = re.match(r"^\s*(-?\d+[.,]?\d*)\s*(°C|°F|C|F|K)?\s*$", raw_temp)
            if temp_match:
                numeric_val = float(temp_match.group(1).replace(",", "."))
                unit_str = (temp_match.group(2) or "C").strip()
                try:
                    converted = normalize_temperature(numeric_val, unit_str)
                    if unit_str.upper() in ("C", "°C"):
                        metadata["temperature_celsius"] = numeric_val
                    metadata["temperature"] = converted
                except ValueError as e:
                    logger.warning(
                        "Could not convert temperature unit '%s': %s",
                        unit_str,
                        e,
                    )
                    # Store raw numeric value so downstream code doesn't fail on a string
                    metadata["temperature"] = numeric_val
        elif isinstance(raw_temp, (int, float)):
            # Numeric value without unit — assume Celsius for TRIOS files
            try:
                metadata["temperature_celsius"] = float(raw_temp)
                metadata["temperature"] = normalize_temperature(float(raw_temp), "C")
            except (TypeError, ValueError):
                pass

    if segment.auxiliary_columns:
        metadata["auxiliary_columns"] = {
            name: arr.tolist() for name, arr in segment.auxiliary_columns.items()
        }

    return RheoData(
        x=segment.x_data,
        y=segment.y_data,
        x_units=segment.x_units,
        y_units=segment.y_units,
        domain=domain,
        initial_test_mode=segment.test_mode,
        metadata=metadata,
        validate=validate,
    )
