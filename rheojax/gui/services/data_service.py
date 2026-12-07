"""
Data Service
===========

Service for loading, validating, and managing rheological data.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rheojax.core.data import RheoData
from rheojax.io import auto_load
from rheojax.io.readers._utils import normalize_temperature
from rheojax.io.readers.csv_reader import detect_csv_delimiter
from rheojax.logging import get_logger

logger = get_logger(__name__)

# A "/" followed by a modulus: "G''/G'", not the unit slash of "G''/GPa".
_QUOTIENT = re.compile(
    r"/[\s(\[|]*(?:[ge](?:['\"*\u2032\u2033\u201d]|[-_]?(?:stor|loss|prime|double)"
    r"|pp?(?![a-z]))|(?:storage|loss)(?![a-z]))",
    re.IGNORECASE,
)


def is_quotient_header(name: str) -> bool:
    """True for a ratio of moduli, which must not be guessed as a modulus."""
    return _QUOTIENT.search(str(name)) is not None


class DataService:
    """Service for rheological data operations.

    Features:
        - Multi-format data loading (TRIOS, CSV, Excel, Anton Paar)
        - Data validation and quality checks
        - Test mode auto-detection
        - Data preprocessing and filtering
        - Column mapping suggestions

    Example
    -------
    >>> service = DataService()
    >>> rheo_data = service.load_file('data.csv', x_col='time', y_col='stress')
    >>> test_mode = service.detect_test_mode(rheo_data)
    >>> warnings = service.validate_data(rheo_data)
    """

    def __init__(self) -> None:
        """Initialize data service."""
        logger.debug("Initializing DataService")
        self._supported_formats = [
            ".csv",
            ".txt",
            ".xlsx",
            ".xls",
            ".dat",
            ".tri",
            ".json",
            ".tsv",
        ]
        logger.debug(
            "DataService initialized",
            supported_formats=self._supported_formats,
        )

    def to_rheo_data(self, dataset: Any) -> RheoData:
        """Convert a DatasetState to a RheoData object.

        Combines y_data and y2_data into complex G* for oscillation data.

        Parameters
        ----------
        dataset : DatasetState
            Dataset state from the store

        Returns
        -------
        RheoData
            Converted data object
        """
        x = np.asarray(dataset.x_data) if dataset.x_data is not None else None
        y = np.asarray(dataset.y_data) if dataset.y_data is not None else None

        # Combine G' + iG'' for oscillation data — only if y is not already
        # complex (readers return complex y when they detect a modulus pair,
        # so combining again would double-count G'').  F-IO-R3-001.
        if dataset.y2_data is not None and y is not None and not np.iscomplexobj(y):
            y2 = np.asarray(dataset.y2_data)
            if np.any(y2 < 0):
                logger.warning(
                    "Negative loss modulus values detected — sign convention may be inverted. "
                    "Some data formats store -G''. Consider flipping the sign.",
                    n_negative=int(np.sum(y2 < 0)),
                    total=len(y2),
                )
            y = y + 1j * y2

        # Determine domain from test_mode
        test_mode = dataset.test_mode if dataset.test_mode is not None else "unknown"
        domain = "frequency" if test_mode == "oscillation" else "time"

        metadata = dict(dataset.metadata) if dataset.metadata else {}
        metadata.setdefault("test_mode", test_mode)

        return RheoData(
            x=x,
            y=y,
            domain=domain,
            initial_test_mode=test_mode,
            metadata=metadata,
            validate=True,
        )

    def load_file(
        self,
        file_path: str | Path,
        x_col: str | None = None,
        y_col: str | None = None,
        y2_col: str | None = None,
        test_mode: str | None = None,
        temp_col: str | None = None,
        **kwargs: Any,
    ) -> RheoData:
        """Load data from file using rheojax.io.auto_load.

        Parameters
        ----------
        file_path : str | Path
            Path to data file
        x_col : str, optional
            X-axis column name (for CSV/Excel files)
        y_col : str, optional
            Y-axis column name (for CSV/Excel files)
        y2_col : str, optional
            Secondary Y-axis column name (e.g., G'' for oscillatory data)
        test_mode : str, optional
            Test mode ('relaxation', 'creep', 'oscillation', 'flow')
        temp_col : str, optional
            Column name holding a scalar temperature value, injected into
            metadata["temperature"] if the reader didn't already populate it
            (mirrors load_file_multi's identical handling).
        **kwargs
            Additional loader arguments

        Returns
        -------
        RheoData
            Loaded rheological data

        Raises
        ------
        FileNotFoundError
            If file does not exist
        ValueError
            If file format is unsupported or data is invalid
        """
        logger.debug(
            "load_file called",
            file_path=str(file_path),
            x_col=x_col,
            y_col=y_col,
            y2_col=y2_col,
            test_mode=test_mode,
        )
        file_path = Path(file_path)
        logger.info("Loading data", filepath=str(file_path))

        if not file_path.exists():
            logger.error("File not found", filepath=str(file_path))
            raise FileNotFoundError(f"File not found: {file_path}")

        if file_path.suffix.lower() not in self._supported_formats:
            logger.error(
                "Unsupported file format",
                filepath=str(file_path),
                suffix=file_path.suffix,
                supported_formats=self._supported_formats,
            )
            raise ValueError(
                f"Unsupported file format: {file_path.suffix}. "
                f"Supported formats: {', '.join(self._supported_formats)}"
            )

        try:
            # Use auto_load to detect format and load
            if x_col and y_col:
                kwargs["x_col"] = x_col
                kwargs["y_col"] = y_col
            if y2_col:
                kwargs["y2_col"] = y2_col
            # Forward test_mode so readers can use it as a column-selection
            # hint (e.g. TRIOS select_xy_columns).  F-IO-R4-003.
            if test_mode is not None:
                kwargs.setdefault("test_mode", test_mode)

            logger.debug("Calling auto_load", filepath=str(file_path), kwargs=kwargs)
            data = auto_load(str(file_path), **kwargs)

            # Ensure we have a single RheoData
            if isinstance(data, list):
                # Multi-segment file (e.g. TRIOS) — return first segment
                if not data:
                    raise ValueError(f"No data segments loaded from {file_path}")
                if len(data) > 1:
                    logger.info(
                        "Multi-segment file: returning first segment. "
                        "Use load_file_multi() to get all segments.",
                        filepath=str(file_path),
                        num_segments=len(data),
                    )
                data = data[0]

            if not isinstance(data, RheoData):
                # Convert to RheoData if needed
                if hasattr(data, "x") and hasattr(data, "y"):
                    logger.debug("Converting loaded data to RheoData")
                    data = RheoData(x=data.x, y=data.y)
                else:
                    logger.error(
                        "Failed to load data as RheoData",
                        filepath=str(file_path),
                        data_type=type(data).__name__,
                    )
                    raise ValueError("Failed to load data as RheoData")

            # Set test mode if provided
            if test_mode is not None:
                data.metadata["test_mode"] = test_mode
                logger.debug("Test mode set", test_mode=test_mode)

            # Light unit conversions for common CSV/Excel cases
            data = self._convert_units(data)

            # Inject temperature from the user-selected column when the
            # readers did not already populate metadata["temperature"]
            # (mirrors load_file_multi's identical handling), else fall back
            # to extracting it from the filename.
            if temp_col is not None:
                temp_value = self._extract_scalar_temperature(file_path, temp_col)
                if temp_value is not None:
                    if "temperature" not in (data.metadata or {}):
                        data.metadata["temperature"] = temp_value
                    logger.debug(
                        "Temperature injected from column",
                        temp_col=temp_col,
                        temp_value=temp_value,
                    )
                else:
                    logger.warning(
                        "temp_col specified but no valid temperature found in file",
                        temp_col=temp_col,
                        file_path=str(file_path),
                    )
            elif "temperature" not in (data.metadata or {}):
                temp_from_name = self._extract_temperature_from_filename(file_path)
                if temp_from_name is not None:
                    data.metadata["temperature"] = temp_from_name

            n_records = len(data.x)
            logger.info(
                "Data loaded",
                filepath=str(file_path),
                n_records=n_records,
            )
            y_for_stats = np.abs(data.y) if np.iscomplexobj(data.y) else data.y
            logger.debug(
                "load_file completed",
                filepath=str(file_path),
                n_records=n_records,
                x_range=(float(np.min(data.x)), float(np.max(data.x))),
                y_range=(float(np.min(y_for_stats)), float(np.max(y_for_stats))),
            )
            return data

        except FileNotFoundError:
            raise
        except ValueError:
            raise
        except Exception as e:
            logger.error(
                "Failed to load file",
                filepath=str(file_path),
                error=str(e),
                exc_info=True,
            )
            raise ValueError(f"Failed to load file: {e}") from e

    def load_file_multi(
        self,
        file_path: str | Path,
        x_col: str | None = None,
        y_col: str | None = None,
        y2_col: str | None = None,
        test_mode: str | None = None,
        temp_col: str | None = None,
        **kwargs: Any,
    ) -> list[RheoData]:
        """Load data from file, returning all segments.

        Like :meth:`load_file` but always returns a list, which is
        needed for TRIOS multi-segment files.

        Parameters
        ----------
        file_path : str | Path
            Path to data file
        x_col, y_col, y2_col : str, optional
            Column names for CSV/Excel files
        test_mode : str, optional
            Test mode override
        temp_col : str, optional
            Column name containing the temperature for this dataset.
            The median value of that column is stored as
            ``metadata["temperature"]`` (in whatever units the column
            uses, typically °C or K).  Datasets that already carry a
            ``"temperature"`` key in their metadata are left unchanged.
        **kwargs
            Additional loader arguments

        Returns
        -------
        list[RheoData]
            One or more loaded datasets
        """
        file_path = Path(file_path)
        logger.debug("load_file_multi called", file_path=str(file_path))

        if x_col and y_col:
            kwargs["x_col"] = x_col
            kwargs["y_col"] = y_col
        if y2_col:
            kwargs["y2_col"] = y2_col
        if test_mode is not None:
            kwargs.setdefault("test_mode", test_mode)

        data = auto_load(str(file_path), **kwargs)

        # Normalise to list
        datasets: list[RheoData] = data if isinstance(data, list) else [data]

        result: list[RheoData] = []
        for ds in datasets:
            if not isinstance(ds, RheoData):
                if hasattr(ds, "x") and hasattr(ds, "y"):
                    ds = RheoData(x=ds.x, y=ds.y)
                else:
                    continue

            if test_mode is not None:
                ds.metadata["test_mode"] = test_mode

            ds = self._convert_units(ds)
            result.append(ds)

        if not result:
            raise ValueError(f"No valid data segments loaded from {file_path}")

        # Inject temperature from the user-selected column when the readers
        # did not already populate metadata["temperature"] (e.g. plain CSV
        # files that lack a TRIOS step-name header).
        if temp_col is not None:
            temp_value = self._extract_scalar_temperature(file_path, temp_col)
            if temp_value is not None:
                for ds in result:
                    if "temperature" not in (ds.metadata or {}):
                        ds.metadata["temperature"] = temp_value
                logger.debug(
                    "Temperature injected from column",
                    temp_col=temp_col,
                    temp_value=temp_value,
                    num_datasets=len(result),
                )
            else:
                logger.warning(
                    "temp_col specified but no valid temperature found in file",
                    temp_col=temp_col,
                    file_path=str(file_path),
                )

        # Fallback: extract temperature from filename when no temp_col was
        # specified and metadata still lacks temperature (e.g. foam_dma_-5C.csv).
        if temp_col is None:
            for ds in result:
                if "temperature" not in (ds.metadata or {}):
                    temp_from_name = self._extract_temperature_from_filename(file_path)
                    if temp_from_name is not None:
                        ds.metadata["temperature"] = temp_from_name

        logger.info(
            "Data loaded (multi)",
            filepath=str(file_path),
            num_segments=len(result),
        )
        return result

    def preview_file(
        self, file_path: str | Path, max_rows: int = 100
    ) -> dict[str, Any]:
        """Return a lightweight preview of a data file.

        The preview keeps parsing simple to avoid the heavier auto_load path and
        trims rows to keep UI rendering responsive.
        """
        logger.debug(
            "preview_file called",
            file_path=str(file_path),
            max_rows=max_rows,
        )

        file_path = Path(file_path)
        if not file_path.exists():
            logger.error("File not found for preview", filepath=str(file_path))
            raise FileNotFoundError(f"File not found: {file_path}")

        suffix = file_path.suffix.lower()
        data: list[list[Any]]
        headers: list[str]
        metadata: dict[str, Any] = {}

        try:
            if suffix in {".csv", ".txt", ".dat"}:
                logger.debug("Previewing CSV/text file", filepath=str(file_path))
                delimiter = detect_csv_delimiter(file_path)
                df = pd.read_csv(file_path, sep=delimiter, nrows=max_rows)
                headers = [str(col) for col in df.columns]
                data = df.fillna("").values.tolist()
                metadata["rows"] = len(df.index)
                metadata["columns"] = len(df.columns)
            elif suffix in {".xlsx", ".xls"}:
                logger.debug("Previewing Excel file", filepath=str(file_path))
                df = pd.read_excel(file_path, nrows=max_rows)
                headers = [str(col) for col in df.columns]
                data = df.fillna("").values.tolist()
                metadata["rows"] = len(df.index)
                metadata["columns"] = len(df.columns)
            else:
                # Fallback: use auto_load and build a simple table from RheoData
                logger.debug(
                    "Previewing via auto_load fallback",
                    filepath=str(file_path),
                )
                data_obj = auto_load(str(file_path))
                # auto_load may return a list for multi-segment files (F-IO-R4-005)
                if isinstance(data_obj, list):
                    data_obj = data_obj[0] if data_obj else None
                if not isinstance(data_obj, RheoData):
                    logger.error(
                        "Unsupported preview format",
                        filepath=str(file_path),
                        data_type=type(data_obj).__name__ if data_obj else "None",
                    )
                    raise ValueError("Unsupported preview format")

                headers = ["x", "y"]
                rows = min(max_rows, len(data_obj.x))
                y_arr = np.asarray(data_obj.y)
                # RheoData stores complex modulus as G'+iG'' in y
                # (no separate .y2 attribute).  F-IO-R4-006.
                if np.iscomplexobj(y_arr):
                    headers.append("y2")
                    data = [
                        [
                            data_obj.x[i],
                            float(np.real(y_arr[i])),
                            float(np.imag(y_arr[i])),
                        ]
                        for i in range(rows)
                    ]
                else:
                    data = [[data_obj.x[i], data_obj.y[i]] for i in range(rows)]

                metadata.update({"rows": len(data_obj.x), "columns": len(headers)})

            logger.debug(
                "preview_file completed",
                filepath=str(file_path),
                n_headers=len(headers),
                n_rows=len(data),
            )
            return {"data": data, "headers": headers, "metadata": metadata}

        except Exception as e:
            logger.error(
                "Failed to preview file",
                filepath=str(file_path),
                error=str(e),
                exc_info=True,
            )
            raise

    def _convert_units(self, data: RheoData) -> RheoData:
        """Convert common units to canonical values.

        - Frequency: Hz -> rad/s
        - Time: ms/min -> s
        - Modulus: kPa/MPa -> Pa
        """
        logger.debug(
            "_convert_units called",
            x_units=data.x_units,
            y_units=data.y_units,
        )

        x_units = (data.x_units or "").lower()
        y_units = (data.y_units or "").lower()

        x = np.asarray(data.x)
        y = np.asarray(data.y)

        x_converted = False
        y_converted = False
        original_x_units = x_units
        original_y_units = y_units

        if x_units == "hz":
            x = x * 2 * np.pi
            x_units = "rad/s"
            x_converted = True
        elif x_units == "ms":
            x = x / 1000.0
            x_units = "s"
            x_converted = True
        elif x_units in ("min", "mins", "minutes"):
            x = x * 60.0
            x_units = "s"
            x_converted = True

        if y_units == "kpa":
            y = y * 1e3
            y_units = "pa"
            y_converted = True
        elif y_units == "mpa":
            y = y * 1e6
            y_units = "pa"
            y_converted = True

        if x_converted:
            logger.debug(
                "X-axis units converted",
                from_units=original_x_units,
                to_units=x_units,
            )
        if y_converted:
            logger.debug(
                "Y-axis units converted",
                from_units=original_y_units,
                to_units=y_units,
            )

        logger.debug("_convert_units completed")
        metadata = dict(data.metadata)

        return RheoData(
            x=x,
            y=y,
            x_units=x_units or None,
            y_units=y_units or None,
            domain=data.domain,
            metadata=metadata,
            initial_test_mode=metadata.get("test_mode"),
            validate=True,
        )

    def detect_test_mode(self, data: RheoData) -> str:
        """Auto-detect test mode from data characteristics.

        Analyzes column names, data ranges, and characteristics to determine
        the most likely test mode.

        Detection priority: oscillation > flow > creep > relaxation > unknown
        Each check is exclusive — first match wins.

        Detailed priority order:
        1. Explicit metadata
        2. Domain indicator (frequency -> oscillation)
        3. Complex data (oscillation)
        4. Flow: strong negative log-log correlation (< -0.7) spanning >= 1.5
           decades AND (not monotonically decreasing OR true power-law with
           log-spaced x).  Checked before relaxation/creep because shear-
           thinning flow curves are monotonically decreasing and would
           otherwise be misclassified.
        5. Relaxation: y monotonically decreasing (>= 95%) AND x >= 0 AND
           NOT already matched as flow.
        6. Creep: y monotonically increasing (>= 95%) AND x >= 0.
        7. Log-spaced x-axis (oscillation frequency sweep) AND y not
           monotonically decreasing.

        Parameters
        ----------
        data : RheoData
            Rheological data

        Returns
        -------
        str
            Test mode ('relaxation', 'creep', 'oscillation', 'flow', 'unknown')
        """
        logger.debug("detect_test_mode called", n_points=len(data.x))

        # Check metadata first
        if data.metadata and "test_mode" in data.metadata:
            mode = data.metadata["test_mode"]
            logger.debug("Test mode found in metadata", test_mode=mode)
            return mode

        # Check domain
        if data.domain == "frequency":
            logger.debug("Detected oscillation from domain=frequency")
            return "oscillation"

        # Analyze data characteristics
        x = np.asarray(data.x)
        y = np.asarray(data.y)

        # Check for complex data (oscillation)
        if np.iscomplexobj(y):
            logger.debug("Detected oscillation from complex y-data")
            return "oscillation"

        # The trend tests below read y against increasing x; a file exported
        # high-to-low (descending time or frequency) must classify like its
        # ascending twin, so order by x first.
        if x.ndim == 1 and y.ndim == 1 and len(x) == len(y) and len(x) > 1:
            order = np.argsort(x, kind="stable")
            x, y = x[order], y[order]

        # Get basic statistics
        x_min, x_max = np.min(x), np.max(x)

        # Check y-axis trends FIRST (before flow detection)
        # This prevents exponential decay from being misclassified as flow
        y_diff = np.diff(y)

        # Flow: shear rate vs viscosity/stress (power-law relationship)
        # Check BEFORE monotonic tests because shear-thinning flow curves
        # are monotonically decreasing and would otherwise be misclassified
        # as relaxation.  Flow data has *positive* x (shear rate) in a
        # power-law relationship across several decades.
        if x_min > 0 and len(x) > 5:
            try:
                mask = (x > 0) & (y > 0)
                if np.sum(mask) > 5:
                    log_x = np.log10(x[mask])
                    log_y = np.log10(y[mask])
                    # Suppress RuntimeWarning when y is constant (zero
                    # variance → division by zero in corrcoef).  The
                    # resulting NaN correctly skips the flow branch.
                    with np.errstate(divide="ignore", invalid="ignore"):
                        correlation = np.corrcoef(log_x, log_y)[0, 1]
                    x_decades = log_x.max() - log_x.min()

                    # Guard: distinguish flow (shear-thinning power law)
                    # from relaxation (exponential decay) and creep.
                    # Key discriminators (F-IO-R5):
                    #   1. X-spacing: flow uses log-spaced shear rates (CV<0.3),
                    #      relaxation/creep uses linearly-spaced time (CV>1)
                    #   2. Log-log linearity: power law |corr|>0.98,
                    #      exponential |corr|≈0.84
                    y_diff_local = np.diff(y[mask])
                    is_mostly_decreasing = len(y_diff_local) > 0 and np.sum(
                        y_diff_local <= 0
                    ) >= 0.9 * len(y_diff_local)

                    # Detect log-spaced x (typical for shear-rate sweeps)
                    log_diffs = np.diff(log_x)
                    is_log_spaced = len(log_diffs) > 2 and (
                        np.std(log_diffs) / (np.mean(np.abs(log_diffs)) + 1e-10) < 0.3
                    )

                    # True power law: perfectly linear in log-log space
                    is_true_power_law = abs(correlation) > 0.98

                    # Primary check: strong negative log-log correlation
                    # spanning at least 1.5 decades.
                    # If data is monotonically decreasing, require BOTH
                    # true power-law linearity AND log-spaced x to
                    # distinguish from exponential relaxation.
                    if (
                        correlation < -0.7
                        and x_decades >= 1.5
                        and (
                            not is_mostly_decreasing
                            or (is_true_power_law and is_log_spaced)
                        )
                    ):
                        logger.debug(
                            "Detected flow: power-law correlation",
                            correlation=float(correlation),
                            x_decades=float(x_decades),
                        )
                        return "flow_curve"

                    # Secondary check: wide shear-rate range (≥3 decades)
                    # with log-spaced x and weakly negative correlation.
                    # Require log-spaced x to exclude linearly-spaced
                    # time-domain data (relaxation/creep).
                    # GUI-IO-018: Also exclude monotonically decreasing data
                    # (e.g. log-spaced relaxation experiments) which satisfies
                    # the wide-range log-spaced criteria but is NOT a flow
                    # curve.  If data is monotonically decreasing we do NOT
                    # apply this secondary flow promotion.
                    if (
                        x_decades >= 3.0
                        and np.all(y[mask] > 0)
                        and np.all(x[mask] > 0)
                        and is_log_spaced
                        and correlation < 0.5
                        and not is_mostly_decreasing
                    ):
                        logger.debug(
                            "Detected flow: wide shear-rate range (>=3 decades)",
                            x_decades=float(x_decades),
                        )
                        return "flow_curve"
            except Exception as exc:
                logger.debug(
                    "Flow detection failed on log-log correlation",
                    error=str(exc),
                )

        # Relaxation: decreasing modulus over time (mostly monotonically decreasing)
        # Typical: G(t) = G0 * exp(-t/tau)
        # Allow up to 5% non-monotonic points for noise tolerance
        if len(y) > 3 and np.sum(y_diff <= 0) >= 0.95 * len(y_diff):
            if x_min >= 0:  # Time-like x-axis (non-negative)
                # Additional check: y values should span significant range
                y_range_ratio = np.max(y) / (np.min(y) + 1e-10)
                if y_range_ratio > 2:  # At least 2x decay
                    logger.debug(
                        "Detected relaxation: monotonic decrease",
                        y_range_ratio=float(y_range_ratio),
                    )
                    return "relaxation"

        # Creep: increasing compliance/strain over time (mostly monotonically increasing)
        # Typical: J(t) = J0 * (1 - exp(-t/tau))
        # Allow up to 5% non-monotonic points for noise tolerance
        if len(y) > 3 and np.sum(y_diff >= 0) >= 0.95 * len(y_diff):
            if x_min >= 0:  # Time-like x-axis (non-negative)
                # Additional check: y values should show significant growth
                y_range_ratio = np.max(y) / (np.min(y) + 1e-10)
                if y_range_ratio > 1.5:  # At least 50% growth
                    logger.debug(
                        "Detected creep: monotonic increase",
                        y_range_ratio=float(y_range_ratio),
                    )
                    return "creep"

        # Oscillation: frequency sweep with log-spaced x-axis
        # x_min threshold relaxed to 1e-6 for sub-mHz DMA data.  F-IO-R4-008.
        if x_min > 1e-6 and x_max < 1e6:
            if len(x) > 10:
                # Check if logarithmically spaced (typical for frequency sweeps)
                try:
                    log_x = np.log10(x[x > 0])
                    if len(log_x) > 5:
                        log_spacing = np.diff(log_x)
                        if np.std(log_spacing) < 0.3:  # Uniform in log space
                            # GUI-IO-018: Guard against misclassifying log-spaced
                            # relaxation data as oscillation. Monotonically
                            # decreasing y with >80% of diffs negative strongly
                            # indicates relaxation even when x is log-spaced.
                            y_real_check = np.real(y) if np.iscomplexobj(y) else y
                            y_diffs_check = np.diff(y_real_check)
                            if len(y_diffs_check) > 2 and np.sum(
                                y_diffs_check < 0
                            ) > 0.8 * len(y_diffs_check):
                                logger.debug(
                                    "Skipping oscillation: log-spaced x but y "
                                    "is monotonically decreasing (likely relaxation)"
                                )
                            else:
                                logger.debug("Detected oscillation: log-spaced x-axis")
                                return "oscillation"
                except Exception as exc:
                    logger.debug("Oscillation detection failed", error=str(exc))

        logger.warning("Could not auto-detect test mode, defaulting to 'unknown'")
        return "unknown"

    def validate_data(self, data: RheoData) -> list[str]:
        """Validate data quality and characteristics.

        Parameters
        ----------
        data : RheoData
            Rheological data

        Returns
        -------
        list[str]
            List of validation warnings/errors
        """
        logger.debug("validate_data called", n_points=len(data.x))
        warnings = []

        x = np.asarray(data.x)
        y = np.asarray(data.y)

        is_complex = np.iscomplexobj(y)
        y_real = np.real(y) if is_complex else y
        y_abs = np.abs(y) if is_complex else y

        # Check for NaN or Inf
        if np.any(~np.isfinite(x)):
            warnings.append("X-axis contains NaN or Inf values")
        if is_complex:
            if np.any(~np.isfinite(y_real)) or np.any(~np.isfinite(np.imag(y))):
                warnings.append("Y-axis contains NaN or Inf values")
        else:
            if np.any(~np.isfinite(y)):
                warnings.append("Y-axis contains NaN or Inf values")

        # Check for negative values where inappropriate (not meaningful for complex)
        if np.any(x < 0):
            warnings.append("X-axis contains negative values (check if appropriate)")
        if not is_complex and np.any(y < 0):
            warnings.append("Y-axis contains negative values (check if appropriate)")

        # Check for sufficient data points
        if len(x) < 5:
            warnings.append(
                f"Insufficient data points: {len(x)} (recommend at least 5)"
            )

        # Check for duplicates
        if len(np.unique(x)) < len(x):
            warnings.append("X-axis contains duplicate values")

        # Check for zero values (can cause log issues; not meaningful for complex)
        if np.any(x == 0):
            warnings.append(
                "X-axis contains zero values (may cause issues with log plots)"
            )
        if not is_complex and np.any(y == 0):
            warnings.append(
                "Y-axis contains zero values (may cause issues with log plots)"
            )

        # Check data range (use magnitude for complex)
        x_range = np.ptp(x)
        y_range = np.ptp(y_abs)

        if x_range == 0:
            warnings.append("X-axis has no variation (constant values)")
        if y_range == 0:
            warnings.append("Y-axis has no variation (constant values)")

        # Check for outliers (simple IQR method; not meaningful for complex)
        if not is_complex and len(y) > 4:
            q1, q3 = np.percentile(y, [25, 75])
            iqr = q3 - q1
            if iqr > 0:
                outliers = np.sum((y < q1 - 3 * iqr) | (y > q3 + 3 * iqr))
                if outliers > 0:
                    warnings.append(f"Detected {outliers} potential outliers")

        # Check for monotonicity (sometimes required)
        if not np.all(np.diff(x) > 0):
            warnings.append("X-axis is not monotonically increasing")

        logger.debug(
            "validate_data completed",
            n_warnings=len(warnings),
            warnings=warnings,
        )
        return warnings

    def get_column_suggestions(self, file_path: Path) -> dict[str, list[str]]:
        """Suggest column mappings based on file headers.

        Parameters
        ----------
        file_path : Path
            Path to data file

        Returns
        -------
        dict
            Dictionary with 'x_suggestions', 'y_suggestions', and 'y2_suggestions' lists
        """
        logger.debug("get_column_suggestions called", filepath=str(file_path))
        import pandas as pd

        suggestions = {"x_suggestions": [], "y_suggestions": [], "y2_suggestions": []}

        def normalize_col(col: str) -> str:
            """Normalize column name for pattern matching."""
            # Convert to lowercase, remove underscores/spaces, handle primes
            normalized = col.lower()
            normalized = normalized.replace("_", "").replace(" ", "").replace("-", "")
            normalized = (
                normalized.replace("\u2033", "''")
                .replace("\u2032", "'")
                .replace('"', "''")
            )
            # Handle prime notation: G' -> gprime, G'' -> gdoubleprime
            normalized = normalized.replace("''", "doubleprime").replace("'", "prime")
            return normalized

        def matches_pattern(
            col: str, patterns: list[str], exclude_patterns: list[str] | None = None
        ) -> bool:
            """Check if column matches any pattern (with word boundaries for short patterns)."""
            col_norm = normalize_col(col)
            col_lower = col.lower()

            # Check exclusions first
            if exclude_patterns:
                for excl in exclude_patterns:
                    if excl in col_norm:
                        return False

            for pattern in patterns:
                pattern_norm = pattern.lower().replace("_", "").replace(" ", "")
                # For very short patterns (1-2 chars), use word boundary matching
                if len(pattern) <= 2:
                    # Match at word boundaries or start/end
                    if re.search(
                        rf"(^|[^a-z]){re.escape(pattern_norm)}($|[^a-z])", col_lower
                    ):
                        return True
                else:
                    # For longer patterns, substring match is fine
                    if pattern_norm in col_norm:
                        return True
            return False

        try:
            # Try to read first few rows
            if file_path.suffix.lower() in [".csv", ".txt", ".dat"]:
                delimiter = detect_csv_delimiter(file_path)
                df = pd.read_csv(file_path, sep=delimiter, nrows=5)
            elif file_path.suffix.lower() in [".xlsx", ".xls"]:
                df = pd.read_excel(file_path, nrows=5)
            else:
                logger.debug(
                    "get_column_suggestions: unsupported format",
                    filepath=str(file_path),
                )
                return suggestions

            columns = df.columns.tolist()
            logger.debug(
                "Read column headers",
                filepath=str(file_path),
                columns=columns,
            )

            # X-axis patterns (frequency, time, rate)
            # Exclude temperature which contains 't'.
            # Exclude matching uses substring check intentionally — compound names
            # like "frequency_temperature" ARE temperature columns and should be
            # excluded from X-axis candidates.
            x_patterns = [
                "time",
                "freq",
                "frequency",
                "omega",
                "angular",
                "shear_rate",
                "shearrate",
                "rate",
                "strain",
                "rad/s",
                "hz",
            ]
            x_exclude = ["temp", "temperature"]

            # Y-axis patterns (storage modulus, stress, viscosity)
            # Exclude loss modulus patterns
            y_patterns = [
                "stress",
                "modulus",
                "gprime",
                "g_prime",
                "g'",
                "gp",
                "storage",
                "viscosity",
                "eta",
                "compliance",
                "j",
            ]
            y_exclude = ["doubleprime", "loss", "g''", "gpp", "gdouble"]

            # Y2-axis patterns (loss modulus G'')
            y2_patterns = [
                "gdoubleprime",
                "g_double_prime",
                "g''",
                "gpp",
                "gdouble",
                "edoubleprime",
                "lossmodulus",
            ]

            # Match columns to patterns
            for col in columns:
                # Check X patterns (exclude temperature)
                if matches_pattern(col, x_patterns, x_exclude):
                    if col not in suggestions["x_suggestions"]:
                        suggestions["x_suggestions"].append(col)
                    continue  # Don't check Y patterns if matched X

                if is_quotient_header(col):
                    continue  # a ratio, not a modulus

                # Check Y2 patterns first (more specific than Y)
                # "epp" needs boundaries: it is a substring of e.g. "step p...".
                if matches_pattern(col, y2_patterns) or re.search(
                    r"(?<![a-z])epp(?![a-z])", col.lower()
                ):
                    if col not in suggestions["y2_suggestions"]:
                        suggestions["y2_suggestions"].append(col)
                    continue

                # Check Y patterns (exclude loss modulus)
                if matches_pattern(col, y_patterns, y_exclude):
                    if col not in suggestions["y_suggestions"]:
                        suggestions["y_suggestions"].append(col)

            logger.debug(
                "get_column_suggestions completed",
                filepath=str(file_path),
                suggestions=suggestions,
            )

        except Exception as e:
            logger.warning(
                "Failed to read column headers",
                filepath=str(file_path),
                error=str(e),
            )

        return suggestions

    def convert_units(
        self, data: RheoData, x_units: str | None = None, y_units: str | None = None
    ) -> RheoData:
        """Convert data units.

        Parameters
        ----------
        data : RheoData
            Input data
        x_units : str, optional
            Target x-axis units
        y_units : str, optional
            Target y-axis units

        Returns
        -------
        RheoData
            Data with converted units

        Notes
        -----
        Currently supports basic conversions. More comprehensive unit
        conversion requires pint or similar library.
        """
        logger.debug(
            "convert_units called",
            source_x_units=data.x_units,
            source_y_units=data.y_units,
            target_x_units=x_units,
            target_y_units=y_units,
        )
        x = np.asarray(data.x)
        y = np.asarray(data.y)
        new_x_units = data.x_units
        new_y_units = data.y_units

        # Simple conversion factors (extend as needed)
        time_conversions = {"s": 1.0, "ms": 1e-3, "min": 60.0, "h": 3600.0}

        pressure_conversions = {"Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "psi": 6894.76}

        # Convert x-axis
        if x_units and data.x_units and x_units != data.x_units:
            if data.x_units in time_conversions and x_units in time_conversions:
                factor = time_conversions[data.x_units] / time_conversions[x_units]
                x = x * factor
                new_x_units = x_units
                logger.info(
                    "Converted x-axis units",
                    from_units=data.x_units,
                    to_units=x_units,
                )
            else:
                logger.warning(
                    "Unsupported x-axis unit conversion, leaving data unconverted",
                    from_units=data.x_units,
                    to_units=x_units,
                )

        # Convert y-axis
        if y_units and data.y_units and y_units != data.y_units:
            if data.y_units in pressure_conversions and y_units in pressure_conversions:
                factor = (
                    pressure_conversions[data.y_units] / pressure_conversions[y_units]
                )
                y = y * factor
                new_y_units = y_units
                logger.info(
                    "Converted y-axis units",
                    from_units=data.y_units,
                    to_units=y_units,
                )
            else:
                logger.warning(
                    "Unsupported y-axis unit conversion, leaving data unconverted",
                    from_units=data.y_units,
                    to_units=y_units,
                )

        logger.debug("convert_units completed")
        # Create new RheoData with converted values
        return RheoData(
            x=x,
            y=y,
            x_units=new_x_units,
            y_units=new_y_units,
            domain=data.domain,
            metadata=data.metadata.copy(),
            initial_test_mode=data.metadata.get("test_mode"),
        )

    def get_supported_formats(self) -> list[str]:
        """Get list of supported file formats.

        Returns
        -------
        list[str]
            File extensions (e.g., ['.csv', '.xlsx', '.txt'])
        """
        logger.debug("get_supported_formats called")
        return self._supported_formats.copy()

    def preprocess_data(
        self,
        data: RheoData,
        remove_outliers: bool = False,
        smooth: bool = False,
        outlier_threshold: float = 3.0,
        **kwargs: Any,
    ) -> RheoData:
        """Preprocess data with filtering and smoothing.

        Parameters
        ----------
        data : RheoData
            Input data
        remove_outliers : bool, default=False
            Remove statistical outliers using IQR method
        smooth : bool, default=False
            Apply smoothing filter
        outlier_threshold : float, default=3.0
            IQR multiplier for outlier detection
        **kwargs
            Additional preprocessing options

        Returns
        -------
        RheoData
            Preprocessed data
        """
        logger.debug(
            "preprocess_data called",
            n_points=len(data.x),
            remove_outliers=remove_outliers,
            smooth=smooth,
            outlier_threshold=outlier_threshold,
        )
        x = np.asarray(data.x).copy()
        y = np.asarray(data.y).copy()

        # Remove outliers (use magnitude for complex/oscillation data)
        if remove_outliers and len(y) > 4:
            y_real = np.abs(y) if np.iscomplexobj(y) else y
            q1, q3 = np.percentile(y_real, [25, 75])
            iqr = q3 - q1
            if iqr > 0:
                mask = (y_real >= q1 - outlier_threshold * iqr) & (
                    y_real <= q3 + outlier_threshold * iqr
                )
                x = x[mask]
                y = y[mask]
                removed = np.sum(~mask)
                if removed > 0:
                    logger.info("Removed outliers", n_removed=removed)

        # Smooth data
        if smooth:
            from scipy.signal import savgol_filter

            window_length = kwargs.get("window_length", min(11, len(y) // 3))
            if window_length % 2 == 0:
                window_length += 1  # Must be odd
            window_length = max(3, window_length)  # Minimum 3

            polyorder = kwargs.get("polyorder", min(2, window_length - 1))

            if len(y) >= window_length:
                # G-009 fix: savgol_filter does not support complex arrays.
                # Split into real and imaginary parts, smooth each independently,
                # then recombine.
                if np.iscomplexobj(y):
                    y_real = savgol_filter(np.real(y), window_length, polyorder)
                    y_imag = savgol_filter(np.imag(y), window_length, polyorder)
                    y = y_real + 1j * y_imag
                else:
                    y = savgol_filter(y, window_length, polyorder)
                logger.info(
                    "Applied Savitzky-Golay smoothing",
                    window_length=window_length,
                    polyorder=polyorder,
                )

        logger.debug(
            "preprocess_data completed",
            n_points_out=len(x),
        )
        return RheoData(
            x=x,
            y=y,
            x_units=data.x_units,
            y_units=data.y_units,
            domain=data.domain,
            metadata=data.metadata.copy(),
            initial_test_mode=data.metadata.get("test_mode"),
        )

    @staticmethod
    def _extract_scalar_temperature(file_path: Path, temp_col: str) -> float | None:
        """Extract a scalar temperature from a column in *file_path*.

        Reads up to 200 rows with pandas (fast, no full parse) and returns the
        median of the non-NaN numeric values in *temp_col*.  Returns ``None``
        when the column is absent or all values are non-numeric.

        Parameters
        ----------
        file_path : Path
            Data file (CSV / TSV / TXT / XLSX / XLS).
        temp_col : str
            Column name (matched case-insensitively).

        Returns
        -------
        float or None
            Temperature in **Kelvin** (see ``_extract_temperature_from_filename``
            for why: ``Mastercurve``'s WLF/Arrhenius shift factors expect K).
            The unit is inferred from a ``[C]``/``(K)``/``°F``-style suffix on
            the matched column header, defaulting to Celsius when absent.
        """
        import re

        import numpy as np
        import pandas as pd

        suffix = file_path.suffix.lower()
        try:
            if suffix in {".csv", ".txt", ".dat", ".tsv"}:
                delimiter = detect_csv_delimiter(file_path)
                df = pd.read_csv(str(file_path), sep=delimiter, nrows=200, comment="#")
            elif suffix in {".xlsx", ".xls"}:
                df = pd.read_excel(str(file_path), nrows=200)
            else:
                return None

            col_lower = temp_col.lower()
            matched = next(
                (
                    c
                    for c in df.columns
                    if str(c).lower() == col_lower or str(c) == temp_col
                ),
                None,
            )
            if matched is None:
                return None

            vals = pd.to_numeric(df[matched], errors="coerce").dropna().values
            if len(vals) == 0:
                return None
            raw_value = float(np.median(vals))

            unit_match = re.search(
                r"[\[(]\s*°?([CKFckf])\s*[\])]|°([CKFckf])\b", str(matched)
            )
            unit = (unit_match.group(1) or unit_match.group(2)) if unit_match else "C"
            return normalize_temperature(raw_value, unit=unit)
        except Exception:
            logger.debug(
                "Temperature extraction failed",
                temp_col=temp_col,
                file_path=str(file_path),
                exc_info=True,
            )
            return None

    @staticmethod
    def _extract_temperature_from_filename(file_path: Path) -> float | None:
        """Extract temperature from a filename like ``foam_dma_-5C.csv``.

        Recognises patterns such as ``_-5C``, ``_60C``, ``_25.5C``,
        ``_-10°C``, ``_298K``.

        A unit marker is required. A bare trailing number (``run_3``,
        ``sample_20240115``) is *not* a temperature -- matching it fabricated
        metadata out of replicate indices and dates, and its unit would be
        unknowable even when the number really was a temperature.

        Returns
        -------
        float or None
            Extracted temperature in **Kelvin** -- the unit every reader
            canonicalises ``metadata["temperature"]`` to (see
            ``io/readers/_utils.py``) and the unit ``Mastercurve``'s WLF/
            Arrhenius shift factors expect. Returning °C here made
            ``get_shift_factor`` evaluate ~273 K below the intended point.
            ``None`` if no match.
        """
        import re

        stem = file_path.stem
        # Number followed by an explicit C/°C or K unit (e.g. _-5C, _25.5°C, _298K)
        # Units are case-sensitive (lowercase "10k" = kilo, "2c" = a run label) and
        # must not be followed by an alphanumeric so "25Cmax" or "run_2cycles"
        # do not match ("PS_25C(1)", "PS_25C,rep" still do).
        m = re.search(r"[-_](-?\d+(?:\.\d+)?)\s*(°?C|K)(?![A-Za-z0-9])", stem)
        if m:
            value = float(m.group(1))
            return value if m.group(2) == "K" else value + 273.15
        # shortcut: lowercase "c" (e.g. sample_40c.csv) is accepted only after a
        # >=2-digit number, so single-digit run labels like "run_2c" stay rejected.
        m = re.search(r"[-_](-?\d{2,}(?:\.\d+)?)c(?![A-Za-z0-9])", stem)
        if m:
            return float(m.group(1)) + 273.15
        return None
