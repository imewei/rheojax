"""Excel writer for rheological data and results."""

from __future__ import annotations

import io
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from rheojax.logging import get_logger, log_io

logger = get_logger(__name__)


def _to_python_scalar(value: Any) -> Any:
    """Convert JAX/numpy scalars to native Python types for Excel compatibility."""
    if isinstance(value, (int, float, str, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    # JAX arrays: check for .item() method (0-d arrays)
    if hasattr(value, "item") and hasattr(value, "shape"):
        try:
            if value.shape == () or value.size == 1:
                return value.item()
        except (TypeError, ValueError):
            pass
    return value


_FORMULA_TRIGGER_CHARS = ("=", "+", "-", "@", "\t", "\r")


def sanitize_excel_cell(value: Any) -> Any:
    """Neutralize CSV/formula-injection triggers (CWE-1236) in cell values.

    Values sourced from parsed data files (headers, sample metadata, unit
    strings) are attacker-controllable. A leading ``=``, ``+``, ``-``, ``@``,
    tab, or CR is a known formula/DDE injection trigger recognized by
    spreadsheet applications; prefixing with a single quote neutralizes it
    while leaving the rest of the text unchanged. Non-string values pass
    through untouched.
    """
    if isinstance(value, str) and value.startswith(_FORMULA_TRIGGER_CHARS):
        return "'" + value
    return value


_SHEET_KEYS = ("parameters", "fit_quality", "data", "predictions", "residuals")


def _rheodata_to_results(data: Any) -> dict[str, Any]:
    """Wrap a RheoData-like object (``x``/``y`` attributes) as a ``data`` payload."""
    return {
        "data": {
            "x": data.x,
            "y": data.y,
            "x_units": getattr(data, "x_units", None),
            "y_units": getattr(data, "y_units", None),
        }
    }


def save_excel(
    results: dict[str, Any], filepath: str | Path, include_plots: bool = False, **kwargs
) -> None:
    """Save results to Excel file for reporting.

    Creates an Excel workbook with multiple sheets for different result types:
    - Parameters sheet: Model parameters and values
    - Fit Quality sheet: R², RMSE, and other metrics
    - Data sheet: Measured x/y (complex y split into real/imag columns)
    - Predictions sheet: Model predictions
    - Residuals sheet: Fitting residuals

    Args:
        results: Dictionary containing results, or a RheoData-like object
            (exported as the Data sheet)
            - 'parameters': dict of parameter names and values
            - 'fit_quality': dict of fit metrics (R2, RMSE, etc.)
            - 'data': dict with 'x', 'y' and optional 'x_units', 'y_units'
            - 'predictions': array of model predictions (optional)
            - 'residuals': array of residuals (optional)
            - 'plots': dict of figures (only written if include_plots=True)
        filepath: Output file path (.xlsx)
        include_plots: Include embedded plots (requires matplotlib)
        **kwargs: Additional arguments

    Raises:
        ImportError: If pandas or openpyxl not installed
        ValueError: If results holds no key that produces a sheet, or the
            'data' payload is malformed
        IOError: If file cannot be written
    """
    try:
        import pandas as pd
    except ImportError as exc:
        logger.error(
            "pandas import failed",
            error_type="ImportError",
            suggestion="pip install pandas openpyxl",
            exc_info=True,
        )
        raise ImportError(
            "pandas is required for Excel writing. Install with: pip install pandas openpyxl"
        ) from exc

    if not isinstance(results, dict):
        if hasattr(results, "x") and hasattr(results, "y"):
            results = _rheodata_to_results(results)
        else:
            raise ValueError(
                "save_excel expects a results dict or a RheoData-like object, "
                f"got {type(results).__name__}"
            )

    # Validate before any file or workbook is created
    if results:
        accepted = _SHEET_KEYS + (("plots",) if include_plots else ())
        unknown = [k for k in results if k not in accepted]
        if unknown:
            logger.warning("Ignoring unrecognised results keys", keys=unknown)
        if not any(k in results for k in accepted):
            raise ValueError(
                f"No exportable content: results keys {list(results)} match none "
                f"of the accepted keys {list(accepted)}"
                + ("" if include_plots else " ('plots' requires include_plots=True)")
            )
    if "data" in results:
        data_df = _create_data_dataframe(results["data"])

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with log_io(logger, "write", filepath=str(filepath)) as ctx:
        sheets_written = []

        if not results:
            tmp_fd, tmp_path = tempfile.mkstemp(
                dir=str(filepath.parent), suffix=".tmp.xlsx"
            )
            try:
                os.close(tmp_fd)
            except OSError:
                os.unlink(tmp_path)
                raise
            try:
                with pd.ExcelWriter(tmp_path, engine="openpyxl") as writer:
                    pd.DataFrame({"Info": ["No results to export"]}).to_excel(
                        writer, sheet_name="Empty", index=False
                    )
                os.replace(tmp_path, str(filepath))
                tmp_path = None  # type: ignore[assignment]  # prevent cleanup
            finally:
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
            ctx["sheets_written"] = ["Empty"]
            ctx["num_sheets"] = 1
            ctx["include_plots"] = include_plots
            return

        # Create Excel writer with atomic write (temp file + replace)
        tmp_fd, tmp_path = tempfile.mkstemp(
            dir=str(filepath.parent), suffix=".tmp.xlsx"
        )
        try:
            os.close(tmp_fd)
        except OSError:
            os.unlink(tmp_path)
            raise
        plot_buffers: list[io.BytesIO] = []
        try:
            with pd.ExcelWriter(tmp_path, engine="openpyxl") as writer:
                # Write parameters sheet
                if "parameters" in results:
                    logger.debug(
                        "Creating parameters dataframe",
                        num_parameters=len(results["parameters"]),
                    )
                    params_df = _create_parameters_dataframe(results["parameters"])
                    params_df.to_excel(writer, sheet_name="Parameters", index=False)
                    sheets_written.append("Parameters")
                    logger.debug("Parameters sheet written", rows=len(params_df))

                # Write fit quality sheet
                if "fit_quality" in results:
                    logger.debug(
                        "Creating fit quality dataframe",
                        num_metrics=len(results["fit_quality"]),
                    )
                    quality_df = _create_quality_dataframe(results["fit_quality"])
                    quality_df.to_excel(writer, sheet_name="Fit Quality", index=False)
                    sheets_written.append("Fit Quality")
                    logger.debug("Fit Quality sheet written", rows=len(quality_df))

                # Write measured data sheet
                if "data" in results:
                    data_df.to_excel(writer, sheet_name="Data", index=False)
                    sheets_written.append("Data")
                    logger.debug("Data sheet written", rows=len(data_df))

                # Write predictions sheet
                if "predictions" in results:
                    logger.debug(
                        "Creating predictions dataframe",
                        num_predictions=len(
                            results["predictions"]["y"]
                            if isinstance(results["predictions"], dict)
                            else results["predictions"]
                        ),
                    )
                    pred_df = _create_predictions_dataframe(results["predictions"])
                    pred_df.to_excel(writer, sheet_name="Predictions", index=False)
                    sheets_written.append("Predictions")
                    logger.debug("Predictions sheet written", rows=len(pred_df))

                # Write residuals sheet
                if "residuals" in results:
                    logger.debug(
                        "Creating residuals dataframe",
                        num_residuals=len(results["residuals"]),
                    )
                    resid_df = _create_residuals_dataframe(results["residuals"])
                    resid_df.to_excel(writer, sheet_name="Residuals", index=False)
                    sheets_written.append("Residuals")
                    logger.debug("Residuals sheet written", rows=len(resid_df))

                # Embed plots if requested
                if include_plots and "plots" in results:
                    logger.debug(
                        "Embedding plots",
                        num_plots=len(results["plots"]),
                    )
                    plot_buffers = _embed_plots(writer, results["plots"])
                    sheets_written.extend(
                        [f"Plot_{name[:25]}" for name in results["plots"].keys()]
                    )
                    logger.debug(
                        "Plots embedded", plot_names=list(results["plots"].keys())
                    )
            # openpyxl's Image keeps a reference to its BytesIO buffer rather
            # than copying it, so the buffers must outlive the `with` block
            # above (where the workbook is actually serialized) — only close
            # them now that the save is complete.
            for buf in plot_buffers:
                buf.close()

            os.replace(tmp_path, str(filepath))
            tmp_path = None  # type: ignore[assignment]  # prevent cleanup
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        ctx["sheets_written"] = sheets_written
        ctx["num_sheets"] = len(sheets_written)
        ctx["include_plots"] = include_plots


def _create_parameters_dataframe(parameters: dict[str, Any]) -> Any:
    """Create DataFrame for parameters.

    Args:
        parameters: Dictionary of parameter names and values

    Returns:
        pandas DataFrame
    """
    import pandas as pd

    data = []
    for name, value in parameters.items():
        if isinstance(value, dict):
            # Parameter with additional info
            data.append(
                {
                    "Parameter": name,
                    "Value": _to_python_scalar(value.get("value", value)),
                    "Units": sanitize_excel_cell(value.get("units", "")),
                    "Bounds": str(value.get("bounds", "")),
                }
            )
        else:
            # Simple parameter value (may be JAX/numpy scalar)
            data.append(
                {
                    "Parameter": name,
                    "Value": _to_python_scalar(value),
                    "Units": "",
                    "Bounds": "",
                }
            )

    return pd.DataFrame(data)


def _create_quality_dataframe(fit_quality: dict[str, Any]) -> Any:
    """Create DataFrame for fit quality metrics.

    Args:
        fit_quality: Dictionary of fit quality metrics

    Returns:
        pandas DataFrame
    """
    import pandas as pd

    data = []
    for metric, value in fit_quality.items():
        data.append(
            {
                "Metric": metric,
                "Value": _to_python_scalar(value),
            }
        )

    return pd.DataFrame(data)


def _create_data_dataframe(data: dict[str, Any]) -> Any:
    """Create DataFrame for measured data, keeping x, y and units.

    Complex y is split into ``y_real``/``y_imag`` columns and 2D y into
    numbered columns. Unit labels use the ``name (unit)`` header form that
    ``load_excel`` parses.

    Raises:
        ValueError: If x/y are missing, not 1D/matching in length.
    """
    import pandas as pd

    if not isinstance(data, dict) or "x" not in data or "y" not in data:
        raise ValueError("'data' must be a dict with 'x' and 'y' entries")
    x = np.asarray(data["x"])
    y = np.asarray(data["y"])
    if x.ndim != 1 or y.ndim not in (1, 2) or len(y) != len(x):
        raise ValueError(
            f"'data' x and y must have matching lengths (x shape {x.shape}, "
            f"y shape {y.shape})"
        )

    def label(name: str, unit: Any) -> str:
        return f"{name} ({unit})" if unit else name

    x_units, y_units = data.get("x_units"), data.get("y_units")
    cols: dict[str, Any] = {label("x", x_units): x}
    if np.iscomplexobj(y):
        cols[label("y_real", y_units)] = np.real(y)
        cols[label("y_imag", y_units)] = np.imag(y)
    elif y.ndim == 2:
        for i in range(y.shape[1]):
            cols[label(f"y_{i}", y_units)] = y[:, i]
    else:
        cols[label("y", y_units)] = y
    return pd.DataFrame(cols)


def _create_predictions_dataframe(
    predictions: np.ndarray | dict[str, Any],
) -> Any:
    """Create DataFrame for predictions.

    Handles complex arrays (G*=G'+iG'') by splitting into separate columns.

    Args:
        predictions: Array of predictions (real or complex), or a dict with
            ``x`` and ``y`` (and optional ``x_units``) so the sheet carries
            the abscissa the predictions were evaluated at in place of the
            row ``Index`` column.
    Returns:
        pandas DataFrame
    """
    if isinstance(predictions, dict):
        x = np.asarray(predictions["x"])
        df = _create_predictions_dataframe(predictions["y"])
        if len(x) != len(df):
            raise ValueError(
                f"'predictions' x and y must have matching lengths "
                f"({len(x)} vs {len(df)})"
            )
        unit = predictions.get("x_units")
        df.insert(0, f"x ({unit})" if unit else "x", x)
        return df.drop(columns="Index")

    import pandas as pd

    predictions = np.asarray(predictions)
    if np.iscomplexobj(predictions):
        return pd.DataFrame(
            {
                "Index": np.arange(len(predictions)),
                "G' (Storage)": np.real(predictions),
                "G'' (Loss)": np.imag(predictions),
            }
        )
    if predictions.ndim == 2:
        # GMM output returns (N, 2) real arrays [G', G'']
        col_names = [f"Component_{i}" for i in range(predictions.shape[1])]
        if predictions.shape[1] == 2:
            col_names = ["G' (Storage)", "G'' (Loss)"]
        df_dict = {"Index": np.arange(len(predictions))}
        for i, name in enumerate(col_names):
            df_dict[name] = predictions[:, i]
        return pd.DataFrame(df_dict)
    return pd.DataFrame(
        {
            "Index": np.arange(len(predictions)),
            "Prediction": predictions,
        }
    )


def _create_residuals_dataframe(residuals: np.ndarray) -> Any:
    """Create DataFrame for residuals.

    Handles complex arrays by splitting into real/imaginary components.

    Args:
        residuals: Array of residuals (real or complex)

    Returns:
        pandas DataFrame
    """
    import pandas as pd

    residuals = np.asarray(residuals)
    if np.iscomplexobj(residuals):
        return pd.DataFrame(
            {
                "Index": np.arange(len(residuals)),
                "Residual (Real)": np.real(residuals),
                "Residual (Imag)": np.imag(residuals),
            }
        )
    return pd.DataFrame(
        {
            "Index": np.arange(len(residuals)),
            "Residual": residuals,
        }
    )


def _embed_plots(writer: Any, plots: dict[str, Any]) -> list[io.BytesIO]:
    """Embed plots in Excel workbook.

    Args:
        writer: ExcelWriter object
        plots: Dictionary of plot names and matplotlib figures

    Note:
        Requires openpyxl and matplotlib. openpyxl.drawing.image.Image keeps
        a reference to its BytesIO buffer rather than copying it — the
        buffer must stay open until the workbook is actually saved (i.e.
        until the caller's ``with pd.ExcelWriter(...)`` block exits), so
        the caller is responsible for closing the returned buffers *after*
        that block exits.

    Returns:
        The open BytesIO buffers backing each embedded image, for the
        caller to close once the workbook has been saved.
    """
    try:
        from openpyxl.drawing.image import Image as XLImage
    except ImportError:
        logger.warning(
            "openpyxl.drawing.image not available — plots will not be embedded. "
            "Install openpyxl with: pip install openpyxl",
            reason="ImportError",
        )
        return []

    workbook = writer.book
    buffers: list[io.BytesIO] = []

    for plot_name, fig in plots.items():
        # Create sheet for this plot
        sheet_name = re.sub(
            r"[\\/*?\[\]:]", "_", f"Plot_{plot_name[:25]}"
        )  # Excel sheet name limit
        logger.debug(
            "Embedding plot",
            plot_name=plot_name,
            sheet_name=sheet_name,
        )
        if sheet_name not in workbook.sheetnames:
            workbook.create_sheet(sheet_name)
        sheet = workbook[sheet_name]

        # Save figure to bytes buffer. NOT closed here — see docstring.
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        logger.debug(
            "Plot saved to buffer",
            plot_name=plot_name,
            buffer_size=buf.getbuffer().nbytes,
        )

        # Create and add image to sheet
        img = XLImage(buf)
        img.anchor = "A1"
        sheet.add_image(img)
        buffers.append(buf)

    return buffers
