"""Structured fit results, model info, and model comparison.

This module provides:
- **FitResult**: Wraps ``OptimizationResult`` with rheology-specific context
  (model name, protocol, parameter units, fitted curve, input data).
- **ModelInfo**: Aggregates ``PluginInfo`` + runtime metadata from a model class.
- **ModelComparison**: Ranks multiple FitResults by information criteria.

FitResult deliberately *delegates* statistical properties (R², AIC, BIC,
confidence intervals, prediction intervals) to the underlying
``OptimizationResult`` — no duplication of computation.

Example:
    >>> model = Maxwell()
    >>> result = model.fit(t, G_data, return_result=True)
    >>> print(result.summary())
    >>> result.plot()
    >>> result.save("maxwell_fit.npz")
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from rheojax.logging import get_logger

if TYPE_CHECKING:
    from rheojax.core.data import RheoData
    from rheojax.utils.optimization import OptimizationResult

logger = get_logger(__name__)

# Statistics computed by OptimizationResult (correctly accounting for
# _use_log_residuals / _normalization_weights) that to_dict()/save() persist
# and load() must read back verbatim rather than recompute. See FitResult
# ._persisted_stats.
_STAT_KEYS = ("r_squared", "adj_r_squared", "rmse", "mae", "aic", "bic", "aicc")


def _align_covariance(
    pcov: Any, cov_names: list[str] | None, param_names: list[str]
) -> np.ndarray | None:
    """Return a persisted covariance matrix in ``param_names`` order.

    ``cov_names`` is the parameter order the matrix was saved with. When it is
    a permutation of ``param_names`` the matrix is reordered to match; a matrix
    whose size does not match the parameters is dropped rather than misapplied.
    """
    if pcov is None:
        return None
    arr = np.asarray(pcov, dtype=np.float64)
    n = len(param_names)
    if arr.shape != (n, n):
        logger.warning(
            "Persisted covariance shape does not match parameters; ignoring",
            shape=arr.shape,
            n_params=n,
        )
        return None
    if cov_names is not None and list(cov_names) != list(param_names):
        if sorted(cov_names) != sorted(param_names):
            logger.warning("Persisted covariance names differ from params; ignoring")
            return None
        idx = [list(cov_names).index(name) for name in param_names]
        arr = arr[np.ix_(idx, idx)]
    return arr


# ---------------------------------------------------------------------------
# FitResult
# ---------------------------------------------------------------------------


@dataclass
class FitResult:
    """Structured result from a model fit.

    Wraps an ``OptimizationResult`` and adds rheology-specific context so
    that results can be inspected, serialized, and compared without reaching
    back into the model instance.

    Attributes:
        model_name: Registry name of the model (e.g. ``"maxwell"``).
        model_class_name: Python class name (e.g. ``"Maxwell"``).
        protocol: Test mode / protocol string (e.g. ``"relaxation"``).
        params: Mapping of parameter name → fitted value.
        params_units: Mapping of parameter name → unit string.
        n_params: Number of fitted parameters.
        optimization_result: The underlying ``OptimizationResult``.
        fitted_curve: Model prediction at the training points.
        input_data: Reference to the ``RheoData`` used for fitting (optional).
        X: Raw input array used for fitting.
        y: Raw target array used for fitting.
        timestamp: ISO-8601 timestamp of when the fit was performed.
        metadata: Arbitrary extra info.
    """

    model_name: str
    model_class_name: str
    protocol: str | None
    params: dict[str, float]
    params_units: dict[str, str]
    n_params: int
    optimization_result: OptimizationResult | None
    fitted_curve: np.ndarray | None = None
    input_data: RheoData | None = field(default=None, repr=False)
    X: np.ndarray | None = field(default=None, repr=False)
    y: np.ndarray | None = field(default=None, repr=False)
    timestamp: str = field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat()
    )
    metadata: dict[str, Any] = field(default_factory=dict)
    _fitted_model: Any = field(default=None, repr=False, compare=False)
    # Statistics persisted at save-time (e.g. r_squared/aic/bic computed by the
    # original OptimizationResult, which correctly accounts for
    # _use_log_residuals / _normalization_weights). load() cannot reconstruct
    # those semantics from the raw y/fitted_curve arrays alone, so the
    # statistics properties below prefer these saved values over recomputing
    # from the reconstructed (linear-space) OptimizationResult.
    _persisted_stats: dict[str, float] | None = field(
        default=None, repr=False, compare=False
    )

    # ------------------------------------------------------------------
    # Delegated statistical properties
    # ------------------------------------------------------------------

    def _persisted(self, name: str) -> float | None:
        """Return a saved statistic from load(), if one was persisted."""
        if self._persisted_stats is not None:
            val = self._persisted_stats.get(name)
            if val is not None:
                return val
        return None

    @property
    def r_squared(self) -> float | None:
        """Coefficient of determination (R²), delegated to OptimizationResult."""
        persisted = self._persisted("r_squared")
        if persisted is not None:
            return persisted
        if self.optimization_result is None:
            return None
        return self.optimization_result.r_squared

    @property
    def adj_r_squared(self) -> float | None:
        """Adjusted R², delegated to OptimizationResult."""
        persisted = self._persisted("adj_r_squared")
        if persisted is not None:
            return persisted
        if self.optimization_result is None:
            return None
        return self.optimization_result.adj_r_squared

    @property
    def rmse(self) -> float | None:
        """Root mean squared error, delegated to OptimizationResult."""
        persisted = self._persisted("rmse")
        if persisted is not None:
            return persisted
        if self.optimization_result is None:
            return None
        return self.optimization_result.rmse

    @property
    def mae(self) -> float | None:
        """Mean absolute error, delegated to OptimizationResult."""
        persisted = self._persisted("mae")
        if persisted is not None:
            return persisted
        if self.optimization_result is None:
            return None
        return self.optimization_result.mae

    @property
    def aic(self) -> float | None:
        """Akaike Information Criterion, delegated to OptimizationResult."""
        persisted = self._persisted("aic")
        if persisted is not None:
            return persisted
        if self.optimization_result is None:
            return None
        return self.optimization_result.aic

    @property
    def bic(self) -> float | None:
        """Bayesian Information Criterion, delegated to OptimizationResult."""
        persisted = self._persisted("bic")
        if persisted is not None:
            return persisted
        if self.optimization_result is None:
            return None
        return self.optimization_result.bic

    @property
    def success(self) -> bool:
        """Whether the optimizer converged successfully."""
        if self.optimization_result is None:
            return False
        return self.optimization_result.success

    @property
    def n_data(self) -> int:
        """Number of data points used in the fit."""
        if self.optimization_result is not None:
            return self.optimization_result._resolve_n_data()
        if self.y is not None:
            return len(self.y)
        return 0

    @property
    def converged(self) -> bool:
        """Alias for :attr:`success` (spec compatibility)."""
        return self.success

    @property
    def n_points(self) -> int:
        """Alias for :attr:`n_data` (spec compatibility)."""
        return self.n_data

    @property
    def residuals(self) -> np.ndarray | None:
        """Residual vector from the fit."""
        if self.optimization_result is None:
            return None
        return getattr(self.optimization_result, "residuals", None)

    @property
    def loss_value(self) -> float | None:
        """Final loss (sum of squared residuals)."""
        if self.optimization_result is None:
            return None
        return getattr(self.optimization_result, "fun", None)

    @property
    def n_iterations(self) -> int | None:
        """Number of optimizer iterations."""
        if self.optimization_result is None:
            return None
        return getattr(self.optimization_result, "nit", None)

    @property
    def optimizer_used(self) -> str | None:
        """Name of the optimizer that produced this result."""
        if self.optimization_result is None:
            return self.metadata.get("optimizer_used")
        return getattr(self.optimization_result, "method", None)

    @property
    def covariance(self) -> np.ndarray | None:
        """Parameter covariance matrix from the Jacobian."""
        if self.optimization_result is None:
            return None
        return getattr(self.optimization_result, "pcov", None)

    @property
    def params_ci(self) -> dict[str, tuple[float, float]] | None:
        """Parameter confidence intervals (95%) as {name: (lower, upper)}."""
        ci_arr = self.confidence_intervals(alpha=0.95)
        if ci_arr is None:
            return None
        names = list(self.params.keys())
        return {
            names[i]: (float(ci_arr[i, 0]), float(ci_arr[i, 1]))
            for i in range(min(len(names), len(ci_arr)))
        }

    # ------------------------------------------------------------------
    # Delegated methods
    # ------------------------------------------------------------------

    def confidence_intervals(self, alpha: float = 0.95) -> np.ndarray | None:
        """Parameter confidence intervals from the covariance matrix.

        Args:
            alpha: Confidence level (default 0.95).

        Returns:
            Array of shape ``(n_params, 2)`` or ``None``.
        """
        if self.optimization_result is None:
            return None
        return self.optimization_result.confidence_intervals(alpha)

    def prediction_interval(
        self, x_new: np.ndarray | None = None, alpha: float = 0.95
    ) -> np.ndarray | None:
        """Prediction intervals for new x values.

        Args:
            x_new: New input array (or None for training points).
            alpha: Confidence level (default 0.95).

        Returns:
            Array of shape ``(n_points, 2)`` or ``None``.
        """
        if self.optimization_result is None:
            return None
        return self.optimization_result.prediction_interval(x_new, alpha)

    # ------------------------------------------------------------------
    # New methods
    # ------------------------------------------------------------------

    @property
    def aicc(self) -> float | None:
        """Corrected AIC (AICc) for small samples.

        AICc = AIC + 2k(k+1) / (n - k - 1)
        """
        persisted = self._persisted("aicc")
        if persisted is not None:
            return persisted
        aic = self.aic
        if aic is None:
            return None
        n = self.n_data
        k = self.n_params
        if n - k - 1 <= 0:
            return None
        return float(aic + 2 * k * (k + 1) / (n - k - 1))

    def summary(self) -> str:
        """Human-readable summary of the fit result.

        Returns:
            Multi-line string with model name, parameters, and statistics.
        """
        lines = [
            f"FitResult: {self.model_class_name} ({self.model_name})",
            f"  Protocol: {self.protocol or 'unknown'}",
            f"  Converged: {self.success}",
            f"  Parameters ({self.n_params}):",
        ]
        ci = self.confidence_intervals()
        for i, (name, value) in enumerate(self.params.items()):
            unit = self.params_units.get(name, "")
            unit_str = f" {unit}" if unit else ""
            ci_str = ""
            if ci is not None:
                ci_str = f"  CI: [{ci[i, 0]:.4g}, {ci[i, 1]:.4g}]"
            lines.append(f"    {name} = {value:.6g}{unit_str}{ci_str}")

        lines.append("  Statistics:")
        for attr_name, label in [
            ("r_squared", "R²"),
            ("adj_r_squared", "Adj R²"),
            ("rmse", "RMSE"),
            ("aic", "AIC"),
            ("bic", "BIC"),
            ("aicc", "AICc"),
        ]:
            val = getattr(self, attr_name)
            if val is not None:
                lines.append(f"    {label}: {val:.6g}")

        lines.append(f"  Timestamp: {self.timestamp}")
        return "\n".join(lines)

    def to_latex(self) -> str:
        """LaTeX table row for this fit result.

        Returns:
            LaTeX-formatted string suitable for inclusion in a tabular environment.
        """
        cols = [self.model_class_name]
        cols.append(str(self.n_params))
        for attr in ("r_squared", "aic", "bic"):
            val = getattr(self, attr)
            cols.append(f"{val:.4f}" if val is not None else "--")
        return " & ".join(cols) + r" \\"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary.

        Returns:
            Dictionary with all scalar fields and numpy arrays as lists.
        """
        result: dict[str, Any] = {
            "model_name": self.model_name,
            "model_class_name": self.model_class_name,
            "protocol": self.protocol,
            "params": dict(self.params),
            "params_units": dict(self.params_units),
            "n_params": self.n_params,
            "r_squared": self.r_squared,
            "adj_r_squared": self.adj_r_squared,
            "rmse": self.rmse,
            "mae": self.mae,
            "aic": self.aic,
            "bic": self.bic,
            "aicc": self.aicc,
            "success": self.success,
            "n_data": self.n_data,
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }
        if self.X is not None:
            result["X"] = np.asarray(self.X).tolist()
        if self.y is not None:
            y_arr = np.asarray(self.y)
            if np.iscomplexobj(y_arr):
                result["y_real"] = y_arr.real.tolist()
                result["y_imag"] = y_arr.imag.tolist()
                result["y_is_complex"] = True
            else:
                result["y"] = y_arr.tolist()
        if self.fitted_curve is not None:
            fc_arr = np.asarray(self.fitted_curve)
            if np.iscomplexobj(fc_arr):
                result["fitted_curve_real"] = fc_arr.real.tolist()
                result["fitted_curve_imag"] = fc_arr.imag.tolist()
                result["fitted_curve_is_complex"] = True
            else:
                result["fitted_curve"] = fc_arr.tolist()
        if self.optimization_result is not None:
            pcov = getattr(self.optimization_result, "pcov", None)
            if pcov is not None:
                # Rows/columns follow the order of "params".
                result["covariance"] = np.asarray(pcov).tolist()
                result["covariance_param_names"] = list(self.params.keys())
            nit = getattr(self.optimization_result, "nit", None)
            if nit is not None:
                result["nit"] = int(nit)
            opt_residuals = getattr(self.optimization_result, "residuals", None)
            if opt_residuals is not None:
                # Persist the exact residuals computed by OptimizationResult
                # (already real-valued even for complex-split fits) so
                # load() doesn't have to re-derive log10/normalization
                # transforms itself (see _load_json).
                result["residuals"] = np.asarray(opt_residuals).tolist()
                result["_use_log_residuals"] = bool(
                    getattr(self.optimization_result, "_use_log_residuals", False)
                )
                norm_w = getattr(
                    self.optimization_result, "_normalization_weights", None
                )
                if norm_w is not None:
                    result["_normalization_weights"] = np.asarray(norm_w).tolist()
                log_floor = getattr(self.optimization_result, "_log_floor", None)
                if log_floor is not None:
                    result["_log_floor"] = float(log_floor)
        return result

    def save(self, path: str) -> None:
        """Save fit result to file. Format is dispatched by extension.

        Supported extensions: ``.npz``, ``.json``, ``.h5`` / ``.hdf5``.

        Args:
            path: Output file path.
        """
        from pathlib import Path as _Path

        ext = _Path(path).suffix.lower()
        if ext == ".json":
            self._save_json(path)
        elif ext == ".npz":
            self._save_npz(path)
        elif ext in (".h5", ".hdf5"):
            from rheojax.io.writers.hdf5_writer import save_fit_result_hdf5

            save_fit_result_hdf5(self, path)
        else:
            raise ValueError(
                f"Unsupported extension '{ext}'. Use .json, .npz, .h5, or .hdf5."
            )

    def _save_json(self, path: str) -> None:
        import json

        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    def _save_npz(self, path: str) -> None:
        np.savez(path, **self._npz_arrays())

    def _npz_arrays(self) -> dict[str, Any]:
        """Arrays of the ``.npz`` archive schema read by :meth:`_load_npz`.

        Shared with ``rheojax.io.writers.npz_writer.save_fit_result_npz`` so
        both writers persist the same fields.
        """
        import json as _json

        def _str_to_bytes(s: str) -> np.ndarray:
            return np.frombuffer(s.encode("utf-8"), dtype=np.uint8)

        save_dict: dict[str, Any] = {
            "model_name": _str_to_bytes(self.model_name),
            "model_class_name": _str_to_bytes(self.model_class_name),
            "protocol": _str_to_bytes(self.protocol or ""),
            "n_params": np.array(self.n_params),
            "timestamp": _str_to_bytes(self.timestamp),
            "param_names": _str_to_bytes(_json.dumps(list(self.params.keys()))),
            "param_values": np.array(list(self.params.values()), dtype=np.float64),
            "params_units": _str_to_bytes(_json.dumps(self.params_units)),
            "metadata": _str_to_bytes(_json.dumps(self.metadata, default=str)),
            # P2-Fit-8: Persist success, n_data, and _is_complex_split for
            # correct round-trip of statistics.
            "success": np.array(self.success),
            "n_data": np.array(self.n_data),
        }
        # Persist statistics so load() can return the exact values computed
        # here (which correctly account for _use_log_residuals /
        # _normalization_weights) instead of recomputing from raw arrays.
        for stat_name in _STAT_KEYS:
            val = getattr(self, stat_name)
            if val is not None:
                save_dict[stat_name] = np.array(val, dtype=np.float64)
        if self.optimization_result is not None:
            pcov = getattr(self.optimization_result, "pcov", None)
            if pcov is not None:
                # Rows/columns follow the order of "param_names".
                save_dict["covariance"] = np.asarray(pcov, dtype=np.float64)
            nit = getattr(self.optimization_result, "nit", None)
            if nit is not None:
                save_dict["nit"] = np.array(int(nit))
            save_dict["_is_complex_split"] = np.array(
                self.optimization_result._is_complex_split
            )
            opt_residuals = getattr(self.optimization_result, "residuals", None)
            if opt_residuals is not None:
                # See to_dict(): persist the exact residuals array verbatim
                # so load() need not re-derive log10/normalization transforms.
                save_dict["residuals"] = np.asarray(opt_residuals)
                save_dict["_use_log_residuals"] = np.array(
                    getattr(self.optimization_result, "_use_log_residuals", False)
                )
                norm_w = getattr(
                    self.optimization_result, "_normalization_weights", None
                )
                if norm_w is not None:
                    save_dict["_normalization_weights"] = np.asarray(norm_w)
                log_floor = getattr(self.optimization_result, "_log_floor", None)
                if log_floor is not None:
                    save_dict["_log_floor"] = np.array(log_floor)
        if self.X is not None:
            save_dict["X"] = np.asarray(self.X)
        if self.y is not None:
            save_dict["y"] = np.asarray(self.y)
        if self.fitted_curve is not None:
            save_dict["fitted_curve"] = np.asarray(self.fitted_curve)
        return save_dict

    @classmethod
    def load(cls, path: str) -> FitResult:
        """Load a fit result from a file.

        Args:
            path: Path to a ``.json``, ``.npz``, ``.h5``, or ``.hdf5`` file.

        Returns:
            Reconstructed FitResult (without the OptimizationResult reference).
        """
        from pathlib import Path as _Path

        ext = _Path(path).suffix.lower()
        if ext == ".json":
            return cls._load_json(path)
        elif ext == ".npz":
            return cls._load_npz(path)
        elif ext in (".h5", ".hdf5"):
            from rheojax.io.writers.hdf5_writer import load_fit_result_hdf5

            return load_fit_result_hdf5(path)
        else:
            raise ValueError(
                f"Unsupported extension '{ext}'. Use .json, .npz, .h5, or .hdf5."
            )

    @classmethod
    def _load_json(cls, path: str) -> FitResult:
        import json

        with open(path) as f:
            d = json.load(f)

        # Reconstruct arrays, handling complex data serialized as
        # separate real/imag keys (see to_dict).
        def _load_array(
            d: dict,
            key: str,
        ) -> np.ndarray | None:
            if d.get(f"{key}_is_complex"):
                return np.array(d[f"{key}_real"]) + 1j * np.array(d[f"{key}_imag"])
            if key in d:
                return np.array(d[key])
            return None

        y_arr = _load_array(d, "y")
        fitted = _load_array(d, "fitted_curve")

        # Reconstruct a minimal OptimizationResult from serialized stats.
        opt_result = None
        if y_arr is not None and fitted is not None:
            from rheojax.utils.optimization import OptimizationResult

            _is_complex = np.iscomplexobj(y_arr)
            if d.get("residuals") is not None:
                # Prefer the exact residuals array persisted by to_dict(),
                # which already accounts for _use_log_residuals /
                # _normalization_weights transforms applied at fit time.
                residuals = np.array(d["residuals"])
            elif _is_complex:
                residuals = np.concatenate(
                    [
                        y_arr.real - fitted.real,
                        y_arr.imag - fitted.imag,
                    ]
                )
            else:
                residuals = (y_arr - fitted).ravel()
            rss = float(np.sum(residuals**2))
            norm_w = d.get("_normalization_weights")
            opt_result = OptimizationResult(
                x=np.array(list(d["params"].values())),
                fun=rss,
                pcov=_align_covariance(
                    d.get("covariance"),
                    d.get("covariance_param_names"),
                    list(d["params"].keys()),
                ),
                success=d.get("success", False),
                # Records saved before nit was persisted have no count.
                nit=d.get("nit"),
                y_data=y_arr,
                residuals=residuals,
                # Persisted n_data wins; legacy fallback follows the 2N-real
                # convention of build_fit_result for complex data.
                n_data=(
                    int(d["n_data"])
                    if d.get("n_data") is not None
                    else (residuals.size if _is_complex else len(y_arr))
                ),
                _is_complex_split=_is_complex,
                _use_log_residuals=bool(d.get("_use_log_residuals", False)),
                _log_floor=d.get("_log_floor"),
                _normalization_weights=(
                    np.array(norm_w) if norm_w is not None else None
                ),
            )

        persisted_stats = {key: d[key] for key in _STAT_KEYS if d.get(key) is not None}

        return cls(
            model_name=d["model_name"],
            model_class_name=d["model_class_name"],
            protocol=d.get("protocol"),
            params=d["params"],
            params_units=d.get("params_units", {}),
            n_params=d["n_params"],
            optimization_result=opt_result,
            fitted_curve=fitted,
            X=np.array(d["X"]) if "X" in d else None,
            y=y_arr,
            timestamp=d.get("timestamp", ""),
            metadata=d.get("metadata", {}),
            _persisted_stats=persisted_stats or None,
        )

    @classmethod
    def _load_npz(cls, path: str) -> FitResult:
        import json as _json

        def _bytes_to_str(arr: np.ndarray) -> str:
            return arr.tobytes().decode("utf-8")

        data = np.load(path, allow_pickle=False)
        param_names = _json.loads(_bytes_to_str(data["param_names"]))
        param_values = list(data["param_values"])

        y_arr = data["y"] if "y" in data else None
        fitted = data["fitted_curve"] if "fitted_curve" in data else None

        # P2-Fit-8: Read back persisted success, n_data, _is_complex_split
        # with backward-compatible defaults.
        _success = bool(data["success"]) if "success" in data else True
        _n_data = (
            int(data["n_data"])
            if "n_data" in data
            else (
                0
                if y_arr is None
                else (2 * len(y_arr) if np.iscomplexobj(y_arr) else len(y_arr))
            )
        )
        _is_complex_split = (
            bool(data["_is_complex_split"]) if "_is_complex_split" in data else False
        )

        # Reconstruct OptimizationResult from y + fitted_curve
        opt_result = None
        if y_arr is not None and fitted is not None:
            from rheojax.utils.optimization import OptimizationResult

            y_np = np.asarray(y_arr)
            fitted_np = np.asarray(fitted)
            if "residuals" in data:
                # Prefer the exact residuals array persisted by _save_npz(),
                # which already accounts for _use_log_residuals /
                # _normalization_weights transforms applied at fit time.
                residuals = np.asarray(data["residuals"])
            elif np.iscomplexobj(y_np):
                residuals = np.concatenate(
                    [y_np.real - fitted_np.real, y_np.imag - fitted_np.imag]
                )
            else:
                residuals = (y_np - fitted_np).ravel()
            opt_result = OptimizationResult(
                x=np.array(param_values),
                fun=float(np.sum(residuals**2)),
                pcov=_align_covariance(
                    data["covariance"] if "covariance" in data else None,
                    None,
                    param_names,
                ),
                success=_success,
                # Records saved before nit was persisted have no count.
                nit=int(data["nit"]) if "nit" in data else None,
                y_data=y_np,
                residuals=residuals,
                n_data=_n_data,
                _is_complex_split=_is_complex_split,
                _use_log_residuals=bool(data["_use_log_residuals"])
                if "_use_log_residuals" in data
                else False,
                _log_floor=float(data["_log_floor"]) if "_log_floor" in data else None,
                _normalization_weights=(
                    np.asarray(data["_normalization_weights"])
                    if "_normalization_weights" in data
                    else None
                ),
            )

        persisted_stats = {key: float(data[key]) for key in _STAT_KEYS if key in data}

        # Backward-compatible: .npz files saved before params_units/metadata
        # were persisted (see _save_npz) fall back to {} rather than KeyError.
        # "_params_units" is the key older save_fit_result_npz versions wrote.
        _units_key = next(
            (k for k in ("params_units", "_params_units") if k in data), None
        )
        params_units = (
            _json.loads(_bytes_to_str(data[_units_key])) if _units_key else {}
        )
        metadata = (
            _json.loads(_bytes_to_str(data["metadata"])) if "metadata" in data else {}
        )

        return cls(
            model_name=_bytes_to_str(data["model_name"]),
            model_class_name=_bytes_to_str(data["model_class_name"]),
            protocol=_bytes_to_str(data["protocol"]) or None,
            params=dict(zip(param_names, param_values, strict=True)),
            params_units=params_units,
            n_params=int(data["n_params"]),
            optimization_result=opt_result,
            fitted_curve=fitted,
            X=data["X"] if "X" in data else None,
            y=y_arr,
            timestamp=_bytes_to_str(data["timestamp"]),
            metadata=metadata,
            _persisted_stats=persisted_stats or None,
        )

    def plot(self, ax=None, show_residuals: bool = True, **kwargs):
        """Plot the fit result (2-panel: fit + residuals).

        Args:
            ax: Optional matplotlib axes (creates figure if None). A single
                ``Axes`` receives the fit only (no residual panel); pass a
                ``(ax_fit, ax_residuals)`` pair to also draw residuals.
            show_residuals: Whether to show residual panel.
            **kwargs: Passed to matplotlib plot().

        Returns:
            matplotlib Figure (the figure owning ``ax`` when supplied).
        """
        import matplotlib.pyplot as plt

        if self.X is None or self.y is None:
            raise ValueError("Cannot plot: X and y data not available.")

        X = np.asarray(self.X)
        y = np.asarray(self.y)

        owns_figure = ax is None
        if ax is not None:
            # Caller-supplied axes: a single Axes holds the fit only; a pair
            # (fit, residual) also receives the residual panel.
            if isinstance(ax, (tuple, list, np.ndarray)):
                ax_fit, ax_res = ax[0], ax[1]
            else:
                ax_fit, ax_res = ax, None
            if not show_residuals or self.fitted_curve is None:
                ax_res = None
            fig = ax_fit.figure
        elif show_residuals and self.fitted_curve is not None:
            fig, (ax_fit, ax_res) = plt.subplots(
                2, 1, figsize=(8, 6), height_ratios=[3, 1], sharex=True
            )
        else:
            fig, ax_fit = plt.subplots(1, 1, figsize=(8, 4))
            ax_res = None

        # Handle complex y data
        if np.iscomplexobj(y):
            ax_fit.loglog(X, y.real, "o", label="G' (data)", ms=4, alpha=0.7, **kwargs)
            ax_fit.loglog(X, y.imag, "s", label="G'' (data)", ms=4, alpha=0.7, **kwargs)
            if self.fitted_curve is not None:
                fc = np.asarray(self.fitted_curve)
                if np.iscomplexobj(fc):
                    ax_fit.loglog(X, fc.real, "-", label="G' (fit)", lw=2)
                    ax_fit.loglog(X, fc.imag, "--", label="G'' (fit)", lw=2)
        else:
            ax_fit.plot(X, y, "o", label="Data", ms=4, alpha=0.7, **kwargs)
            if self.fitted_curve is not None:
                ax_fit.plot(X, np.asarray(self.fitted_curve), "-", label="Fit", lw=2)

        ax_fit.set_ylabel("Response")
        ax_fit.legend()
        ax_fit.set_title(
            f"{self.model_class_name} — R² = {self.r_squared:.4f}"
            if self.r_squared is not None
            else self.model_class_name
        )

        if ax_res is not None and self.fitted_curve is not None:
            # Prefer the log-space residuals actually used for r_squared/aic/
            # bic (self.residuals, via OptimizationResult) when the fit used
            # _use_log_residuals=True, so this panel doesn't contradict the
            # R² reported in the title above. Falls back to the plain linear
            # y - fitted_curve when unavailable or shape-incompatible with X
            # (e.g. residuals aren't split-complex-aligned with X).
            use_log = bool(
                getattr(self.optimization_result, "_use_log_residuals", False)
            )
            residuals = None
            res_label = "Residuals"
            if use_log and self.residuals is not None:
                res_arr = np.asarray(self.residuals)
                norm_w = getattr(
                    self.optimization_result, "_normalization_weights", None
                )
                if norm_w is not None:
                    res_arr = res_arr * np.asarray(norm_w)
                is_split = bool(
                    getattr(self.optimization_result, "_is_complex_split", False)
                )
                if is_split and res_arr.size == 2 * len(X):
                    half = res_arr.size // 2
                    residuals = res_arr[:half] + 1j * res_arr[half:]
                    res_label = "Log10 Residual"
                elif not is_split and res_arr.size == len(X):
                    residuals = res_arr
                    res_label = "Log10 Residual"
            if residuals is None:
                residuals = y - np.asarray(self.fitted_curve)
            if np.iscomplexobj(residuals):
                ax_res.plot(X, residuals.real, "o", ms=3, label="real")
                ax_res.plot(X, residuals.imag, "s", ms=3, label="imag")
            else:
                ax_res.plot(X, residuals, "o", ms=3)
            ax_res.axhline(0, color="k", lw=0.5)
            ax_res.set_ylabel(res_label)
            ax_res.set_xlabel("X")

        if owns_figure:
            fig.tight_layout()
        return fig


# ---------------------------------------------------------------------------
# ModelInfo
# ---------------------------------------------------------------------------


@dataclass
class ModelInfo:
    """Aggregated information about a registered model.

    Combines ``PluginInfo`` from the registry with runtime metadata obtained
    by temporarily instantiating the model class.

    Attributes:
        name: Registry name (e.g. ``"maxwell"``).
        class_name: Python class name (e.g. ``"Maxwell"``).
        param_names: List of parameter names.
        param_bounds: Mapping of name → (lower, upper); either side may be
            ``None`` for an unbounded parameter.
        param_units: Mapping of name → unit string.
        n_params: Number of parameters.
        protocols: List of supported Protocol enum values.
        supports_bayesian: Whether the model supports Bayesian inference.
        doc: First paragraph of the model docstring.
    """

    name: str
    class_name: str
    model_class: type | None
    param_names: list[str]
    param_bounds: dict[str, tuple[float | None, float | None]]
    param_units: dict[str, str]
    n_params: int
    protocols: list[Any]
    supports_bayesian: bool
    doc: str | None = None

    @classmethod
    def from_registry(cls, name: str) -> ModelInfo:
        """Construct ModelInfo by inspecting a registered model.

        Temporarily instantiates the model class to read parameter metadata.

        Args:
            name: Registry name of the model.

        Returns:
            Populated ModelInfo instance.

        Raises:
            KeyError: If the model is not registered.
        """
        from rheojax.core.registry import ModelRegistry

        info = ModelRegistry.get_info(name)
        if info is None:
            raise KeyError(f"Model '{name}' not found in registry.")

        # Instantiate to read parameter metadata
        try:
            instance = info.plugin_class()
            param_names = list(instance.parameters.keys())
            param_bounds = {}
            param_units = {}
            for pname in param_names:
                p = instance.parameters[pname]
                param_bounds[pname] = p.bounds if p.bounds else (None, None)
                param_units[pname] = getattr(p, "units", "") or ""
            n_params = len(param_names)
            # NOTE: fit_bayesian is defined unconditionally on BaseModel, so
            # hasattr(instance, "fit_bayesian") is always True and cannot
            # discriminate. The actual runtime contract enforced by
            # BayesianMixin._validate_bayesian_requirements() requires
            # model_function; check that instead.
            supports_bayesian = hasattr(instance, "model_function")
        except Exception:
            logger.warning(
                "ModelInfo.from_registry: instantiation failed for model '%s'",
                name,
                exc_info=True,
            )
            param_names = []
            param_bounds = {}
            param_units = {}
            n_params = 0
            supports_bayesian = False

        return cls(
            name=name,
            class_name=info.plugin_class.__name__,
            model_class=info.plugin_class,
            param_names=param_names,
            param_bounds=param_bounds,
            param_units=param_units,
            n_params=n_params,
            protocols=list(info.protocols),
            supports_bayesian=supports_bayesian,
            doc=info.doc,
        )


# ---------------------------------------------------------------------------
# ModelComparison
# ---------------------------------------------------------------------------


@dataclass
class ModelComparison:
    """Comparison of multiple model fit results.

    Ranks models by an information criterion (AIC, BIC, or AICc) and
    computes Akaike weights for model-averaging.

    Attributes:
        results: List of FitResult objects.
        criterion: Which criterion was used for ranking (``"aic"``, ``"bic"``, ``"aicc"``).
        rankings: Model names sorted from best (index 0) to worst.
        delta_criterion: Δ_i = criterion_i - criterion_best.
        weights: Akaike weights w_i = exp(-0.5 Δ_i) / Σ exp(-0.5 Δ_j).
        best_model: Name of the best model.
    """

    results: list[FitResult]
    criterion: str = "aic"
    rankings: dict[str, int] = field(default_factory=dict)
    delta_criterion: dict[str, float] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)
    best_model: str = ""
    # Maps ranking key (possibly "#index"-suffixed, see _compute_rankings)
    # back to its source FitResult, so summary() can look results up
    # correctly even when duplicate model_names were disambiguated.
    _entry_results: dict[str, FitResult] = field(
        default_factory=dict, repr=False, compare=False
    )

    _VALID_CRITERIA = {"aic", "bic", "aicc"}

    def __post_init__(self):
        if self.criterion not in self._VALID_CRITERIA:
            raise ValueError(
                f"criterion must be one of {self._VALID_CRITERIA!r}, "
                f"got {self.criterion!r}"
            )
        if self.results and not self.rankings:
            self._compute_rankings()

    def _compute_rankings(self) -> None:
        """Compute rankings and Akaike weights from results."""
        # Collect criterion values, carrying the source FitResult along so
        # it can still be recovered after any disambiguation below.
        entries: list[tuple[str, float, FitResult]] = []
        for r in self.results:
            val = getattr(r, self.criterion, None)
            if val is not None and np.isfinite(val):
                entries.append((r.model_name, float(val), r))

        if not entries:
            return

        # Sort by criterion (lower is better)
        entries.sort(key=lambda e: e[1])

        # Disambiguate duplicate model_names (e.g. two pre-instantiated
        # instances of the same model class, as via compare_models(models=[...])).
        # Without this, self.rankings/delta_criterion/weights below — all
        # dict-keyed purely by model_name — would silently collide and drop
        # every result but the last one with a given name. The suffix index
        # is derived from position within `entries` (already filtered to
        # finite-criterion results), not a raw self.results index, since the
        # two lists can desync.
        names = [name for name, _, _ in entries]
        if len(set(names)) != len(names):
            logger.warning(
                "ModelComparison: duplicate model_name(s) found among "
                "results for criterion %r; disambiguating rankings with "
                "'#index' suffixes so no result is silently dropped.",
                self.criterion,
            )
            entries = [
                (f"{name}#{i}", val, r) for i, (name, val, r) in enumerate(entries)
            ]

        best_val = entries[0][1]

        self.rankings = {name: rank for rank, (name, _, _) in enumerate(entries, 1)}
        self.best_model = entries[0][0]
        self._entry_results = {name: r for name, _, r in entries}

        # Delta and Akaike weights
        deltas = {name: val - best_val for name, val, _ in entries}
        self.delta_criterion = deltas

        raw_weights = {name: np.exp(-0.5 * d) for name, d in deltas.items()}
        total = sum(raw_weights.values())
        if total > 0:
            self.weights = {name: w / total for name, w in raw_weights.items()}
        else:
            self.weights = dict.fromkeys(deltas, 0.0)

    def ranked_names(self) -> list[str]:
        """Return model names sorted by rank (best first)."""
        return sorted(self.rankings, key=lambda n: self.rankings[n])

    def summary(self) -> str:
        """Human-readable summary table.

        Returns:
            Formatted string with model rankings.
        """
        lines = [
            f"Model Comparison (criterion: {self.criterion.upper()})",
            f"{'Rank':<6}{'Model':<25}{'Criterion':<14}{'Delta':<12}{'Weight':<10}",
            "-" * 67,
        ]
        for name in self.ranked_names():
            rank = self.rankings[name]
            r = self._entry_results.get(name)
            crit_val = getattr(r, self.criterion, None) if r else None
            delta = self.delta_criterion.get(name, float("nan"))
            weight = self.weights.get(name, 0.0)
            crit_str = f"{crit_val:.4f}" if crit_val is not None else "--"
            # Recover the original model_name if it was "#index"-suffixed
            # for disambiguation (see _compute_rankings).
            label = name.rsplit("#", 1)[0] if "#" in name else name
            lines.append(
                f"{rank:<6}{label:<25}{crit_str:<14}{delta:<12.4f}{weight:<10.4f}"
            )
        return "\n".join(lines)

    def plot(self, ax=None, **kwargs):
        """Bar plot of Akaike weights.

        Args:
            ax: Optional matplotlib axes.
            **kwargs: Passed to matplotlib bar().

        Returns:
            matplotlib Figure.
        """
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 4))
        else:
            fig = ax.figure

        names = self.ranked_names()
        w = [self.weights.get(n, 0.0) for n in names]
        ax.bar(range(len(names)), w, tick_label=names, **kwargs)
        ax.set_ylabel("Akaike Weight")
        ax.set_title(f"Model Comparison ({self.criterion.upper()})")
        ax.set_ylim(0, 1.05)
        for tick in ax.get_xticklabels():
            tick.set_rotation(45)
            tick.set_ha("right")
        fig.tight_layout()
        return fig
