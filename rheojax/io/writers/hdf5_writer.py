"""HDF5 writer for rheological data."""

from __future__ import annotations

import enum
import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from rheojax.core._validation import REMOVED_OPTION_NAMES
from rheojax.core.data import RheoData
from rheojax.io._exceptions import RheoJaxValidationWarning, UnsupportedDataError
from rheojax.io.json_encoder import NumpyJSONEncoder, numpy_json_object_hook
from rheojax.logging import get_logger, log_io

logger = get_logger(__name__)

# Types that HDF5 can natively store as attributes
_HDF5_SCALAR_TYPES = (
    str,
    int,
    float,
    bool,
    complex,
    np.integer,
    np.floating,
    np.complexfloating,
    np.bool_,
)

# Sentinel for None values in HDF5 attributes
_NONE_SENTINEL = "__rheojax_None__"

# Group attribute listing the keys whose value is stored as JSON text
_JSON_KEYS_ATTR = "__rheojax_json_keys__"

# Attribute listing metadata keys whose value is None. Written for every
# metadata group; when present, a string equal to the None sentinel is a
# literal string rather than a None marker.
_NONE_KEYS_ATTR = "__rheojax_v1_none_keys__"

# Earlier name of the None-keys attribute; read only if it holds a JSON list
# of strings, otherwise it is ordinary user metadata.
_LEGACY_NONE_KEYS_ATTR = "__rheojax_none_keys__"

# User metadata keys starting with the reserved "__rheojax_" prefix are stored
# with this escape prefix so they cannot collide with bookkeeping attributes.
# Escape decoding applies only to groups carrying the v1 marker
# (_NONE_KEYS_ATTR, written for every group by this version); groups without it
# are read verbatim, so a legacy attribute that happens to start with the
# escape prefix keeps its name and cannot overwrite another key. Legacy rule for
# the round-1 marker (_LEGACY_NONE_KEYS_ATTR): a JSON list of strings is a
# None-key list, any other value is user data; neither enables escape decoding.
_RESERVED_PREFIX = "__rheojax_"
_ESCAPE_PREFIX = "__rheojax_esc__"


def _escape_key(key: str) -> str:
    return _ESCAPE_PREFIX + key if key.startswith(_RESERVED_PREFIX) else key


def _unescape_key(key: str) -> str:
    return key[len(_ESCAPE_PREFIX) :] if key.startswith(_ESCAPE_PREFIX) else key


def _read_key_list(group: Any, attr: str) -> set[str] | None:
    """Return the key list stored in ``attr``, or None if absent or not a JSON
    list of strings (a malformed value is then treated as user metadata)."""
    if attr not in group.attrs:
        return None
    try:
        keys = json.loads(_safe_decode_hdf5_string(group.attrs[attr]))
    except (ValueError, TypeError):
        return None
    if isinstance(keys, list) and all(isinstance(k, str) for k in keys):
        return set(keys)
    return None


def _contains_dict(values: list[Any] | tuple[Any, ...]) -> bool:
    """Return True if any (nested) element of ``values`` is a dict."""
    for item in values:
        if isinstance(item, dict):
            return True
        if isinstance(item, (list, tuple)) and _contains_dict(item):
            return True
    return False


def save_hdf5(
    data: RheoData,
    filepath: str | Path,
    compression: bool = True,
    compression_level: int = 4,
) -> None:
    """Save RheoData to HDF5 file.

    HDF5 is the recommended format for archiving rheological data. It provides:
    - Efficient storage with compression
    - Preservation of all metadata
    - Fast read/write performance
    - Cross-platform compatibility

    Args:
        data: RheoData object to save
        filepath: Output file path
        compression: Enable gzip compression (default: True)
        compression_level: Compression level 0-9 (default: 4)

    Raises:
        ImportError: If h5py not installed
        ValueError: If data is invalid
        IOError: If file cannot be written
    """
    try:
        import h5py
    except ImportError as exc:
        logger.error(
            "h5py import failed",
            error_type="ImportError",
            suggestion="pip install h5py",
            exc_info=True,
        )
        raise ImportError(
            "h5py is required for HDF5 writing. Install with: pip install h5py"
        ) from exc

    if not (0 <= compression_level <= 9):
        raise ValueError(f"compression_level must be 0-9, got {compression_level}")

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Determine compression settings
    compression_algorithm: str | None = None
    compression_opts = None
    if compression:
        compression_algorithm = "gzip"
        compression_opts = compression_level
        logger.debug(
            "Compression settings configured",
            algorithm=compression_algorithm,
            compression_level=compression_opts,
        )

    with log_io(logger, "write", filepath=str(filepath)) as ctx:
        # Atomic write: write to a temp file in the same directory, then rename.
        # This prevents corrupt files from interrupted writes.
        tmp_fd = None
        tmp_path = None
        try:
            tmp_fd, tmp_path = tempfile.mkstemp(dir=filepath.parent, suffix=".h5.tmp")
            os.close(tmp_fd)
            tmp_fd = None

            with h5py.File(tmp_path, "w") as f:
                # Store x and y data with explicit float64 preservation
                x_arr = np.asarray(data.x, dtype=np.float64)
                y_arr = np.asarray(data.y)
                # Preserve complex dtype; ensure real arrays are float64
                if not np.issubdtype(y_arr.dtype, np.complexfloating):
                    y_arr = np.asarray(y_arr, dtype=np.float64)

                logger.debug(
                    "Writing data arrays",
                    x_shape=x_arr.shape,
                    x_dtype=str(x_arr.dtype),
                    y_shape=y_arr.shape,
                    y_dtype=str(y_arr.dtype),
                    compression=compression_algorithm,
                )
                f.create_dataset(
                    "x",
                    data=x_arr,
                    compression=compression_algorithm,
                    compression_opts=compression_opts,
                )

                f.create_dataset(
                    "y",
                    data=y_arr,
                    compression=compression_algorithm,
                    compression_opts=compression_opts,
                )

                # Store units as attributes
                if data.x_units is not None:
                    f["x"].attrs["units"] = data.x_units
                if data.y_units is not None:
                    f["y"].attrs["units"] = data.y_units
                logger.debug(
                    "Units stored",
                    x_units=data.x_units,
                    y_units=data.y_units,
                )

                # Store domain
                f.attrs["domain"] = data.domain
                logger.debug("Domain stored", domain=data.domain)

                # Store the *declared* test_mode as a top-level attr
                # (belt-and-suspenders: also in metadata dict). An
                # auto-detected guess is never promoted to a declaration: the
                # reloaded container would otherwise fit under that protocol
                # with full confidence. The guess stays visible through
                # metadata["detected_test_mode"].
                test_mode = data._explicit_test_mode or data.metadata.get("test_mode")
                if test_mode is not None:
                    f.attrs["test_mode"] = str(getattr(test_mode, "value", test_mode))

                # Store metadata
                if data.metadata:
                    metadata_group = f.create_group("metadata")
                    dropped = _write_metadata_recursive(metadata_group, data.metadata)
                    logger.debug(
                        "Metadata written",
                        metadata_keys=list(data.metadata.keys()),
                    )
                    if dropped:
                        logger.warning(
                            "Some metadata keys could not be serialized "
                            "and were dropped from the HDF5 file",
                            dropped_keys=dropped,
                        )

                # Store rheojax version
                try:
                    import rheojax

                    f.attrs["rheojax_version"] = rheojax.__version__
                    logger.debug("Version stored", rheojax_version=rheojax.__version__)
                except ImportError:
                    pass

            # Atomic rename: only overwrites target after successful write
            os.replace(tmp_path, filepath)
            tmp_path = None  # Prevent cleanup since rename succeeded

        finally:
            # Clean up temp file if rename didn't happen (write failed)
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        ctx["data_points"] = len(data.x)  # type: ignore[arg-type]
        ctx["compression"] = compression
        ctx["has_metadata"] = bool(data.metadata)


def _write_metadata_recursive(
    group: Any,
    metadata: dict[str, Any],
    _path: str = "",
) -> list[str]:
    """Recursively write metadata to HDF5 group.

    Args:
        group: HDF5 group
        metadata: Metadata dictionary
        _path: Internal path prefix for logging (do not set externally)

    Returns:
        List of metadata key paths that could not be serialized.
    """
    dropped_keys: list[str] = []
    json_keys: list[str] = []
    none_keys: list[str] = []

    seen_keys: set[str] = set()
    for key, value in metadata.items():
        # HDF5 names/attrs must be str (e.g. Mastercurve shift_factors have
        # float temperature keys).
        key = str(key)
        full_key = f"{_path}/{key}" if _path else key
        key = _escape_key(key)
        if key in seen_keys:
            # e.g. {1: a, "1": b}: str() collision would silently overwrite
            logger.warning("Metadata key collision after str(): %s dropped", full_key)
            dropped_keys.append(full_key)
            continue
        seen_keys.add(key)

        if value is None:
            # None is not HDF5-storable; store as sentinel string
            group.attrs[key] = _NONE_SENTINEL
            none_keys.append(key)
            continue

        # Convert enum values to their underlying Python type
        # (h5py can't serialize str-enum subclasses directly)
        if isinstance(value, enum.Enum):
            value = value.value

        # Lists holding dicts and dicts with non-str keys (e.g. float
        # temperatures) cannot round-trip through attrs/groups: store as JSON
        # and record the key so the reader decodes it (types preserved).
        # Sequences of mixed element types (e.g. [1, "a"] or [None, 2.0]) would
        # be coerced by NumPy to a common dtype (ints become strings) or to an
        # object array HDF5 cannot hold: keep their types through the same JSON
        # encoding.
        lossy_ints = _lossy_int_sequence(value)
        if lossy_ints is not None:
            value = lossy_ints
        mixed_sequence = lossy_ints is not None or (
            (
                isinstance(value, (list, tuple))
                or (isinstance(value, np.ndarray) and value.dtype.kind == "O")
            )
            and _sequence_kind(value) is None
        )
        if (
            (isinstance(value, dict) and not all(isinstance(k, str) for k in value))
            or (isinstance(value, (list, tuple)) and _contains_dict(value))
            or mixed_sequence
        ):
            try:
                if isinstance(value, np.ndarray):
                    value = value.tolist()
                if mixed_sequence and not _is_json_native(value):
                    # The encoder would silently str() opaque objects; take the
                    # warned string fallback instead.
                    raise TypeError("sequence holds non-JSON-native elements")
                payload = json.dumps(value, cls=NumpyJSONEncoder, preserve_keys=True)
                if len(payload) > 60_000:  # HDF5 attrs are limited to 64 KB
                    import h5py

                    group.create_dataset(key, data=payload, dtype=h5py.string_dtype())
                else:
                    group.attrs[key] = payload
                json_keys.append(key)
                continue
            except (TypeError, ValueError):
                pass  # fall through to the legacy handling below

        if isinstance(value, dict):
            subgroup = group.create_group(key)
            dropped_keys.extend(
                _write_metadata_recursive(subgroup, value, _path=full_key)
            )
            continue

        if isinstance(value, (list, tuple)):
            try:
                if mixed_sequence:
                    # JSON encoding above failed: never coerce silently.
                    raise TypeError("mixed-type sequence")
                if value and all(isinstance(v, str) for v in value):
                    _store_array(group, key, np.array(value, dtype=object))
                else:
                    _store_array(group, key, np.array(value))
            except (TypeError, ValueError):
                _store_mixed_as_string(group, key, full_key, value)
            continue

        if isinstance(value, np.ndarray):
            try:
                if mixed_sequence:
                    raise TypeError("mixed-type sequence")
                _store_array(group, key, value)
            except (TypeError, ValueError):
                _store_mixed_as_string(group, key, full_key, value)
            continue

        if _is_oversized_int(value):
            # Beyond the int64/uint64 range HDF5 has no native integer: keep
            # the exact value through the versioned JSON encoding.
            group.attrs[key] = json.dumps(value)
            json_keys.append(key)
            continue

        if isinstance(value, _HDF5_SCALAR_TYPES):
            group.attrs[key] = value
            continue

        # Last resort: stringify
        try:
            group.attrs[key] = str(value)
            logger.debug(
                "Metadata stringified for storage",
                key=full_key,
                original_type=type(value).__name__,
            )
        except (TypeError, ValueError, OSError):
            dropped_keys.append(full_key)
            logger.warning(
                "Could not serialize metadata key — value dropped",
                key=full_key,
                value_type=type(value).__name__,
            )
            warnings.warn(
                f"Metadata key '{full_key}' could not be serialized "
                f"(value of type {type(value).__name__}) and was dropped "
                f"from the HDF5 file",
                RheoJaxValidationWarning,
                stacklevel=4,
            )

    if json_keys:
        group.attrs[_JSON_KEYS_ATTR] = json.dumps(json_keys)
    group.attrs[_NONE_KEYS_ATTR] = json.dumps(none_keys)

    return dropped_keys


def _is_oversized_int(value: Any) -> bool:
    """True for a Python int outside the native HDF5 integer range."""
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and not (-(2**63) <= value < 2**64)
    )


def _exact_int_structure(value: Any) -> Any:
    """Nested lists of exact Python ints, or ``_NOT_INTS`` if any leaf is not an int.

    NumPy integer scalars and object arrays are normalised so that no value is
    judged (or stored) through a lossy NumPy promotion.
    """
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "iuO":
            return _NOT_INTS
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        out = []
        for v in value:
            v = _exact_int_structure(v)
            if v is _NOT_INTS:
                return _NOT_INTS
            out.append(v)
        return out
    if isinstance(value, (bool, np.bool_)):
        return _NOT_INTS
    if isinstance(value, (int, np.integer)):
        return int(value)
    return _NOT_INTS


_NOT_INTS = object()


def _lossy_int_sequence(value: Any) -> list | None:
    """Exact-int nested list when NumPy cannot hold ``value`` as one integer array.

    ``[2**63 - 1, 2**63]`` or ``[-1, 2**63]`` mix int64 and uint64 values, which
    NumPy promotes to float64 (losing the integer type and low bits); the same
    holds for NumPy integer scalars, nested lists and object arrays. Ragged
    nesting is also reported, since it has no array form. Returns None when the
    value is not an all-integer sequence or an integer array stores it exactly.
    """
    if not isinstance(value, (list, tuple, np.ndarray)):
        return None
    exact = _exact_int_structure(value)
    if exact is _NOT_INTS or not exact:
        return None
    try:
        arr = np.array(exact)
    except (OverflowError, ValueError):
        return exact
    if arr.dtype.kind in "iu" and arr.tolist() == exact:
        return None
    return exact


def _sequence_kind(value: Any) -> str | None:
    """Classify a metadata value as all-strings ("s"), all-bools ("b"), all-numbers
    ("n") or None.

    None means the elements are of mixed kinds (or of a kind NumPy would coerce
    unpredictably, e.g. ``None``), so the sequence cannot be stored as one
    typed array without altering values.
    """
    if isinstance(value, (str, np.str_, bytes)):
        return "s"
    if isinstance(value, (bool, np.bool_)):
        return "b"  # distinct from numbers: [True, 2] must not become [1, 2]
    if _is_oversized_int(value):
        return None
    if isinstance(value, (int, float, complex, np.number)):
        return "n"
    if isinstance(value, np.ndarray):
        if value.dtype.kind in ("U", "S"):
            return "s"
        if value.dtype.kind == "b":
            return "b"
        if value.dtype.kind != "O":
            return "n"
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        kinds = {_sequence_kind(v) for v in value}
        if len(kinds) == 0:
            return "n"
        return kinds.pop() if len(kinds) == 1 else None
    return None


def _is_json_native(value: Any) -> bool:
    """True when every leaf is None, a str/number/bool, or NumPy scalar/array."""
    if value is None or isinstance(
        value, (str, bool, int, float, complex, np.generic, np.ndarray)
    ):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_json_native(v) for v in value)
    if isinstance(value, dict):
        return all(_is_json_native(v) for v in value.values())
    return False


def _store_mixed_as_string(group: Any, key: str, full_key: str, value: Any) -> None:
    """Last-resort storage of an unencodable sequence, with an explicit warning."""
    group.attrs[key] = str(value)
    logger.warning(
        "Metadata key '%s' contains mixed-type list, stored as string representation",
        full_key,
    )
    warnings.warn(
        f"Metadata key '{full_key}' contains mixed-type list, "
        f"stored as string representation",
        RheoJaxValidationWarning,
        stacklevel=5,
    )


def _store_array(group: Any, key: str, arr: np.ndarray) -> None:
    """Store a metadata array as an attribute, or as a dataset if it is large.

    HDF5 attributes are limited to 64 KB. Fixed-width numpy string arrays
    (dtype ``U``/``S``) have no HDF5 equivalent and are stored as
    variable-length strings.
    """
    import h5py

    kwargs: dict[str, Any] = {}
    if arr.dtype.kind in ("U", "S", "O"):
        arr = arr.astype(object)
        kwargs["dtype"] = h5py.string_dtype()
        nbytes = sum(len(str(v).encode("utf-8")) + 16 for v in arr.flat)
    else:
        nbytes = arr.nbytes
    if nbytes > 60_000:
        group.create_dataset(key, data=arr, **kwargs)
    else:
        group.attrs.create(key, arr, **kwargs)


def _contains_dict(value: Any) -> bool:
    return isinstance(value, dict) or (
        isinstance(value, (list, tuple)) and any(_contains_dict(v) for v in value)
    )


def save_fit_result_hdf5(
    result: Any,
    filepath: str | Path,
    compression: bool = True,
    compression_level: int = 4,
) -> None:
    """Save a FitResult to HDF5 file.

    Stores model parameters, statistics, fitted curve, and metadata
    in a structured HDF5 layout.

    Args:
        result: A FitResult instance (from rheojax.core.fit_result).
        filepath: Output file path.
        compression: Enable gzip compression (default: True).
        compression_level: Compression level 0-9 (default: 4).

    Raises:
        ImportError: If h5py not installed.
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "h5py is required for HDF5 writing. Install with: pip install h5py"
        ) from exc

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    comp_algo: str | None = "gzip" if compression else None
    comp_opts = compression_level if compression else None

    # Atomic write: write to a temp file in the same directory, then rename.
    tmp_fd = None
    tmp_path = None
    try:
        tmp_fd, tmp_path = tempfile.mkstemp(dir=filepath.parent, suffix=".h5.tmp")
        os.close(tmp_fd)
        tmp_fd = None

        with h5py.File(tmp_path, "w") as f:
            f.attrs["rheojax_type"] = "FitResult"
            f.attrs["model_name"] = result.model_name or ""
            f.attrs["model_class_name"] = result.model_class_name or ""
            f.attrs["protocol"] = result.protocol or ""
            f.attrs["n_params"] = result.n_params
            f.attrs["n_data"] = int(result.n_data)

            # Store scalar statistics (including non-finite NaN/Inf values —
            # HDF5 attrs support IEEE754 NaN/Inf, and dropping them silently
            # would hide degenerate fits; matches save_fit_result_npz).
            for attr_name in (
                "r_squared",
                "adj_r_squared",
                "aic",
                "bic",
                "aicc",
                "rmse",
                "mae",
            ):
                val = getattr(result, attr_name, None)
                if val is not None:
                    f.attrs[attr_name] = float(val)

            # Parameters
            params_grp = f.create_group("params")
            for name, value in result.params.items():
                params_grp.attrs[name] = float(value)
            # HDF5 attributes iterate alphabetically; persist the declared
            # order so the covariance rows/columns can be matched on load.
            f.attrs["param_names"] = json.dumps(list(result.params.keys()))
            f.attrs["success"] = bool(result.success)

            pcov = getattr(result.optimization_result, "pcov", None)
            if pcov is not None:
                f.create_dataset("covariance", data=np.asarray(pcov, dtype=np.float64))

            # Optimizer-side state the statistics depend on (mirrors
            # FitResult._save_npz): the exact residual vector, whether it is in
            # log10 space or normalized, and the iteration count.
            opt = result.optimization_result
            if opt is not None:
                f.attrs["is_complex_split"] = bool(
                    getattr(opt, "_is_complex_split", False)
                )
                nit = getattr(opt, "nit", None)
                if nit is not None:
                    f.attrs["nit"] = int(nit)
                opt_residuals = getattr(opt, "residuals", None)
                if opt_residuals is not None:
                    f.create_dataset(
                        "residuals",
                        data=np.asarray(opt_residuals),
                        compression=comp_algo,
                        compression_opts=comp_opts,
                    )
                    f.attrs["use_log_residuals"] = bool(
                        getattr(opt, "_use_log_residuals", False)
                    )
                    if getattr(opt, "_log_floor", None) is not None:
                        f.attrs["log_floor"] = float(opt._log_floor)
                    norm_w = getattr(opt, "_normalization_weights", None)
                    if norm_w is not None:
                        f.create_dataset(
                            "normalization_weights",
                            data=np.asarray(norm_w),
                            compression=comp_algo,
                            compression_opts=comp_opts,
                        )

            # Parameter units
            if result.params_units:
                units_grp = f.create_group("params_units")
                for name, unit in result.params_units.items():
                    units_grp.attrs[name] = str(unit)

            # Fitted curve
            if result.fitted_curve is not None:
                arr = np.asarray(result.fitted_curve)
                f.create_dataset(
                    "fitted_curve",
                    data=arr,
                    compression=comp_algo,
                    compression_opts=comp_opts,
                )

            # Input data
            if result.X is not None:
                f.create_dataset(
                    "input_x",
                    data=np.asarray(result.X),
                    compression=comp_algo,
                    compression_opts=comp_opts,
                )
            if result.y is not None:
                f.create_dataset(
                    "input_y",
                    data=np.asarray(result.y),
                    compression=comp_algo,
                    compression_opts=comp_opts,
                )

            # Timestamp
            if result.timestamp:
                f.attrs["timestamp"] = result.timestamp

            # Free-form metadata (including error/error_type of failed fits),
            # through the same versioned encoder as RheoData metadata.
            if result.metadata:
                dropped = _write_metadata_recursive(
                    f.create_group("metadata"), dict(result.metadata)
                )
                if dropped:
                    logger.warning(
                        "Some FitResult metadata keys could not be serialized "
                        "and were dropped from the HDF5 file",
                        dropped_keys=dropped,
                    )

        # Atomic rename
        os.replace(tmp_path, filepath)
        tmp_path = None

    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    logger.info(
        "Saved FitResult to HDF5",
        filepath=str(filepath),
        model_name=result.model_name,
    )


def load_fit_result_hdf5(filepath: str | Path) -> Any:
    """Load a FitResult previously written by :func:`save_fit_result_hdf5`.

    This is the HDF5 counterpart of ``FitResult._load_npz``: it reconstructs
    a best-effort ``OptimizationResult`` from the stored ``y``/``fitted_curve``
    arrays (statistics not stored directly are set to backward-compatible defaults,
    matching ``FitResult._load_npz``; ``success``, the covariance matrix, the
    residual vector with its log/normalization flags, and ``nit`` are restored
    when present).

    Args:
        filepath: Path to the HDF5 file.

    Returns:
        Reconstructed FitResult.

    Raises:
        ImportError: If h5py not installed.
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a FitResult HDF5 archive.
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "h5py is required for HDF5 reading. Install with: pip install h5py"
        ) from exc

    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    from rheojax.core.fit_result import FitResult, _align_covariance
    from rheojax.utils.optimization import OptimizationResult

    with h5py.File(filepath, "r") as f:
        rheojax_type = f.attrs.get("rheojax_type")
        if isinstance(rheojax_type, bytes):
            rheojax_type = rheojax_type.decode("utf-8")
        if rheojax_type != "FitResult":
            raise ValueError(
                f"Not a FitResult HDF5 archive (rheojax_type={rheojax_type!r}): "
                f"{filepath}"
            )

        model_name = _safe_decode_hdf5_string(f.attrs.get("model_name", ""))
        model_class_name = _safe_decode_hdf5_string(f.attrs.get("model_class_name", ""))
        protocol = _safe_decode_hdf5_string(f.attrs.get("protocol", "")) or None
        n_params = int(f.attrs["n_params"])

        params: dict[str, float] = {}
        if "params" in f:
            params = {name: float(val) for name, val in f["params"].attrs.items()}
            # Restore the declared parameter order (attrs iterate alphabetically).
            if "param_names" in f.attrs:
                saved_order = json.loads(
                    _safe_decode_hdf5_string(f.attrs["param_names"])
                )
                if sorted(saved_order) == sorted(params):
                    params = {name: params[name] for name in saved_order}

        params_units: dict[str, str] = {}
        if "params_units" in f:
            params_units = {
                name: _safe_decode_hdf5_string(val)
                for name, val in f["params_units"].attrs.items()
            }

        fitted_curve = f["fitted_curve"][:] if "fitted_curve" in f else None
        X = f["input_x"][:] if "input_x" in f else None
        y = f["input_y"][:] if "input_y" in f else None
        timestamp = _safe_decode_hdf5_string(f.attrs.get("timestamp", ""))

        opt_result = None
        if y is not None and fitted_curve is not None:
            y_np = np.asarray(y)
            fitted_np = np.asarray(fitted_curve)
            is_complex = np.iscomplexobj(y_np)
            if "residuals" in f:
                # Exact residual vector persisted at save time (already in the
                # log10 / normalized space the fit used).
                residuals = np.asarray(f["residuals"][:])
            elif is_complex:
                residuals = np.concatenate(
                    [y_np.real - fitted_np.real, y_np.imag - fitted_np.imag]
                )
            else:
                residuals = (y_np - fitted_np).ravel()
            opt_result = OptimizationResult(
                x=np.array(list(params.values())),
                fun=float(np.sum(residuals**2)),
                pcov=_align_covariance(
                    f["covariance"][:] if "covariance" in f else None,
                    None,
                    list(params.keys()),
                ),
                # Archives written before "success" was persisted load as
                # successful, matching FitResult._load_npz.
                success=bool(f.attrs["success"]) if "success" in f.attrs else True,
                y_data=y_np,
                residuals=residuals,
                # Persisted n_data wins; fallback is the 2N-real convention
                # (residuals.size) for complex data.
                n_data=(
                    int(f.attrs["n_data"])
                    if "n_data" in f.attrs
                    else (residuals.size if is_complex else len(y_np))
                ),
                _is_complex_split=(
                    bool(f.attrs["is_complex_split"])
                    if "is_complex_split" in f.attrs
                    else is_complex
                ),
                _use_log_residuals=bool(f.attrs.get("use_log_residuals", False)),
                _log_floor=(
                    float(f.attrs["log_floor"]) if "log_floor" in f.attrs else None
                ),
                _normalization_weights=(
                    np.asarray(f["normalization_weights"][:])
                    if "normalization_weights" in f
                    else None
                ),
                # Archives saved before nit was persisted have no count.
                nit=int(f.attrs["nit"]) if "nit" in f.attrs else None,
            )

        # Restore the statistics computed at save time (they honour the fit's
        # weighting/log-residual conventions, which are not recoverable here).
        persisted_stats = {
            k: float(f.attrs[k])
            for k in ("r_squared", "adj_r_squared", "rmse", "mae", "aic", "bic", "aicc")
            if k in f.attrs
        }

        return FitResult(
            model_name=model_name,
            model_class_name=model_class_name,
            protocol=protocol,
            params=params,
            params_units=params_units,
            n_params=n_params,
            optimization_result=opt_result,
            fitted_curve=fitted_curve,
            X=X,
            y=y,
            timestamp=timestamp,
            # Archives written before metadata was persisted have no group.
            metadata=(
                _read_metadata_recursive(f["metadata"]) if "metadata" in f else {}
            ),
            _persisted_stats=persisted_stats or None,
        )


def load_hdf5(filepath: str | Path) -> RheoData:
    """Load RheoData from HDF5 file.

    Args:
        filepath: Path to HDF5 file

    Returns:
        RheoData object

    Raises:
        ImportError: If h5py not installed
        FileNotFoundError: If file doesn't exist
        ValueError: If file format is invalid
    """
    try:
        import h5py
    except ImportError as exc:
        logger.error(
            "h5py import failed",
            error_type="ImportError",
            suggestion="pip install h5py",
            exc_info=True,
        )
        raise ImportError(
            "h5py is required for HDF5 reading. Install with: pip install h5py"
        ) from exc

    filepath = Path(filepath)
    if not filepath.exists():
        logger.error(
            "File not found",
            filepath=str(filepath),
            error_type="FileNotFoundError",
        )
        raise FileNotFoundError(f"File not found: {filepath}")

    with log_io(logger, "read", filepath=str(filepath)) as ctx:
        with h5py.File(filepath, "r") as f:
            # Load data
            x = f["x"][:]
            y = f["y"][:]
            logger.debug(
                "Data arrays loaded",
                x_shape=x.shape,
                y_shape=y.shape,
            )

            # Load units
            # R6-HDF5-001: h5py may return bytes instead of str on some
            # platforms/backends. Decode to str for downstream compatibility.
            x_units = f["x"].attrs.get("units", None)
            if isinstance(x_units, (bytes, str)):
                x_units = _safe_decode_hdf5_string(x_units)
            y_units = f["y"].attrs.get("units", None)
            if isinstance(y_units, (bytes, str)):
                y_units = _safe_decode_hdf5_string(y_units)
            logger.debug(
                "Units loaded",
                x_units=x_units,
                y_units=y_units,
            )

            # Load domain
            # R6-HDF5-002: Decode bytes for top-level string attrs.
            domain = f.attrs.get("domain", "time")
            if isinstance(domain, (bytes, str)):
                domain = _safe_decode_hdf5_string(domain)
            logger.debug("Domain loaded", domain=domain)

            # Load metadata
            metadata = {}
            if "metadata" in f:
                metadata = _read_metadata_recursive(f["metadata"])
                logger.debug(
                    "Metadata loaded",
                    metadata_keys=list(metadata.keys()),
                )

            # Reject legacy DMTA files only after loading the required datasets,
            # so malformed files still report missing x/y before geometry.
            geometry_markers = (
                f.attrs.get("measurement_geometry"),
                f.attrs.get(REMOVED_OPTION_NAMES[0]),
                metadata.get("measurement_geometry"),
                metadata.get(REMOVED_OPTION_NAMES[0]),
            )
            for marker in geometry_markers:
                marker = _normalize_hdf5_geometry_marker(marker)
                if marker in {"tension", "tensile", "bending", "compression"}:
                    raise UnsupportedDataError(
                        f"Unsupported measurement geometry: {marker}"
                    )
            for removed_option in REMOVED_OPTION_NAMES:
                metadata.pop(removed_option, None)

            # Restore test_mode from top-level attrs
            # into metadata (belt-and-suspenders with metadata dict)
            # R6-HDF5-003: Decode bytes for top-level string attrs.
            test_mode = f.attrs.get("test_mode", None)
            if test_mode is not None:
                test_mode = _safe_decode_hdf5_string(test_mode)
                if "test_mode" not in metadata:
                    metadata["test_mode"] = test_mode

            ctx["data_points"] = len(x)
            ctx["has_metadata"] = bool(metadata)
            ctx["domain"] = domain

            return RheoData(
                x=x,
                y=y,
                x_units=x_units,
                y_units=y_units,
                domain=domain,
                initial_test_mode=metadata.get("test_mode"),
                metadata=metadata,
                validate=True,
            )


_MAX_HDF5_STRING_LEN = 1_000_000  # Generous cap on string attributes from HDF5 files


def _normalize_hdf5_geometry_marker(value: Any) -> str | None:
    """Normalize a scalar or one-element HDF5 string attribute."""
    if isinstance(value, np.ndarray):
        if value.size != 1:
            return None
        value = value.reshape(-1)[0]
    elif isinstance(value, (list, tuple)):
        if len(value) != 1:
            return None
        value = value[0]

    if isinstance(value, np.generic):
        value = value.item()
    if not isinstance(value, (bytes, str)):
        return None
    return _safe_decode_hdf5_string(value).strip().lower()


def _safe_decode_hdf5_string(
    value: bytes | str, max_len: int = _MAX_HDF5_STRING_LEN
) -> str:
    """Decode a string value read from HDF5 attributes.

    Rejects (rather than silently truncating) strings past max_len: this
    project's integrity principle is no silent data loss, so an oversize
    attribute — most likely a corrupt or hostile file, since RheoJAX's own
    writer never produces metadata this large — must fail loudly instead of
    round-tripping as quietly-corrupted data.
    """
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if len(value) > max_len:
        raise ValueError(
            f"HDF5 string attribute exceeds max length ({len(value)} > "
            f"{max_len} chars); refusing to silently truncate it."
        )
    return value


def _read_metadata_recursive(group: Any) -> dict[str, Any]:
    """Recursively read metadata from HDF5 group.

    Args:
        group: HDF5 group

    Returns:
        Metadata dictionary
    """
    metadata: dict[str, Any] = {}

    markers: set[str] = set()
    json_keys_read = _read_key_list(group, _JSON_KEYS_ATTR)
    json_keys: set[str] = json_keys_read or set()
    if json_keys_read is not None:
        markers.add(_JSON_KEYS_ATTR)

    # Files that record their None keys distinguish a None value from a
    # literal string equal to the sentinel; older files do not.
    none_keys: set[str] | None = None
    for attr in (_NONE_KEYS_ATTR, _LEGACY_NONE_KEYS_ATTR):
        none_keys = _read_key_list(group, attr)
        if none_keys is not None:
            markers.add(attr)
            break
    versioned = _NONE_KEYS_ATTR in markers

    def decode(stored: str) -> str:
        return _unescape_key(stored) if versioned else stored

    # Read attributes
    for key, value in group.attrs.items():
        if key in markers:
            continue
        name = decode(key)
        # h5py may return bytes instead of str on some platforms
        if isinstance(value, bytes):
            value = _safe_decode_hdf5_string(value)
        elif isinstance(value, str):
            value = _safe_decode_hdf5_string(value)
        # R8-IO-003: decode numpy arrays of bytes from h5py string_dtype()
        elif hasattr(value, "dtype") and hasattr(value, "tolist"):
            try:
                items = value.tolist()
                if not isinstance(items, list):
                    # 0-d array: tolist() returns a scalar — unwrap to Python native type
                    if isinstance(items, (bytes, str)):
                        value = _safe_decode_hdf5_string(items)
                    else:
                        # int, float, bool, None — unwrap from 0-d numpy array
                        value = items
                elif items and isinstance(items[0], bytes):
                    value = [
                        _safe_decode_hdf5_string(v) if isinstance(v, bytes) else str(v)
                        for v in items
                    ]
                elif items and isinstance(items[0], str):
                    value = [_safe_decode_hdf5_string(v) for v in items]
            except (AttributeError, UnicodeDecodeError):
                pass
        if key in json_keys and isinstance(value, str):
            metadata[name] = json.loads(value, object_hook=numpy_json_object_hook)
        # Restore None values from sentinel (backward-compatible with old "__None__")
        elif isinstance(value, str) and (
            key in none_keys
            if none_keys is not None
            else value in (_NONE_SENTINEL, "__None__")
        ):
            metadata[name] = None
        else:
            metadata[name] = value

    # VIS-HDF-001: Move import to top of function (not inside for loop).
    # Python caches modules so repeated imports are cheap, but placing import
    # inside a loop is misleading and signals incomplete refactoring.
    import h5py

    # Read subgroups and datasets.
    # HDF5-READ-001: attrs are loaded first; skip any dataset/subgroup whose
    # name collides with an already-loaded attribute.  Without this guard the
    # dataset loop would silently overwrite the attribute value, corrupting
    # metadata that was intentionally stored as a scalar attribute (e.g.
    # test_mode stored as belt-and-suspenders duplicates).
    for key in group.keys():
        name = decode(key)
        if name in metadata:
            # Attribute with the same name already loaded — skip the
            # dataset/subgroup to preserve the attribute's value.
            logger.debug(
                "Skipping HDF5 dataset/subgroup — name collides with "
                "previously loaded attribute; attribute value is kept",
                key=key,
            )
            continue
        if isinstance(group[key], h5py.Group):
            metadata[name] = _read_metadata_recursive(group[key])
        elif key in json_keys:
            metadata[name] = json.loads(
                _safe_decode_hdf5_string(group[key].asstr()[()]),
                object_hook=numpy_json_object_hook,
            )
        else:
            raw = group[key][:]
            # Sanitise string datasets the same way as attributes
            if hasattr(raw, "dtype") and raw.dtype.kind in ("S", "U", "O"):
                try:
                    items = raw.tolist()
                    if isinstance(items, (bytes, str)):
                        raw = _safe_decode_hdf5_string(items)
                    elif isinstance(items, list) and items:
                        raw = [
                            (
                                _safe_decode_hdf5_string(v)
                                if isinstance(v, (bytes, str))
                                else v
                            )
                            for v in items
                        ]
                except (AttributeError, UnicodeDecodeError):
                    pass
            metadata[name] = raw

    return metadata
