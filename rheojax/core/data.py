"""RheoData class - JAX-native rheological data container.

This module provides the RheoData abstraction for rheological data that supports
both NumPy and JAX arrays with additional features for rheological analysis.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import InitVar, dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing helper only
    import jax.numpy as jnp_typing

    from rheojax.core.test_modes import TestModeEnum
else:
    jnp_typing = np

from rheojax.core.jax_config import safe_import_jax
from rheojax.logging import get_logger

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()
HAS_JAX = True

# Module-level logger
logger = get_logger(__name__)


type ArrayLike = np.ndarray | jnp_typing.ndarray | list | tuple


def _coerce_ndarray(data: ArrayLike | jnp_typing.ndarray | None) -> np.ndarray:
    """Convert any array-like input to a NumPy array for scalar ops."""
    if data is None:
        logger.error("Array data is None during conversion")
        raise ValueError("Array data must be initialized before conversion")
    if isinstance(data, np.ndarray):
        return data
    if HAS_JAX and isinstance(data, jnp.ndarray):
        logger.debug(
            "Converting JAX array to NumPy",
            from_type="jax.ndarray",
            to_type="np.ndarray",
        )
        return np.asarray(data)
    logger.debug(
        "Converting array-like to NumPy",
        from_type=type(data).__name__,
        to_type="np.ndarray",
    )
    return np.asarray(data)


def _check_dtype(arr: np.ndarray, name: str, *, allow_complex: bool = False) -> None:
    """Raise if arr's dtype is not numeric.

    Rejects bool and object dtypes (e.g. an accidental 0/1 mask array),
    which would otherwise silently pass NaN/finite checks and be treated
    as real physical data.
    """
    kind = arr.dtype.kind
    allowed_kinds = "fiu" + ("c" if allow_complex else "")
    if kind not in allowed_kinds:
        kinds_desc = "floating/integer" + (" or complex" if allow_complex else "")
        raise ValueError(f"{name} data must be {kinds_desc}, got dtype {arr.dtype}")


def _copy_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy metadata so derived RheoData never aliases nested values."""
    try:
        return copy.deepcopy(metadata)
    except Exception:  # unpicklable/uncopyable value
        # shortcut: shallow copy; nested values stay shared, upgrade if a
        # caller needs isolation for such objects.
        return dict(metadata)


@dataclass(eq=False)
class RheoData:
    """JAX-native container for rheological data with NumPy/JAX array support.

    This class provides a unified interface for rheological data that supports
    both NumPy and JAX arrays with additional features needed for rheological
    analysis including automatic test mode detection, data validation, and
    domain-specific operations.

    Attributes:
        x: Independent variable data (e.g., time, frequency)
        y: Dependent variable data (e.g., stress, strain, modulus)
        x_units: Units for x-axis data
        y_units: Units for y-axis data
        domain: Data domain ('time' or 'frequency')
        metadata: Dictionary of additional metadata
        validate: Whether to validate data on creation
    """

    x: ArrayLike | None = None
    y: ArrayLike | None = None
    x_units: str | None = None
    y_units: str | None = None
    domain: str = "time"
    # Optional explicit test mode passed during initialization (e.g., relaxation/creep/oscillation)
    initial_test_mode: InitVar[str | None] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    validate: bool = True
    _explicit_test_mode: str | None = field(default=None, repr=False, init=False)
    _jax_cache: RheoData | None = field(default=None, repr=False, init=False)

    def __post_init__(self, initial_test_mode: str | None):
        """Initialize and validate RheoData."""
        logger.debug(
            "Creating RheoData",
            domain=self.domain,
            test_mode=initial_test_mode,
            validate=self.validate,
        )

        # Normalize metadata container (defensive — callers may pass None explicitly,
        # bypassing the type checker since dataclasses do not validate at runtime)
        # and always copy so two RheoData instances never alias the same dict.
        self.metadata = dict(self.metadata) if self.metadata else {}

        # Persist explicitly provided test mode into metadata and internal cache
        if initial_test_mode is not None:
            self._explicit_test_mode = initial_test_mode
            self.metadata["test_mode"] = initial_test_mode
            self.metadata["detected_test_mode"] = initial_test_mode
        elif self.metadata and "test_mode" in self.metadata:
            self._explicit_test_mode = self.metadata.get("test_mode")
            # R12-B-012: also populate "detected_test_mode" in the elif path so
            # that callers which read metadata["detected_test_mode"] (e.g. test
            # assertions and the GUI) see the same value regardless of whether
            # the mode was set at construction time or pre-populated in metadata.
            self.metadata["detected_test_mode"] = self._explicit_test_mode

        if self.x is None or self.y is None:
            logger.error("x and y data must be provided")
            raise ValueError("x and y data must be provided")

        # Convert to arrays
        self.x = self._ensure_array(self.x)
        self.y = self._ensure_array(self.y)

        x_array = _coerce_ndarray(self.x)
        y_array = _coerce_ndarray(self.y)

        # Log creation details after array conversion
        logger.debug(
            "RheoData arrays created",
            x_shape=x_array.shape,
            y_shape=y_array.shape,
            x_dtype=str(x_array.dtype),
            y_dtype=str(y_array.dtype),
        )

        if x_array.ndim == 0 or y_array.ndim == 0:
            logger.error(
                "Scalar (0-d) x or y data provided",
                x_shape=x_array.shape,
                y_shape=y_array.shape,
            )
            raise ValueError(
                "x and y must be at least 1-dimensional arrays, got 0-d input"
            )

        if x_array.ndim > 1:
            logger.error("x data is not 1-dimensional", x_shape=x_array.shape)
            raise ValueError(f"x must be 1-dimensional, got shape {x_array.shape}")

        # Validate shapes — allow (N,) x with (N,2) y for DMTA/GMM complex
        # data (G', G'' as separate columns). is_complex/y_real/y_imag/etc.
        # below recognize this (N,2) convention as well as complex dtype.
        if y_array.ndim > 2 or (y_array.ndim == 2 and y_array.shape[1] != 2):
            logger.error("y data has unsupported shape", y_shape=y_array.shape)
            raise ValueError(
                f"y must be 1-dimensional (real/complex), or 2-dimensional with "
                f"shape (N, 2) for the DMTA/GMM G'/G'' convention. Got shape {y_array.shape}"
            )

        if x_array.shape[0] != y_array.shape[0]:
            logger.error(
                "Shape mismatch between x and y data",
                x_shape=x_array.shape,
                y_shape=y_array.shape,
            )
            raise ValueError(
                f"x and y must have the same first dimension. "
                f"Got x: {x_array.shape}, y: {y_array.shape}"
            )

        # Validate data if requested
        if self.validate:
            self._validate_data()

    def __eq__(self, other: object) -> bool:
        """Array-aware equality.

        The dataclass-generated __eq__ (disabled via eq=False above) compares
        fields with plain `==`, which for x/y arrays returns an array rather
        than a bool and crashes with the classic "truth value of an array
        with more than one element is ambiguous" error. Compare arrays with
        np.array_equal instead.
        """
        if not isinstance(other, RheoData):
            return NotImplemented
        return (
            np.array_equal(_coerce_ndarray(self.x), _coerce_ndarray(other.x))
            and np.array_equal(_coerce_ndarray(self.y), _coerce_ndarray(other.y))
            and self.x_units == other.x_units
            and self.y_units == other.y_units
            and self.domain == other.domain
            and self.metadata == other.metadata
        )

    def __setattr__(self, name: str, value: object) -> None:
        """Invalidate the JAX and test-mode caches when the data is reassigned."""
        super().__setattr__(name, value)
        if name in ("x", "y") and hasattr(self, "_jax_cache"):
            super().__setattr__("_jax_cache", None)
        if name in ("x", "y", "domain", "x_units") and hasattr(self, "metadata"):
            # The auto-detected test mode is a function of these fields.
            if getattr(self, "_detected_test_mode", None) is not None:
                super().__setattr__("_detected_test_mode", None)
                super().__setattr__("_detected_confident", False)
                if self._explicit_test_mode is None:
                    self.metadata.pop("detected_test_mode", None)

    def _ensure_array(self, data: ArrayLike) -> np.ndarray:
        """Ensure data is a proper array."""
        if isinstance(data, (np.ndarray, jnp.ndarray)):
            return data
        elif isinstance(data, (list, tuple)):
            logger.debug(
                "Converting list/tuple to array", from_type=type(data).__name__
            )
            return np.array(data)
        else:
            logger.debug("Converting to array", from_type=type(data).__name__)
            return np.array(data)

    def _validate_data(self):
        """Validate data for common issues."""
        logger.debug(
            "Validating data",
            checks=["dtype", "nan", "finite", "monotonic", "negative_frequency"],
        )

        # Reject non-numeric dtypes (bool masks, object arrays) before the
        # NaN/finite checks below — those checks trivially pass for bool/int
        # data (never NaN, always finite), so a stray mask array would
        # otherwise be silently treated as real physical data.
        _check_dtype(_coerce_ndarray(self.x), "x")
        _check_dtype(_coerce_ndarray(self.y), "y", allow_complex=True)

        # Check for NaN values first (NaN is also non-finite)
        if isinstance(self.x, np.ndarray):
            if np.any(np.isnan(self.x)):
                logger.error("x data contains NaN values")
                raise ValueError("x data contains NaN values")
            if not np.all(np.isfinite(self.x)):
                logger.error("x data contains non-finite values")
                raise ValueError("x data contains non-finite values")
        elif isinstance(self.x, jnp.ndarray):
            if bool(jnp.any(jnp.isnan(self.x))):
                logger.error("x data contains NaN values")
                raise ValueError("x data contains NaN values")
            if not bool(jnp.all(jnp.isfinite(self.x))):
                logger.error("x data contains non-finite values")
                raise ValueError("x data contains non-finite values")

        if isinstance(self.y, np.ndarray):
            # Note: For complex arrays, np.isnan() returns True if EITHER
            # real or imaginary part is NaN. This is intentional — partial
            # NaN in complex modulus data is not physically meaningful.
            if np.any(np.isnan(self.y)):
                logger.error("y data contains NaN values")
                raise ValueError("y data contains NaN values")
            if not np.all(np.isfinite(self.y)):
                logger.error("y data contains non-finite values")
                raise ValueError("y data contains non-finite values")
        elif isinstance(self.y, jnp.ndarray):
            if bool(jnp.any(jnp.isnan(self.y))):
                logger.error("y data contains NaN values")
                raise ValueError("y data contains NaN values")
            if not bool(jnp.all(jnp.isfinite(self.y))):
                logger.error("y data contains non-finite values")
                raise ValueError("y data contains non-finite values")

        # Check for monotonic x-axis
        if len(self.x) > 1:
            if isinstance(self.x, np.ndarray):
                diffs = np.diff(self.x)
                if not (np.all(diffs > 0) or np.all(diffs < 0)):
                    logger.debug("x-axis is not monotonic")
                    warnings.warn("x-axis is not monotonic", UserWarning, stacklevel=2)
            elif isinstance(self.x, jnp.ndarray):
                diffs = jnp.diff(self.x)
                is_increasing = bool(jnp.all(diffs > 0))
                is_decreasing = bool(jnp.all(diffs < 0))
                if not (is_increasing or is_decreasing):
                    logger.debug("x-axis is not monotonic")
                    warnings.warn("x-axis is not monotonic", UserWarning, stacklevel=2)

        # Check for negative values in frequency domain
        if self.domain == "frequency":
            if isinstance(self.x, np.ndarray):
                if np.any(self.x <= 0):
                    logger.debug("x data contains non-positive frequency values")
                    warnings.warn(
                        "x data contains non-positive frequency values",
                        UserWarning,
                        stacklevel=2,
                    )
            elif isinstance(self.x, jnp.ndarray):
                if bool(jnp.any(self.x <= 0)):
                    logger.debug("x data contains non-positive frequency values")
                    warnings.warn(
                        "x data contains non-positive frequency values",
                        UserWarning,
                        stacklevel=2,
                    )
            if isinstance(self.y, np.ndarray):
                if np.any(np.real(self.y) < 0):
                    logger.debug("y data contains negative values in frequency domain")
                    warnings.warn(
                        "y data contains negative values in frequency domain",
                        UserWarning,
                        stacklevel=2,
                    )
            elif isinstance(self.y, jnp.ndarray):
                if bool(jnp.any(jnp.real(self.y) < 0)):
                    logger.debug("y data contains negative values in frequency domain")
                    warnings.warn(
                        "y data contains negative values in frequency domain",
                        UserWarning,
                        stacklevel=2,
                    )

        logger.debug("Data validation completed successfully")

    def to_jax(self) -> RheoData:
        """Convert arrays to JAX arrays.

        Returns cached result on subsequent calls — invalidated if x or y
        are reassigned.

        Returns:
            New RheoData with JAX arrays
        """
        if self._jax_cache is not None:
            return self._jax_cache

        logger.debug(
            "Converting RheoData to JAX arrays", from_type="numpy", to_type="jax"
        )
        if self.x is None or self.y is None:
            raise ValueError("RheoData.to_jax() requires non-None x and y data")
        x, y = self.x, self.y
        y_dtype = jnp.complex128 if np.iscomplexobj(y) else jnp.float64
        result = RheoData(
            x=jnp.array(x, dtype=jnp.float64),
            y=jnp.array(y, dtype=y_dtype),
            x_units=self.x_units,
            y_units=self.y_units,
            domain=self.domain,
            initial_test_mode=self._explicit_test_mode,
            metadata=_copy_metadata(self.metadata),
            validate=False,
        )
        self._jax_cache = result
        return result

    def to_numpy(self) -> RheoData:
        """Convert arrays to NumPy arrays.

        Uses np.asarray() for zero-copy conversion when possible, providing
        10-30% memory savings for large arrays (>100k points).

        Returns:
            New RheoData with NumPy arrays
        """
        logger.debug(
            "Converting RheoData to NumPy arrays", from_type="jax", to_type="numpy"
        )
        # Use asarray for zero-copy when array is already NumPy-compatible
        # Preserve dtype (handles both float64 and complex128)
        x_np = np.asarray(self.x)
        y_np = np.asarray(self.y)

        return RheoData(
            x=x_np,
            y=y_np,
            x_units=self.x_units,
            y_units=self.y_units,
            domain=self.domain,
            initial_test_mode=self._explicit_test_mode,
            metadata=_copy_metadata(self.metadata),
            validate=False,
        )

    def copy(self) -> RheoData:
        """Create a copy of the RheoData.

        Returns:
            Copy of the RheoData instance
        """
        logger.debug("Creating copy of RheoData")
        if self.x is None or self.y is None:
            raise ValueError("RheoData.copy() requires non-None x and y data")
        x, y = self.x, self.y
        return RheoData(
            x=x.copy() if hasattr(x, "copy") else x,
            y=y.copy() if hasattr(y, "copy") else y,
            x_units=self.x_units,
            y_units=self.y_units,
            domain=self.domain,
            initial_test_mode=self._explicit_test_mode,
            metadata=_copy_metadata(self.metadata),
            validate=False,
        )

    def update_metadata(self, metadata: dict[str, Any]):
        """Update metadata dictionary.

        Args:
            metadata: Dictionary of metadata to add/update
        """
        if logger.isEnabledFor(10):  # logging.DEBUG == 10
            logger.debug("Updating metadata", keys=list(metadata.keys()))
        # R10-DATA-001: Invalidate auto-detection cache when test_mode is updated.
        # Otherwise get_test_mode() continues returning the stale detected value
        # even after the caller explicitly sets metadata["test_mode"].
        if "test_mode" in metadata:
            self._detected_test_mode: TestModeEnum | None = None
            self._explicit_test_mode = metadata["test_mode"]  # R11-DATA-001: sync
            self.metadata.pop("detected_test_mode", None)  # R11-DATA-002: clear stale
        self.metadata.update(metadata)
        # Invalidate JAX cache since metadata snapshot is now stale
        if hasattr(self, "_jax_cache"):
            super().__setattr__("_jax_cache", None)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation.

        Returns:
            Dictionary with data and metadata
        """
        logger.debug("Converting RheoData to dictionary")
        if self.x is None or self.y is None:
            raise ValueError("RheoData.to_dict() requires non-None x and y data")
        x, y = self.x, self.y
        x_data = x.tolist() if hasattr(x, "tolist") else list(x)
        y_arr = np.asarray(y)

        data_dict: dict[str, Any] = {
            "x": x_data,
            "x_units": self.x_units,
            "y_units": self.y_units,
            "domain": self.domain,
            "metadata": self.metadata,
        }

        if np.iscomplexobj(y_arr):
            data_dict["y_real"] = np.real(y_arr).tolist()
            data_dict["y_imag"] = np.imag(y_arr).tolist()
        else:
            data_dict["y"] = y_arr.tolist()

        if self._explicit_test_mode is not None:
            data_dict["test_mode"] = self._explicit_test_mode

        return data_dict

    @classmethod
    def from_dict(cls, data_dict: dict[str, Any], validate: bool = True) -> RheoData:
        """Create from dictionary representation.

        Args:
            data_dict: Dictionary with data and metadata
            validate: Whether to validate the deserialized data (NaN/Inf/
                monotonicity checks). Defaults to True since this is a
                deserialization boundary for potentially external/edited
                payloads, matching the primary constructor's default.

        Returns:
            RheoData instance
        """
        logger.debug("Creating RheoData from dictionary")
        metadata = data_dict.get("metadata", {}) or {}
        test_mode = data_dict.get("test_mode")

        if "y_real" in data_dict and "y_imag" in data_dict:
            y = np.array(data_dict["y_real"]) + 1j * np.array(data_dict["y_imag"])
        else:
            y = np.array(data_dict["y"])

        return cls(
            x=np.array(data_dict["x"]),
            y=y,
            x_units=data_dict.get("x_units"),
            y_units=data_dict.get("y_units"),
            domain=data_dict.get("domain", "time"),
            metadata=dict(metadata),
            initial_test_mode=test_mode,
            validate=validate,
        )

    # NumPy-like interface
    @property
    def shape(self) -> tuple:
        """Shape of the y data."""
        return _coerce_ndarray(self.y).shape

    @property
    def ndim(self) -> int:
        """Number of dimensions of y data."""
        return _coerce_ndarray(self.y).ndim

    @property
    def size(self) -> int:
        """Size of y data."""
        return int(_coerce_ndarray(self.y).size)

    @property
    def dtype(self):
        """Data type of y data."""
        return _coerce_ndarray(self.y).dtype

    @property
    def is_complex(self) -> bool:
        """Check if y data represents complex modulus data.

        True for complex-dtype y (G* = G' + i*G'') and for the real-valued
        (N,2) DMTA/GMM convention (G', G'' as separate columns) — both
        encode the same storage/loss modulus split; see y_real/y_imag.
        """
        y = _coerce_ndarray(self.y)
        return bool(np.iscomplexobj(y) or (y.ndim == 2 and y.shape[1] == 2))

    @property
    def modulus(self) -> np.ndarray | None:
        """Get modulus of complex modulus data (|G*| = sqrt(G'^2 + G''^2))."""
        if self.is_complex:
            if self.y is None:
                raise ValueError("RheoData.modulus requires non-None y data")
            G_prime, G_double_prime = self.y_real, self.y_imag
            if isinstance(self.y, jnp.ndarray):
                return jnp.sqrt(G_prime**2 + G_double_prime**2)
            return np.sqrt(G_prime**2 + G_double_prime**2)
        return None

    @property
    def phase(self) -> np.ndarray | None:
        """Get phase angle of complex modulus data (delta = atan2(G'', G'))."""
        if self.is_complex:
            if self.y is None:
                raise ValueError("RheoData.phase requires non-None y data")
            G_prime, G_double_prime = self.y_real, self.y_imag
            if isinstance(self.y, jnp.ndarray):
                return jnp.arctan2(G_double_prime, G_prime)
            return np.arctan2(G_double_prime, G_prime)
        return None

    @property
    def y_real(self) -> np.ndarray | jnp_typing.ndarray:
        """Get real component of y data.

        For complex modulus data (G* = G' + i·G''), this returns the storage
        modulus (G'). For the real-valued (N,2) DMTA/GMM convention (G', G''
        as separate columns), this returns column 0 (G'). For plain real
        data, returns y unchanged.

        Returns:
            Real component of y data (G' for complex modulus)

        Example:
            >>> data = read_trios('frequency_sweep.txt')  # Returns complex G*
            >>> G_prime = data[0].y_real  # Storage modulus (G')
            >>> plt.loglog(data[0].x, G_prime, label="G'")
        """
        if self.y is None:
            raise ValueError("RheoData.y_real requires non-None y data")
        y = self.y
        # Invariant: __post_init__ always converts x/y via _ensure_array, so y is
        # never a bare list/tuple here — narrow for mypy, raise loudly if violated.
        if not isinstance(y, (np.ndarray, jnp.ndarray)):
            raise TypeError(
                f"RheoData.y_real: expected a converted ndarray, got {type(y).__name__}"
            )
        y_np = _coerce_ndarray(y)
        if np.iscomplexobj(y_np):
            if isinstance(y, jnp.ndarray):
                return jnp.real(y)
            return np.real(y)
        if y_np.ndim == 2 and y_np.shape[1] == 2:
            # (N,2) DMTA/GMM convention: column 0 is G' (storage modulus)
            return y[:, 0]
        return y

    @property
    def y_imag(self) -> np.ndarray | jnp_typing.ndarray:
        """Get imaginary component of y data.

        For complex modulus data (G* = G' + i·G''), this returns the loss
        modulus (G''). For the real-valued (N,2) DMTA/GMM convention (G', G''
        as separate columns), this returns column 1 (G''). For plain real
        data, returns zeros.

        Returns:
            Imaginary component of y data (G'' for complex modulus)

        Example:
            >>> data = read_trios('frequency_sweep.txt')  # Returns complex G*
            >>> G_double_prime = data[0].y_imag  # Loss modulus (G'')
            >>> plt.loglog(data[0].x, G_double_prime, label='G"')
        """
        if self.y is None:
            raise ValueError("RheoData.y_imag requires non-None y data")
        y = self.y
        # Invariant: __post_init__ always converts x/y via _ensure_array, so y is
        # never a bare list/tuple here — narrow for mypy, raise loudly if violated.
        if not isinstance(y, (np.ndarray, jnp.ndarray)):
            raise TypeError(
                f"RheoData.y_imag: expected a converted ndarray, got {type(y).__name__}"
            )
        y_np = _coerce_ndarray(y)
        if np.iscomplexobj(y_np):
            if isinstance(y, jnp.ndarray):
                return jnp.imag(y)
            return np.imag(y)
        if y_np.ndim == 2 and y_np.shape[1] == 2:
            # (N,2) DMTA/GMM convention: column 1 is G'' (loss modulus)
            return y[:, 1]
        if isinstance(y, jnp.ndarray):
            return jnp.zeros_like(y)
        return np.zeros_like(y)

    @property
    def storage_modulus(self) -> np.ndarray | jnp_typing.ndarray | None:
        """Get storage modulus (G') from complex modulus data.

        Alias for y_real that makes rheological intent explicit.

        Returns:
            Storage modulus (G') if data is complex, None otherwise

        Example:
            >>> data = read_trios('frequency_sweep.txt')
            >>> G_prime = data[0].storage_modulus
        """
        if self.is_complex:
            return self.y_real
        return None

    @property
    def loss_modulus(self) -> np.ndarray | jnp_typing.ndarray | None:
        """Get loss modulus (G'') from complex modulus data.

        Alias for y_imag that makes rheological intent explicit.

        Returns:
            Loss modulus (G'') if data is complex, None otherwise

        Example:
            >>> data = read_trios('frequency_sweep.txt')
            >>> G_double_prime = data[0].loss_modulus
        """
        if self.is_complex:
            return self.y_imag
        return None

    @property
    def tan_delta(self) -> np.ndarray | None:
        """Get loss tangent (tan δ = G''/G') from complex modulus data.

        The loss tangent quantifies the ratio of viscous to elastic response:
        - tan δ < 1: Elastic-dominant (solid-like)
        - tan δ > 1: Viscous-dominant (liquid-like)
        - tan δ = 1: Equal elastic and viscous contributions

        Returns:
            Loss tangent (dimensionless) if data is complex, None otherwise

        Example:
            >>> data = read_trios('frequency_sweep.txt')
            >>> tan_d = data[0].tan_delta
            >>> print(f"Material type: {'solid-like' if tan_d.mean() < 1 else 'liquid-like'}")
        """
        if self.is_complex:
            G_prime = self.y_real
            G_double_prime = self.y_imag
            # Avoid division by zero
            if isinstance(G_prime, jnp.ndarray):
                return jnp.where(G_prime > 0, G_double_prime / G_prime, jnp.nan)
            return np.where(G_prime > 0, G_double_prime / G_prime, np.nan)
        return None

    @property
    def test_mode(self) -> str:
        """Automatically detect or retrieve test mode.

        The test mode is detected based on data characteristics and cached
        in a private field. If already detected, returns the cached value. If
        explicitly set in metadata['test_mode'], returns that value.

        Returns:
            Test mode string (relaxation, creep, oscillation, rotation, unknown)
        """
        # metadata['test_mode'] is the live source of truth: check it first so a
        # direct `data.metadata['test_mode'] = ...` mutation takes effect, matching
        # this docstring's contract instead of silently deferring to the frozen
        # _explicit_test_mode snapshot taken at construction time.
        if "test_mode" in self.metadata:
            _raw = self.metadata["test_mode"]
            try:
                from rheojax.core.test_modes import TestMode

                return TestMode(_raw.lower()).value if isinstance(_raw, str) else _raw
            except (ValueError, AttributeError):
                return _raw

        # R8-DATA-001: check private cache first, avoid shared metadata dict
        _cached = getattr(self, "_detected_test_mode", None)
        if _cached is not None:
            return _cached

        # Fall back to explicitly provided test mode (kept for the case where
        # _explicit_test_mode was set without a corresponding metadata entry)
        if self._explicit_test_mode is not None:
            return self._explicit_test_mode

        # Lazy import to avoid circular dependency
        from rheojax.core.test_modes import detect_test_mode_with_confidence

        # Detect test mode
        logger.debug("Detecting test mode from data characteristics")
        mode, confident = detect_test_mode_with_confidence(self)
        self._detected_confident = confident

        # R8-DATA-001: cache in private field AND metadata for observability.
        # Metadata cache allows downstream code to check detected mode without
        # triggering re-detection, consistent with __post_init__ behavior.
        self._detected_test_mode = mode
        self.metadata["detected_test_mode"] = mode

        logger.debug("Test mode detected", test_mode=mode)

        return mode

    @property
    def test_mode_confident(self) -> bool:
        """Whether :attr:`test_mode` is declared or conclusively detected.

        False when the mode rests on y-monotonicity alone (a heuristic guess).
        """
        if self.metadata.get("test_mode") is not None or self._explicit_test_mode:
            return True
        _ = self.test_mode  # populates the detection cache
        return bool(getattr(self, "_detected_confident", False))

    @property
    def storage_modulus_label(self) -> str:
        """Get storage modulus label. Always returns "G'" (shear)."""
        return "G'"

    @property
    def loss_modulus_label(self) -> str:
        """Get loss modulus label. Always returns 'G"' (shear)."""
        return 'G"'

    def __getitem__(self, idx):
        """Support indexing and slicing."""
        if isinstance(idx, (int, np.integer)):
            return (self.x[idx], self.y[idx])
        else:
            logger.debug("Slicing RheoData", index_type=type(idx).__name__)
            return RheoData(
                x=self.x[idx],
                y=self.y[idx],
                x_units=self.x_units,
                y_units=self.y_units,
                domain=self.domain,
                initial_test_mode=self._explicit_test_mode,
                metadata=_copy_metadata(self.metadata),
                validate=False,
            )

    def __add__(self, other):
        """Add two RheoData objects or scalar."""
        if isinstance(other, RheoData):
            try:
                _axes_equal = np.array_equal(np.asarray(self.x), np.asarray(other.x))
            except Exception:
                _axes_equal = bool(jnp.all(self.x == other.x))
            if not _axes_equal:
                logger.error("x-axes must match for addition")
                raise ValueError("x-axes must match for addition")
            return RheoData(
                x=self.x,
                y=self.y + other.y,
                x_units=self.x_units,
                y_units=self.y_units,
                domain=self.domain,
                initial_test_mode=self._explicit_test_mode,
                metadata=_copy_metadata(self.metadata),
                validate=False,
            )
        else:
            return RheoData(
                x=self.x,
                y=self.y + other,
                x_units=self.x_units,
                y_units=self.y_units,
                domain=self.domain,
                initial_test_mode=self._explicit_test_mode,
                metadata=_copy_metadata(self.metadata),
                validate=False,
            )

    def __sub__(self, other):
        """Subtract two RheoData objects or scalar."""
        if isinstance(other, RheoData):
            try:
                _axes_equal = np.array_equal(np.asarray(self.x), np.asarray(other.x))
            except Exception:
                _axes_equal = bool(jnp.all(self.x == other.x))
            if not _axes_equal:
                logger.error("x-axes must match for subtraction")
                raise ValueError("x-axes must match for subtraction")
            return RheoData(
                x=self.x,
                y=self.y - other.y,
                x_units=self.x_units,
                y_units=self.y_units,
                domain=self.domain,
                initial_test_mode=self._explicit_test_mode,
                metadata=_copy_metadata(self.metadata),
                validate=False,
            )
        else:
            return RheoData(
                x=self.x,
                y=self.y - other,
                x_units=self.x_units,
                y_units=self.y_units,
                domain=self.domain,
                initial_test_mode=self._explicit_test_mode,
                metadata=_copy_metadata(self.metadata),
                validate=False,
            )

    def __mul__(self, other):
        """Multiply by scalar or another RheoData."""
        if isinstance(other, RheoData):
            try:
                _axes_equal = np.array_equal(np.asarray(self.x), np.asarray(other.x))
            except Exception:
                _axes_equal = bool(jnp.all(self.x == other.x))
            if not _axes_equal:
                logger.error("x-axes must match for multiplication")
                raise ValueError("x-axes must match for multiplication")
            y_result = self.y * other.y
        else:
            y_result = self.y * other

        return RheoData(
            x=self.x,
            y=y_result,
            x_units=self.x_units,
            y_units=self.y_units,
            domain=self.domain,
            initial_test_mode=self._explicit_test_mode,
            metadata=_copy_metadata(self.metadata),
            validate=False,
        )

    # Data operations
    def interpolate(self, new_x: ArrayLike) -> RheoData:
        """Interpolate data to new x values.

        Args:
            new_x: New x values for interpolation

        Returns:
            Interpolated RheoData
        """
        logger.debug(
            "Interpolating data",
            n_new_points=len(new_x) if hasattr(new_x, "__len__") else 1,
        )
        new_x = self._ensure_array(new_x)

        if self.x is None or self.y is None:
            raise ValueError("RheoData.interpolate() requires non-None x and y data")

        # Sort data into ascending x order for np.interp/jnp.interp compatibility
        # (both functions assume strictly increasing x)
        x_for_interp: ArrayLike = self.x
        y_for_interp: ArrayLike = self.y
        if len(x_for_interp) > 1:
            x_np = _coerce_ndarray(x_for_interp)
            diffs = np.diff(x_np)
            if not np.all(diffs > 0):  # not already strictly increasing
                # Covers both the strictly-decreasing case and genuinely
                # unsorted/mixed-sign x (which _validate_data only warns
                # about) — np.interp/jnp.interp silently produce wrong
                # values unless x is increasing.
                order = np.argsort(x_np)
                if isinstance(x_for_interp, jnp.ndarray):
                    x_for_interp = x_for_interp[order]
                    y_for_interp = y_for_interp[order]
                else:
                    x_for_interp = np.asarray(x_for_interp)[order]
                    y_for_interp = np.asarray(y_for_interp)[order]

        if np.iscomplexobj(y_for_interp):
            # Complex data: interpolate real and imaginary parts separately.
            # jnp.interp and np.interp do not support complex arrays — the
            # imaginary part would be silently discarded.
            if isinstance(x_for_interp, jnp.ndarray):
                new_y_real = jnp.interp(new_x, x_for_interp, jnp.real(y_for_interp))
                new_y_imag = jnp.interp(new_x, x_for_interp, jnp.imag(y_for_interp))
            else:
                new_y_real = np.interp(new_x, x_for_interp, np.real(y_for_interp))
                new_y_imag = np.interp(new_x, x_for_interp, np.imag(y_for_interp))
            new_y = new_y_real + 1j * new_y_imag
        elif getattr(y_for_interp, "ndim", 1) == 2 and y_for_interp.shape[1] == 2:
            # (N, 2) real/imag (DMTA/GMM G'/G'' convention): interpolate each
            # column independently, same as the complex branch above.
            if isinstance(x_for_interp, jnp.ndarray):
                new_y = jnp.stack(
                    [
                        jnp.interp(new_x, x_for_interp, y_for_interp[:, 0]),
                        jnp.interp(new_x, x_for_interp, y_for_interp[:, 1]),
                    ],
                    axis=1,
                )
            else:
                new_y = np.stack(
                    [
                        np.interp(new_x, x_for_interp, y_for_interp[:, 0]),
                        np.interp(new_x, x_for_interp, y_for_interp[:, 1]),
                    ],
                    axis=1,
                )
        elif isinstance(x_for_interp, jnp.ndarray) or isinstance(
            y_for_interp, jnp.ndarray
        ):
            # Use JAX interpolation
            new_y = jnp.interp(new_x, x_for_interp, y_for_interp)
        else:
            # Use NumPy interpolation
            new_y = np.interp(new_x, x_for_interp, y_for_interp)

        return RheoData(
            x=new_x,
            y=new_y,
            x_units=self.x_units,
            y_units=self.y_units,
            domain=self.domain,
            initial_test_mode=self._explicit_test_mode,
            metadata=_copy_metadata(self.metadata),
            validate=False,
        )

    def resample(self, n_points: int) -> RheoData:
        """Resample data to specified number of points.

        Args:
            n_points: Number of points to resample to

        Returns:
            Resampled RheoData
        """
        logger.debug("Resampling data", n_points=n_points, domain=self.domain)
        x_array = _coerce_ndarray(self.x)

        # Detect log-vs-linear spacing from the data itself rather than trusting
        # `domain` alone: relaxation/creep data (domain == "time") is routinely
        # sampled on a log-time grid, and unconditionally using linspace there
        # silently under-resolves the fast-decay region.
        use_log = self.domain == "frequency"
        if not use_log and x_array.size > 2 and np.all(x_array > 0):
            diffs = np.diff(x_array)
            log_diffs = np.diff(np.log(x_array))
            linear_cv = (
                np.std(diffs) / abs(np.mean(diffs)) if np.mean(diffs) != 0 else np.inf
            )
            log_cv = (
                np.std(log_diffs) / abs(np.mean(log_diffs))
                if np.mean(log_diffs) != 0
                else np.inf
            )
            use_log = log_cv < linear_cv

        if use_log:
            if x_array.min() <= 0:
                raise ValueError(
                    f"Cannot resample in log-space: x contains non-positive values "
                    f"(min={float(x_array.min()):.3g}). Ensure all x > 0 for frequency domain."
                )
            new_x = np.logspace(
                np.log10(x_array.min()), np.log10(x_array.max()), n_points
            )
        else:
            new_x = np.linspace(x_array.min(), x_array.max(), n_points)

        return self.interpolate(new_x)

    def smooth(self, window_size: int = 5) -> RheoData:
        """Smooth data using moving average.

        Args:
            window_size: Size of smoothing window

        Returns:
            Smoothed RheoData
        """
        if window_size % 2 == 0:
            window_size += 1  # Make odd for symmetric window

        logger.debug("Smoothing data", window_size=window_size)

        if self.y is None:
            raise ValueError("RheoData.smooth() requires non-None y data")
        y = self.y
        if window_size > len(y):
            raise ValueError(
                f"window_size ({window_size}) exceeds data length ({len(y)})"
            )

        # Moving average with edge-aware normalisation: zero padding at the
        # boundaries is divided out by the number of in-bounds samples, so a
        # constant signal stays constant (no bias toward zero at the edges).
        kernel = np.ones(window_size)

        def _ma(a):
            xp = jnp if isinstance(a, jnp.ndarray) else np
            count = xp.convolve(xp.ones(a.shape[0]), kernel, mode="same")
            return xp.convolve(a, kernel, mode="same") / count

        if np.iscomplexobj(y):
            # Complex data: convolve real and imaginary parts separately.
            smoothed_y = _ma(y.real) + 1j * _ma(y.imag)
        elif getattr(y, "ndim", 1) == 2 and y.shape[1] == 2:
            # (N, 2) real/imag convention: smooth each column independently.
            xp = jnp if isinstance(y, jnp.ndarray) else np
            smoothed_y = xp.stack([_ma(y[:, 0]), _ma(y[:, 1])], axis=1)
        else:
            smoothed_y = _ma(y)

        return RheoData(
            x=self.x,
            y=smoothed_y,
            x_units=self.x_units,
            y_units=self.y_units,
            domain=self.domain,
            initial_test_mode=self._explicit_test_mode,
            metadata=_copy_metadata(self.metadata),
            validate=False,
        )

    def derivative(self) -> RheoData:
        """Compute numerical derivative.

        Returns:
            RheoData with derivative values
        """
        logger.debug("Computing numerical derivative")
        if self.x is None or self.y is None:
            raise ValueError("RheoData.derivative() requires non-None x and y data")
        x, y = self.x, self.y
        if np.iscomplexobj(y):
            if isinstance(y, jnp.ndarray):
                dy_dx = jnp.gradient(jnp.real(y), x) + 1j * jnp.gradient(jnp.imag(y), x)
            else:
                dy_dx = np.gradient(np.real(y), x) + 1j * np.gradient(np.imag(y), x)
        elif getattr(y, "ndim", 1) == 2 and y.shape[1] == 2:
            # (N, 2) real/imag convention: differentiate each column independently.
            if isinstance(x, jnp.ndarray) or isinstance(y, jnp.ndarray):
                dy_dx = jnp.stack(
                    [jnp.gradient(y[:, 0], x), jnp.gradient(y[:, 1], x)], axis=1
                )
            else:
                dy_dx = np.stack(
                    [np.gradient(y[:, 0], x), np.gradient(y[:, 1], x)], axis=1
                )
        elif isinstance(x, jnp.ndarray) or isinstance(y, jnp.ndarray):
            dy_dx = jnp.gradient(y, x)
        else:
            dy_dx = np.gradient(y, x)

        if not np.all(np.isfinite(np.asarray(dy_dx))):
            logger.error("derivative() produced non-finite values")
            raise ValueError(
                "derivative() produced non-finite values; check for "
                "duplicate/zero-spacing x values"
            )

        return RheoData(
            x=self.x,
            y=dy_dx,
            x_units=self.x_units,
            y_units=(
                f"d({self.y_units})/d({self.x_units})"
                if self.y_units and self.x_units
                else None
            ),
            domain=self.domain,
            initial_test_mode=self._explicit_test_mode,
            metadata=_copy_metadata(self.metadata),
            validate=False,
        )

    def integral(self) -> RheoData:
        """Compute numerical integral.

        Returns:
            RheoData with integrated values
        """
        logger.debug("Computing numerical integral")
        if self.x is None or self.y is None:
            raise ValueError("RheoData.integral() requires non-None x and y data")
        x, y = self.x, self.y
        is_dual_column = getattr(y, "ndim", 1) == 2 and y.shape[1] == 2
        if isinstance(x, jnp.ndarray) or isinstance(y, jnp.ndarray):
            # JAX has no cumulative_trapezoid; compute manually via
            # trapezoidal rule: I[0]=0, I[k] = I[k-1] + (y[k-1]+y[k])/2 * dx[k]
            dx = jnp.diff(x)
            if is_dual_column:
                dx = dx[:, None]
            avg_y = (y[:-1] + y[1:]) / 2.0  # type: ignore[operator]
            zero_row = jnp.zeros((1, 2) if is_dual_column else 1, dtype=y.dtype)
            integrated = jnp.concatenate(
                [zero_row, jnp.cumsum(avg_y * dx, axis=0 if is_dual_column else None)]  # type: ignore[union-attr]
            )
        else:
            # Use NumPy/SciPy cumulative trapezoid
            from scipy.integrate import cumulative_trapezoid

            if is_dual_column:
                # (N, 2) real/imag convention: integrate each column independently.
                integrated = np.stack(
                    [
                        cumulative_trapezoid(y[:, 0], x, initial=0),
                        cumulative_trapezoid(y[:, 1], x, initial=0),
                    ],
                    axis=1,
                )
            else:
                integrated = cumulative_trapezoid(y, x, initial=0)

        return RheoData(
            x=self.x,
            y=integrated,
            x_units=self.x_units,
            y_units=(
                f"∫{self.y_units}·d{self.x_units}"
                if self.y_units and self.x_units
                else None
            ),
            domain=self.domain,
            initial_test_mode=self._explicit_test_mode,
            metadata=_copy_metadata(self.metadata),
            validate=False,
        )

    # Domain conversion placeholders
    def to_frequency_domain(self) -> RheoData:
        """Convert time domain data to frequency domain.

        Returns:
            Frequency domain RheoData
        """
        if self.domain == "frequency":
            logger.debug("Data is already in frequency domain")
            warnings.warn(
                "Data is already in frequency domain", UserWarning, stacklevel=2
            )
            return self.copy()

        logger.error("Frequency domain conversion not yet implemented")
        # This would use FFT transform when implemented
        raise NotImplementedError(
            "Frequency domain conversion will be implemented with transforms"
        )

    def to_time_domain(self) -> RheoData:
        """Convert frequency domain data to time domain.

        Returns:
            Time domain RheoData
        """
        if self.domain == "time":
            logger.debug("Data is already in time domain")
            warnings.warn("Data is already in time domain", UserWarning, stacklevel=2)
            return self.copy()

        logger.error("Time domain conversion not yet implemented")
        # This would use inverse FFT transform when implemented
        raise NotImplementedError(
            "Time domain conversion will be implemented with transforms"
        )

    # Data slicing methods
    def slice(self, start: float | None = None, end: float | None = None) -> RheoData:
        """Slice data between x values.

        Args:
            start: Start x value
            end: End x value

        Returns:
            Sliced RheoData
        """
        logger.debug("Slicing data by x range", start=start, end=end)
        if self.x is None or self.y is None:
            raise ValueError("RheoData.slice() requires non-None x and y data")
        x, y = self.x, self.y
        # Use np.asarray only for mask computation — preserves JAX or NumPy array type
        x_np = np.asarray(x)

        mask = np.ones_like(x_np, dtype=bool)

        if start is not None:
            mask &= x_np >= start
        if end is not None:
            mask &= x_np <= end

        sliced_x = x[mask]
        sliced_y = y[mask]

        logger.debug("Sliced data", original_size=len(x_np), new_size=len(sliced_x))

        result = RheoData(
            x=sliced_x,
            y=sliced_y,
            x_units=self.x_units,
            y_units=self.y_units,
            domain=self.domain,
            initial_test_mode=self._explicit_test_mode,
            metadata=_copy_metadata(self.metadata),
            validate=False,
        )

        if len(_coerce_ndarray(result.x)) == 0:
            import warnings as _warnings

            _warnings.warn(
                f"RheoData.slice(start={start}, end={end}) produced an empty result.",
                stacklevel=2,
            )

        return result


_HZ_TAGS = frozenset({"hz", "hertz"})
# Frequency tags that are neither rad/s nor Hz. Reading them as rad/s would be
# silently wrong by 2*pi (cycles/s) or 2*pi*1e3 and more (kHz, MHz, GHz).
_UNSUPPORTED_FREQUENCY_TAGS = frozenset(
    {"khz", "mhz", "ghz", "cycles/s", "cycle/s", "cps"}
)


def is_hz_unit(units: Any) -> bool:
    return isinstance(units, str) and units.strip().lower() in _HZ_TAGS


def angular_frequency_x(data: Any) -> np.ndarray:
    """Return ``data.x`` as the array a model should evaluate.

    Models evaluate ``omega`` in rad/s. A container whose ``x_units`` is
    ``Hz`` or ``hertz`` (case and surrounding spaces ignored) is converted
    with x 2*pi so that a tagged container is never read as rad/s, which
    shifts every frequency by a factor of 2*pi. kHz, MHz, GHz and cycles/s
    raise ``ValueError`` (convert to Hz or rad/s first). Any other tag, or none, is
    returned unchanged. Call this where a container is reduced to a raw
    array that is fed to a model; keep ``data.x`` for the caller's own axis.
    """
    x = np.asarray(data.x)
    units = getattr(data, "x_units", None)
    if isinstance(units, str) and units.strip().lower() in _UNSUPPORTED_FREQUENCY_TAGS:
        raise ValueError(
            f"Unsupported frequency unit {units!r}; convert x to Hz or rad/s first."
        )
    return x * (2.0 * np.pi) if is_hz_unit(units) else x
