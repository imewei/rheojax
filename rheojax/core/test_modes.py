"""Test mode detection for rheological data.

This module provides automatic detection of rheological test modes based on
data characteristics, units, and metadata.
"""

from __future__ import annotations

import warnings
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np

from rheojax.core.inventory import Protocol
from rheojax.core.jax_config import safe_import_jax
from rheojax.logging import get_logger

logger = get_logger(__name__)

# Safe JAX import (enforces float64)
jax, jnp = safe_import_jax()

if TYPE_CHECKING:
    from rheojax.core.data import RheoData


class TestModeEnum(StrEnum):
    """Enumeration of rheological test modes.

    Note: Named TestModeEnum (not TestMode) to avoid pytest collection warnings.
    Pytest treats classes starting with 'Test' and ending without 'Enum' as test classes.

    Note on EPM/Flow protocols:
        - FLOW_CURVE: Steady-state stress vs shear rate (same physics as ROTATION)
        - STARTUP: Transient stress evolution at constant shear rate
        - ROTATION: Generic rotational/steady shear mode (legacy)
    """

    RELAXATION = "relaxation"
    CREEP = "creep"
    OSCILLATION = "oscillation"
    LAOS = "laos"  # Large Amplitude Oscillatory Shear
    ROTATION = "rotation"
    FLOW_CURVE = "flow_curve"  # Steady-state flow curve protocol
    STARTUP = "startup"  # Startup shear protocol
    UNKNOWN = "unknown"

    def __str__(self) -> str:
        """Return string representation."""
        return self.value

    @classmethod
    def from_protocol(cls, protocol: Protocol) -> TestModeEnum:
        """Convert inventory Protocol to TestModeEnum."""
        if protocol == Protocol.FLOW_CURVE:
            return cls.FLOW_CURVE
        elif protocol == Protocol.CREEP:
            return cls.CREEP
        elif protocol == Protocol.RELAXATION:
            return cls.RELAXATION
        elif protocol == Protocol.STARTUP:
            return cls.STARTUP
        elif protocol == Protocol.OSCILLATION:
            return cls.OSCILLATION
        # R8-TM-001: Protocol.SAOS does not exist in Protocol enum — branch deleted
        elif protocol == Protocol.LAOS:
            return cls.LAOS
        return cls.UNKNOWN  # type: ignore[unreachable]

    def to_protocol(self) -> Protocol | None:
        """Convert TestModeEnum to inventory Protocol (best effort)."""
        if self == self.ROTATION:
            return Protocol.FLOW_CURVE
        elif self == self.FLOW_CURVE:
            return Protocol.FLOW_CURVE
        elif self == self.STARTUP:
            return Protocol.STARTUP
        elif self == self.CREEP:
            return Protocol.CREEP
        elif self == self.RELAXATION:
            return Protocol.RELAXATION
        elif self == self.OSCILLATION:
            return Protocol.OSCILLATION
        elif self == self.LAOS:
            return Protocol.LAOS
        return None


# TestMode is the primary public name, used throughout the codebase (see
# import sites). It is NOT deprecated — TestModeEnum is the alias that
# exists only to dodge pytest's "Test*" class-collection heuristic (see
# the class docstring above). RheoTestMode is a secondary transition alias.
RheoTestMode = TestModeEnum
TestMode = TestModeEnum


def is_monotonic_increasing(
    data: np.ndarray | jnp.ndarray,  # type: ignore[name-defined]
    strict: bool = False,
    tolerance: float = 1e-10,
    allow_fraction: float = 0.1,
) -> bool:
    """Check if data is mostly monotonically increasing.

    Args:
        data: Array to check
        strict: If True, require strictly increasing (no equal values)
        tolerance: Relative tolerance based on data magnitude
        allow_fraction: Fraction of points allowed to violate monotonicity (0-1)

    Returns:
        True if data is mostly monotonically increasing
    """
    # Convert to numpy for easier checking
    if isinstance(data, jnp.ndarray):
        data = np.array(data)

    if len(data) < 2:
        return True

    # Calculate tolerance based on data magnitude
    data_mag = np.mean(np.abs(data))
    rel_tolerance = tolerance * data_mag

    diffs = np.diff(data)

    if strict:
        violations = np.sum(diffs <= rel_tolerance)
    else:
        violations = np.sum(diffs < -rel_tolerance)

    # Allow a small fraction of violations for noisy data
    max_violations = int(allow_fraction * len(diffs))
    return bool(violations <= max_violations)


def is_monotonic_decreasing(
    data: np.ndarray | jnp.ndarray,  # type: ignore[name-defined]
    strict: bool = False,
    tolerance: float = 1e-10,
    allow_fraction: float = 0.1,
) -> bool:
    """Check if data is mostly monotonically decreasing.

    Args:
        data: Array to check
        strict: If True, require strictly decreasing (no equal values)
        tolerance: Relative tolerance based on data magnitude
        allow_fraction: Fraction of points allowed to violate monotonicity (0-1)

    Returns:
        True if data is mostly monotonically decreasing
    """
    # Convert to numpy for easier checking
    if isinstance(data, jnp.ndarray):
        data = np.array(data)

    if len(data) < 2:
        return True

    # Calculate tolerance based on data magnitude
    data_mag = np.mean(np.abs(data))
    rel_tolerance = tolerance * data_mag

    diffs = np.diff(data)

    if strict:
        violations = np.sum(diffs >= -rel_tolerance)
    else:
        violations = np.sum(diffs > rel_tolerance)

    # Allow a small fraction of violations for noisy data
    max_violations = int(allow_fraction * len(diffs))
    return bool(violations <= max_violations)


# x-unit spellings that identify a time axis (relaxation/creep evidence).
# Same spellings as transforms/_units.py (a test keeps the two in step).
_TIME_X_UNITS = frozenset(
    "s sec secs second seconds ms millisecond milliseconds us µs μs "
    "microsecond microseconds ns nanosecond nanoseconds min mins minute minutes "
    "h hr hrs hour hours".split()
)


def detect_test_mode_with_confidence(
    rheo_data: RheoData,
) -> tuple[TestModeEnum, bool]:
    """Detect the test mode and report whether the evidence is conclusive.

    The second element is True when the mode follows from declared metadata,
    complex data, the domain, or x-units (frequency, shear-rate or time
    units). It is False when the mode rests on y-monotonicity or flatness
    alone, or could not be determined; such a mode is a heuristic guess.
    See :func:`detect_test_mode` for the algorithm.
    """
    return _detect(rheo_data)


def detect_test_mode(rheo_data: RheoData) -> TestModeEnum:
    """Detect rheological test mode from data characteristics.

    The detection algorithm uses the following heuristics:

    1. Check metadata['test_mode'] if explicitly provided
    2. Complex y (G* = G' + iG'') → OSCILLATION; then check domain and units:

       - frequency domain with rad/s or Hz → OSCILLATION
       - time domain with 1/s or s^-1 x-units → ROTATION

    3. Check monotonicity for time-domain data:

       - monotonic decreasing → RELAXATION
       - monotonic increasing → CREEP

    4. Fall back to UNKNOWN if ambiguous

    Args:
        rheo_data: RheoData object to analyze

    Returns:
        Detected TestMode

    Raises:
        ValueError: If rheo_data is invalid
    """
    return _detect(rheo_data)[0]


def _detect(rheo_data: RheoData) -> tuple[TestModeEnum, bool]:
    """Implementation of :func:`detect_test_mode_with_confidence`."""
    if rheo_data is None or rheo_data.x is None or rheo_data.y is None:
        raise ValueError("Invalid RheoData: x and y must be provided")

    # 1. Check for explicit test_mode in metadata
    if "test_mode" in rheo_data.metadata:
        explicit_mode = rheo_data.metadata["test_mode"]
        try:
            return (
                TestMode(
                    explicit_mode.lower()
                    if isinstance(explicit_mode, str)
                    else explicit_mode
                ),
                True,
            )
        except (ValueError, AttributeError):
            warnings.warn(
                f"Invalid test_mode in metadata: {explicit_mode}. Attempting auto-detection.",
                UserWarning,
                stacklevel=2,
            )

    # 2. Check domain and units
    domain = rheo_data.domain
    x_units = rheo_data.x_units

    # Complex data is a dynamic modulus G* regardless of the declared domain
    # (the default domain is "time"), unless x is explicitly a time axis.
    if np.iscomplexobj(np.asarray(rheo_data.y)) and not (
        x_units is not None and x_units.lower().strip() in _TIME_X_UNITS
    ):
        return TestModeEnum.OSCILLATION, True

    # Frequency domain → OSCILLATION (SAOS)
    if domain == "frequency":
        return TestModeEnum.OSCILLATION, True

    # Check x_units for frequency indicators
    if x_units is not None:
        x_units_lower = x_units.lower().strip()

        # Frequency units → OSCILLATION
        if any(unit in x_units_lower for unit in ["rad/s", "hz", "hertz"]):
            return TestModeEnum.OSCILLATION, True

        # Shear rate units → ROTATION (steady shear)
        if any(unit in x_units_lower for unit in ["1/s", "s^-1", "s-1", "/s"]):
            # R-TESTMODE-002: '1/s'/'s^-1' is dimensionally identical to Hz
            # (both are "per second"), so this is genuinely ambiguous between
            # shear rate (rotation) and frequency (oscillation). domain ==
            # 'frequency' already returned OSCILLATION above, so reaching here
            # means domain is 'time'/None (the default) — warn instead of
            # silently assuming ROTATION.
            warnings.warn(
                f"x_units='{x_units}' is ambiguous between shear rate "
                "(rotation) and frequency (Hz = 1/s); assuming ROTATION "
                "because domain != 'frequency'. If this is frequency-domain "
                "oscillation/modulus data, construct RheoData with "
                "domain='frequency' explicitly.",
                UserWarning,
                stacklevel=2,
            )
            return TestModeEnum.ROTATION, True

    # Two positive columns (G', G'') over a positive monotonic axis: the
    # real/imag split of a dynamic modulus. Explicit evidence (frequency or
    # shear-rate units, frequency domain, a time unit) is resolved above/below
    # and wins; this shape guess is not conclusive on its own and does not
    # depend on the order the sweep is presented in.
    _y2 = np.asarray(rheo_data.y)
    _x1 = np.asarray(rheo_data.x)
    if (
        not (x_units is not None and x_units.lower().strip() in _TIME_X_UNITS)
        and _y2.ndim == 2
        and _y2.shape[1] == 2
        and _x1.ndim == 1
        and len(_x1) == len(_y2)
        and np.all(np.isfinite(_y2))
        and np.all(_y2 > 0)
        and np.all(_x1 > 0)
        and (np.all(np.diff(_x1) > 0) or np.all(np.diff(_x1) < 0))
    ):
        return TestModeEnum.OSCILLATION, False

    # 3. Time-domain analysis: check monotonicity
    if domain == "time" or domain is None:
        # Get y data (handle complex by taking real part if needed)
        y_data = rheo_data.y
        if isinstance(y_data, jnp.ndarray):
            y_data = np.array(y_data)

        if np.iscomplexobj(y_data):
            y_data = np.real(y_data)

        # Monotonicity is a statement about y along the x axis, so evaluate it
        # in ascending-x order (the order fit() sorts to), not in the order the
        # caller happened to present the arrays.
        _x_axis = np.asarray(rheo_data.x)
        if (
            _x_axis.ndim == 1
            and y_data.ndim >= 1
            and len(y_data) == len(_x_axis)
            and np.all(np.isfinite(_x_axis))
            and not np.all(np.diff(_x_axis) >= 0)
        ):
            y_data = y_data[np.argsort(_x_axis, kind="stable")]

        # R-TESTMODE-NAN: NaN/Inf must never fall through to the flatness
        # heuristic below. np.max/np.min/np.mean all propagate NaN, which
        # makes `data_magnitude > 0` False (NaN comparisons are always
        # False), silently collapsing relative_change to 0 and misreporting
        # NaN-poisoned data as flat RELAXATION. Fail loudly instead.
        if not np.all(np.isfinite(y_data)):
            warnings.warn(
                "Time-domain y-data contains NaN or Inf; cannot reliably "
                "detect test mode. Set test_mode explicitly in metadata.",
                UserWarning,
                stacklevel=2,
            )
            return TestModeEnum.UNKNOWN, False

        # Check if data is essentially flat (no significant change)
        # This handles elastic solids that have fully relaxed to equilibrium.
        # Use the full-series range (not just endpoints) so an oscillatory
        # (e.g. LAOS) trace that happens to start/end at the same value isn't
        # mistaken for flat/relaxed data.
        data_range = np.max(y_data) - np.min(y_data)
        data_magnitude = np.mean(np.abs(y_data))
        relative_change = data_range / data_magnitude if data_magnitude > 0 else 0

        # If change < 5% of magnitude, consider it flat
        # Flat time-domain data is more likely relaxation (reached equilibrium) than creep
        if relative_change < 0.05:
            # R10-TESTMODE-001: Warn before defaulting — flat data could be creep
            # that has reached a plateau, and silent defaulting would give wrong
            # posteriors for Bayesian inference. Caller can suppress by setting
            # metadata['test_mode'] explicitly.
            warnings.warn(
                "Time-domain data is nearly flat (relative change < 5%). "
                "Defaulting to 'relaxation'. Set test_mode explicitly if "
                "this is creep data.",
                UserWarning,
                stacklevel=2,
            )
            return TestModeEnum.RELAXATION, False

        # Check for monotonic behavior
        # Use relative tolerance of 1% of data magnitude
        # Allow up to 30% of points to violate monotonicity (for noisy data that plateaus)
        tolerance = 0.01  # 1% of data magnitude
        allow_fraction = 0.3  # Allow 30% violations

        # Monotonicity alone is a heuristic (a flow curve looks the same);
        # only time units on x make the time-domain reading conclusive.
        _time_axis = x_units is not None and x_units.lower().strip() in _TIME_X_UNITS

        # For relaxation: stress should decrease over time
        if is_monotonic_decreasing(
            y_data, strict=False, tolerance=tolerance, allow_fraction=allow_fraction
        ):
            return TestModeEnum.RELAXATION, _time_axis

        # For creep: strain/compliance should increase over time
        if is_monotonic_increasing(
            y_data, strict=False, tolerance=tolerance, allow_fraction=allow_fraction
        ):
            return TestModeEnum.CREEP, _time_axis

    # 4. Fall back to UNKNOWN if we can't determine
    warnings.warn(
        "Could not automatically detect test mode. "
        "Consider setting test_mode explicitly in metadata.",
        UserWarning,
        stacklevel=2,
    )
    return TestModeEnum.UNKNOWN, False


def validate_test_mode(test_mode: str | TestMode) -> TestMode:
    """Validate and convert test mode to TestMode enum.

    Args:
        test_mode: Test mode as string or TestMode enum

    Returns:
        TestMode enum

    Raises:
        ValueError: If test_mode is invalid
    """
    if isinstance(test_mode, TestMode):
        return test_mode

    try:
        return TestMode(test_mode.lower() if isinstance(test_mode, str) else test_mode)
    except (ValueError, AttributeError) as e:
        valid_modes = [mode.value for mode in TestMode]
        raise ValueError(
            f"Invalid test mode: {test_mode}. Valid modes are: {valid_modes}"
        ) from e


# Legacy spellings that models accept internally; map onto TestModeEnum values.
_TEST_MODE_ALIASES = {
    "steady_shear": "flow_curve",
    "flow": "flow_curve",
    "saos": "oscillation",
    "creep_compliance": "creep",
    "oscillation_laos": "laos",
}


def check_test_mode_supported(
    model_cls: type, test_mode: object, *, strict: bool = True
) -> None:
    """Reject a ``test_mode`` the model did not declare at registration.

    This validates the *declaration* only. The global aliases below are accepted
    here, but a model's own ``predict`` dispatch may still reject a spelling it
    does not implement (for example ``oscillation_laos`` on ``DMTLocal``).

    No-op when ``test_mode`` is None/"unknown" or neither the model nor any
    registered base declares a protocol (unregistered/custom models). Aliases ("rotation",
    "steady_shear", "saos", ...) resolve to their inventory protocol first.
    With ``strict=False`` (values read from RheoData metadata) a spelling that
    resolves to no known protocol is ignored so the caller's own mode
    resolution/auto-detection applies; a recognised-but-undeclared mode still
    raises.

    Raises:
        ValueError: naming the model, the requested mode and the supported list.
    """
    if test_mode is None:
        return
    from rheojax.core.registry import ModelRegistry

    declared = ModelRegistry.declared_protocols(model_cls)
    if not declared:
        return
    raw = str(getattr(test_mode, "value", test_mode)).lower()
    try:
        mode = TestModeEnum(_TEST_MODE_ALIASES.get(raw, raw))
    except ValueError:
        mode = None
    if mode == TestModeEnum.UNKNOWN or (mode is None and not strict):
        return
    proto = mode.to_protocol() if mode is not None else None
    if proto is None or proto not in declared:
        supported = sorted(p.value for p in declared)
        raise ValueError(
            f"Unsupported test_mode {raw!r}: {model_cls.__name__} does not "
            f"support test_mode={raw!r}; "
            f"supported protocols: {supported}"
        )


def drop_unknown_test_mode(kwargs: dict) -> None:
    """Remove the "unknown" sentinel (no protocol declared) from fit kwargs.

    Must run before a wrapper strips a RheoData, so the data's own mode applies.
    """
    mode = kwargs.get("test_mode")
    if str(getattr(mode, "value", mode)).lower() == "unknown":
        del kwargs["test_mode"]


def declared_test_mode(data: object, *, confident_only: bool = False) -> str | None:
    """Return the protocol a ``RheoData`` carries, or None.

    An explicit ``metadata["test_mode"]`` wins over auto-detection; both are
    read through ``RheoData.test_mode``. Anything that is not a RheoData, and
    an unresolved ("unknown") mode, yields None so callers fall back to their
    own default instead of forwarding a placeholder.

    With ``confident_only=True`` a mode that rests on y-monotonicity alone
    (see :func:`detect_test_mode_with_confidence`) is also treated as absent.
    """
    from rheojax.core.data import RheoData

    if not isinstance(data, RheoData):
        return None
    mode = data.test_mode
    if mode is None or str(getattr(mode, "value", mode)).lower() == "unknown":
        return None
    if confident_only and not data.test_mode_confident:
        return None
    return getattr(mode, "value", mode)


def heuristic_test_mode(data: object) -> str | None:
    """Return the auto-detected mode of ``data`` when it is only a heuristic.

    None for declared modes, conclusive detections and non-RheoData input.
    """
    mode = declared_test_mode(data)
    if mode is None or declared_test_mode(data, confident_only=True) is not None:
        return None
    return mode


def get_compatible_test_modes(model_name: str) -> list[TestMode]:
    """Get compatible test modes for a given model.

    Queries the ModelRegistry to determine which test modes are supported
    by the specified model, using the Protocol-Driven Inventory System.

    Args:
        model_name: Name of the rheological model

    Returns:
        List of compatible TestMode values
    """
    from rheojax.core.registry import ModelRegistry

    # Try to get model info from registry
    info = ModelRegistry.get_info(model_name)

    if info and info.protocols:
        # Convert Protocols to TestModes
        modes = []
        for p in info.protocols:
            tm = TestModeEnum.from_protocol(p)
            if tm != TestModeEnum.UNKNOWN:
                modes.append(tm)
        # Deduplicate while preserving order
        return list(dict.fromkeys(modes))

    # Fallback to legacy detection if no protocols registered
    if info is None:
        # Unknown model, return common modes
        return [TestMode.RELAXATION, TestMode.CREEP, TestMode.OSCILLATION]
    model_cls = info.plugin_class

    # Check for supported_test_modes attribute (legacy)
    if hasattr(model_cls, "supported_test_modes"):
        modes = model_cls.supported_test_modes
        try:
            return [TestMode(m) if isinstance(m, str) else m for m in modes]
        except (ValueError, KeyError) as e:
            logger.warning(
                f"Invalid supported_test_modes on model '{model_name}': {e}. "
                "Falling back to default test modes."
            )
            return [TestMode.RELAXATION, TestMode.CREEP, TestMode.OSCILLATION]

    # Check for _fit method and infer from docstring or signature (legacy)
    if hasattr(model_cls, "_fit"):
        modes = [TestMode.OSCILLATION, TestMode.RELAXATION]
        if hasattr(model_cls, "_fit_creep_mode") or hasattr(
            model_cls, "_predict_creep"
        ):
            modes.append(TestMode.CREEP)
        if hasattr(model_cls, "_fit_steady_shear_mode") or hasattr(
            model_cls, "_fit_rotation_mode"
        ):
            modes.append(TestMode.ROTATION)
        return modes  # type: ignore[return-value]

    return [TestMode.RELAXATION, TestMode.CREEP, TestMode.OSCILLATION]


def suggest_models_for_test_mode(test_mode: TestMode) -> list[str]:
    """Suggest appropriate models for a given test mode.

    Queries the ModelRegistry to find models compatible with the specified
    test mode using the Protocol-Driven Inventory System.

    Args:
        test_mode: Detected test mode

    Returns:
        List of recommended model names
    """
    from rheojax.core.registry import ModelRegistry

    # Convert TestMode to Protocol
    if isinstance(test_mode, str):
        try:
            test_mode = TestMode(test_mode.lower())
        except ValueError:
            return []

    protocol = test_mode.to_protocol()

    if protocol:
        # Use new inventory system
        compatible = ModelRegistry.find(protocol=protocol)
    else:
        # Fallback for UNKNOWN or unsupported modes
        return []

    # If we found compatible models, return them sorted by priority
    if compatible:
        # Prioritize common models
        priority = [
            "maxwell",
            "zener",
            "sgr_conventional",
            "herschel_bulkley",
            "power_law",
            "generalized_maxwell",
        ]
        sorted_models = sorted(
            compatible,
            key=lambda m: priority.index(m.lower()) if m.lower() in priority else 100,
        )
        return sorted_models

    return []
