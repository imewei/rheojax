"""Axis-unit canonicalisation shared by the transforms.

``time_to_seconds`` and ``angular_frequency_rad_s`` convert an x axis to the
SI unit the Prony/spectrum/envelope kernels assume (s, rad/s) and reject any
tag of a different dimension, so a mislabelled axis fails instead of being
read at face value. An absent tag (``None`` or ``""``) is taken as already SI.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

_TIME_TO_SECONDS: dict[str, float] = {
    **dict.fromkeys(("s", "sec", "secs", "second", "seconds"), 1.0),
    **dict.fromkeys(("ms", "millisecond", "milliseconds"), 1e-3),
    **dict.fromkeys(("us", "µs", "μs", "microsecond", "microseconds"), 1e-6),
    **dict.fromkeys(("ns", "nanosecond", "nanoseconds"), 1e-9),
    **dict.fromkeys(("min", "mins", "minute", "minutes"), 60.0),
    **dict.fromkeys(("h", "hr", "hrs", "hour", "hours"), 3600.0),
}

_FREQUENCY_TO_RAD_S: dict[str, float] = {
    **dict.fromkeys(("rad/s", "rad/sec", "radian/s", "radians/s"), 1.0),
    **dict.fromkeys(("hz", "hertz"), 2.0 * np.pi),
}


def _tag(units: Any) -> str:
    return units.strip().lower() if isinstance(units, str) else ""


def _scale(values: Any, factor: float) -> np.ndarray:
    arr = np.asarray(values)
    return arr if factor == 1.0 else np.asarray(arr, dtype=np.float64) * factor


def time_to_seconds(values: Any, units: str | None, who: str = "transform"):
    """Return a time axis in seconds; raise ValueError for non-time units."""
    tag = _tag(units)
    if tag == "":
        return np.asarray(values)
    factor = _TIME_TO_SECONDS.get(tag)
    if factor is None:
        raise ValueError(
            f"{who} expects a time axis (s, ms, min, h) on the x axis, got {units!r}"
        )
    return _scale(values, factor)


def angular_frequency_rad_s(values: Any, units: str | None, who: str = "transform"):
    """Return a frequency axis in rad/s; raise ValueError for other units."""
    tag = _tag(units)
    if tag == "":
        return np.asarray(values)
    factor = _FREQUENCY_TO_RAD_S.get(tag)
    if factor is None:
        raise ValueError(f"{who} expects rad/s on the x axis (or Hz), got {units!r}")
    return _scale(values, factor)


def require_common_x_units(datasets: Iterable[Any], who: str) -> None:
    """Raise ValueError if datasets carry different (non-empty) x_units tags."""
    tags = {_tag(getattr(d, "x_units", None)) for d in datasets} - {""}
    if len(tags) > 1:
        raise ValueError(
            f"{who} requires one x-axis unit across datasets, got {sorted(tags)}; "
            "convert them to a common unit first"
        )
