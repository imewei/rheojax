"""RFC 8259 JSON for exported reports: non-finite numbers become ``null``."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dumps_strict(obj: Any, **kwargs: Any) -> str:
    """``json.dumps`` that writes NaN/inf as ``null`` and never emits bare ``NaN``."""
    kwargs.setdefault("default", str)
    return json.dumps(_clean(obj), allow_nan=False, **kwargs)
