"""Shared JSON encoder for numpy/JAX types.

Used by both analysis_exporter and npz_writer to serialize numpy scalars,
arrays, and JAX arrays into JSON-compatible Python types.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np


class NumpyJSONEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy/JAX scalar and array types.

    Handles:
    - numpy ndarrays → lists
    - numpy integer/floating/bool scalars → Python int/float/bool
    - numpy/Python complex → dict with real/imag (see ``numpy_json_object_hook``)
    - JAX arrays (scalar or shaped) → Python scalar or list
    - Non-serializable types → str fallback

    With ``preserve_keys=True`` a dict having any non-str key (e.g. float
    temperatures) is written as ``{"__dict_items__": [[key, value], ...]}`` so
    ``numpy_json_object_hook`` can restore the original key types.
    """

    def __init__(self, *args: Any, preserve_keys: bool = False, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._preserve_keys = preserve_keys

    def iterencode(self, o: Any, _one_shot: bool = False):
        if self._preserve_keys:
            o = self._wrap_keys(o)
        return super().iterencode(o, _one_shot)

    def _wrap_keys(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            if all(isinstance(k, str) for k in obj):
                return {k: self._wrap_keys(v) for k, v in obj.items()}
            return {
                "__dict_items__": [
                    [self._wrap_keys(k), self._wrap_keys(v)] for k, v in obj.items()
                ]
            }
        if isinstance(obj, (list, tuple)):
            return [self._wrap_keys(v) for v in obj]
        return obj

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, (complex, np.complexfloating)):
            return {
                "__complex__": True,
                "real": float(obj.real),
                "imag": float(obj.imag),
            }
        # JAX arrays
        if hasattr(obj, "item") and hasattr(obj, "shape"):
            try:
                if obj.shape == () or obj.size == 1:
                    return obj.item()
                return np.asarray(obj).tolist()
            except (TypeError, ValueError):
                pass
        # Fallback: stringify non-serializable types (Path, datetime, enum, etc.)
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)


def numpy_json_object_hook(d: dict) -> Any:
    """``json.loads`` object_hook inverting complex and ``preserve_keys`` encoding."""
    if d.get("__complex__") is True and set(d) == {"__complex__", "real", "imag"}:
        return complex(d["real"], d["imag"])
    if set(d) == {"__dict_items__"}:
        return {
            (tuple(k) if isinstance(k, list) else k): v for k, v in d["__dict_items__"]
        }
    return d
