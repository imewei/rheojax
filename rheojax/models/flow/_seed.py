"""Start values for the flow-curve fits."""

import numpy as np

from rheojax.core.parameters import ParameterSet


def set_seed(parameters: ParameterSet, name: str, value: float) -> float:
    """Set a data-driven start value, projected onto the parameter's live bounds."""
    lo, hi = parameters[name].bounds or (None, None)
    value = float(
        np.clip(value, -np.inf if lo is None else lo, np.inf if hi is None else hi)
    )
    parameters.set_value(name, value)
    return value
