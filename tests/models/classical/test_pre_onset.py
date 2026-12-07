"""Classical step-response kernels give no response before the step (t < 0)."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.models import Maxwell, SpringPot, Zener


@pytest.mark.parametrize("cls", [Maxwell, Zener, SpringPot])
@pytest.mark.parametrize("mode", ["relaxation", "creep"])
def test_zero_before_onset(cls, mode):
    model = cls()
    t = np.array([-1.0, -0.1, 1.0])
    out = np.asarray(model.predict(t, test_mode=mode))
    np.testing.assert_array_equal(out[:2], 0.0)
    assert np.isfinite(out[2]) and out[2] > 0.0
