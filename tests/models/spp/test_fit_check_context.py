"""SPP fit-check context: the cached ``yield_type`` is part of the forward model."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.core.test_modes import TestMode
from rheojax.models import SPPYieldStress

_G0 = np.logspace(-2, 0, 8)


@pytest.mark.unit
def test_spp_cached_yield_type_is_used():
    m = SPPYieldStress()
    m.fit(_G0, 50.0 * _G0**0.6, test_mode=TestMode.OSCILLATION, yield_type="dynamic")
    assert m._fit_check_context({})["yield_type"] == "dynamic"


@pytest.mark.unit
def test_spp_explicit_protocol_yield_type_wins():
    m = SPPYieldStress()
    assert m._fit_check_context({"yield_type": "dynamic"})["yield_type"] == "dynamic"
    assert m._fit_check_context({})["yield_type"] == "static"
