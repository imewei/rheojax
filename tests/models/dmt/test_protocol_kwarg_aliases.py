"""DMTLocal.predict accepts the protocol-amplitude names used by the other models."""

from __future__ import annotations

import numpy as np

from rheojax.models import DMTLocal

T = np.linspace(0.01, 20.0, 30)


def test_creep_sigma_applied_alias_matches_sigma_0_and_is_not_ignored():
    m = DMTLocal()
    a = m.predict(T, test_mode="creep", sigma_0=50.0)
    b = m.predict(T, test_mode="creep", sigma_applied=50.0)
    c = m.predict(T, test_mode="creep", sigma_applied=500.0)
    np.testing.assert_allclose(b, a)
    assert not np.allclose(b, c)


def test_relaxation_sigma_0_alias_matches_sigma_init_and_is_not_ignored():
    m = DMTLocal()
    a = m.predict(T, test_mode="relaxation", sigma_init=50.0)
    b = m.predict(T, test_mode="relaxation", sigma_0=50.0)
    c = m.predict(T, test_mode="relaxation", sigma_0=200.0)
    np.testing.assert_allclose(b, a)
    assert not np.allclose(b, c)
