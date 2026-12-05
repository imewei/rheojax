"""DMTLocal.predict accepts the protocol-amplitude names used by the other models."""

from __future__ import annotations

import numpy as np
import pytest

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


@pytest.mark.parametrize("n", [11, 30])
def test_creep_and_relaxation_predict_return_one_value_per_time_sample(n):
    m = DMTLocal()
    t = np.linspace(0.0, 0.1, n)
    assert m.predict(t, test_mode="creep", sigma_applied=50.0).shape == t.shape
    assert m.predict(t, test_mode="relaxation", sigma_0=50.0).shape == t.shape
    assert m.predict(t, test_mode="startup", gamma_dot=1.0).shape == t.shape


def test_fit_caches_the_amplitude_given_by_either_name():
    m0 = DMTLocal()
    t = np.linspace(0.01, 5.0, 40)
    gamma = m0.predict(t, test_mode="creep", sigma_0=50.0)
    for kw in ({"sigma_0": 50.0}, {"sigma_applied": 50.0}):
        m = DMTLocal()
        m.fit(t, gamma, test_mode="creep", max_iter=1, **kw)
        assert m._sigma_applied == 50.0
    stress = m0.predict(t, test_mode="relaxation", sigma_init=50.0)
    for kw in ({"sigma_init": 50.0}, {"sigma_0": 50.0}):
        m = DMTLocal()
        m.fit(t, stress, test_mode="relaxation", max_iter=1, **kw)
        assert m._relax_sigma_init == 50.0


@pytest.mark.parametrize("mode", ["creep", "relaxation", "startup"])
def test_non_uniform_time_axis_is_rejected(mode):
    m = DMTLocal()
    kw = {"creep": {"sigma_applied": 50.0}, "relaxation": {"sigma_0": 50.0}, "startup": {"gamma_dot": 1.0}}[mode]
    with pytest.raises(ValueError, match="uniformly sampled"):
        m.predict(np.array([0.0, 0.01, 0.1, 1.0]), test_mode=mode, **kw)
