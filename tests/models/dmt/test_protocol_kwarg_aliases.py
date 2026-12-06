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
def test_non_uniform_time_axis_is_integrated_over_its_own_spacing(mode):
    """A non-uniform grid gives one finite value per sample (no rejection)."""
    m = DMTLocal()
    kw = {
        "creep": {"sigma_applied": 50.0},
        "relaxation": {"sigma_0": 50.0},
        "startup": {"gamma_dot": 1.0},
    }[mode]
    t = np.array([0.0, 0.01, 0.1, 1.0])
    y = np.asarray(m.predict(t, test_mode=mode, **kw))
    assert y.shape == t.shape and np.all(np.isfinite(y))


def test_laos_predict_uses_the_supplied_time_axis():
    m = DMTLocal()
    t1 = np.linspace(0.0, 20.0, 200)
    t2 = np.linspace(0.0, 10.0, 200)
    a = m.predict(t1, test_mode="laos", gamma_0=0.5, omega=1.0)
    b = m.predict(t2, test_mode="laos", gamma_0=0.5, omega=1.0)
    assert a.shape == t1.shape and b.shape == t2.shape
    assert not np.allclose(a, b)


def test_laos_fit_caches_the_amplitude_and_frequency_it_was_given():
    m = DMTLocal()
    t = np.linspace(0.0, 20.0, 200)
    y = m.predict(t, test_mode="laos", gamma_0=0.5, omega=1.0)
    m2 = DMTLocal()
    m2.fit(t, y, test_mode="laos", gamma_0=0.5, omega=1.0, max_iter=1)
    np.testing.assert_allclose(
        m2.predict(t, test_mode="laos"),
        m2.predict(t, test_mode="laos", gamma_0=0.5, omega=1.0),
    )


def test_failed_fit_does_not_change_cached_state():
    m = DMTLocal(include_elasticity=False)
    m._relax_sigma_init = 7.0
    t = np.linspace(0.01, 5.0, 20)
    with pytest.raises(ValueError, match="include_elasticity"):
        m.fit(t, np.ones(20), test_mode="relaxation", sigma_0=50.0)
    assert m._relax_sigma_init == 7.0


@pytest.mark.parametrize(
    "mode,method,attr",
    [
        ("startup", "_fit_transient", "_gamma_dot_applied"),
        ("relaxation", "_fit_relaxation", "_relax_sigma_init"),
        ("laos", "_fit_laos", "_gamma_0"),
    ],
)
def test_failed_fit_leaves_every_cache_untouched(monkeypatch, mode, method, attr):
    """A fit that fails after writing its cache restores the previous value."""
    m = DMTLocal()
    setattr(m, attr, 1.25)

    def boom(self, X, y, **kwargs):
        setattr(self, attr, 9.9)
        raise ValueError("boom after caching")

    monkeypatch.setattr(DMTLocal, method, boom)
    with pytest.raises(ValueError, match="boom"):
        m.fit(np.linspace(0.01, 5.0, 20), np.ones(20), test_mode=mode)
    assert getattr(m, attr) == 1.25


@pytest.mark.parametrize("return_result", [False, True])
def test_failed_fit_after_a_successful_fit_preserves_the_whole_fitted_state(
    return_result,
):
    g = np.logspace(-2, 1, 10)
    m = DMTLocal(include_elasticity=False)
    y = m.predict(g, test_mode="flow_curve")
    m.fit(g, y, test_mode="flow_curve", max_iter=1)
    before = {k: getattr(m, k) for k in ("_test_mode", "X_data", "y_data")}
    params = {n: m.parameters.get_value(n) for n in m.parameters.keys()}
    bad_t = np.linspace(0.01, 5.0, 20)
    kw = {"test_mode": "relaxation", "sigma_0": 3.0, "return_result": return_result}
    if return_result:
        res = m.fit(bad_t, np.ones(20), **kw)
        assert res.metadata["error_type"] == "ValueError"
    else:
        with pytest.raises(ValueError, match="include_elasticity"):
            m.fit(bad_t, np.ones(20), **kw)
    assert m._test_mode == before["_test_mode"] == "flow_curve"
    assert m.X_data is before["X_data"] and m.y_data is before["y_data"]
    assert {n: m.parameters.get_value(n) for n in m.parameters.keys()} == params
    p = [params[n] for n in m.parameters.keys()]
    np.testing.assert_allclose(
        np.asarray(m.model_function(g, p)),
        np.asarray(m.predict(g, test_mode="flow_curve")),
        rtol=1e-6,
    )


def test_rollback_restores_parameters_mutated_before_the_failure(monkeypatch):
    """The restore loop matters when a fit fails after the optimizer moved parameters."""
    m = DMTLocal()
    name = next(iter(m.parameters.keys()))
    before = m.parameters.get_value(name)

    def boom(self, X, y, **kwargs):
        self.parameters.set_value(name, before * 1.001)
        raise ValueError("boom after mutating parameters")

    monkeypatch.setattr(DMTLocal, "_fit_flow_curve", boom)
    with pytest.raises(ValueError, match="boom"):
        m.fit(np.logspace(-2, 1, 10), np.ones(10), test_mode="flow_curve")
    assert m.parameters.get_value(name) == before
