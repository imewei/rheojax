"""Regression: DMTLocal predict output layout (relaxation/creep/LAOS)."""

import numpy as np
import pytest

from rheojax.models.dmt.local import DMTLocal


def _params(m):
    return np.array([m.parameters.get_value(k) for k in m.parameters.keys()])


@pytest.mark.unit
@pytest.mark.parametrize("elastic", [True, False])
class TestPredictLayout:
    def test_creep_nonuniform_times(self, elastic):
        m = DMTLocal(closure="exponential", include_elasticity=elastic)
        for t in (np.logspace(-2, 1, 25), np.linspace(0, 10, 1001)):
            y = m._predict(t, test_mode="creep", sigma_0=10.0)
            assert y.shape == t.shape
            assert np.all(np.isfinite(y))
            mf = m.model_function(t, _params(m), "creep", sigma_0=10.0)
            np.testing.assert_allclose(y, np.asarray(mf), rtol=1e-10)

    def test_uniform_grid_matches_simulate_creep(self, elastic):
        m = DMTLocal(closure="exponential", include_elasticity=elastic)
        dt, n = 0.5, 20
        t = np.arange(n) * dt
        y = m._predict(t, test_mode="creep", sigma_0=10.0)
        _, g, _, _ = m.simulate_creep(10.0, n * dt, dt)
        np.testing.assert_allclose(y, g, rtol=1e-10)


@pytest.mark.unit
class TestRelaxationLayout:
    def test_nonuniform_times(self):
        m = DMTLocal(closure="exponential", include_elasticity=True)
        for t in (np.logspace(-2, 1, 25), np.linspace(0, 10, 1001)):
            y = m._predict(t, test_mode="relaxation", sigma_init=100.0)
            assert y.shape == t.shape
            mf = m.model_function(t, _params(m), "relaxation", sigma_init=100.0)
            np.testing.assert_allclose(y, np.asarray(mf), rtol=1e-10)

    def test_uniform_grid_matches_simulate_relaxation(self):
        m = DMTLocal(closure="exponential", include_elasticity=True)
        dt, n = 0.5, 20
        t = np.arange(n) * dt
        y = m._predict(t, test_mode="relaxation", sigma_init=100.0, lam_init=0.5)
        _, s, _ = m.simulate_relaxation(n * dt, dt, 100.0, 0.5)
        np.testing.assert_allclose(y, s, rtol=1e-10)


@pytest.mark.unit
@pytest.mark.parametrize("elastic", [True, False])
class TestLaosDefaults:
    def test_predict_without_kwargs_uses_input_times(self, elastic):
        m = DMTLocal(closure="exponential", include_elasticity=elastic)
        t = np.linspace(0, 10, 101)
        y = m._predict(t, test_mode="laos")  # previously TypeError (None attrs)
        assert y.shape == t.shape and np.all(np.isfinite(y))

    def test_model_function_kwargs_and_defaults(self, elastic):
        m = DMTLocal(closure="exponential", include_elasticity=elastic)
        t = np.linspace(0, 10, 101)
        p = _params(m)
        default = np.asarray(m.model_function(t, p, "laos"))  # no TypeError
        kw = np.asarray(m.model_function(t, p, "laos", gamma_0=0.5, omega=2.0))
        assert default.shape == kw.shape == t.shape
        assert not np.allclose(default, kw)
        pred = m._predict(t, test_mode="laos", gamma_0=0.5, omega=2.0)
        np.testing.assert_allclose(pred, kw, rtol=1e-10)
