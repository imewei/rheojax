"""Regression: DMT step sizes (len<2 guard) and non-uniform LAOS grids."""

import numpy as np
import pytest

from rheojax.models.dmt.local import DMTLocal, _step_sizes


def _params(m):
    return np.array([m.parameters.get_value(k) for k in m.parameters.keys()])


@pytest.mark.unit
class TestStepSizes:
    # Protocols start at t = 0, so a single sample is well defined (state at
    # t[0]); the old "need >= 2 samples" guard came from dt = t[1]-t[0].
    def test_steps_start_from_zero(self):
        dts = np.asarray(_step_sizes(np.array([0.5, 1.0, 3.0])))
        np.testing.assert_allclose(dts, [0.5, 0.5, 2.0])

    def test_single_sample_ok(self):
        m = DMTLocal(closure="exponential", include_elasticity=True)
        out = np.asarray(m.predict(np.array([1.0]), test_mode="relaxation"))
        assert out.shape == (1,) and np.isfinite(out).all()

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            _step_sizes(np.array([]))


@pytest.mark.unit
@pytest.mark.parametrize("elastic", [True, False])
def test_laos_nonuniform_grid_matches_fine_uniform(elastic):
    m = DMTLocal(closure="exponential", include_elasticity=elastic)
    p = _params(m)
    kw = dict(gamma_0=1.0, omega=2.0)
    h = 0.001
    n = 6000  # 6 s ~ 2 periods
    t_ref = np.arange(n) * h
    ref = np.asarray(m.model_function(t_ref, p, "laos", **kw))

    # Alternating 1h / 3h steps: mean spacing 2h, but dt[0]=h would badly
    # mis-integrate if applied uniformly.
    steps = np.tile([1, 3], n // 4)
    idx = np.concatenate([[0], np.cumsum(steps)])
    idx = idx[idx < n]
    y = np.asarray(m.model_function(t_ref[idx], p, "laos", **kw))

    scale = np.max(np.abs(ref))
    assert np.max(np.abs(y - ref[idx])) / scale < 5e-3
