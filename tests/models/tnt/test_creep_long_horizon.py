"""Long-horizon high-stress creep with a resolved solvent (Newton termination).

Oracle: once the strain is linear in t, the model's own steady flow curve at
the late creep rate must return the applied stress.
"""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.giesekus.single_mode import GiesekusSingleMode
from rheojax.models.tnt import TNTLoopBridge, TNTSingleMode

jax, jnp = safe_import_jax()

SIGMA = 1e4


def _late_rate_check(model, p, tend):
    t = np.linspace(tend / 50, tend, 50)
    y = np.asarray(model.model_function(t, p, test_mode="creep", sigma_applied=SIGMA))
    assert np.all(np.isfinite(y))
    rate = (y[-1] - y[-2]) / (t[-1] - t[-2])
    sigma = float(
        np.asarray(model.model_function(np.array([rate]), p, test_mode="flow_curve"))[0]
    )
    assert sigma == pytest.approx(SIGMA, rel=1e-4)


@pytest.mark.parametrize("tend", [3.0, 100.0])
def test_bell_long_creep(tend):
    _late_rate_check(
        TNTSingleMode(breakage="bell"), jnp.array([1000.0, 1.0, 1.0, 1.0]), tend
    )


@pytest.mark.parametrize("tend", [3.0, 100.0])
def test_giesekus_long_creep(tend):
    m = GiesekusSingleMode()
    _late_rate_check(m, jnp.array([100.0, 1.0, 0.3, 1.0, 1.0]), tend)


def test_loop_bridge_long_creep():
    m = TNTLoopBridge()
    m.parameters.set_value("eta_s", 1.0)
    p = jnp.array([m.parameters.get_value(n) for n in m.parameters.keys()])
    _late_rate_check(m, p, 100.0)
