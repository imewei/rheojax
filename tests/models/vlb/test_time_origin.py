"""VLBLocal/VLBVariant time-domain protocols start at t=0, not at t[0]."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rheojax.models import VLBLocal, VLBVariant

T_FULL = np.linspace(0.0, 5.0, 101)
T_LATE = T_FULL[10:]  # starts at 0.5

CASES = [
    ("laos", {"gamma_0": 0.5, "omega": 2.0}),
    ("startup", {"gamma_dot": 1.0}),
    ("creep", {"sigma_applied": 50.0}),
    ("relaxation", {}),
]


def _make(kind):
    if kind == "local":
        return VLBLocal()
    return VLBVariant(breakage="bell", stress_type="fene")


@pytest.mark.parametrize("kind", ["local", "variant"])
@pytest.mark.parametrize("mode,kw", CASES)
def test_late_grid_matches_origin_grid(kind, mode, kw):
    m = _make(kind)
    full = np.asarray(m.predict(T_FULL, test_mode=mode, **kw))
    late = np.asarray(m.predict(T_LATE, test_mode=mode, **kw))
    np.testing.assert_allclose(late, full[10:], rtol=1e-6, atol=1e-9)
    assert np.all(np.isfinite(late))


def test_simulate_laos_late_grid_matches_origin_grid():
    m = VLBLocal()
    full = m.simulate_laos(T_FULL, gamma_0=0.5, omega=2.0)
    late = m.simulate_laos(T_LATE, gamma_0=0.5, omega=2.0)
    for key in ("stress", "N1"):
        np.testing.assert_allclose(late[key], full[key][10:], rtol=1e-6, atol=1e-9)


def test_laos_stress_not_zero_at_late_start():
    """Regression: old code started at rest at t[0], giving sigma(t[0]) = 0."""
    m = VLBLocal()
    late = np.asarray(m.predict(T_LATE, test_mode="laos", gamma_0=0.5, omega=2.0))
    assert abs(late[0]) > 1.0


@pytest.mark.parametrize("kind", ["local", "variant"])
def test_unsorted_t_raises(kind):
    m = _make(kind)
    t_bad = np.array([0.0, 2.0, 1.0, 3.0])
    with pytest.raises(ValueError, match="monoton|sorted"):
        m.predict(t_bad, test_mode="laos", gamma_0=0.5, omega=2.0)
    # the solver-level guard itself (bypassing predict()'s input validation)
    with pytest.raises(ValueError, match="sorted"):
        m._simulate_laos_internal(
            jnp.asarray(t_bad), 100.0, 1.0, 0.5, 2.0
        ) if kind == "local" else m._simulate_laos_internal(
            jnp.asarray(t_bad), 100.0, 1.0, 0.0, 0.5, 2.0, {"nu": 0.0, "L_max": 10.0}
        )


def test_jit_and_grad_safe():
    m = VLBLocal()
    f = jax.jit(lambda t: m._simulate_laos_internal(t, 100.0, 1.0, 0.5, 2.0)[1])
    np.testing.assert_allclose(
        np.asarray(f(jnp.asarray(T_LATE))),
        np.asarray(
            m._simulate_laos_internal(jnp.asarray(T_LATE), 100.0, 1.0, 0.5, 2.0)[1]
        ),
        rtol=1e-12,
    )
    g = jax.grad(
        lambda kd: jnp.sum(
            m._simulate_laos_internal(jnp.asarray(T_LATE), 100.0, kd, 0.5, 2.0)[1]
        )
    )(1.0)
    assert np.isfinite(float(g))
