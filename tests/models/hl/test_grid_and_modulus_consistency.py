"""HL: one stress grid and one elastic modulus across fit, predict and restore."""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.hl import HebraudLequeux

jax, jnp = safe_import_jax()


def _params(m):
    return jnp.asarray([m.parameters.get_value(k) for k in m.parameters.keys()])


def _restore(m):
    """Fresh instance carrying the parameters and the saved fit state."""
    r = HebraudLequeux()
    r.parameters.set_values({k: m.parameters.get_value(k) for k in m.parameters})
    r._test_mode = m._test_mode
    r._last_fit_kwargs = dict(m._last_fit_kwargs)
    return r


def test_creep_predict_uses_fit_grid():
    t = np.linspace(0.1, 10.0, 25)
    src = HebraudLequeux()
    src.parameters.set_values({"alpha": 0.3, "tau": 1.0, "sigma_c": 2.0})
    J = np.asarray(src.predict(t, test_mode="creep", stress_target=2.0))

    m = HebraudLequeux()
    m.parameters.set_values({"alpha": 0.3, "tau": 1.0, "sigma_c": 2.0})
    m.fit(t, J, test_mode="creep", stress_target=2.0, max_iter=1)

    pred = np.asarray(m.predict(t))
    mf = np.asarray(m.model_function(t, _params(m)))
    np.testing.assert_allclose(pred, mf, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(_restore(m).predict(t)), pred, rtol=1e-12)


@pytest.mark.parametrize("sigma_c", [1.0, 2.0])
def test_startup_and_relaxation_share_the_elastic_modulus(sigma_c):
    """Startup slope at small strain and G(t->0) are the same modulus."""
    m = HebraudLequeux()
    m.parameters.set_values({"alpha": 0.3, "tau": 1.0, "sigma_c": sigma_c})
    t = np.linspace(0.0, 0.05, 11)
    su = np.asarray(m.predict(t, test_mode="startup", gdot=1.0))
    slope = (su[5] - su[0]) / (t[5] - t[0])
    g = np.asarray(m.predict(t, test_mode="relaxation", gamma0=0.01))
    np.testing.assert_allclose(g[0], slope, rtol=1e-3)
    mf = np.asarray(
        m.model_function(t, _params(m), test_mode="relaxation", gamma0=0.01)
    )
    np.testing.assert_allclose(mf[0], slope, rtol=1e-3)


def test_relaxation_fit_modulus_is_used_by_startup():
    """A relaxation fit sets the modulus; startup loads with the same one."""
    t = np.linspace(0.05, 3.0, 12)
    src = HebraudLequeux()
    G = 50.0 * np.asarray(src.predict(t, test_mode="relaxation", gamma0=0.05))
    m = HebraudLequeux()
    m.fit(t, G, test_mode="relaxation", gamma0=0.05, max_iter=2)
    G0 = m._last_fit_kwargs["_G0_relax"]

    ts = np.linspace(0.0, 1e-3, 11)
    su = np.asarray(m.predict(ts, test_mode="startup", gdot=1.0))
    slope = (su[5] - su[0]) / (ts[5] - ts[0])
    np.testing.assert_allclose(slope, G0, rtol=1e-3)
    p = _params(m)
    mf = np.asarray(m.model_function(ts, p, test_mode="startup", gdot=1.0))
    np.testing.assert_allclose(mf[5] / ts[5], G0, rtol=1e-3)
    # Restored instance reproduces the relaxation prediction.
    np.testing.assert_allclose(
        np.asarray(_restore(m).predict(t)), np.asarray(m.predict(t)), rtol=1e-12
    )


def _relaxed_state(**extra):
    """alpha=.3, tau=1, sigma_c=2 with a relaxation-fit modulus G0=20."""
    m = HebraudLequeux()
    m.parameters.set_values({"alpha": 0.3, "tau": 1.0, "sigma_c": 2.0})
    m._last_fit_kwargs = {"_G0_relax": 20.0, **extra}
    return m


def test_flow_curve_uses_the_shared_modulus():
    """Steady flow equals the long-time startup stress at the same rate."""
    m = _relaxed_state()
    # Rate low enough that the stress distribution stays on the startup grid.
    t = np.linspace(0.0, 30.0, 301)
    su = np.asarray(m.predict(t, test_mode="startup", gdot=0.05))
    flow = np.asarray(m.predict(np.array([0.05]), test_mode="flow_curve"))
    np.testing.assert_allclose(flow[0], su[-1], rtol=0.02)


def test_startup_with_large_modulus_is_converged_in_dt():
    from rheojax.utils.hl_kernels import run_startup

    m = _relaxed_state()
    t = np.linspace(0.0, 5.0, 51)
    pred = np.asarray(m.predict(t, test_mode="startup", gdot=10.0))
    sm, nb = m._get_grid_params()
    ref = np.asarray(
        run_startup(jnp.asarray(t), 10.0, 0.3, 1.0, 2.0, 2.5e-4, sm, nb, 20.0)
    )
    np.testing.assert_allclose(pred, ref, atol=0.01 * np.max(np.abs(ref)))


def test_legacy_relaxation_grid_is_not_applied_to_physical_stresses():
    """State saved before _grid_mode existed: a relaxation fit is recognised
    by _G0_relax, so its normalized grid stays out of startup."""
    t = np.linspace(0.0, 5.0, 11)

    def startup(**extra):
        m = HebraudLequeux()
        m.parameters.set_values({"alpha": 0.3, "tau": 1.0, "sigma_c": 10.0})
        m._last_fit_kwargs = {
            "_G0_relax": 50.0,
            "_sigma_max": 5.0,
            "_n_bins": 51,
            **extra,
        }
        return np.asarray(m.predict(t, test_mode="startup", gdot=1.0))

    np.testing.assert_allclose(startup(), startup(_grid_mode="relaxation"), rtol=1e-12)


def test_optimizer_controls_are_not_stored_as_protocol_state():
    """Optimizer controls (a callback, iteration and tolerance limits) are not
    protocol state: a callable in ``_last_fit_kwargs`` makes the GUI state
    serializer drop the whole dict, and NUTS then runs a different forward
    model than the NLSQ fit."""
    m = HebraudLequeux()
    g = np.logspace(-1, 1, 6)
    y = np.asarray(m.predict(g, test_mode="steady_shear")) * 1.05
    m.fit(
        g,
        y,
        test_mode="steady_shear",
        callback=lambda *a, **k: None,
        max_iter=5,
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
        workflow="auto",
    )
    lfk = m._last_fit_kwargs
    assert not {"callback", "max_iter", "ftol", "xtol", "gtol", "workflow"} & set(lfk)
    assert "_grid_mode" in lfk

    def leaves(v):
        if isinstance(v, dict):
            for x in v.values():
                yield from leaves(x)
        elif isinstance(v, list | tuple):
            for x in v:
                yield from leaves(x)
        else:
            yield v

    assert not any(callable(v) for v in leaves(lfk))
