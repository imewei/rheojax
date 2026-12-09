"""HL fit-check context: cached protocol inputs resolved into fit-ready kwargs."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.core.fit_check import plan
from rheojax.core.jax_config import safe_import_jax
from rheojax.models.hl import HebraudLequeux
from rheojax.utils.hl_kernels import run_flow_curve

_, jnp = safe_import_jax()

T = np.linspace(0.05, 3.0, 12)


def _inputs(ctx):
    """The protocol inputs of a context (private forward state left out)."""
    return {k: v for k, v in ctx.items() if not k.startswith("_")}


def _fitted(mode, **fit_kw):
    m = HebraudLequeux()
    y = np.asarray(m.predict(T, test_mode=mode, **fit_kw)).real
    m.fit(T, y, test_mode=mode, max_iter=2, **fit_kw)
    return m, y


def _copy_refits(m, y, mode, ctx):
    clone = m._fit_check_clone()
    clone.fit(T, y, test_mode=mode, max_iter=2, **ctx)
    return clone


@pytest.mark.smoke
@pytest.mark.parametrize(
    "mode, fit_kw, expected",
    [
        ("startup", {"gdot": 0.31}, {"gdot": 0.31}),
        ("creep", {"stress_target": 0.5}, {"stress_target": 0.5}),
        ("relaxation", {"gamma0": 0.2}, {"gamma0": 0.2}),
    ],
)
def test_cached_input_is_in_the_context_and_the_copy_fit_runs(mode, fit_kw, expected):
    m, y = _fitted(mode, **fit_kw)
    ctx = m._fit_check_context({})  # Bayesian call without the input
    assert _inputs(ctx) == pytest.approx(expected)
    _copy_refits(m, y, mode, ctx)


def _saos_state():
    """A model as a SAOS fit leaves it (the multi-start SAOS fit takes minutes)."""
    m = HebraudLequeux()
    m._test_mode = "oscillation"
    m._last_fit_kwargs.update({"_saos_gamma0": 0.05, "_saos_n_cycles": 3})
    return m


@pytest.mark.smoke
def test_saos_context_carries_the_fitted_amplitude_and_cycles():
    ctx = _saos_state()._fit_check_context({})
    assert _inputs(ctx) == {"gamma0": 0.05, "n_cycles": 3}


@pytest.mark.smoke
def test_call_kwargs_override_the_cached_value_in_any_alias():
    m, _ = _fitted("startup", gdot=0.31)
    assert _inputs(m._fit_check_context({"gamma_dot": 0.7})) == {"gdot": 0.7}
    m, _ = _fitted("creep", stress_target=0.5)
    ctx = m._fit_check_context({"sigma_applied": 0.9})
    assert _inputs(ctx) == {"stress_target": 0.9}
    m = _saos_state()
    ctx = m._fit_check_context({"gamma_0": 0.2})
    assert _inputs(ctx) == {"gamma0": 0.2, "n_cycles": 3}


@pytest.mark.smoke
def test_unused_and_private_state_stays_out_of_the_context():
    m, _ = _fitted("startup", gdot=0.31)
    ctx = m._fit_check_context({"strain": 0.1, "omega": 2.0})
    assert _inputs(ctx) == {"gdot": 0.31}  # startup reads only the rate
    assert HebraudLequeux()._fit_check_context({"gdot": 1.0}) == {}  # no protocol yet


@pytest.mark.smoke
def test_snapshot_and_plan_share_one_context():
    m, y = _fitted("startup", gdot=0.31)

    def _plan(call):
        return plan(
            m,
            X=T,
            y=y,
            test_mode="startup",
            protocol=m._fit_check_context(call),
            initial_values=None,
            warm_start=False,
            fit_check="warn",
        )

    assert _plan({}).use_snapshot is not None  # call omits the cached rate
    assert _plan({"gdot": 0.31}).use_snapshot is not None  # same rate, explicit
    assert _plan({"gdot": 0.9}).use_snapshot is None  # another rate: refit a copy


# ---------------------------------------------------------------------------
# Cold protocols: the sampler's defaults, resolved
# ---------------------------------------------------------------------------

_COLD = {
    # mode: (X, defaults the sampler uses when nothing is given)
    "startup": (T, {"gdot": 1.0}),
    "creep": (T, {"stress_target": 1.0}),
    "relaxation": (T, {"gamma0": 1.0}),
    "laos": (T, {"gamma0": 1.0, "omega": 1.0}),
    "oscillation": (np.array([0.3, 1.0, 3.0]), {"gamma0": 0.01, "n_cycles": 10}),
    "flow_curve": (np.logspace(-2, 1, 6), {}),
}


def _cold(mode):
    m = HebraudLequeux()
    m._test_mode = mode
    return m


@pytest.mark.smoke
@pytest.mark.parametrize("mode", list(_COLD))
def test_cold_context_is_complete_and_equals_the_samplers_forward(mode):
    """With nothing given anywhere, the context carries the sampler's defaults."""
    X, defaults = _COLD[mode]
    m = _cold(mode)
    ctx = m._fit_check_context({})
    assert ctx == defaults
    p = jnp.asarray(m.parameters.get_values())
    # Independent oracle: model_function resolving its own defaults, no kwargs.
    want = np.asarray(m.model_function(X, p, mode))
    got = np.asarray(m.model_function(X, p, mode, **ctx))
    np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.smoke
@pytest.mark.parametrize("mode", ["startup", "creep", "relaxation", "flow_curve"])
def test_cold_copy_fit_runs_and_stores_the_samplers_inputs(mode):
    """The copy fit no longer raises "must be provided" for a defaulted input."""
    X, defaults = _COLD[mode]
    m = _cold(mode)
    ctx = m._fit_check_context({})
    p = jnp.asarray(m.parameters.get_values())
    y = np.asarray(m.model_function(X, p, mode))
    clone = m._fit_check_clone()
    clone.fit(X, y, test_mode=mode, max_iter=2, **ctx)
    for name, value in defaults.items():
        assert clone._last_fit_kwargs[name] == value  # what its own forward reads


# ---------------------------------------------------------------------------
# Fitted material state the likelihood reads whatever the protocol
# ---------------------------------------------------------------------------


def _relaxation_fitted():
    t = np.logspace(-2, 1, 12)
    g = 0.5 + 1.5 * np.exp(-t / 0.7)
    m = HebraudLequeux().fit(t, g, test_mode="relaxation", gamma0=0.1, max_iter=2)
    return m, t, g


@pytest.mark.smoke
def test_relaxation_modulus_reaches_the_flow_context_and_copy_fit():
    m, _, _ = _relaxation_fitted()
    g0 = m._last_fit_kwargs["_G0_relax"]
    assert g0 != pytest.approx(m.parameters.get_value("sigma_c"))
    m._test_mode = "flow_curve"  # a Bayesian flow call on the same instance
    ctx = m._fit_check_context({})
    assert ctx["_G0_relax"] == g0
    assert "_sigma_max" not in ctx  # the relaxation grid is not the flow grid

    gd = np.logspace(-2, 1, 8)
    p = jnp.asarray(m.parameters.get_values())
    y = np.asarray(m.model_function(gd, p, "flow_curve"))
    clone = m._fit_check_clone()
    clone.fit(gd, y, test_mode="flow_curve", max_iter=2, **ctx)
    alpha, tau, sigma_c = clone.parameters.get_values()
    # Independent evaluation of the flow forward with the relaxation modulus.
    want = np.asarray(run_flow_curve(jnp.asarray(gd), alpha, tau, sigma_c, modulus=g0))
    got = np.asarray(
        clone.model_function(gd, jnp.asarray([alpha, tau, sigma_c]), "flow_curve")
    )
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert clone._last_fit_kwargs["_G0_relax"] == g0


@pytest.mark.smoke
def test_grid_and_modulus_overrides_survive_and_call_wins():
    m = _cold("startup")
    ctx = m._fit_check_context({"_sigma_max": 9.0, "_n_bins": 77, "_G0_relax": 3.0})
    assert (ctx["_sigma_max"], ctx["_n_bins"], ctx["_G0_relax"]) == (9.0, 77, 3.0)
    m._last_fit_kwargs.update(
        {"_grid_mode": "startup", "_sigma_max": 4.0, "_n_bins": 55, "_G0_relax": 2.0}
    )
    ctx = m._fit_check_context({})
    assert (ctx["_sigma_max"], ctx["_n_bins"], ctx["_G0_relax"]) == (4.0, 55, 2.0)
    ctx = m._fit_check_context({"_sigma_max": 9.0, "_G0_relax": 3.0})
    assert (ctx["_sigma_max"], ctx["_n_bins"], ctx["_G0_relax"]) == (9.0, 55, 3.0)


@pytest.mark.smoke
def test_relaxation_snapshot_is_reused_with_the_private_state_in_the_key():
    m, t, g = _relaxation_fitted()

    def _plan(call):
        return plan(
            m,
            X=t,
            y=g,
            test_mode="relaxation",
            protocol=m._fit_check_context(call),
            initial_values=None,
            warm_start=False,
            fit_check="warn",
        )

    assert _plan({}).use_snapshot is m._fit_reference
    assert _plan({"_G0_relax": 9.0}).use_snapshot is None  # another modulus
