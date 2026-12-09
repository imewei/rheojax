"""Resolved protocol context and the clone the fit check fits.

The clone must evaluate the same forward model as the sampler's
``model_function``, hold none of the sampler's result or closure, and leave the
original untouched when it is fitted.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from rheojax.core import fit_check as fc
from rheojax.core.fit_check import FitCheckUnavailable, plan
from rheojax.core.jax_config import safe_import_jax
from rheojax.core.test_modes import TestMode
from rheojax.models import (
    HebraudLequeux,
    LatticeEPM,
    Maxwell,
    PowerLaw,
    SPPYieldStress,
    Zener,
)

_, jnp = safe_import_jax()

_T = np.logspace(-2.0, 2.0, 20)
_GAMMA0 = np.logspace(-2, 0, 8)


def _maxwell():
    return Maxwell(), _T, "relaxation"


def _zener():
    return Zener(), _T, "relaxation"


def _hl():
    m = HebraudLequeux()
    m._test_mode = "oscillation"
    return m, np.array([0.3, 1.0, 3.0]), "oscillation"


def _spp():
    m = SPPYieldStress()
    m._test_mode = TestMode.OSCILLATION
    m._yield_type = "dynamic"
    return m, _GAMMA0, TestMode.OSCILLATION


def _epm():
    m = LatticeEPM(L=8, dt=0.1)
    m._test_mode = "flow_curve"
    return m, np.array([0.1, 1.0]), "flow_curve"


@pytest.mark.parametrize("factory", [_maxwell, _zener, _hl, _spp, _epm])
def test_clone_forward_equals_sampler_forward(factory):
    model, X, mode = factory()
    p = jnp.asarray(model.parameters.get_values())
    clone = model._fit_check_clone()
    assert clone is not model
    got = clone.model_function(X, p, mode, **clone._fit_check_context({}))
    want = model.model_function(X, p, mode, **model._fit_check_context({}))
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-12)


def test_default_context_is_the_protocol_kwargs():
    ctx_in = {"gamma0": 0.2, "omega": 3.0}
    out = Maxwell()._fit_check_context(ctx_in)
    assert out == ctx_in and out is not ctx_in


def test_clone_drops_sampler_result_and_cache():
    t = _T
    y = 5.0 * np.exp(-t / 2.0)
    model = Maxwell()
    model.fit(t, y, test_mode="relaxation")
    model.fit_bayesian(
        t, y, test_mode="relaxation", num_warmup=20, num_samples=20, num_chains=1
    )
    assert model._bayesian_result is not None
    before = model.parameters.get_values().copy()

    clone = model._fit_check_clone()
    assert clone._bayesian_result is None
    assert len(clone._closure_cache) == 0
    assert clone._fit_reference is None
    assert clone.fitted_ == model.fitted_
    assert model._bayesian_result is not None  # original keeps its result

    clone.fit(t, 2.0 * y, test_mode="relaxation")
    np.testing.assert_array_equal(model.parameters.get_values(), before)
    assert not np.allclose(clone.parameters.get_values(), before)


def test_failed_clone_degrades():
    class Uncopyable(Maxwell):
        def __deepcopy__(self, memo):
            raise TypeError("no copy")

    with pytest.raises(FitCheckUnavailable, match="cannot be copied"):
        Uncopyable()._fit_check_clone()
    assert issubclass(FitCheckUnavailable, RuntimeError)


def _holding(cls):
    """An instance of ``cls`` that holds a result, a cache entry and a reference."""
    m = cls()
    m._bayesian_result = result = object()
    m._closure_cache["k"] = closure = object()
    m._fit_reference = ref = object()
    return m, (result, closure, ref)


def _original_intact(m, held):
    result, closure, ref = held
    assert m._bayesian_result is result
    assert m._closure_cache["k"] is closure
    assert m._fit_reference is ref


def test_identity_returning_copy_hook_is_rejected_and_harmless():
    class SelfCopy(Maxwell):
        def __deepcopy__(self, memo):
            return self

    m, held = _holding(SelfCopy)
    with pytest.raises(FitCheckUnavailable, match="independent"):
        m._fit_check_clone()
    _original_intact(m, held)


def test_shell_sharing_parameters_is_rejected_and_harmless():
    class Shell(Maxwell):
        def __deepcopy__(self, memo):
            return copy.copy(self)  # a new object over the same parameter set

    m, held = _holding(Shell)
    with pytest.raises(FitCheckUnavailable, match="independent"):
        m._fit_check_clone()
    _original_intact(m, held)


def test_shell_sharing_one_parameter_object_is_rejected():
    class Partial(Maxwell):
        def __deepcopy__(self, memo):
            new = copy.copy(self)
            new.parameters = copy.deepcopy(self.parameters)
            name = next(iter(self.parameters.keys()))
            new.parameters._parameters[name] = self.parameters._parameters[name]
            return new

    m, held = _holding(Partial)
    with pytest.raises(FitCheckUnavailable, match="independent"):
        m._fit_check_clone()
    _original_intact(m, held)


def test_bayes_protocol_kwargs_recorded():
    t = _T
    y = 5.0 * np.exp(-t / 2.0)
    model = Maxwell()
    model.fit_bayesian(
        t,
        y,
        test_mode="relaxation",
        gamma_dot=0.5,
        num_warmup=10,
        num_samples=10,
        num_chains=1,
    )
    assert model._bayes_protocol_kwargs == {"gamma_dot": 0.5}


def test_snapshot_is_keyed_on_the_resolved_context():
    """The snapshot and the later plan() share one forward protocol (SPP)."""
    model = SPPYieldStress()
    model.fit(
        _GAMMA0, 60.0 * _GAMMA0**0.7, test_mode="oscillation", yield_type="dynamic"
    )

    def _plan(yield_type):
        probe = model._fit_check_context({})
        probe["yield_type"] = yield_type
        return plan(
            model,
            X=_GAMMA0,
            y=60.0 * _GAMMA0**0.7,
            test_mode=TestMode.OSCILLATION,
            protocol=probe,
            initial_values=None,
            warm_start=False,
            fit_check="warn",
        )

    assert model._fit_check_context({})["yield_type"] == "dynamic"
    assert model._fit_reference.key == fc.reference_key(
        model.X_data,
        model.y_data,
        "oscillation",
        model._fit_check_context(model._last_fit_kwargs),
        "linear",
        model,
    )
    assert _plan("dynamic").use_snapshot is not None
    assert _plan("static").use_snapshot is None


def test_epm_snapshot_is_keyed_on_the_resolved_context():
    """EPM's cached protocol inputs are in both the key and the plan's context."""
    X = np.array([0.1, 1.0])
    y = np.array([0.5, 1.0])
    model = LatticeEPM(L=8, dt=0.1)
    model.fit(X, y, test_mode="flow_curve", gamma_dot=0.31, max_iter=2)
    ctx = model._fit_check_context({})
    assert ctx["gamma_dot"] == 0.31

    def _plan(protocol):
        return plan(
            model,
            X=X,
            y=y,
            test_mode="flow_curve",
            protocol=protocol,
            initial_values=None,
            warm_start=False,
            fit_check="warn",
        )

    assert _plan(ctx).use_snapshot is not None
    assert _plan({**ctx, "gamma_dot": 0.5}).use_snapshot is None


def test_failed_fit_bayesian_keeps_the_context_of_the_standing_result():
    """A call that fails after resolving its context leaves the record alone."""
    t = _T
    y = 5.0 * np.exp(-t / 2.0)
    kw = {"test_mode": "relaxation", "num_warmup": 10, "num_samples": 10}
    model = Maxwell()
    with pytest.raises(ValueError):
        model.fit_bayesian(t, np.where(t > 1, np.nan, y), gamma_dot=2.0, **kw)
    assert not hasattr(model, "_bayes_protocol_kwargs")  # absence restored

    model.fit_bayesian(t, y, gamma_dot=0.5, num_chains=1, **kw)
    standing = model._bayesian_result
    with pytest.raises(ValueError):
        model.fit_bayesian(t, np.where(t > 1, np.nan, y), gamma_dot=1.0, **kw)
    assert model._bayesian_result is standing
    assert model._bayes_protocol_kwargs == {"gamma_dot": 0.5}


def test_clone_edits_leave_the_original_untouched():
    model = Maxwell()
    model.fit(_T, 5.0 * np.exp(-_T / 2.0), test_mode="relaxation")
    model._last_fit_kwargs["table"] = np.arange(3.0)
    name = next(iter(model.parameters.keys()))
    snap = {
        "bounds": model.parameters[name].bounds,
        "fixed": model.parameters[name].fixed,
        "prior": model.parameters[name].prior,
        "values": model.parameters.get_values().copy(),
        "X": model.X_data.copy(),
        "table": model._last_fit_kwargs["table"].copy(),
    }

    clone = model._fit_check_clone()
    cp = clone.parameters[name]
    cp.bounds = (cp.bounds[0], cp.bounds[1] * 0.5 + 1e-3)
    cp.fixed = True
    cp.prior = {"dist": "Normal", "loc": 0.0, "scale": 1.0}
    clone.parameters.set_value(name, 0.9 * cp.bounds[1])
    clone.X_data[0] = -1.0
    clone._last_fit_kwargs["table"][0] = 99.0

    op = model.parameters[name]
    assert op.bounds == snap["bounds"]
    assert op.fixed == snap["fixed"]
    assert op.prior == snap["prior"]
    np.testing.assert_array_equal(model.parameters.get_values(), snap["values"])
    np.testing.assert_array_equal(model.X_data, snap["X"])
    np.testing.assert_array_equal(model._last_fit_kwargs["table"], snap["table"])


def test_clone_evicts_a_real_closure_and_the_original_keeps_it():
    t = _T
    y = 3.0 * t**0.5
    model = PowerLaw()
    model.fit(t, y, test_mode="flow_curve")
    model.fit_bayesian(
        t, y, test_mode="flow_curve", num_warmup=10, num_samples=10, num_chains=1
    )
    held = dict(model._closure_cache)
    assert held, "the original must hold a sampler closure before cloning"

    clone = model._fit_check_clone()
    assert len(clone._closure_cache) == 0
    assert clone._bayesian_result is None
    assert dict(model._closure_cache) == held  # same closures, still cached
    assert all(model._closure_cache[k] is v for k, v in held.items())
    assert model._bayesian_result is not None


def test_epm_context_reproduces_the_sampler_forward_and_the_copy_fit():
    """Oracle: ``model_function`` told the inputs explicitly (no cache lookups)."""
    t = np.linspace(0.1, 5.0, 5)
    explicit = {
        "gamma_dot": 0.31,
        "gamma": 0.1,
        "stress": 1.0,
        "gamma0": 0.01,
        "omega": 1.0,
        "seed": 7,
    }
    model = LatticeEPM(L=8, dt=0.1, sigma_c_std=0.5)
    p = jnp.asarray(model.parameters.get_values())
    y = np.asarray(model.model_function(t, p, "startup", **explicit))
    default = np.asarray(
        model.model_function(t, p, "startup", **{**explicit, "seed": 42})
    )
    slow = np.asarray(
        model.model_function(t, p, "startup", **{**explicit, "gamma_dot": 0.1})
    )
    assert not np.allclose(y, default, rtol=1e-6)  # the seed changes the output
    assert not np.allclose(y, slow, rtol=1e-6)  # so does the rate

    model.fit(t, y, test_mode="startup", gamma_dot=0.31, seed=7, max_iter=2)
    ctx = model._fit_check_context({})
    p = jnp.asarray(model.parameters.get_values())
    want = model.model_function(t, p, "startup", **explicit)
    clone = model._fit_check_clone()
    np.testing.assert_allclose(
        np.asarray(clone.model_function(t, p, "startup", **ctx)),
        np.asarray(want),
        rtol=1e-12,
    )

    # The copy fit itself runs on the resolved context and ends on the sampler's
    # forward model: same rate and seed, checked against the explicit oracle.
    clone.fit(t, y, test_mode="startup", max_iter=2, **ctx)
    p2 = jnp.asarray(clone.parameters.get_values())
    np.testing.assert_allclose(
        np.asarray(clone.model_function(t, p2, "startup")),
        np.asarray(model.model_function(t, p2, "startup", **explicit)),
        rtol=1e-12,
    )
