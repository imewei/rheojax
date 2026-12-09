"""Resolved protocol context and the clone the fit check fits.

The clone must evaluate the same forward model as the sampler's
``model_function``, hold none of the sampler's result or closure, and leave the
original untouched when it is fitted.
"""

from __future__ import annotations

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
