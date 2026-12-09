"""EPM fit-check context: cached protocol inputs and the forward seed."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.models import LatticeEPM

_GDOT = np.array([0.1, 1.0])


def _tiny():
    return LatticeEPM(L=8, dt=0.1)


@pytest.mark.unit
def test_epm_context_returns_cached_inputs_and_forward_seed():
    m = _tiny()
    m._test_mode = "flow_curve"
    m._cached_gamma_dot = 0.31
    m._cached_seed = 7
    ctx = m._fit_check_context({})
    assert ctx["gamma_dot"] == 0.31
    assert ctx["seed"] == 7
    assert set(ctx) >= {"gamma_dot", "gamma", "stress", "gamma0", "omega", "seed"}


@pytest.mark.unit
def test_epm_context_defaults_match_model_function():
    ctx = _tiny()._fit_check_context({})
    assert ctx == {
        "gamma_dot": 0.1,
        "gamma": 0.1,
        "stress": 1.0,
        "gamma0": 0.01,
        "omega": 1.0,
        "seed": 42,
    }


@pytest.mark.unit
def test_epm_context_explicit_protocol_wins_and_aliases_resolve():
    ctx = _tiny()._fit_check_context({"strain": 0.4, "sigma_applied": 2.0, "seed": 5})
    assert (ctx["gamma"], ctx["stress"], ctx["seed"]) == (0.4, 2.0, 5)
    assert "strain" not in ctx and "sigma_applied" not in ctx


@pytest.mark.unit
def test_epm_sampler_seed_differs_from_forward_seed():
    m = _tiny()
    m.fit_bayesian(
        _GDOT,
        np.array([0.5, 1.0]),
        test_mode="flow_curve",
        gamma_dot=0.31,
        seed=19,
        num_warmup=2,
        num_samples=2,
        num_chains=1,
    )
    ctx = m._fit_check_context(m._bayes_protocol_kwargs)
    assert ctx["gamma_dot"] == 0.31
    assert ctx["seed"] == 42  # forward seed model_function uses, not the NUTS 19
