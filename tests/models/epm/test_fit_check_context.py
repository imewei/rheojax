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


@pytest.mark.unit
def test_unconverged_epm_fit_is_published_and_the_snapshot_rejected(monkeypatch):
    """A finite but unsuccessful solve must not become a trusted reference."""
    import rheojax.utils.optimization as opt

    real = opt.nlsq_optimize

    def unsuccessful(*args, **kwargs):
        res = real(*args, **kwargs)
        res.success = False
        return res

    monkeypatch.setattr(opt, "nlsq_optimize", unsuccessful)
    m = _tiny()
    m.fit(_GDOT, np.array([0.5, 1.0]), test_mode="flow_curve", max_iter=2)
    assert m._fit_success is False
    assert np.isfinite(m.parameters.get_values()).all()
    assert m._fit_reference.converged is False
    assert m._fit_success is False


@pytest.mark.unit
def test_converged_epm_fit_publishes_success(monkeypatch):
    import rheojax.utils.optimization as opt

    real = opt.nlsq_optimize

    def successful(*args, **kwargs):
        res = real(*args, **kwargs)
        res.success = True
        return res

    monkeypatch.setattr(opt, "nlsq_optimize", successful)
    m = _tiny()
    m.fit(_GDOT, np.array([0.5, 1.0]), test_mode="flow_curve", max_iter=2)
    assert m._fit_reference.converged is True


def _key(model):
    from rheojax.core.fit_check import reference_key

    t = np.linspace(0.5, 5.0, 4)
    return reference_key(t, np.full(4, 0.5), "creep", {"stress": 0.5}, "linear", model)


def test_reference_key_covers_the_forward_configuration():
    from rheojax.models import TensorialEPM

    assert _key(LatticeEPM(L=8, dt=0.1)) == _key(LatticeEPM(L=8, dt=0.1))
    assert _key(LatticeEPM(L=8, dt=0.1)) != _key(LatticeEPM(L=16, dt=0.1))
    assert _key(LatticeEPM(L=8, dt=0.1)) != _key(LatticeEPM(L=8, dt=0.05))
    assert _key(LatticeEPM(L=8)) != _key(LatticeEPM(L=8, fluidity_form="power"))
    assert _key(TensorialEPM(L=8)) != _key(TensorialEPM(L=8, yield_criterion="hill"))
