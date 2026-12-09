"""HL fit-check context: cached protocol inputs resolved into fit-ready kwargs."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.core.fit_check import plan
from rheojax.models.hl import HebraudLequeux

T = np.linspace(0.05, 3.0, 12)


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
    assert ctx == pytest.approx(expected)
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
    assert ctx == {"gamma0": 0.05, "n_cycles": 3}


@pytest.mark.smoke
def test_call_kwargs_override_the_cached_value_in_any_alias():
    m, _ = _fitted("startup", gdot=0.31)
    assert m._fit_check_context({"gamma_dot": 0.7}) == {"gdot": 0.7}
    m, _ = _fitted("creep", stress_target=0.5)
    assert m._fit_check_context({"sigma_applied": 0.9}) == {"stress_target": 0.9}
    m = _saos_state()
    assert m._fit_check_context({"gamma_0": 0.2}) == {"gamma0": 0.2, "n_cycles": 3}


@pytest.mark.smoke
def test_unused_and_private_state_stays_out_of_the_context():
    m, _ = _fitted("startup", gdot=0.31)
    ctx = m._fit_check_context({"strain": 0.1, "omega": 2.0})
    assert ctx == {"gdot": 0.31}  # startup reads only the rate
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
