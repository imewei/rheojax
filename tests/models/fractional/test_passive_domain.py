"""Coupled passive domains of the fractional Maxwell, Zener-LL and Jeffreys models.

FMM and the FZLL series branch need 0 < beta <= alpha <= 1; Jeffreys needs
eta2 <= eta1. Box bounds cannot express either coupling, so the domain is
flagged with ``RheoJaxPhysicsWarning`` at fit, predict and fit_bayesian.
The boundary (alpha == beta, eta2 == eta1) is admissible.
"""

import warnings

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.io._exceptions import RheoJaxPhysicsWarning
from rheojax.models import (
    FractionalJeffreysModel,
    FractionalMaxwellModel,
    FractionalZenerLiquidLiquid,
)
from rheojax.utils.physics_checks import check_fit_physics

W = np.logspace(-3, 3, 61)
T = np.logspace(-3, 2, 40)


def _set(model, **p):
    for k, v in p.items():
        model.parameters.set_value(k, v)
    return model


def _flags(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn()
    return out, [r for r in rec if issubclass(r.category, RheoJaxPhysicsWarning)]


def _moduli(model, w=W):
    G = np.asarray(model.predict(w, test_mode="oscillation"))
    return (G[:, 0], G[:, 1]) if G.ndim == 2 else (G.real, G.imag)


FMM_BAD = dict(c1=1.0, tau=1.0, alpha=0.2, beta=0.8)
FMM_EDGE = dict(c1=1.0, tau=1.0, alpha=0.5, beta=0.5)
FMM_OK = dict(c1=1.0, tau=1.0, alpha=0.8, beta=0.2)
FZLL_BAD = dict(c1=1.0, c2=1.0, tau=1.0, alpha=0.2, beta=0.8, gamma=0.5)
FZLL_OK = dict(c1=1.0, c2=1.0, tau=1.0, alpha=0.8, beta=0.2, gamma=0.5)
JEFF_BAD = dict(eta1=1.0, eta2=2.0, alpha=0.5, tau1=1.0)
JEFF_EDGE = dict(eta1=1.0, eta2=1.0, alpha=0.5, tau1=1.0)
JEFF_OK = dict(eta1=1.0, eta2=0.5, alpha=0.5, tau1=1.0)


@pytest.mark.smoke
class TestFractionalMaxwell:
    def test_inadmissible_orders_are_nonpassive_and_flagged(self):
        m = _set(FractionalMaxwellModel(), **FMM_BAD)
        (_, loss), flags = _flags(lambda: _moduli(m))
        assert loss.min() < -0.1  # the audit's negative loss
        assert len(flags) == 1 and "0 < beta <= alpha <= 1" in str(flags[0].message)

    @pytest.mark.parametrize("p", [FMM_EDGE, FMM_OK])
    def test_admissible_orders_are_passive_and_silent(self, p):
        m = _set(FractionalMaxwellModel(), **p)
        (store, loss), flags = _flags(lambda: _moduli(m))
        assert store.min() > 0 and loss.min() > 0
        assert flags == []

    def test_rheodata_predict_is_flagged(self):
        m = _set(FractionalMaxwellModel(), **FMM_BAD)
        data = RheoData(
            x=W,
            y=np.ones_like(W),
            domain="frequency",
            metadata={"test_mode": "oscillation"},
        )
        _, flags = _flags(lambda: m.predict(data))
        assert len(flags) == 1

    def test_fit_and_bayesian_paths_flag_the_domain(self):
        w = np.logspace(-2, 2, 30)
        truth = _set(FractionalMaxwellModel(), c1=1e3, tau=1.0, alpha=0.2, beta=0.8)
        G = np.asarray(truth.predict(w, test_mode="oscillation"))
        data = RheoData(
            x=w,
            y=G[:, 0] + 1j * G[:, 1] if G.ndim == 2 else G,
            domain="frequency",
            metadata={"test_mode": "oscillation"},
        )
        model = FractionalMaxwellModel()
        _, fit_flags = _flags(lambda: model.fit(data))
        assert len(fit_flags) == 1
        _, bayes_flags = _flags(
            lambda: model.fit_bayesian(
                data, num_warmup=30, num_samples=30, num_chains=1, seed=0
            )
        )
        assert any("of the draws" in str(f.message) for f in bayes_flags)

    def test_check_fit_physics_reports_the_domain(self):
        bad = check_fit_physics(_set(FractionalMaxwellModel(), **FMM_BAD))
        assert any(v.check == "passive_domain" for v in bad)
        ok = check_fit_physics(_set(FractionalMaxwellModel(), **FMM_EDGE))
        assert not any(v.check == "passive_domain" for v in ok)


@pytest.mark.smoke
class TestFractionalZenerLiquidLiquid:
    def test_series_branch_order_rule_fires_even_when_output_is_positive(self):
        # The parallel branch masks the nonphysical series branch on this
        # window; the branchwise order rule is what the flag tests.
        m = _set(FractionalZenerLiquidLiquid(), **FZLL_BAD)
        (store, loss), flags = _flags(lambda: _moduli(m))
        assert store.min() > 0 and loss.min() > 0
        assert len(flags) == 1

    def test_admissible_orders_are_silent(self):
        m = _set(FractionalZenerLiquidLiquid(), **FZLL_OK)
        _, flags = _flags(lambda: _moduli(m))
        assert flags == []


@pytest.mark.smoke
class TestFractionalJeffreys:
    def test_eta2_above_eta1_is_nonpassive_and_flagged(self):
        m = _set(FractionalJeffreysModel(), **JEFF_BAD)
        (store, _), flags = _flags(lambda: _moduli(m))
        assert store.min() < -0.05  # the audit's negative storage
        assert len(flags) == 1 and "eta2 <= eta1" in str(flags[0].message)
        g_t, _ = _flags(lambda: np.asarray(m.predict(T, test_mode="relaxation")))
        assert g_t.min() < 0  # the regular relaxation modulus is negative too

    @pytest.mark.parametrize("p", [JEFF_EDGE, JEFF_OK])
    def test_admissible_viscosity_ratio_is_passive_and_silent(self, p):
        m = _set(FractionalJeffreysModel(), **p)
        (store, loss), flags = _flags(lambda: _moduli(m))
        # eta2 == eta1 gives G' = 0 up to roundoff relative to |G*|.
        assert store.min() > -1e-9 * np.abs(loss).max() and loss.min() > 0
        g_t, _ = _flags(lambda: np.asarray(m.predict(T, test_mode="relaxation")))
        assert g_t.min() >= -1e-9 * np.abs(g_t).max()
        assert flags == []


def test_posterior_draws_report_the_inadmissible_fraction():
    m = FractionalJeffreysModel()
    draws = {"eta1": np.ones(10), "eta2": np.r_[np.full(3, 2.0), np.full(7, 0.5)]}
    _, flags = _flags(lambda: m._warn_if_inadmissible(draws))
    assert len(flags) == 1 and "30% of the draws" in str(flags[0].message)
