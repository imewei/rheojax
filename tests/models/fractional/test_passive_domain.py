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


@pytest.mark.smoke
@pytest.mark.parametrize("cls", [FractionalMaxwellModel, FractionalZenerLiquidLiquid])
class TestOrderDomainEdges:
    def test_mask_enforces_the_whole_declared_domain(self, cls):
        m = cls()

        def ok(a, b):
            return bool(m._admissible_mask({"alpha": a, "beta": b}))

        assert ok(0.5, 0.5) and ok(1.0, 1.0) and ok(1.0, 0.2)
        assert not ok(0.5, 0.0)  # beta must be positive
        assert not ok(0.5, -0.1)
        assert not ok(1.5, 0.5)  # alpha must not exceed 1
        assert not ok(0.2, 0.8)


@pytest.mark.smoke
class TestJeffreysCreep:
    T = np.array([1e-6, 1e-3, 0.1, 1.0, 10.0, 1e3, 1e5])

    @classmethod
    def _creep(cls, eta1, eta2, alpha=0.5, tau1=1.0):
        m = _set(
            FractionalJeffreysModel(), eta1=eta1, eta2=eta2, alpha=alpha, tau1=tau1
        )
        return np.asarray(m.predict(cls.T, test_mode="creep"))

    @pytest.mark.parametrize("gap", [0.0, 1e-12, 1e-9, 1e-6, 1e-4, -1e-4])
    def test_creep_is_the_dashpot_compliance_at_and_near_eta2_eq_eta1(self, gap):
        # J = t/eta1 at the Newtonian edge; the departure is O(gap).
        J = self._creep(2.0, 2.0 * (1.0 - gap))
        np.testing.assert_allclose(J, self.T / 2.0, rtol=max(1e-9, 10 * abs(gap)))

    @pytest.mark.parametrize("ratio", [0.02, 0.25, 0.9, 1.5])
    def test_matches_the_exact_alpha_half_closed_form(self, ratio):
        # alpha = 1/2: t*E_{1/2,2}(-a*sqrt(t)) = 2 sqrt(t)/(a sqrt(pi)) - 1/a^2
        #   + erfcx(a sqrt(t))/a^2 with a = 1/(r tau1^alpha), r = sqrt(eta2/eta1).
        from scipy.special import erfcx

        eta1, tau1 = 3.0, 2.0
        r = np.sqrt(ratio)
        a = 1.0 / (r * np.sqrt(tau1))
        t = self.T
        f = (
            2.0 * np.sqrt(t) / (a * np.sqrt(np.pi))
            - 1.0 / a**2
            + erfcx(a * np.sqrt(t)) / a**2
        )
        exact = t / eta1 + (1.0 - r) / (r * eta1) * f
        # The closed form cancels for tiny a*sqrt(t), so compare where it is stable.
        keep = a * np.sqrt(t) > 1e-2
        J = self._creep(eta1, eta1 * ratio, 0.5, tau1)
        np.testing.assert_allclose(J[keep], exact[keep], rtol=1e-7)

    def test_compliance_exceeds_the_dashpot_for_a_passive_network(self):
        # eta2 < eta1: the springpot branch adds compliance on top of t/eta1.
        J = self._creep(1.0, 0.25)
        assert np.all(J > self.T)

    def test_gradient_is_finite_at_the_edge(self):
        from rheojax.core.jax_config import safe_import_jax

        jax, jnp = safe_import_jax()
        g = jax.grad(
            lambda e2: FractionalJeffreysModel._predict_creep(
                jnp.array([1.0]), 1.0, e2, 0.5, 1.0
            )[0]
        )(1.0)
        assert np.isfinite(float(g))


@pytest.mark.smoke
class TestFitReportsTheDomainOnce:
    @staticmethod
    def _data():
        w = np.logspace(-2, 2, 30)
        truth = _set(FractionalMaxwellModel(), c1=1e3, tau=1.0, alpha=0.2, beta=0.8)
        G = np.asarray(truth.predict(w, test_mode="oscillation"))
        y = G if G.ndim == 1 else G[:, 0] + 1j * G[:, 1]
        return RheoData(
            x=w, y=y, domain="frequency", metadata={"test_mode": "oscillation"}
        )

    @pytest.mark.parametrize("return_result", [False, True])
    @pytest.mark.parametrize("check_physics", [False, True])
    def test_one_domain_message_per_fit(self, return_result, check_physics):
        data = self._data()  # built outside the capture: truth.predict also flags
        _, flags = _flags(
            lambda: FractionalMaxwellModel().fit(
                data, return_result=return_result, check_physics=check_physics
            )
        )
        assert sum("passive domain" in str(f.message) for f in flags) == 1

    def test_physics_warning_has_no_nan_placeholder(self):
        data = self._data()
        _, flags = _flags(
            lambda: FractionalMaxwellModel().fit(data, check_physics=True)
        )
        msgs = [str(f.message) for f in flags if "passive_domain" in str(f.message)]
        assert len(msgs) == 1 and "nan" not in msgs[0].lower()

    def test_get_params_keeps_the_deep_keyword(self):
        assert FractionalMaxwellModel().get_params(deep=True) == (
            FractionalMaxwellModel().get_params()
        )
