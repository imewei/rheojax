"""Fit wiring of the fractional models (start selection, optimiser options, modes).

U3-1: Jeffreys flow data fit the constant-viscosity law; unknown modes raise.
U3-2: heuristic initializers no longer overwrite explicit/default starts; the
      lower-cost start in the actual fit objective is kept.
U3-3: use_multi_start / n_starts / perturb_factor / use_log_residuals reach the
      optimiser, and the recorded residual space matches the one used.
U3-5: FractionalBurgers relaxation is the exact inverse Laplace transform and
      exact relaxation data are recovered from the default start.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.core.parameters import ParameterSet
from rheojax.core.registry import ModelRegistry

jax, jnp = safe_import_jax()

import rheojax.models as _models  # noqa: E402

_models._ensure_all_registered()

FRACTIONAL = [
    "fractional_maxwell_model",
    "fractional_maxwell_gel",
    "fractional_maxwell_liquid",
    "fractional_kelvin_voigt",
    "fractional_zener_ll",
    "fractional_zener_sl",
    "fractional_zener_ss",
    "fractional_kv_zener",
    "fractional_poynting_thomson",
    "fractional_jeffreys",
    "fractional_burgers",
]
ORDERS = ("alpha", "beta", "gamma")
GRID = np.logspace(-2, 2, 30)


def _truth(name, scale=1.3):
    """Defaults scaled by ``scale`` (orders kept inside (0.05, 0.95)), passive."""
    m = ModelRegistry.create(name)
    for k in m.parameters.keys():
        lo, hi = m.parameters[k].bounds
        v = m.parameters.get_value(k) * scale
        if k in ORDERS:
            v = min(max(v, 0.05), 0.95)
        m.parameters.set_value(k, min(max(v, lo), hi))
    if "beta" in m.parameters.keys() and "alpha" in m.parameters.keys():
        if m.parameters.get_value("beta") > m.parameters.get_value("alpha"):
            m.parameters.set_value("beta", 0.8 * m.parameters.get_value("alpha"))
    return {k: m.parameters.get_value(k) for k in m.parameters.keys()}


def _data(name, truth, mode):
    m = ModelRegistry.create(name)
    for k, v in truth.items():
        m.parameters.set_value(k, v)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(m.predict(GRID, test_mode=mode))


def _fit_err(name, mode, start=None, **kw):
    truth = _truth(name)
    y = _data(name, truth, mode)
    m = ModelRegistry.create(name)
    for k, v in (start or {}).items():
        m.parameters.set_value(k, v)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(GRID, y, test_mode=mode, **kw)
        yp = np.asarray(m.predict(GRID, test_mode=mode))
    return float(np.linalg.norm(np.ravel(yp - y)) / np.linalg.norm(np.ravel(y)))


# --------------------------------------------------------------------- U3-2
def select_start(*args):
    from rheojax.models.fractional._fit_helpers import select_start as f

    return f(*args)


class TestStartSelection:
    @staticmethod
    def _ps(v):
        ps = ParameterSet()
        ps.add("a", value=v, bounds=(-10.0, 10.0))
        return ps

    @staticmethod
    def _obj(z):
        return jnp.atleast_1d(z[0] - 2.0)

    def _init(self, ps, value, ok=True):
        def f():
            ps.set_value("a", value)
            return ok

        return f

    def test_better_initializer_is_kept(self):
        ps = self._ps(5.0)
        assert select_start(ps, self._obj, [self._init(ps, 2.5)]) == "initializer[0]"
        assert ps.get_value("a") == 2.5

    def test_worse_or_equal_initializer_keeps_the_incoming_start(self):
        ps = self._ps(2.1)
        assert select_start(ps, self._obj, [self._init(ps, 5.0)]) == "incoming"
        assert ps.get_value("a") == 2.1
        ps = self._ps(3.0)  # tie (cost 1 both sides) keeps the incoming vector
        assert select_start(ps, self._obj, [self._init(ps, 1.0)]) == "incoming"
        assert ps.get_value("a") == 3.0

    def test_failed_or_raising_initializer_is_ignored(self):
        ps = self._ps(4.0)

        def boom():
            ps.set_value("a", 2.0)
            raise RuntimeError("estimator failed")

        inits = [self._init(ps, 2.0, ok=False), boom]
        assert select_start(ps, self._obj, inits) == "incoming"
        assert ps.get_value("a") == 4.0

    def test_relaxation_initializers_report_success(self):
        """A falsy return drops the candidate, so the estimators must return True."""
        for name in ("fractional_zener_ll", "fractional_zener_ss"):
            truth = _truth(name)
            y = _data(name, truth, "relaxation")
            m = ModelRegistry.create(name)
            assert m._initialize_relaxation_parameters(GRID, y) is True


@pytest.mark.parametrize("mode", ["relaxation", "oscillation"])
@pytest.mark.parametrize("start", ["default", "warm"])
def test_fzll_recovers_exact_data(mode, start):
    """The smart initializer used to overwrite even a near-truth start (0.127)."""
    warm = {k: v * 1.02 for k, v in _truth("fractional_zener_ll").items()}
    err = _fit_err("fractional_zener_ll", mode, warm if start == "warm" else None)
    assert err < 1e-8


@pytest.mark.parametrize("name", FRACTIONAL)
@pytest.mark.parametrize("mode", ["relaxation", "oscillation", "creep"])
def test_sweep_recovers_exact_data_from_defaults(name, mode):
    assert _fit_err(name, mode) < 1e-6


# --------------------------------------------------------------------- U3-3
@pytest.mark.parametrize("name", FRACTIONAL)
def test_optimizer_options_reach_the_optimizer(name, monkeypatch):
    import rheojax.utils.optimization as opt

    seen = {}
    real_obj, real_ms = opt.create_least_squares_objective, opt.nlsq_multistart_optimize

    def obj(*a, **k):
        seen["log"] = k.get("use_log_residuals")
        return real_obj(*a, **k)

    def ms(objective, parameters, **k):
        seen["n_starts"], seen["perturb"] = k["n_starts"], k["perturb_factor"]
        return real_ms(objective, parameters, **k)

    monkeypatch.setattr(opt, "create_least_squares_objective", obj)
    monkeypatch.setattr(opt, "nlsq_multistart_optimize", ms)
    y = _data(name, _truth(name), "oscillation")
    m = ModelRegistry.create(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(
            GRID,
            y,
            test_mode="oscillation",
            use_log_residuals=True,
            use_multi_start=True,
            n_starts=3,
            perturb_factor=0.2,
        )
    assert seen == {"log": True, "n_starts": 3, "perturb": 0.2}
    assert m._last_fit_use_log_residuals is True


@pytest.mark.parametrize("name", FRACTIONAL)
def test_unknown_test_mode_raises(name):
    m = ModelRegistry.create(name)
    with pytest.raises(ValueError, match="(?i)unsupported test mode"):
        m._fit(GRID, np.ones_like(GRID), test_mode="laos")


# --------------------------------------------------------------------- U3-1
def test_jeffreys_flow_curve_fits_the_constant_viscosity():
    truth = ModelRegistry.create("fractional_jeffreys")
    truth.parameters.set_value("eta1", 1300.0)
    y = np.asarray(truth.predict(GRID, test_mode="flow_curve"))
    m = ModelRegistry.create("fractional_jeffreys")
    with pytest.warns(UserWarning, match="eta2, alpha and tau1 are unconstrained"):
        m.fit(GRID, y, test_mode="flow_curve")
    assert m.parameters.get_value("eta1") == pytest.approx(1300.0, rel=1e-8)
    assert str(m._test_mode) == "flow_curve"
    np.testing.assert_allclose(np.asarray(m.predict(GRID)), 1300.0, rtol=1e-8)


# --------------------------------------------------------------------- U3-5
# mpmath 1.x invertlaplace(method="dehoog", dps=40) of
# 1/(s (Jg + 1/(eta1 s) + Jk/(1 + (s tau_k)^alpha))) at T_REF.
T_REF = np.array([1e-6, 1e-3, 0.1, 1.0, 10.0, 1e3])
BURGERS_REF = {
    (1.3e-6, 1300.0, 1.3e-5, 0.65, 1.3): [
        767870.02188744037,
        389832.25017099827,
        122.46238973832556,
        4.3111205888199661,
        0.029920070624828792,
        1.2582562663200981e-7,
    ],
    (1e-3, 10.0, 1e-2, 0.3, 0.01): [
        591.78415317579011,
        199.4148186064764,
        30.033682103839341,
        0.087411034175876578,
        0.00032876991789030571,
        9.0788167257594827e-9,
    ],
    (1e-5, 1e6, 1e-4, 0.9, 100.0): [
        99999.924395982775,
        99957.130607862149,
        96977.750854392079,
        77039.361802373073,
        14263.535648341767,
        22.240753913899938,
    ],
}


class TestBurgersRelaxation:
    @pytest.mark.parametrize("p", list(BURGERS_REF))
    def test_matches_de_hoog(self, p):
        from rheojax.models import FractionalBurgersModel as B

        g = np.asarray(B._predict_relaxation(jnp.asarray(T_REF), *p))
        np.testing.assert_allclose(g, BURGERS_REF[p], rtol=1e-5)

    def test_t0_jit_and_grad(self):
        from rheojax.models import FractionalBurgersModel as B

        p = (1.3e-6, 1300.0, 1.3e-5, 0.65, 1.3)
        g0 = float(jax.jit(B._predict_relaxation)(jnp.zeros(1), *p)[0])
        assert g0 == pytest.approx(1.0 / p[0], rel=1e-5)
        grad = jax.grad(
            lambda a: jnp.sum(
                B._predict_relaxation(jnp.asarray(T_REF), *p[:3], a, p[4])
            )
        )(0.65)
        assert np.isfinite(float(grad))

    def test_fit_recovers_exact_data_from_defaults(self):
        from rheojax.models import FractionalBurgersModel as B

        p = (1.3e-6, 1300.0, 1.3e-5, 0.65, 1.3)
        t = np.logspace(-2, 2, 10)
        y = np.asarray(B._predict_relaxation(jnp.asarray(t), *p))
        m = B()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(t, y, test_mode="relaxation")
        got = [
            m.parameters.get_value(k) for k in ("Jg", "eta1", "Jk", "alpha", "tau_k")
        ]
        np.testing.assert_allclose(got, p, rtol=1e-4)

    def test_log_parameter_fit_reports_real_space_covariance(self):
        from rheojax.models import FractionalBurgersModel as B

        p = (1.3e-6, 1300.0, 1.3e-5, 0.65, 1.3)
        t = np.logspace(-2, 2, 12)
        y = np.asarray(B._predict_relaxation(jnp.asarray(t), *p)) * (
            1.0 + 1e-3 * np.sin(7.0 * np.arange(t.size))
        )
        m = B()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(t, y, test_mode="relaxation")
        r = m._nlsq_result
        np.testing.assert_allclose(r.x, m.parameters.get_values())
        # pcov must be proportional to inv(J^T J) with J the real-space Jacobian.
        ref = np.linalg.inv(r.jac.T @ r.jac)
        ratio = np.diag(r.pcov) / np.diag(ref)
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-3)


# Reviewer probe p_init_fit.py: one generator shared across the models in this
# order, trial 0 = defaults*1.3, trials 1-5 = defaults*U(0.4, 2.5).
PROBE_ORDER = [
    "fractional_burgers",
    "fractional_jeffreys",
    "fractional_kelvin_voigt",
    "fractional_kv_zener",
    "fractional_maxwell_gel",
    "fractional_maxwell_liquid",
    "fractional_maxwell_model",
    "fractional_poynting_thomson",
    "fractional_zener_ll",
    "fractional_zener_sl",
    "fractional_zener_ss",
]


def _probe_truths():
    rng = np.random.default_rng(0)
    out = {}
    for name in PROBE_ORDER:
        out[name] = []
        for trial in range(6):
            m = ModelRegistry.create(name)
            for k in m.parameters.keys():
                lo, hi = m.parameters[k].bounds
                f = rng.uniform(0.4, 2.5) if trial else 1.3
                v = m.parameters[k].value * f
                if k in ORDERS:
                    v = min(max(v, 0.05), 0.95)
                m.parameters.set_value(k, min(max(v, lo), hi))
            out[name].append(
                {k: m.parameters.get_value(k) for k in m.parameters.keys()}
            )
    return out


@pytest.mark.parametrize("name", PROBE_ORDER)
def test_oscillation_recovery_over_probe_truths(name):
    """Six truths of the reviewer probe, from defaults and from truth*1.02."""
    w = np.logspace(-1, 2, 10)
    misses = []
    for trial, truth in enumerate(_probe_truths()[name]):
        y = _data_at(name, truth, w)
        for start in ("default", "warm"):
            m = ModelRegistry.create(name)
            if start == "warm":
                for k, v in truth.items():
                    lo, hi = m.parameters[k].bounds
                    m.parameters.set_value(k, min(max(v * 1.02, lo), hi))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(w, y, test_mode="oscillation")
                yp = np.asarray(m.predict(w, test_mode="oscillation"))
            loss = float(np.sum((yp / y - 1.0) ** 2))
            if not loss < 1e-8:
                misses.append((trial, start, loss))
    assert misses == []


def _data_at(name, truth, x):
    m = ModelRegistry.create(name)
    for k, v in truth.items():
        m.parameters.set_value(k, v)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(m.predict(x, test_mode="oscillation"))


# ------------------------------------------------- bounds-free parameters (rv9)
def _bound_cases():
    for name in FRACTIONAL:
        m = ModelRegistry.create(name)
        for k in m.parameters.keys():
            for kind in ("none", "lower_only", "upper_only"):
                yield name, k, kind


@pytest.mark.parametrize("name,param,kind", list(_bound_cases()))
def test_fit_accepts_unbounded_and_half_open_bounds(name, param, kind):
    """None or (lo, None) / (None, hi) bounds must not break start selection,
    the log-space transform or its inverse (TypeError on None at 06bf9d70)."""
    x = np.geomspace(0.01, 10.0, 8)
    m = ModelRegistry.create(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = np.asarray(m.predict(x, test_mode="relaxation"))
    lo, hi = m.parameters[param].bounds
    m.parameters[param].bounds = {
        "none": None,
        "lower_only": (lo, None),
        "upper_only": (None, hi),
    }[kind]
    before = np.asarray(m.parameters.get_values(), dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(x, y, test_mode="relaxation")
        yp = np.asarray(m.predict(x, test_mode="relaxation"))
    assert before.shape == np.asarray(m.parameters.get_values()).shape
    assert np.all(np.isfinite(m.parameters.get_values()))
    assert np.all(np.isfinite(yp))
    if kind == "lower_only" or lo is None or lo <= 0:
        # The physical domain is intact, so exact data must be recovered.
        # Dropping a positive lower bound opens a nonphysical region (e.g.
        # tau < 0) where a local optimiser can stop; only finiteness is required.
        np.testing.assert_allclose(yp, y, rtol=1e-6)
