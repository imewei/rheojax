"""LAOS fit/predict consistency: predict() must reproduce the fitted MC curve."""

import numpy as np
import pytest

from rheojax.models.sgr import SGRConventional, SGRGeneric
from rheojax.utils.sgr_monte_carlo import fit_laos_mc, laos_mc_stress

G0_AMP, OMEGA, N_PART = 0.5, 2.0, 300
# Absolute time origin != 0, not whole periods.
T = np.linspace(0.13, 3.1 * 2 * np.pi / OMEGA, 120)
SEED = 7


def _data():
    return laos_mc_stress(T, G0_AMP, OMEGA, N_PART, SEED, 40)(1.4, 80.0, 0.3)


def _fit(cls):
    m = cls()
    for k, v in (("x", 1.8), ("G0", 10.0), ("tau0", 1.0)):
        m.parameters.set_value(k, v)
    m.fit(
        T,
        _data(),
        test_mode="laos",
        gamma_0=G0_AMP,
        omega=OMEGA,
        n_particles=N_PART,
        seed=SEED,
        max_iter=2,
    )
    return m


@pytest.mark.parametrize("cls", [SGRConventional, SGRGeneric])
def test_predict_reproduces_fitted_objective(cls):
    m = _fit(cls)
    ref = fit_laos_mc(
        T, _data(), G0_AMP, OMEGA, N_PART, x0=1.8, tau0_0=1.0, seed=SEED, max_iter=2
    )
    np.testing.assert_allclose(
        [m.parameters.get_value(k) for k in ("x", "G0", "tau0")], ref.x, rtol=1e-12
    )
    expected = laos_mc_stress(T, G0_AMP, OMEGA, N_PART, SEED, ref.points_per_cycle)(
        *ref.x
    )
    pred = np.asarray(m.predict(T))
    np.testing.assert_allclose(pred, expected, rtol=1e-12, atol=1e-12)
    # Independent of the evaluation grid: sub-sampled X sees same curve.
    idx = np.array([3, 7, 50, 90])
    np.testing.assert_allclose(
        np.asarray(m.predict(T[idx])), expected[idx], rtol=1e-12, atol=1e-12
    )
    # Fitted residual is the one the optimiser reported.
    r = np.sum((pred - _data()) ** 2) / np.sum(_data() ** 2)
    assert r == pytest.approx(ref.fun, rel=1e-9)


def test_model_function_matches_predict_conventional():
    m = _fit(SGRConventional)
    p = np.array([m.parameters.get_value(k) for k in ("x", "G0", "tau0")])
    np.testing.assert_allclose(
        np.asarray(m.model_function(T, p, test_mode="laos")),
        np.asarray(m.predict(T)),
        rtol=1e-12,
    )


BOTH = [SGRConventional, SGRGeneric]


def _p(m):
    return np.array([m.parameters.get_value(k) for k in ("x", "G0", "tau0")])


def _state(m):
    return (m._gamma_0, m._omega_laos, m._test_mode, dict(m._laos_mc_cfg))


@pytest.mark.parametrize("cls", BOTH)
def test_nonmc_refit_clears_stale_mc_cfg(cls):
    m = _fit(cls)
    assert m._laos_mc_cfg is not None
    w = np.logspace(-1, 1, 5)
    m.fit(w, m.predict(w, test_mode="oscillation"), test_mode="oscillation")
    assert m._laos_mc_cfg is None
    # A later LAOS predict is the analytic one, not the stale MC trajectory.
    mc = laos_mc_stress(T, G0_AMP, OMEGA, N_PART, SEED, 40)(*_p(m))
    pred = np.asarray(m.predict(T, test_mode="laos", gamma_0=G0_AMP, omega=OMEGA))
    assert not np.allclose(pred, mc, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("cls", BOTH)
def test_saos_laos_fit_clears_mc_cfg(cls):
    m = _fit(cls)
    assert m._laos_mc_cfg is not None  # populated by a real MC fit
    t = np.linspace(0, 4 * np.pi, 80)
    m.fit(t, 50.0 * 0.05 * np.sin(t), test_mode="laos", gamma_0=0.05, omega=1.0)
    assert m._laos_mc_cfg is None


@pytest.mark.parametrize("cls", BOTH)
def test_predict_overrides_do_not_mutate_fitted_state(cls):
    m = _fit(cls)
    before, p0 = _state(m), np.asarray(m.predict(T))
    other = np.asarray(m.predict(T, test_mode="laos", gamma_0=0.25, omega=2.5))
    assert not np.allclose(other, p0)  # the override really was applied
    assert _state(m) == before
    np.testing.assert_array_equal(np.asarray(m.predict(T)), p0)


@pytest.mark.parametrize("cls", BOTH)
def test_simulate_laos_does_not_mutate_fitted_state(cls):
    m = _fit(cls)
    before, p0 = _state(m), np.asarray(m.predict(T))
    m.simulate_laos(gamma_0=0.25, omega=2.5)
    assert _state(m) == before
    np.testing.assert_array_equal(np.asarray(m.predict(T)), p0)


@pytest.mark.parametrize("cls", BOTH)
def test_precompile_preserves_mc_state(cls):
    m = _fit(cls)
    before, p0, par0 = _state(m), np.asarray(m.predict(T)), _p(m)
    m.precompile("laos", T, _data())  # no gamma_0/omega -> internal fit fails
    assert _state(m) == before
    np.testing.assert_array_equal(_p(m), par0)
    np.testing.assert_array_equal(np.asarray(m.predict(T)), p0)


@pytest.mark.parametrize("cls", BOTH)
def test_failed_fit_preserves_mc_state(cls):
    m = _fit(cls)
    before, p0 = _state(m), np.asarray(m.predict(T))
    with pytest.raises(Exception):
        m.fit(T, _data(), test_mode="laos")  # gamma_0/omega missing
    assert _state(m) == before
    np.testing.assert_array_equal(np.asarray(m.predict(T)), p0)


def _full_state(m):
    return {
        "params": _p(m),
        "X": np.array(m.X_data),
        "y": np.array(m.y_data),
        "flags": (m.fitted_, m._test_mode, m._gamma_0, m._omega_laos),
        "cfg": dict(m._laos_mc_cfg),
        "fit_result": getattr(m, "fit_result_", None),
    }


def _assert_same(a, b):
    np.testing.assert_array_equal(a["params"], b["params"])
    np.testing.assert_array_equal(a["X"], b["X"])
    np.testing.assert_array_equal(a["y"], b["y"])
    assert a["flags"] == b["flags"] and a["cfg"] == b["cfg"]
    assert a["fit_result"] is b["fit_result"]


@pytest.mark.parametrize("cls", BOTH)
@pytest.mark.parametrize("auto_init", [True, False])
def test_failed_refit_with_param_mutation_restores_model(cls, auto_init):
    """Orchestrator auto-init / X_data assignment must not outlive a failed fit."""
    m = _fit(cls)
    before, p0 = _full_state(m), np.asarray(m.predict(T))
    t2 = np.linspace(0.1, 6.0, 40)
    res = m.fit(
        t2,
        np.sin(t2) * 3.0 + 1.0,
        test_mode="laos",
        gamma_0=-1.0,  # invalid amplitude
        omega=2.0,
        auto_init=auto_init,
        return_result=True,
    )
    assert res.success is False
    _assert_same(_full_state(m), before)
    np.testing.assert_array_equal(np.asarray(m.predict(T)), p0)


@pytest.mark.parametrize("cls", BOTH)
def test_raising_refit_restores_parameters_and_data(cls):
    m = _fit(cls)
    before, p0 = _full_state(m), np.asarray(m.predict(T))
    with pytest.raises(Exception):
        m.fit(
            T[:50],
            _data()[:50],
            test_mode="laos",
            gamma_0=-1.0,
            omega=2.0,
            auto_init=True,
        )
    _assert_same(_full_state(m), before)
    np.testing.assert_array_equal(np.asarray(m.predict(T)), p0)


@pytest.mark.parametrize("cls", BOTH)
def test_legacy_pickle_without_mc_cfg_predicts(cls):
    m = cls()
    for k, v in (("x", 1.8), ("G0", 10.0), ("tau0", 1.0)):
        m.parameters.set_value(k, v)
    m._test_mode, m._gamma_0, m._omega_laos = "laos", G0_AMP, OMEGA
    m.fitted_ = True
    del m._laos_mc_cfg
    assert np.all(np.isfinite(m.predict(T)))
    assert np.all(np.isfinite(m.predict(T, test_mode="laos", gamma_0=0.2, omega=1.0)))
    m.precompile("oscillation")  # snapshot/restore tolerates the missing attr


def test_conventional_model_function_traced_mc_error_is_explicit():
    import jax
    import jax.numpy as jnp

    m = _fit(SGRConventional)
    p = jnp.asarray(_p(m))
    with pytest.raises(NotImplementedError, match=r"Monte Carlo.*predict\(\)"):
        jax.jit(lambda q: m.model_function(T, q, test_mode="laos"))(p)


def test_conventional_nuts_on_mc_laos_fit_raises_explicit_error():
    m = _fit(SGRConventional)
    # core wraps the sampler error in RuntimeError but keeps the explanation.
    with pytest.raises(RuntimeError, match="Monte Carlo.*predict"):
        m.fit_bayesian(
            T,
            _data(),
            test_mode="laos",
            num_warmup=2,
            num_samples=2,
            num_chains=1,
            gamma_0=G0_AMP,
            omega=OMEGA,
        )


@pytest.mark.parametrize("cls", BOTH)
def test_completed_fit_with_success_false_keeps_iterate(cls, monkeypatch):
    """Only exceptions / structured errors roll back, not a finished fit."""
    from types import SimpleNamespace

    from rheojax.core.base import BaseModel

    m = _fit(cls)
    name = next(iter(m.parameters.keys()))
    new = float(m.parameters.get_value(name)) * 1.01

    def fake_fit(self, *a, **k):
        self.parameters.set_value(name, new)
        return SimpleNamespace(success=False, metadata={})

    monkeypatch.setattr(BaseModel, "fit", fake_fit)
    m.fit(T, _data())
    assert m.parameters.get_value(name) == new


def _saos_series(cls, t, gamma_0, omega, offset=0.0):
    """Stress from the model's own G*(omega) at x=1.8, G0=500, tau0=0.01."""
    truth = cls()
    for k, v in (("x", 1.8), ("G0", 500.0), ("tau0", 0.01)):
        truth.parameters.set_value(k, v)
    Gs = complex(truth.predict(np.array([omega]), test_mode="oscillation")[0])
    sigma = gamma_0 * (Gs.real * np.sin(omega * t) + Gs.imag * np.cos(omega * t))
    return Gs, sigma + offset


@pytest.mark.parametrize("cls", BOTH)
@pytest.mark.parametrize(
    "t",
    [
        np.linspace(0.0, 10 * 2 * np.pi, 2000, endpoint=False),  # whole periods
        np.linspace(0.37, 0.37 + 2.6 * 2 * np.pi, 333),  # shifted, partial
    ],
    ids=["whole", "shifted_partial"],
)
def test_small_amplitude_laos_recovers_moduli(cls, t):
    """gamma_0 < 0.1 projects the first harmonic onto sin/cos (G', G'')."""
    omega, gamma_0 = 1.0, 0.05
    Gs, sigma = _saos_series(cls, t, gamma_0, omega, offset=3.0)
    m = cls()
    m.fit(t, sigma, test_mode="laos", gamma_0=gamma_0, omega=omega)
    fitted = complex(m.predict(np.array([omega]), test_mode="oscillation")[0])
    np.testing.assert_allclose(
        [fitted.real, fitted.imag], [Gs.real, Gs.imag], rtol=1e-4
    )
