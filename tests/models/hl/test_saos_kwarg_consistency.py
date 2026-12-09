"""HL oscillation: predict, model_function and fit resolve gamma0/n_cycles alike."""

import numpy as np
import pytest

from rheojax.core.jax_config import safe_import_jax
from rheojax.models.hl import HebraudLequeux

jax, jnp = safe_import_jax()

W = np.array([0.3, 1.0, 3.0])


def _compare(m, **kw):
    sm, nb = m._get_grid_params()
    p = jnp.asarray(m.parameters.get_values())
    pred = np.asarray(m.predict(W, test_mode="oscillation", **kw))
    mf = np.asarray(
        m.model_function(
            jnp.asarray(W),
            p,
            test_mode="oscillation",
            _sigma_max=sm,
            _n_bins=nb,
            **kw,
        )
    )
    np.testing.assert_allclose(pred.real, mf[:, 0], rtol=1e-10)
    np.testing.assert_allclose(pred.imag, mf[:, 1], rtol=1e-10, atol=1e-12)
    return pred


@pytest.mark.smoke
@pytest.mark.parametrize("kw", [{"gamma0": 0.01}, {"gamma0": 2.0}, {}])
def test_predict_matches_model_function(kw):
    m = HebraudLequeux()
    m._test_mode = "oscillation"
    _compare(m, **kw)


@pytest.mark.smoke
def test_predict_amplitude_dependent():
    m = HebraudLequeux()
    m._test_mode = "oscillation"
    lo = _compare(m, gamma0=0.01)
    hi = _compare(m, gamma0=2.0)
    assert hi[0].real < 0.5 * lo[0].real  # nonlinear softening at large strain


@pytest.mark.smoke
def test_n_cycles_override_reaches_kernel():
    m = HebraudLequeux()
    m._test_mode = "oscillation"
    a = _compare(m, gamma0=2.0, n_cycles=2)
    b = _compare(m, gamma0=2.0, n_cycles=10)
    assert not np.array_equal(a, b)


@pytest.mark.smoke
def test_fit_kwargs_used_by_predict_and_defaults_agree():
    m = HebraudLequeux()
    m._test_mode = "oscillation"
    m._last_fit_kwargs.update({"_saos_gamma0": 2.0, "_saos_n_cycles": 4})
    fitted = _compare(m)
    explicit = _compare(m, gamma0=2.0, n_cycles=4)
    np.testing.assert_allclose(fitted, explicit)


def _fresh_osc():
    m = HebraudLequeux()
    m._test_mode = "oscillation"
    return m


def _fit_then_osc_predict(mode, **fit_kw):
    t = np.linspace(0.05, 3.0, 12)
    m = HebraudLequeux()
    y = np.asarray(m.predict(t, test_mode=mode, **fit_kw))
    m.fit(t, y.real, test_mode=mode, max_iter=2, **fit_kw)
    got = np.asarray(m.predict(W, test_mode="oscillation"))
    # Same parameters on a fresh model: amplitude must be the SAOS default.
    ref = HebraudLequeux()
    ref.parameters.set_values(
        {k: m.parameters.get_value(k) for k in m.parameters.keys()}
    )
    ref._test_mode = "oscillation"
    # The elastic modulus a relaxation fit measures is model state shared by
    # every protocol; it is restored with the parameters.
    if "_G0_relax" in m._last_fit_kwargs:
        ref._last_fit_kwargs["_G0_relax"] = m._last_fit_kwargs["_G0_relax"]
    return got, np.asarray(ref.predict(W, test_mode="oscillation"))


@pytest.mark.smoke
def test_relaxation_fit_gamma0_does_not_leak_into_oscillation():
    got, ref = _fit_then_osc_predict("relaxation", gamma0=1.0)
    np.testing.assert_allclose(got, ref, rtol=1e-10)


@pytest.mark.smoke
def test_laos_fit_gamma0_does_not_leak_into_oscillation():
    got, ref = _fit_then_osc_predict("laos", gamma0=1.0, omega=1.0)
    np.testing.assert_allclose(got, ref, rtol=1e-10)


@pytest.mark.smoke
def test_oscillation_fit_amplitude_reused_by_predict(monkeypatch):
    from types import SimpleNamespace

    # Optimizer is irrelevant here (only amplitude bookkeeping); skip its cost.
    monkeypatch.setattr(
        "scipy.optimize.minimize",
        lambda f, x0, **kw: SimpleNamespace(fun=0.0, x=np.asarray(x0, float)),
    )
    m = HebraudLequeux()
    w = np.array([0.5, 1.0, 2.0])
    y = np.asarray(m.predict(w, test_mode="oscillation", gamma0=2.0, n_cycles=3))
    m.fit(w, y, test_mode="oscillation", gamma0=2.0, n_cycles=3)
    assert m._last_fit_kwargs["_saos_gamma0"] == 2.0
    assert m._last_fit_kwargs["_saos_n_cycles"] == 3
    np.testing.assert_allclose(
        np.asarray(m.predict(w, test_mode="oscillation")),
        np.asarray(m.predict(w, test_mode="oscillation", gamma0=2.0, n_cycles=3)),
    )


@pytest.mark.smoke
def test_handset_state_predict_matches_model_function_default_grid():
    # No fit, no explicit grid kwargs: model_function must fall back to the
    # grid predict() derives from the current parameters (was 50/201 vs 5/501).
    m = HebraudLequeux()
    m.parameters.set_values({"alpha": 0.6, "tau": 1.0, "sigma_c": 1.0})
    m._test_mode = "oscillation"
    p = jnp.asarray(m.parameters.get_values())
    pred = np.asarray(m.predict(W, test_mode="oscillation"))
    mf = np.asarray(m.model_function(jnp.asarray(W), p, test_mode="oscillation"))
    np.testing.assert_allclose(pred.real, mf[:, 0], rtol=1e-10)
    np.testing.assert_allclose(pred.imag, mf[:, 1], rtol=1e-10, atol=1e-12)


@pytest.mark.smoke
def test_linear_regime_saos_is_elastic_alpha_06():
    # gamma0=0.01 << sigma_c: no block yields, so the exact linear response is
    # G'=G0=1, G''=0 at every omega. The old half-step phase lag gave
    # G''/G' = -0.033 at omega=100 and -0.0025 at omega=1 (now ~1e-3 / 1e-5).
    m = HebraudLequeux()
    m.parameters.set_values({"alpha": 0.6, "tau": 1.0, "sigma_c": 1.0})
    m._test_mode = "oscillation"
    w = np.array([0.5, 1.0, 5.0, 20.0, 100.0])
    g = np.asarray(m.predict(w, test_mode="oscillation"))
    np.testing.assert_allclose(g.real, 1.0, atol=2e-2)
    assert np.all(np.abs(g.imag) < 3e-3)


@pytest.mark.smoke
def test_fit_check_context_is_canonical():
    m = HebraudLequeux()
    m._test_mode = "startup"
    assert m._fit_check_context({"gamma_dot": 3.0, "gdot": 2.0}) == {"gdot": 2.0}
    m._test_mode = "creep"
    assert m._fit_check_context({"stress": 0.5}) == {"stress_target": 0.5}
