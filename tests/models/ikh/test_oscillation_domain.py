"""MIKH / MLIKH oscillation: one domain decision shared by fit/predict/model_function.

Domain rule (no sample-count heuristic):
  explicit ``oscillation_mode`` > strain history (time domain) / complex or
  (N, 2) moduli (frequency domain) > domain remembered from fit > frequency.

Constitutive laws (M2):
  * time domain   -> strain-driven return mapping (startup/LAOS law); its
    sub-yield linearisation is G* = G + i omega eta_inf (eta, mu_p unused).
  * frequency     -> sub-yield linearisation of the Perzyna-Maxwell ODE law
    used for creep/relaxation: G* = G i w tau / (1 + i w tau) + i w eta_inf.
"""

import numpy as np
import pytest

from rheojax.models import MIKH, MLIKH

pytestmark = pytest.mark.unit

W = np.logspace(-2, 2, 30)


def _maxwell_gstar(w, G=1000.0, tau=1.0):
    return G * (1j * w * tau) / (1 + 1j * w * tau)


def _models():
    return [MIKH(), MLIKH(), MLIKH(yield_mode="weighted_sum")]


@pytest.mark.parametrize("model", _models(), ids=["MIKH", "MLIKH", "MLIKH_ws"])
@pytest.mark.parametrize("alias", ["oscillation", "saos"])
def test_frequency_fit_then_predict_and_model_function(model, alias):
    model.fit(W, _maxwell_gstar(W), test_mode=alias)
    p = model.parameters.get_values()
    mf = np.asarray(model.model_function(W, p, test_mode=alias))
    assert mf.shape == (W.size, 2)
    for kw in ({}, {"test_mode": "oscillation"}):
        pred = np.asarray(model.predict(W, **kw))
        assert pred.shape == (W.size,) and np.iscomplexobj(pred)
        np.testing.assert_allclose(pred.real, mf[:, 0], rtol=1e-12)
        np.testing.assert_allclose(pred.imag, mf[:, 1], rtol=1e-12)


@pytest.mark.parametrize("n", [150, 600])
def test_time_domain_fit_routes_by_strain_not_length(n):
    """Strain history => time domain, at any length (old rule: <=200 => |G*|)."""
    t = np.linspace(0.05, 30.0, n)
    strain = 0.5 * np.sin(t)
    gen = MIKH()
    y = np.asarray(gen.predict(t, test_mode="oscillation", strain=strain))
    assert y.shape == (n,)

    m = MIKH()
    m.fit(t, y, test_mode="oscillation", strain=strain, max_iter=20)
    p = m.parameters.get_values()
    mf = np.asarray(m.model_function(t, p, test_mode="oscillation", strain=strain))
    assert mf.shape == (n,)
    pred = np.asarray(m.predict(t, test_mode="oscillation", strain=strain))
    np.testing.assert_allclose(mf, pred, rtol=1e-12, atol=1e-12)
    # started at the generating parameters: the fit must stay on the data
    assert np.max(np.abs(pred - y)) <= 1e-6 * np.max(np.abs(y))


def test_no_fit_model_function_infers_domain_from_inputs():
    """NUTS without a prior NLSQ fit: representation alone picks the law."""
    t = np.linspace(0.0, 20.0, 400)
    strain = 1e-3 * np.sin(t)
    for model in _models():
        p = model.parameters.get_values()
        td = np.asarray(
            model.model_function(t, p, test_mode="oscillation", strain=strain)
        )
        fd = np.asarray(model.model_function(W, p, test_mode="oscillation"))
        assert td.shape == (t.size,)
        assert fd.shape == (W.size, 2)


def test_conflicting_representation_raises():
    t = np.linspace(0.1, 10.0, 30)
    with pytest.raises(ValueError, match="oscillation"):
        MIKH().fit(t, _maxwell_gstar(t), test_mode="oscillation", strain=np.sin(t))


def test_unknown_oscillation_mode_raises():
    with pytest.raises(ValueError, match="oscillation_mode"):
        MIKH().fit(
            W, _maxwell_gstar(W), test_mode="oscillation", oscillation_mode="fft"
        )


def test_frequency_fit_estimates_only_its_law_parameters():
    """Only G, eta, eta_inf enter the frequency law; the rest stay put."""
    m = MIKH()
    before = dict(zip(m.parameters.keys(), m.parameters.get_values(), strict=True))
    m.fit(W, _maxwell_gstar(W, G=500.0, tau=0.3), test_mode="oscillation")
    after = dict(zip(m.parameters.keys(), m.parameters.get_values(), strict=True))
    for name in before:
        if name not in ("G", "eta", "eta_inf"):
            assert after[name] == before[name], name
    assert after["G"] == pytest.approx(500.0, rel=1e-4)
    assert after["eta"] / after["G"] == pytest.approx(0.3, rel=1e-4)


def test_frequency_branch_is_fourier_pair_of_subyield_relaxation():
    """Frequency law == linearisation of the creep/relaxation (Maxwell ODE) law."""
    m = MIKH()
    m.parameters.set_value("eta", 1000.0)  # tau = eta / G = 1 s
    m.parameters.set_value("eta_inf", 0.0)
    t = np.linspace(0.0, 3.0, 61)
    s = np.asarray(m.predict_relaxation(t, sigma_0=1.0))  # 1 Pa << sigma_y
    np.testing.assert_allclose(s, np.exp(-t), rtol=1e-4, atol=1e-6)
    mf = np.asarray(m.model_function(W, m.parameters.get_values(), "oscillation"))
    g = _maxwell_gstar(W, G=1000.0, tau=1.0)
    np.testing.assert_allclose(mf[:, 0], g.real, rtol=1e-12)
    np.testing.assert_allclose(mf[:, 1], g.imag, rtol=1e-12)


def test_time_branch_subyield_linearisation():
    """Return-mapping law below yield: G' = G, G'' = eta_inf * omega."""
    m = MIKH()
    p = dict(zip(m.parameters.keys(), m.parameters.get_values(), strict=True))
    om, g0 = 1.0, 1e-4
    t = np.linspace(0.0, 60.0, 3001)
    s = np.asarray(m.predict(t, test_mode="oscillation", strain=g0 * np.sin(om * t)))
    sel = t > 40
    A = np.column_stack([np.sin(om * t[sel]), np.cos(om * t[sel])])
    gp, gpp = np.linalg.lstsq(A, s[sel], rcond=None)[0] / g0
    assert gp == pytest.approx(p["G"], rel=1e-3)
    assert gpp == pytest.approx(p["eta_inf"] * om, rel=2e-2)


def test_time_domain_fit_leaves_eta_mu_p_untouched():
    """eta / mu_p are absent from the return-mapping law: not estimated."""
    t = np.linspace(0.05, 20.0, 300)
    strain = 0.5 * np.sin(t)
    y = np.asarray(MIKH().predict(t, test_mode="oscillation", strain=strain))
    m = MIKH()
    m.parameters.set_value("G", 800.0)
    eta0 = m.parameters.get_value("eta")
    mu0 = m.parameters.get_value("mu_p")
    m.fit(t, y, test_mode="oscillation", strain=strain, max_iter=30)
    assert m.parameters.get_value("eta") == eta0
    assert m.parameters.get_value("mu_p") == mu0
