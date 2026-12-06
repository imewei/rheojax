"""Public Saramito flow curve: HB for minimal coupling, tau_y(f_ss) + HB for full."""

from __future__ import annotations

import numpy as np
import pytest

from rheojax.models import FluiditySaramitoLocal

G = np.logspace(-4, 1, 11)


def _p(m):
    return {k: float(m.parameters.get_value(k)) for k in m.parameters.keys()}


def test_minimal_coupling_flow_curve_is_herschel_bulkley():
    m = FluiditySaramitoLocal(coupling="minimal")
    p = _p(m)
    hb = p["tau_y0"] + p["K_HB"] * G ** p["n_HB"] + p["eta_s"] * G
    np.testing.assert_allclose(m.predict(G, test_mode="flow_curve"), hb, rtol=1e-6)


def test_full_coupling_flow_curve_uses_the_steady_fluidity_yield_stress():
    m = FluiditySaramitoLocal(coupling="full")
    p = _p(m)
    r = p["b"] * G ** p["n_rej"]
    f_ss = (p["f_age"] / p["t_a"] + r * p["f_flow"]) / (1.0 / p["t_a"] + r)
    ty = p["tau_y0"] + p["tau_y_coupling"] / f_ss ** p["m_yield"]
    expect = ty + p["K_HB"] * G ** p["n_HB"] + p["eta_s"] * G
    np.testing.assert_allclose(m.predict(G, test_mode="flow_curve"), expect, rtol=1e-4)


def test_full_coupling_flow_curve_is_non_monotonic_with_default_parameters():
    s = np.asarray(
        FluiditySaramitoLocal(coupling="full").predict(G, test_mode="flow_curve")
    )
    assert s[0] > s.min() and s[-1] > s.min() and np.argmin(s) not in (0, len(s) - 1)


@pytest.mark.parametrize("coupling", ["minimal", "full"])
def test_flow_curve_includes_the_solvent_viscosity_term(coupling):
    m = FluiditySaramitoLocal(coupling=coupling)
    base = np.asarray(m.predict(G, test_mode="flow_curve"))
    m.parameters.set_value("eta_s", 2.0)
    with_s = np.asarray(m.predict(G, test_mode="flow_curve"))
    np.testing.assert_allclose(with_s - base, 2.0 * G, rtol=1e-6)
    # model_function (the Bayesian bridge) must agree with predict
    p = [float(m.parameters.get_value(k)) for k in m.parameters.keys()]
    np.testing.assert_allclose(
        np.asarray(m.model_function(G, p, test_mode="flow_curve")), with_s, rtol=1e-6
    )


def test_startup_long_time_stress_is_not_the_flow_curve_closure_documented_gap():
    t = np.linspace(0.1, 1000.0, 400)
    m = FluiditySaramitoLocal(coupling="minimal")
    su = float(np.asarray(m.predict(t, test_mode="startup", gamma_dot=10.0))[-1])
    fc = float(np.asarray(m.predict(np.array([10.0]), test_mode="flow_curve"))[0])
    assert su > 3.0 * fc  # documented open inconsistency (saramito_evp.rst)
