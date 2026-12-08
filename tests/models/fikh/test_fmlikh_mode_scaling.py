"""FMLIKH shares the material's stresses between its modes.

N identical modes in parallel are one FIKH material, so every protocol must
give the FIKH curve. Copying the shared yield stress into each mode made the
total yield stress grow with N.
"""

import numpy as np
import pytest

from rheojax.models import FIKH, FMLIKH

pytestmark = pytest.mark.unit

SHARED = {
    "m": 2.0,
    "sigma_y0": 20.0,
    "delta_sigma_y": 30.0,
    "tau_thix": 5.0,
    "Gamma": 0.5,
    "eta_inf": 2.0,
    "mu_p": 3.0,
}
THERMAL = {"rho_cp": 1e5, "h": 1e3, "chi": 0.9, "E_y": 2e5, "E_a": 2e5}
MODE = {"G": 1000.0, "eta": 1e4, "C": 400.0, "gamma_dyn": 0.05}


def _pair(n_modes, thermal):
    shared = {**SHARED, **(THERMAL if thermal else {})}
    single = FIKH(include_thermal=thermal)
    multi = FMLIKH(n_modes=n_modes, include_thermal=thermal)
    for name, value in shared.items():
        single.parameters.set_value(name, value)
        multi.parameters.set_value(name, value)
    for name, value in MODE.items():
        single.parameters.set_value(name, value)
    for i in range(n_modes):
        multi.parameters.set_value(f"G_{i}", MODE["G"] / n_modes)
        multi.parameters.set_value(f"eta_{i}", MODE["eta"] / n_modes)
        multi.parameters.set_value(f"C_{i}", MODE["C"] / n_modes)
        # Armstrong-Frederick recovery is of degree m in the backstress.
        multi.parameters.set_value(
            f"gamma_dyn_{i}", MODE["gamma_dyn"] * n_modes ** (SHARED["m"] - 1.0)
        )
    return single, multi


@pytest.mark.parametrize("thermal", [False, True], ids=["isothermal", "thermal"])
@pytest.mark.parametrize("n_modes", [2, 3])
def test_identical_modes_reproduce_fikh_in_yielding_startup(n_modes, thermal):
    single, multi = _pair(n_modes, thermal)
    t = np.linspace(0.0, 20.0, 201)
    expected = np.asarray(single.predict(t, test_mode="startup", strain=0.5 * t))
    got = np.asarray(multi.predict(t, test_mode="startup", strain=0.5 * t))
    assert expected.max() > SHARED["sigma_y0"]  # the sample did yield
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-8)


@pytest.mark.smoke
@pytest.mark.parametrize("n_modes", [2, 3])
def test_identical_modes_reproduce_fikh_flow_curve(n_modes):
    single, multi = _pair(n_modes, thermal=False)
    rates = np.logspace(-3, 2, 8)
    np.testing.assert_allclose(
        np.asarray(multi.predict(rates, test_mode="flow_curve")),
        np.asarray(single.predict(rates, test_mode="flow_curve")),
        rtol=1e-10,
    )


def test_total_yield_stress_does_not_grow_with_mode_count():
    rate = np.array([1e-8])
    stresses = []
    for n_modes in (1, 2, 5):
        model = FMLIKH(n_modes=n_modes, include_thermal=False)
        for i in range(n_modes):
            model.parameters.set_value(f"C_{i}", 0.0)
        stresses.append(float(model.predict(rate, test_mode="flow_curve")[0]))
    np.testing.assert_allclose(stresses, stresses[0], rtol=1e-3)


@pytest.mark.parametrize("protocol", ["relaxation", "oscillation"])
def test_identical_modes_reproduce_fikh(protocol):
    single, multi = _pair(2, thermal=False)
    if protocol == "relaxation":
        x, kwargs = np.linspace(0.0, 10.0, 101), {"sigma_0": 200.0}
    else:
        x, kwargs = np.array([0.5, 5.0]), {"gamma_0": 0.2}
    np.testing.assert_allclose(
        np.asarray(multi.predict(x, test_mode=protocol, **kwargs)),
        np.asarray(single.predict(x, test_mode=protocol, **kwargs)),
        rtol=1e-5,
        atol=1e-8,
    )
