"""initialize_from_saos must recover a single Maxwell mode from SAOS data."""

import numpy as np
import pytest

from rheojax.models import GiesekusSingleMode, TNTSingleMode, VLBLocal

G, TAU = 1000.0, 1.0


def _saos(omega, eta_s=0.0):
    wt = omega * TAU
    return G * wt**2 / (1 + wt**2), G * wt / (1 + wt**2) + eta_s * omega


def _estimates(model):
    p = model.parameters
    if isinstance(model, VLBLocal):
        return p.get_value("G0"), 1.0 / p.get_value("k_d")
    if isinstance(model, GiesekusSingleMode):
        return p.get_value("eta_p") / p.get_value("lambda_1"), p.get_value("lambda_1")
    return p.get_value("G"), p.get_value("tau_b")


MODELS = [TNTSingleMode, VLBLocal, GiesekusSingleMode]
WINDOWS = {
    "crossover_inside": np.logspace(-2, 2, 30),
    "crossover_above_window": np.logspace(-4, -1, 20),
    "crossover_below_window": np.logspace(1, 3, 20),
    "descending": np.logspace(2, -2, 30),
}


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("omega", WINDOWS.values(), ids=WINDOWS.keys())
def test_recovers_maxwell_mode(cls, omega):
    model = cls()
    model.initialize_from_saos(omega, *_saos(omega))

    G_est, tau_est = _estimates(model)
    np.testing.assert_allclose([G_est, tau_est], [G, TAU], rtol=1e-6)


@pytest.mark.parametrize("cls", MODELS)
def test_solvent_viscosity_does_not_pick_second_crossover(cls):
    omega = np.logspace(-2, 4, 60)
    model = cls()
    model.initialize_from_saos(omega, *_saos(omega, eta_s=5.0))

    G_est, tau_est = _estimates(model)
    np.testing.assert_allclose([G_est, tau_est], [G, TAU], rtol=0.05)


@pytest.mark.parametrize("cls", MODELS)
def test_noisy_data(cls):
    omega = np.logspace(-2, 2, 30)
    rng = np.random.default_rng(0)
    gp, gpp = (m * (1 + 0.03 * rng.standard_normal(omega.size)) for m in _saos(omega))
    model = cls()
    model.initialize_from_saos(omega, gp, gpp)

    G_est, tau_est = _estimates(model)
    np.testing.assert_allclose([G_est, tau_est], [G, TAU], rtol=0.2)


@pytest.mark.parametrize(
    ("cls", "name", "bounds"),
    [
        (TNTSingleMode, "G", (1.0, 500.0)),
        (TNTSingleMode, "tau_b", (5.0, 50.0)),
        (VLBLocal, "G0", (1.0, 500.0)),
        (GiesekusSingleMode, "lambda_1", (5.0, 50.0)),
    ],
)
def test_estimate_outside_user_bounds_is_clamped(cls, name, bounds):
    omega = WINDOWS["crossover_inside"]
    model = cls()
    model.parameters[name].value = bounds[0]
    model.parameters[name].bounds = bounds

    model.initialize_from_saos(omega, *_saos(omega))

    assert bounds[0] <= model.parameters.get_value(name) <= bounds[1]
