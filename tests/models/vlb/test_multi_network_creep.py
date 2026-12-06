"""VLBMultiNetwork creep against exact linear-viscoelastic oracles."""

import numpy as np
import pytest

from rheojax.models.vlb import VLBMultiNetwork


def _creep(model, t, sigma):
    return np.asarray(model.predict(t, test_mode="creep", sigma_applied=sigma))


def test_zero_solvent_creep_jump_and_steady_rate():
    model = VLBMultiNetwork()  # G = 500, 500; k_d = 1, 10; eta_s = 0
    eta_0 = 500.0 / 1.0 + 500.0 / 10.0
    t = np.linspace(0.0, 60.0, 601)
    gamma = _creep(model, t, 100.0)
    assert gamma[0] == pytest.approx(100.0 / 1000.0, rel=1e-9)
    rate = (gamma[-1] - gamma[-101]) / (t[-1] - t[-101])
    assert rate == pytest.approx(100.0 / eta_0, rel=1e-5)


def test_positive_solvent_creep_starts_from_zero_strain():
    model = VLBMultiNetwork()
    model.parameters.set_value("eta_s", 20.0)
    t = np.linspace(0.0, 60.0, 601)
    gamma = _creep(model, t, 100.0)
    assert gamma[0] == 0.0
    rate = (gamma[-1] - gamma[-101]) / (t[-1] - t[-101])
    assert rate == pytest.approx(100.0 / 570.0, rel=1e-5)
