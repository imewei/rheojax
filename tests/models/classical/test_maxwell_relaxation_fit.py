"""Maxwell relaxation fit() on data where the starting estimate matters."""

import numpy as np
import pytest

from rheojax.core.parameters import ParameterConstraint
from rheojax.models import Maxwell


def _fit(t, g):
    model = Maxwell()
    model.fit(t, g, test_mode="relaxation")
    return model.parameters.get_value("G0"), model.parameters.get_value("eta")


@pytest.mark.parametrize("G0", [1.0, 1e3, 1e6])
@pytest.mark.parametrize("tau", [100.0, 1e4])
def test_noisy_data_with_a_long_relaxation_time(G0, tau):
    t = tau * np.geomspace(0.02, 5, 25)
    noise = 1 + 0.02 * np.random.default_rng(1).standard_normal(t.size)

    modulus, eta = _fit(t, G0 * np.exp(-t / tau) * noise)

    assert modulus == pytest.approx(G0, rel=0.05)
    assert eta == pytest.approx(G0 * tau, rel=0.05)


def test_long_noise_floor_after_full_relaxation():
    # Many late points with additive noise, some negative.
    t = np.linspace(0.0, 5000.0, 2000)
    noise = 0.01 * np.random.default_rng(0).standard_normal(t.size)

    modulus, eta = _fit(t, 500.0 * (np.exp(-t / 100.0) + noise))

    assert modulus == pytest.approx(500.0, rel=0.05)
    assert eta == pytest.approx(5e4, rel=0.05)


def test_unrelaxed_data_does_not_report_a_short_relaxation_time():
    t = np.linspace(50.0, 100.0, 20)
    g = 500.0 * (1 + 0.01 * np.random.default_rng(0).standard_normal(t.size))

    modulus, eta = _fit(t, g)

    assert modulus == pytest.approx(500.0, rel=0.05)
    assert eta / modulus > 10 * t.max()


@pytest.mark.parametrize("noise", [0.02, 0.1])
def test_densely_sampled_noisy_data(noise):
    # Neighbouring points differ by less than the noise, so the slope between
    # two of them can be far steeper than the decay.
    t = np.linspace(2.0, 4.0, 400)
    scatter = 1 + noise * np.random.default_rng(3).standard_normal(t.size)

    modulus, eta = _fit(t, 1000.0 * np.exp(-t) * scatter)

    assert modulus == pytest.approx(1000.0, rel=0.1)
    assert eta == pytest.approx(1000.0, rel=0.1)


@pytest.mark.parametrize("name, value", [("eta", 8000.0), ("G0", 400.0)])
def test_noisy_data_with_one_parameter_fixed(name, value):
    t = np.linspace(100.0, 120.0, 30)
    scatter = 1 + 0.05 * np.random.default_rng(1).standard_normal(t.size)
    model = Maxwell()
    model.parameters.fix(name, value)

    model.fit(t, 400.0 * np.exp(-t / 20.0) * scatter, test_mode="relaxation")

    assert model.parameters.get_value("G0") == pytest.approx(400.0, rel=0.1)
    assert model.parameters.get_value("eta") == pytest.approx(8000.0, rel=0.1)


def _long_tau_data():
    # The two-point estimate fails here and the first fit does not move.
    t = 100.0 * np.geomspace(0.02, 5, 25)
    noise = 1 + 0.02 * np.random.default_rng(1).standard_normal(t.size)
    return t, 1000.0 * np.exp(-t / 100.0) * noise


def _count_solves(model):
    solves = []
    original = model._standard_nlsq_fit

    def counted(*args, **kwargs):
        solves.append(1)
        return original(*args, **kwargs)

    model._standard_nlsq_fit = counted
    return solves


def test_a_healthy_fit_is_solved_once():
    t = np.geomspace(0.02, 5, 40)
    noise = 1 + 0.02 * np.random.default_rng(0).standard_normal(t.size)
    model = Maxwell()
    solves = _count_solves(model)

    model.fit(t, np.exp(-t) * noise, test_mode="relaxation")

    assert len(solves) == 1


def test_a_stop_from_the_callback_is_not_overridden():
    # Start far off but not flat, so the first fit iterates and can be stopped.
    t = np.geomspace(0.02, 5, 40)
    noise = 1 + 0.02 * np.random.default_rng(0).standard_normal(t.size)
    model = Maxwell()

    def poor_start(*_):
        model.parameters.set_value("G0", 30.0)
        model.parameters.set_value("eta", 3.0)
        return True

    model._initialize_relaxation_parameters = poor_start
    solves = _count_solves(model)

    model.fit(t, np.exp(-t) * noise, test_mode="relaxation", callback=lambda **_: True)

    assert len(solves) == 1


def test_a_rejected_second_start_keeps_the_first_result():
    t, g = _long_tau_data()
    model = Maxwell()
    model.parameters["eta"].constraints.append(
        ParameterConstraint(type="custom", validator=lambda eta: eta <= 2000.0)
    )

    model.fit(t, g, test_mode="relaxation")

    values = [model.parameters.get_value(name) for name in ("G0", "eta")]
    np.testing.assert_allclose(values, model._nlsq_result.x)


@pytest.mark.parametrize("hold", ["fixed", "bounded"])
def test_short_late_window_with_a_known_modulus(hold):
    # Too short to give a slope: only the modulus sets the time constant, and a
    # bounded modulus leaves a range of equally good answers.
    t = np.linspace(100.0, 100.1, 25)
    noise = 1 + 0.02 * np.random.default_rng(8).standard_normal(t.size)
    model = Maxwell()
    if hold == "fixed":
        model.parameters.fix("G0", 1000.0)
    else:
        model.parameters.set_bounds("G0", (900.0, 1100.0))

    g = 1000.0 * np.exp(-t / 20.0) * noise

    model.fit(t, g, test_mode="relaxation")

    assert np.sqrt(np.mean((np.asarray(model.predict(t)) / g - 1) ** 2)) < 0.03


def test_a_rejected_refit_respects_a_constraint_between_parameters():
    t, g = _long_tau_data()
    model = Maxwell()
    model.parameters.set_values([50000.0, 100.0])
    model.parameters["G0"].constraints.append(
        ParameterConstraint(type="relative", other_param="eta", relation="greater_than")
    )

    result = model.fit(t, g, test_mode="relaxation", return_result=True)

    assert result.success
    values = [model.parameters.get_value(name) for name in ("G0", "eta")]
    np.testing.assert_allclose(values, model._nlsq_result.x)
    assert values[0] > values[1]


def test_samples_before_the_step_do_not_hide_a_stall():
    # No parameters can fit t < 0, so that cost must not enter the comparison.
    t = np.linspace(100.0, 100.1, 25)
    g = 1000.0 * np.exp(-t / 20.0)
    g = g * (1 + 0.02 * np.random.default_rng(8).standard_normal(t.size))
    model = Maxwell()
    model.parameters.fix("G0", 1000.0)

    model.fit(
        np.r_[np.linspace(-5.0, -0.1, 30), t],
        np.r_[np.ones(30), g],
        test_mode="relaxation",
    )

    assert model.parameters.get_value("eta") == pytest.approx(20000.0, rel=0.05)
