"""Maxwell's default priors: fit_bayesian without a prior fit() (cold start)."""

from pathlib import Path

import numpy as np
import pytest

from rheojax.models import Maxwell

FIXTURE = Path(__file__).parents[2] / "fixtures" / "bayesian_multi_technique.csv"


def _sample(x, y, mode, model=None, seed=0):
    model = model or Maxwell()
    result = model.fit_bayesian(
        x,
        y,
        test_mode=mode,
        num_warmup=800,
        num_samples=800,
        num_chains=2,
        seed=seed,
        progress_bar=False,
    )
    samples = result.posterior_samples
    return np.asarray(samples["G0"]), np.asarray(samples["eta"])


@pytest.mark.parametrize("time_scale, stress_scale", [(1.0, 1.0), (10.0, 1000.0)])
def test_cold_start_recovers_fixture(time_scale, stress_scale):
    t0, g0 = np.loadtxt(FIXTURE, delimiter=",", skiprows=1, unpack=True)

    modulus, eta = _sample(t0 * time_scale, g0 * stress_scale, "relaxation")
    modulus = modulus / stress_scale
    eta = eta / (time_scale * stress_scale)
    curve = np.mean(modulus[:, None] * np.exp(-t0 * (modulus / eta)[:, None]), axis=0)

    assert 0.9 < np.median(eta) < 1.1
    assert np.mean((eta > 0.8) & (eta < 1.2)) >= 0.95
    assert np.sqrt(np.mean((curve - g0) ** 2)) < 0.03


# Cases where a linear-uniform prior on G0 or eta returns values orders of
# magnitude off from a cold start.
@pytest.mark.parametrize(
    "mode, G0, tau",
    [("relaxation", 1.0, 100.0), ("creep", 1.0, 1.0), ("oscillation", 1000.0, 1.0)],
)
def test_cold_start_across_protocols(mode, G0, tau):
    rng = np.random.default_rng(1)

    def noisy(values):
        return values * (1 + 0.02 * rng.standard_normal(values.shape))

    if mode == "relaxation":
        x = tau * np.geomspace(0.02, 5, 25)
        y = noisy(G0 * np.exp(-x / tau))
    elif mode == "creep":
        x = tau * np.geomspace(0.02, 5, 25)
        y = noisy(1 / G0 + x / (G0 * tau))
    else:
        x = np.geomspace(0.05, 50, 25) / tau
        g_star = G0 * (1j * x * tau) / (1 + 1j * x * tau)
        y = noisy(g_star.real) + 1j * noisy(g_star.imag)

    modulus, eta = _sample(x, y, mode)

    assert np.median(modulus) == pytest.approx(G0, rel=0.2)
    assert np.median(eta) == pytest.approx(G0 * tau, rel=0.2)


def test_unrelaxed_data_leaves_viscosity_broad():
    t = np.linspace(0.1, 2.0, 20)
    y = 500.0 * (1 + 0.01 * np.random.default_rng(0).standard_normal(t.size))

    modulus, eta = _sample(t, y, "relaxation")

    assert np.median(modulus) == pytest.approx(500.0, rel=0.05)
    low, high = np.quantile(eta, [0.025, 0.975])
    assert high / low > 100


def test_prior_samples_are_log_uniform():
    samples = Maxwell().sample_prior(num_samples=4000, seed=0)

    for name, (lower, upper) in (("G0", (1e-3, 1e9)), ("eta", (1e-6, 1e12))):
        log_median = np.median(np.log10(samples[name]))
        assert log_median == pytest.approx(np.log10(lower * upper) / 2, abs=0.5)


def test_user_prior_replaces_the_default():
    model = Maxwell()
    model.parameters.get("eta").prior = {"type": "uniform", "low": 2.0, "high": 3.0}

    assert model.bayesian_prior_factory("eta", 1e-6, 1e12) is None
    eta = model.sample_prior(num_samples=200, seed=0)["eta"]
    assert eta.min() >= 2.0 and eta.max() <= 3.0


def test_factory_leaves_other_sites_and_pinned_bounds_alone():
    model = Maxwell()

    assert model.bayesian_prior_factory("sigma", 0.0, None) is None
    assert model.bayesian_prior_factory("G0", 5.0, 5.0) is None
    assert model.bayesian_prior_factory("G0", 0.0, 0.0) is None
    assert model.bayesian_prior_factory("G0", -1.0, 10.0) is None
    assert model.bayesian_prior_factory("G0", 1.0, np.inf) is None

    model.parameters.fix("G0", 7.0)
    assert np.all(model.sample_prior(num_samples=20, seed=0)["G0"] == 7.0)


@pytest.mark.parametrize(
    "setting",
    [("bounds", (0.0, 1e12)), ("prior", {}), ("prior", {"type": "nonsense"})],
    ids=["zero-lower-bound", "empty-prior", "unknown-prior"],
)
def test_no_silent_return_to_a_linear_uniform_prior(setting):
    model = Maxwell()
    setattr(model.parameters["eta"], *setting)

    eta = model.sample_prior(num_samples=4000, seed=0)["eta"]

    assert np.median(np.log10(eta)) == pytest.approx(3.0, abs=0.5)
