"""GeneralizedMaxwell through the GUI services: NLSQ fit, then NUTS.

The fit comes first because it drops modes the data cannot resolve. Sampling
surplus modes does not converge under any ordering or parameterization: they
merge with, or vanish beside, the resolved ones.
"""

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.gui.services.bayesian_service import BayesianService
from rheojax.gui.services.model_service import ModelService
from rheojax.models import _ensure_all_registered

pytestmark = [pytest.mark.slow]

MODEL = "generalized_maxwell"


def _fit_then_sample(t, y, seed=0):
    _ensure_all_registered()
    data = RheoData(x=t, y=y, metadata={"test_mode": "relaxation"}, validate=False)
    fit = ModelService().fit(
        MODEL, data, {}, test_mode="relaxation", model_config={"n_modes": 3}
    )
    result = BayesianService().run_mcmc(
        MODEL,
        data,
        num_warmup=800,
        num_samples=1000,
        num_chains=2,
        warm_start=dict(fit.parameters),
        test_mode="relaxation",
        target_accept_prob=0.9,
        max_tree_depth=8,
        seed=seed,
    )
    return fit, result


def _assert_converged(result):
    # Divergences alone miss non-convergence: surplus modes can reach
    # R-hat 1.5 with zero divergences.
    assert result.diagnostics["divergences"] == 0
    r_hat = result.diagnostics["r_hat"]
    assert r_hat and all(value < 1.05 for value in r_hat.values()), r_hat


def test_bayesian_full_parity_gmm_like():
    """Single-exponential data: the fit keeps one of three modes."""
    t, y = np.loadtxt(
        "tests/fixtures/bayesian_multi_technique.csv", delimiter=",", skiprows=1
    ).T[:2]

    fit, result = _fit_then_sample(t, y)

    assert set(fit.parameters) == {"G_inf", "G_1", "tau_1"}
    assert set(fit.parameters) <= set(result.posterior_samples)
    assert "tau_2" not in result.posterior_samples
    _assert_converged(result)
    # The posterior must describe the data: noise level near the fit residual.
    assert np.mean(result.posterior_samples["sigma"]) < 0.05


def test_bayesian_resolves_three_separated_modes():
    """Three modes the data do resolve are kept, converge and are recovered."""
    tau_true = np.array([0.05, 1.0, 20.0])
    t = np.logspace(-2, 2, 40)
    y = 1e3 + np.exp(-t[:, None] / tau_true) @ np.array([1e5, 4e4, 1e4])
    y = y * (1 + 0.02 * np.random.default_rng(0).normal(size=t.size))

    _, result = _fit_then_sample(t, y)

    _assert_converged(result)
    samples = result.posterior_samples
    tau = np.sort([np.median(samples[f"tau_{i}"]) for i in (1, 2, 3)])
    np.testing.assert_allclose(tau, tau_true, rtol=0.25)
