"""Strict Bayesian parity test for GMM-like flow.

Uses bundled multi-technique fixture with GMM model if available.
"""

import numpy as np
import pytest

from rheojax.core.data import RheoData
from rheojax.gui.services.bayesian_service import BayesianService
from rheojax.models import _ensure_all_registered

pytestmark = [pytest.mark.slow]


def test_bayesian_full_parity_gmm_like():
    pytest.importorskip("jax")

    fixture_path = "tests/fixtures/bayesian_multi_technique.csv"
    data_arr = np.loadtxt(fixture_path, delimiter=",", skiprows=1)
    t = data_arr[:, 0]
    y = data_arr[:, 1]

    data = RheoData(x=t, y=y, metadata={"test_mode": "relaxation"}, validate=False)

    _ensure_all_registered()  # otherwise the guard below skips silently
    svc = BayesianService()
    model_name = "generalized_maxwell"
    if not svc.get_default_priors(model_name):
        pytest.skip(f"{model_name} model not registered for Bayesian tests")

    result = svc.run_mcmc(
        model_name,
        data,
        num_warmup=800,
        num_samples=1000,
        num_chains=2,
        target_accept_prob=0.9,
        max_tree_depth=8,
        seed=0,
    )

    diagnostics = result.diagnostics or {}
    divergences = diagnostics.get("divergences")
    if divergences is not None:
        assert divergences == 0

    # The posterior must describe the data: noise level near the fit residual.
    assert np.mean(result.posterior_samples["sigma"]) < 0.05
