"""Strict notebook-length Bayesian parity check.

Runs a longer SPP-like Bayesian inference on the bundled multi-technique
fixture with notebook-like sampler settings and checks convergence and fit.
"""

import arviz as az
import numpy as np
import pytest

from rheojax.core.arviz_utils import inference_data_from_dict
from rheojax.core.data import RheoData
from rheojax.gui.services.bayesian_service import BayesianService
from rheojax.models import _ensure_all_registered

pytestmark = [pytest.mark.slow]


def test_bayesian_full_parity_notebook_like_relaxation():
    pytest.importorskip("jax")

    fixture_path = "tests/fixtures/bayesian_multi_technique.csv"
    data_arr = np.loadtxt(fixture_path, delimiter=",", skiprows=1)
    t = data_arr[:, 0]
    y = data_arr[:, 1]

    data = RheoData(x=t, y=y, metadata={"test_mode": "relaxation"}, validate=False)

    _ensure_all_registered()  # otherwise the guard below skips silently
    svc = BayesianService()
    if not svc.get_default_priors("maxwell"):
        pytest.skip("maxwell model not registered for Bayesian tests")

    result = svc.run_mcmc(
        "maxwell",
        data,
        num_warmup=1000,
        num_samples=1200,
        num_chains=2,
        target_accept_prob=0.9,
        max_tree_depth=10,
        seed=0,
        # NLSQ values; a cold start settles on the eta plateau (see fit_bayesian).
        warm_start={"G0": 0.97, "eta": 1.03},
    )

    diagnostics = result.diagnostics or {}
    divergences = diagnostics.get("divergences")
    if divergences is not None:
        assert divergences == 0

    # Reshape posterior to (chains, draws) to compute strict diagnostics.
    chains = int(diagnostics.get("num_chains", result.metadata.get("num_chains", 2)))
    draws_total = len(next(iter(result.posterior_samples.values())))
    assert draws_total % chains == 0
    draws_per_chain = draws_total // chains

    posterior = {
        k: v.reshape(chains, draws_per_chain)
        for k, v in result.posterior_samples.items()
    }
    idata = inference_data_from_dict({"posterior": posterior})

    rhat = az.rhat(idata)
    ess = az.ess(idata)

    max_rhat = max(float(v.values) for v in rhat.data_vars.values())
    min_ess = min(float(v.values) for v in ess.data_vars.values())

    assert max_rhat < 1.05
    assert min_ess > 400

    # The posterior must describe the data (Maxwell, G0 = 1 Pa, eta = 1 Pa.s).
    assert np.mean(result.posterior_samples["G0"]) == pytest.approx(1.0, abs=0.05)
    assert np.mean(result.posterior_samples["eta"]) == pytest.approx(1.0, abs=0.1)
