"""The tensorial propagator cache must never store a JAX tracer."""

import numpy as np

from rheojax.core.jax_config import safe_import_jax
from rheojax.models import TensorialEPM
from rheojax.utils.epm_kernels_tensorial import make_tensorial_propagator_q

jax, jnp = safe_import_jax()


def test_rebuilding_inside_jit_keeps_cache_concrete():
    model = TensorialEPM(L=8)
    model.parameters.set_value("nu", 0.4)  # differs from the cached build

    jax.jit(lambda mu: model._propagator_q_norm * mu)(1.0)

    # a leaked tracer raises UnexpectedTracerError on this next use
    np.testing.assert_allclose(
        np.asarray(model._propagator_q_norm),
        np.asarray(make_tensorial_propagator_q(8, nu=0.4, mu=1.0)),
    )


def test_fit_bayesian_after_fit():
    gamma_dot = np.array([0.01, 0.1, 1.0])
    stress = np.array([0.8, 1.0, 1.6])
    model = TensorialEPM(L=8, n_bayesian_steps=20)
    model.fit(gamma_dot, stress, test_mode="flow_curve", max_iter=3)

    result = model.fit_bayesian(
        gamma_dot,
        stress,
        test_mode="flow_curve",
        num_warmup=5,
        num_samples=5,
        num_chains=1,
        seed=0,
    )

    assert np.asarray(result.posterior_samples["mu"]).shape == (5,)
