"""ODE-protocol fits default to method="scipy" and keep an explicit method.

diffrax's adjoint is a custom_vjp, which NLSQ's forward-mode Jacobian cannot
differentiate; without the default every fit raises inside NLSQ, logs the
fallback warning with a traceback and only then retries with SciPy.
"""

import logging

import numpy as np
import pytest

import rheojax.utils.optimization as opt
from rheojax.models.fluidity.saramito import (
    FluiditySaramitoLocal,
    FluiditySaramitoNonlocal,
)

_FALLBACK = "falling back to SciPy"


def _cases():
    t = np.linspace(0.1, 5.0, 10)
    t_laos = np.linspace(0.0, 2 * np.pi, 16)
    return [
        (
            "saramito_local_creep",
            FluiditySaramitoLocal,
            t,
            {"test_mode": "creep", "sigma_applied": 150.0},
        ),
        (
            "saramito_local_startup",
            FluiditySaramitoLocal,
            t,
            {"test_mode": "startup", "gamma_dot": 1.0},
        ),
        (
            "saramito_local_laos",
            FluiditySaramitoLocal,
            t_laos,
            {"test_mode": "laos", "gamma_0": 0.01, "omega": 1.0},
        ),
        (
            "saramito_nonlocal_creep",
            lambda: FluiditySaramitoNonlocal(N_y=8),
            t,
            {"test_mode": "creep", "sigma_applied": 200.0},
        ),
        (
            "saramito_nonlocal_startup",
            lambda: FluiditySaramitoNonlocal(N_y=8),
            t,
            {"test_mode": "startup", "gamma_dot": 1.0},
        ),
    ]


@pytest.mark.parametrize(("name", "factory", "t", "kw"), _cases())
def test_default_route_uses_scipy_without_fallback(name, factory, t, kw, caplog):
    y = np.asarray(factory().predict(t, **kw))
    model = factory()
    with caplog.at_level(logging.WARNING):
        model.fit(t, y, max_iter=2, **kw)
    assert not any(_FALLBACK in r.getMessage() for r in caplog.records), name


@pytest.mark.parametrize(("name", "factory", "t", "kw"), _cases())
def test_method_forwarding(name, factory, t, kw, monkeypatch):
    seen = []
    real = opt.nlsq_optimize

    def spy(objective, parameters, **kwargs):
        seen.append(kwargs.get("method"))
        return real(objective, parameters, **{**kwargs, "max_iter": 1})

    monkeypatch.setattr(opt, "nlsq_optimize", spy)
    y = np.asarray(factory().predict(t, **kw))
    factory()._fit(t, y, **kw)
    factory()._fit(t, y, method="trf", **kw)
    assert seen == ["scipy", "trf"], name
