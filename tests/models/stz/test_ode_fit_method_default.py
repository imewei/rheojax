"""STZ ODE-protocol fits default to method="scipy" and keep an explicit method.

diffrax's adjoint is a custom_vjp, which NLSQ's forward-mode Jacobian cannot
differentiate; without the default every fit raises inside NLSQ, logs the
fallback warning with a traceback and only then retries with SciPy.
"""

import logging

import numpy as np
import pytest

import rheojax.utils.optimization as opt
from rheojax.models.stz import STZConventional

_FALLBACK = "falling back to SciPy"


def _cases():
    return [
        (
            "startup",
            np.linspace(0.0, 10.0, 12),
            {"test_mode": "startup", "gamma_dot": 1.0},
        ),
        (
            "laos",
            np.linspace(0.0, 2 * np.pi, 16),
            {"test_mode": "laos", "gamma_0": 0.5, "omega": 1.0},
        ),
    ]


@pytest.mark.parametrize(("name", "t", "kw"), _cases())
def test_default_route_uses_scipy_without_fallback(name, t, kw, caplog):
    y = np.asarray(STZConventional().predict(t, **kw))
    with caplog.at_level(logging.WARNING):
        STZConventional().fit(t, y, max_iter=2, **kw)
    assert not any(_FALLBACK in r.getMessage() for r in caplog.records), name


@pytest.mark.parametrize(("name", "t", "kw"), _cases())
def test_method_forwarding(name, t, kw, monkeypatch):
    seen = []
    real = opt.nlsq_optimize

    def spy(objective, parameters, **kwargs):
        seen.append(kwargs.get("method"))
        return real(objective, parameters, **{**kwargs, "max_iter": 1})

    monkeypatch.setattr(opt, "nlsq_optimize", spy)
    y = np.asarray(STZConventional().predict(t, **kw))
    STZConventional()._fit(t, y, **kw)
    STZConventional()._fit(t, y, method="trf", **kw)
    assert seen == ["scipy", "trf"], name
