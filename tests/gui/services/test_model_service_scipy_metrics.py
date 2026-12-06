"""GW2-2: metrics reported for CPU method="scipy" fits must be in data units."""

from __future__ import annotations

import numpy as np

from rheojax.core.data import RheoData
from rheojax.core.registry import ModelRegistry
from rheojax.gui.services.model_service import ModelService
from rheojax.models import _ensure_all_registered


def test_scipy_path_fit_metrics_match_data_space_residuals():
    _ensure_all_registered()
    x = np.logspace(-2, 2, 30)
    truth = ModelRegistry.create("giesekus")
    y = np.asarray(truth.predict(x, test_mode="relaxation")).real * 1.1 + 0.5 * np.sin(
        5 * np.log(x)
    )
    res = ModelService().fit(
        "giesekus",
        RheoData(x=x, y=y, metadata={"test_mode": "relaxation"}),
        {},
        test_mode="relaxation",
    )
    resid = np.asarray(res.residuals)
    np.testing.assert_allclose(res.rmse, np.sqrt(np.mean(resid**2)), rtol=1e-6)
    np.testing.assert_allclose(res.mae, np.mean(np.abs(resid)), rtol=1e-6)
    r2 = 1.0 - np.sum(resid**2) / np.sum((y - y.mean()) ** 2)
    np.testing.assert_allclose(res.r_squared, r2, rtol=1e-6)
