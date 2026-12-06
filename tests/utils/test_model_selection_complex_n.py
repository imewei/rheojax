"""compare_models must use n = 2N for complex data, also for real (N, 2) predictors."""

import numpy as np
import pytest

from rheojax.core.registry import ModelRegistry
from rheojax.utils.model_selection import compare_models


def test_real_two_column_predictors_share_n_and_aic():
    w = np.logspace(-1, 1, 12)
    rng = np.random.default_rng(0)
    G = np.asarray(ModelRegistry.create("maxwell").predict(w, test_mode="oscillation"))
    y = G * (1 + 0.01 * rng.standard_normal(w.size))

    names = ["maxwell", "fractional_maxwell_liquid", "fractional_maxwell_model"]
    cmp = compare_models(w, y, models=names, test_mode="oscillation")

    assert len(cmp.results) == 3
    for fr in cmp.results:
        assert fr.n_data == 2 * w.size
        assert fr.aic is not None
        assert np.isfinite(fr.aic)
    assert cmp.best_model == "maxwell"


def test_real_two_column_y_matches_complex_y():
    """(N, 2) [G', G''] y must be scored exactly like complex y."""
    w = np.logspace(-1, 2, 10)
    rng = np.random.default_rng(1)
    m = ModelRegistry.create("fractional_zener_ss")
    for k, v in {"Ge": 100.0, "Gm": 1e4, "alpha": 0.4, "tau_alpha": 1.0}.items():
        m.parameters.set_value(k, v)
    G = np.asarray(m.predict(w, test_mode="oscillation"))
    G = G[:, 0] + 1j * G[:, 1] if not np.iscomplexobj(G) else G
    G = G.real * (1 + 0.03 * rng.standard_normal(w.size)) + 1j * G.imag * (
        1 + 0.03 * rng.standard_normal(w.size)
    )
    names = ["maxwell", "zener", "fractional_zener_ss"]
    out = {}
    for label, y in (("c", G), ("r", np.column_stack([G.real, G.imag]))):
        cmp = compare_models(w, y, models=names, test_mode="oscillation")
        assert len(cmp.results) == 3
        out[label] = cmp
    for a, b in zip(out["c"].results, out["r"].results, strict=True):
        assert a.model_name == b.model_name
        assert a.n_data == b.n_data == 2 * w.size
        for attr in ("aic", "bic", "r_squared"):
            assert getattr(a, attr) == pytest.approx(getattr(b, attr), rel=1e-6)
    assert out["c"].best_model == out["r"].best_model
