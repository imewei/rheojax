"""fitted_model_state must survive the subprocess boundary leaf by leaf."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from rheojax.gui.jobs.subprocess_fit import _state_to_numpy


def test_non_serializable_leaf_drops_only_that_leaf():
    state = {
        "_last_fit_kwargs": {
            "_stress_scale": 2.5,
            "_precomputed_schedule": [np.arange(3.0), np.arange(2.0)],
            "_grid_mode": "fixed",
            "callback": lambda *a, **k: None,
            "nested": {"keep": np.ones(2), "bad": object()},
        },
        "_use_forward_mode_ad": True,
    }
    out = _state_to_numpy(state)
    lk = out["_last_fit_kwargs"]
    assert "callback" not in lk
    assert "bad" not in lk["nested"]
    assert lk["_stress_scale"] == 2.5
    assert lk["_grid_mode"] == "fixed"
    np.testing.assert_array_equal(lk["nested"]["keep"], np.ones(2))
    np.testing.assert_array_equal(lk["_precomputed_schedule"][1], np.arange(2.0))
    assert out["_use_forward_mode_ad"] is True
    pickle.dumps(out)


def test_nested_jax_arrays_become_numpy():
    import jax.numpy as jnp

    out = _state_to_numpy({"_last_fit_kwargs": {"grid": jnp.arange(4.0)}})
    assert isinstance(out["_last_fit_kwargs"]["grid"], np.ndarray)


def test_list_with_unserializable_element_is_dropped_whole():
    out = _state_to_numpy({"a": [1.0, object(), 3.0], "b": 1})
    assert out == {"b": 1}


def test_empty_or_fully_unserializable_state_is_none():
    assert _state_to_numpy(None) is None
    assert _state_to_numpy({"cb": lambda: None}) is None


def test_hl_restored_forward_model_matches_live_model(tmp_path):
    """Live fit state -> subprocess sanitiser -> pickle -> project file must give
    the same forward prediction at the fitted parameters (HL flow curve)."""
    from rheojax.core.data import RheoData
    from rheojax.core.registry import ModelRegistry
    from rheojax.gui.foundation.project_codec import (
        read_result_arrays,
        write_result_arrays,
    )
    from rheojax.gui.services.model_service import ModelService
    from rheojax.models import _ensure_all_registered

    _ensure_all_registered()
    gd = np.logspace(-1, 1, 6)
    truth = ModelRegistry.create("hebraud_lequeux")
    y = np.asarray(truth.predict(gd, test_mode="flow_curve")) * 1.05
    res = ModelService().fit(
        "hebraud_lequeux",
        RheoData(x=gd, y=y, metadata={"test_mode": "flow_curve"}),
        {},
        test_mode="flow_curve",
        progress_callback=lambda *a, **k: None,  # as run_fit_isolated passes
        max_iter=20,
    )
    live = res.metadata["fitted_model_state"]
    names = list(truth.parameters.keys())
    p = np.array([res.parameters[k] for k in names])

    def forward(state):
        m = ModelRegistry.create("hebraud_lequeux")
        for k, v in state.items():
            setattr(m, k, v)
        m._test_mode = "flow_curve"
        return np.asarray(m.model_function(gd, p, test_mode="flow_curve"))

    sent = pickle.loads(pickle.dumps(_state_to_numpy(live)))
    assert "_last_fit_kwargs" in sent
    np.testing.assert_allclose(forward(sent), forward(live), rtol=1e-12)

    path = tmp_path / "state.hdf5"
    shape = write_result_arrays(path, {"fitted_model_state": sent})
    restored = read_result_arrays(path, shape)["fitted_model_state"]
    np.testing.assert_allclose(forward(restored), forward(live), rtol=1e-12)
