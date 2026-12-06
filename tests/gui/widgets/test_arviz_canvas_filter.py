"""ArviZ canvas must filter constant parameters by relative, not absolute, spread."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from rheojax.gui.widgets.arviz_canvas import ArvizCanvas, _filter_degenerate_vars


def _posterior():
    rng = np.random.default_rng(0)
    return xr.Dataset(
        {
            "G0": (("chain", "draw"), 1e3 * (1 + 0.1 * rng.standard_normal((2, 500)))),
            "tau0": (
                ("chain", "draw"),
                1e-12 * (1 + 0.3 * rng.standard_normal((2, 500))),
            ),
            "kBT": (
                ("chain", "draw"),
                4.1e-21 * (1 + 0.2 * rng.standard_normal((2, 500))),
            ),
            "fixed": (("chain", "draw"), np.full((2, 500), 3.5e-15)),
            "zero": (("chain", "draw"), np.zeros((2, 500))),
            "nan": (("chain", "draw"), np.full((2, 500), np.nan)),
        }
    )


def test_small_scale_varying_parameters_are_kept():
    idata = SimpleNamespace(posterior=_posterior())
    assert _filter_degenerate_vars(idata) == ["G0", "tau0", "kBT"]


def test_filter_is_invariant_to_rescaling_the_posterior():
    post = _posterior()
    for factor in (1e-9, 1.0, 1e9):
        scaled = post * factor
        assert _filter_degenerate_vars(SimpleNamespace(posterior=scaled)) == [
            "G0",
            "tau0",
            "kBT",
        ]


def test_all_constant_returns_none():
    post = _posterior()[["fixed", "zero"]]
    assert _filter_degenerate_vars(SimpleNamespace(posterior=post)) is None


def test_omitted_names_are_disclosed(qtbot, monkeypatch):
    canvas = ArvizCanvas()
    qtbot.addWidget(canvas)
    seen = {}
    monkeypatch.setattr(
        canvas,
        "_arviz_plot",
        lambda fn, *a, **k: seen.update(var_names=k.get("var_names")),
    )
    canvas._inference_data = SimpleNamespace(posterior=_posterior())
    canvas._current_plot_type = "trace"
    canvas._refresh_plot()

    assert seen["var_names"] == ["G0", "tau0", "kBT"]
    assert not canvas._status_label.isHidden()
    text = canvas._status_label.text()
    for name in ("fixed", "zero", "nan"):
        assert name in text
    assert "tau0" not in text and "kBT" not in text
