"""Rank / ESS / autocorr panels must render above ArviZ's default max_subplots."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("arviz_base")
from arviz_base import from_dict  # noqa: E402

from rheojax.gui.widgets.arviz_canvas import ArvizCanvas  # noqa: E402


def _idata(n_params: int, n_chains: int, constant: tuple[str, ...] = ()):
    rng = np.random.default_rng(0)
    post = {f"p{i}": rng.normal(size=(n_chains, 120)) for i in range(n_params)}
    for name in constant:
        post[name] = np.full((n_chains, 120), 2.5)
    return from_dict({"posterior": post})


def _render(qtbot, plot_type: str, idata) -> ArvizCanvas:
    canvas = ArvizCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(600, 400)
    canvas.set_plot_type(plot_type)
    canvas.set_inference_data(idata)
    return canvas


def _status(canvas: ArvizCanvas) -> str:
    return canvas._status_label.text() if not canvas._status_label.isHidden() else ""


def test_autocorr_with_default_four_chains_above_ten_params(qtbot):
    # 11 params x 4 chains = 44 subplots > default plot.max_subplots=40.
    canvas = _render(qtbot, "autocorr", _idata(11, 4))
    assert not _status(canvas).startswith("Error"), _status(canvas)
    assert len(canvas._figure.get_axes()) >= 11


@pytest.mark.parametrize("plot_type", ["rank", "ess"])
def test_rank_and_ess_above_forty_params(qtbot, plot_type):
    canvas = _render(qtbot, plot_type, _idata(45, 2))
    assert not _status(canvas).startswith("Error"), _status(canvas)
    assert len(canvas._figure.get_axes()) >= 45


@pytest.mark.parametrize("plot_type", ["rank", "ess", "autocorr"])
def test_constant_parameters_are_filtered_and_disclosed(qtbot, plot_type, monkeypatch):
    canvas = ArvizCanvas()
    qtbot.addWidget(canvas)
    seen = {}
    monkeypatch.setattr(
        canvas,
        "_arviz_plot",
        lambda fn, *a, **k: seen.update(var_names=k.get("var_names")),
    )
    canvas._inference_data = _idata(3, 2, constant=("fixed",))
    canvas._current_plot_type = plot_type
    canvas._refresh_plot()

    assert seen["var_names"] == ["p0", "p1", "p2"]
    assert "fixed" in canvas._status_label.text()


@pytest.mark.parametrize("plot_type", ["rank", "ess", "autocorr"])
def test_all_constant_shows_empty_selection_message(qtbot, plot_type, monkeypatch):
    canvas = ArvizCanvas()
    qtbot.addWidget(canvas)
    called = []
    monkeypatch.setattr(canvas, "_arviz_plot", lambda *a, **k: called.append(1))
    post = xr.Dataset({"c": (("chain", "draw"), np.full((2, 50), 1.0))})
    canvas._inference_data = SimpleNamespace(posterior=post)
    canvas._current_plot_type = plot_type
    canvas._refresh_plot()

    assert not called
    texts = [t.get_text() for t in canvas._figure.axes[0].texts]
    assert any("No non-degenerate parameters" in t for t in texts)


def test_rank_with_single_chain_shows_explanatory_message(qtbot):
    canvas = _render(qtbot, "rank", _idata(3, 1))

    assert not _status(canvas).startswith("Error")
    texts = [t.get_text() for t in canvas._figure.axes[0].texts]
    assert any("at least 2 chains" in t and "has 1" in t for t in texts)


@pytest.mark.parametrize("plot_type", ["ess", "autocorr", "trace", "posterior"])
def test_other_panels_still_render_with_single_chain(qtbot, plot_type):
    canvas = _render(qtbot, plot_type, _idata(3, 1))

    assert not _status(canvas).startswith("Error"), _status(canvas)
    assert len(canvas._figure.get_axes()) >= 3
