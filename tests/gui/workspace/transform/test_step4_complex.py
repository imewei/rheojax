"""Transform Visualize with complex G* payloads (E2E-1)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")

from rheojax.core.data import RheoData
from rheojax.gui.foundation.state import TransformState
from rheojax.gui.widgets.pyqtgraph_canvas import PyQtGraphCanvas
from rheojax.gui.workspace.transform.step4_visualize import (
    TransformVisualizeStep,
    _components,
)

W = np.geomspace(0.1, 100, 12)
G = 1000j * W / (1 + 1j * W)


def _trace_names(canvas):
    return [
        getattr(item, "name", lambda: None)()
        for item in canvas.get_plot_widget().getPlotItem().listDataItems()
    ]


def test_components_split_complex_paired_and_real():
    names = [c[0] for c in _components("Output", W, G)]
    assert names == ["Output G'", "Output G''"]
    np.testing.assert_allclose(_components("Output", W, G)[1][2], G.imag)
    paired = np.column_stack((G.real, G.imag))
    assert [c[0] for c in _components("Input", W, paired)] == ["Input G'", "Input G''"]
    assert [c[0] for c in _components("Input", W, G.real)] == ["Input"]


@pytest.mark.parametrize("key", ["mastercurve", "fft_analysis"])
def test_complex_input_and_output_render_with_labelled_components(qtbot, key):
    st = TransformState(
        transform_key=key,
        result={
            "input": RheoData(x=W, y=G, x_units="rad/s"),
            "output": RheoData(x=W, y=G * 2, x_units="rad/s"),
            "result": {"n": 1},
        },
    )
    step = TransformVisualizeStep(st)
    qtbot.addWidget(step)

    assert step.tab_names()[-1] == "Result"
    assert len(step.tab_names()) == 2  # never zero tabs
    canvases = step._tabs.widget(0).findChildren(PyQtGraphCanvas) or [
        step._tabs.widget(0)
    ]
    names = [n for c in canvases for n in _trace_names(c)]
    assert any("G'" in n for n in names if n) and any("G''" in n for n in names if n)


def test_refresh_survives_a_failing_view_and_keeps_tabs(qtbot, monkeypatch):
    st = TransformState(transform_key="cox_merz", result={})
    step = TransformVisualizeStep(st)
    qtbot.addWidget(step)

    def boom():
        raise RuntimeError("plot failed")

    monkeypatch.setattr(step, "_build_primary_tab", boom)
    step.refresh()
    assert step.tab_names() == ["Input vs output", "Result"]
