"""Regression tests for PyQtGraphCanvas export behavior."""

from __future__ import annotations

import pytest

pytest.importorskip("pyqtgraph")

from rheojax.gui.widgets.pyqtgraph_canvas import (  # noqa: E402
    PYQTGRAPH_AVAILABLE,
    PyQtGraphCanvas,
)

pytestmark = pytest.mark.skipif(
    not PYQTGRAPH_AVAILABLE, reason="pyqtgraph not available"
)


def test_on_export_uses_svg_exporter_for_svg_path(qtbot, monkeypatch, tmp_path):
    """Regression: _on_export used ImageExporter (PNG) unconditionally, even
    when the user chose the SVG filter and a .svg path, corrupting the file.
    """
    import pyqtgraph as pg

    from rheojax.gui.compat import QFileDialog

    canvas = PyQtGraphCanvas()
    qtbot.addWidget(canvas)
    canvas.plot_data([1, 2, 3], [1, 4, 9], name="test")

    svg_path = str(tmp_path / "plot.svg")
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *a, **k: (svg_path, "SVG Vector (*.svg)")
    )

    used_exporter_types = []
    for exporter_cls_name in ("SVGExporter", "ImageExporter"):
        orig_cls = getattr(pg.exporters, exporter_cls_name)

        def make_tracker(cls, name=exporter_cls_name):
            def _tracker(item):
                used_exporter_types.append(name)
                instance = cls(item)
                instance.export = lambda path: None  # avoid touching disk twice
                return instance

            return _tracker

        monkeypatch.setattr(pg.exporters, exporter_cls_name, make_tracker(orig_cls))

    canvas._on_export()

    assert used_exporter_types == ["SVGExporter"]


def test_on_export_uses_image_exporter_for_png_path(qtbot, monkeypatch, tmp_path):
    """Non-SVG paths (e.g. .png) must still use ImageExporter."""
    import pyqtgraph as pg

    from rheojax.gui.compat import QFileDialog

    canvas = PyQtGraphCanvas()
    qtbot.addWidget(canvas)
    canvas.plot_data([1, 2, 3], [1, 4, 9], name="test")

    png_path = str(tmp_path / "plot.png")
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *a, **k: (png_path, "PNG Image (*.png)")
    )

    used_exporter_types = []
    for exporter_cls_name in ("SVGExporter", "ImageExporter"):
        orig_cls = getattr(pg.exporters, exporter_cls_name)

        def make_tracker(cls, name=exporter_cls_name):
            def _tracker(item):
                used_exporter_types.append(name)
                instance = cls(item)
                instance.export = lambda path: None
                return instance

            return _tracker

        monkeypatch.setattr(pg.exporters, exporter_cls_name, make_tracker(orig_cls))

    canvas._on_export()

    assert used_exporter_types == ["ImageExporter"]


def _log_mode(canvas):
    return tuple(canvas._plot_item.getViewBox().state["logMode"])


def test_signed_waveform_does_not_start_log_log(qtbot):
    import numpy as np

    canvas = PyQtGraphCanvas()
    qtbot.addWidget(canvas)
    assert canvas._scale_combo.currentText() == "Log-Log"
    t = np.linspace(0, 10, 1000)  # includes t=0, stress changes sign
    canvas.plot_data(t, np.sin(2 * np.pi * t), name="stress")

    assert canvas._scale_combo.currentText() == "Lin-Lin"
    assert _log_mode(canvas) == (False, False)


def test_positive_data_stays_log_log_and_mixed_axes_are_chosen(qtbot):
    import numpy as np

    canvas = PyQtGraphCanvas()
    qtbot.addWidget(canvas)
    w = np.logspace(-2, 2, 30)
    canvas.plot_data(w, 1e3 * w**0.5, name="G'")
    assert canvas._scale_combo.currentText() == "Log-Log"
    assert _log_mode(canvas) == (True, True)

    canvas.clear()
    canvas.plot_data(w, np.sin(w), name="signed y")
    assert canvas._scale_combo.currentText() == "Log-Lin"
    assert _log_mode(canvas) == (True, False)


def test_overlay_with_non_positive_values_relaxes_axes(qtbot):
    import numpy as np

    canvas = PyQtGraphCanvas()
    qtbot.addWidget(canvas)
    w = np.logspace(-2, 2, 30)
    canvas.plot_data(w, w, name="data")
    assert _log_mode(canvas) == (True, True)
    canvas.plot_line(w, -w, name="fit")
    assert _log_mode(canvas) == (True, False)


def test_explicit_user_scale_choice_is_preserved(qtbot):
    import numpy as np

    canvas = PyQtGraphCanvas()
    qtbot.addWidget(canvas)
    canvas._scale_combo.setCurrentText("Lin-Lin")
    canvas._scale_combo.setCurrentText("Log-Log")  # user picks it
    t = np.linspace(0, 10, 100)
    canvas.plot_data(t, np.sin(t), name="signed")
    assert canvas._scale_combo.currentText() == "Log-Log"
    assert _log_mode(canvas) == (True, True)

    canvas2 = PyQtGraphCanvas()
    qtbot.addWidget(canvas2)
    canvas2.set_log_scale(x=False, y=True)
    canvas2.plot_data(t, np.sin(t), name="signed")
    assert canvas2._scale_combo.currentText() == "Lin-Log"
    assert _log_mode(canvas2) == (False, True)
