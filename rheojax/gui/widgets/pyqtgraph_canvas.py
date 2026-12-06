"""PyQtGraph Canvas Widget for GPU-Accelerated Plotting.

This module provides GPU-accelerated real-time plotting using PyQtGraph,
complementing the matplotlib-based PlotCanvas for different use cases:

- PyQtGraphCanvas: Real-time streaming, large datasets (100k+ points), interactive exploration
- PlotCanvas (matplotlib): Publication-quality exports, complex annotations, ArviZ integration

Following Technical Guidelines §6.2 for GPU-accelerated visualization.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

import numpy as np

try:
    import pyqtgraph as pg
    import pyqtgraph.exporters  # noqa: F401 - registers pg.exporters namespace
    from pyqtgraph import PlotWidget, mkBrush, mkPen

    PYQTGRAPH_AVAILABLE = True
    # macOS deprecated OpenGL; its Metal compatibility layer can segfault during
    # QOpenGLWidget context init (especially inside QSplitter before the native
    # window is shown).  Disable OpenGL there, keep it on Linux/Windows.
    # enableExperimental is tied to useOpenGL because current experimental
    # features (e.g. GPU-backed rendering paths) depend on an active GL context.
    _use_opengl = sys.platform != "darwin"
    pg.setConfigOptions(
        antialias=True,
        useOpenGL=_use_opengl,
        enableExperimental=_use_opengl,
    )
except ImportError:
    PYQTGRAPH_AVAILABLE = False

from rheojax.gui.compat import (
    QHBoxLayout,
    QPushButton,
    Qt,
    QVBoxLayout,
    QWidget,
)
from rheojax.gui.utils.layout_helpers import set_toolbar_margins, set_zero_margins
from rheojax.gui.widgets.dropdown import RheoComboBox
from rheojax.logging import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from numpy.typing import NDArray


class PyQtGraphCanvas(QWidget):
    """GPU-accelerated interactive plot canvas using PyQtGraph.

    Optimized for:
        - Real-time streaming data visualization
        - Large datasets (100k+ points) with smooth pan/zoom
        - Interactive exploration with crosshairs and data inspection
        - Log-scale rheological data (storage/loss moduli, viscosity)

    Features:
        - OpenGL-accelerated rendering
        - Mouse wheel zoom (centered on cursor)
        - Click-drag pan
        - Crosshair with coordinate display
        - Automatic log-scale detection
        - Multiple data series with legend
        - Export to image/clipboard

    Example
    -------
    >>> canvas = PyQtGraphCanvas()  # doctest: +SKIP
    >>> canvas.plot_data(omega, G_storage, name='G\\'', color='blue')  # doctest: +SKIP
    >>> canvas.plot_data(omega, G_loss, name='G\\'\\'', color='red')  # doctest: +SKIP
    >>> canvas.set_log_scale(x=True, y=True)  # doctest: +SKIP
    """

    @property
    def COLORS(self) -> list[str]:
        """Dynamic color palette based on current theme."""
        from rheojax.gui.resources.styles.tokens import themed

        # Ordered so no two colorblind-confusable hues (red/green, red/brown) are
        # adjacent -- red (index 1) and green (index 4) are kept apart by purple
        # and orange, since multi-series G'/G'' overlays are core to this app.
        return [
            themed("CHART_1"),  # Blue - typically G'
            themed("CHART_5"),  # Red - typically G''
            themed("CHART_2"),  # Purple
            themed("CHART_4"),  # Orange - secondary data
            themed("CHART_3"),  # Green - fits/predictions
            themed("CHART_6"),  # Pink
            themed("TEXT_SECONDARY"),  # Gray
        ]

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the PyQtGraph canvas.

        Parameters
        ----------
        parent : QWidget, optional
            Parent widget

        Raises
        ------
        ImportError
            If pyqtgraph is not installed
        """
        super().__init__(parent)

        if not PYQTGRAPH_AVAILABLE:
            raise ImportError(
                "pyqtgraph is required for PyQtGraphCanvas. "
                "Install with: pip install pyqtgraph"
            )

        logger.debug("Initializing", class_name=self.__class__.__name__)

        from rheojax.gui.resources.styles.tokens import themed

        # Create plot widget with themed background
        self._plot_widget = PlotWidget(background=themed("BG_BASE"))
        self._plot_item = self._plot_widget.getPlotItem()

        # Apply themed foreground to axes
        foreground = themed("TEXT_PRIMARY")
        self._plot_item.getAxis("left").setPen(foreground)
        self._plot_item.getAxis("bottom").setPen(foreground)

        # Enable grid
        self._plot_item.showGrid(x=True, y=True, alpha=0.3)

        # Large series (e.g. LAOS/time-domain sweeps) were rendering every
        # raw sample; peak-mode downsampling collapses off-screen density
        # without losing visible curve shape, and clip-to-view skips points
        # outside the current pan/zoom range.
        self._plot_widget.setDownsampling(auto=True, mode="peak")
        self._plot_widget.setClipToView(True)

        # Setup axes
        self._plot_item.setLabel("left", "Y")
        self._plot_item.setLabel("bottom", "X")

        # Add legend
        self._legend = self._plot_item.addLegend()

        # Track plot items for management
        self._data_items: list[pg.PlotDataItem] = []
        self._item_data: list[tuple[np.ndarray, np.ndarray]] = []
        self._color_index = 0
        # Axis scales follow the plotted data until the user picks one.
        self._user_scale = False
        self._syncing_scale = False

        # Setup crosshair
        self._crosshair_v = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen(themed("SUCCESS"), width=1)
        )
        self._crosshair_h = pg.InfiniteLine(
            angle=0, movable=False, pen=pg.mkPen(themed("SUCCESS"), width=1)
        )
        self._plot_item.addItem(self._crosshair_v, ignoreBounds=True)
        self._plot_item.addItem(self._crosshair_h, ignoreBounds=True)
        self._crosshair_v.hide()
        self._crosshair_h.hide()

        # Coordinate label
        self._coord_label = pg.TextItem(anchor=(0, 1))
        self._plot_item.addItem(self._coord_label, ignoreBounds=True)
        self._coord_label.hide()

        # Connect mouse events
        self._plot_widget.scene().sigMouseMoved.connect(self._on_mouse_moved)

        # Create toolbar
        toolbar = self._create_toolbar()

        # Layout
        layout = QVBoxLayout(self)
        layout.addWidget(toolbar)
        layout.addWidget(self._plot_widget)
        set_zero_margins(layout)

        logger.debug("PyQtGraph canvas initialized")

    def _create_toolbar(self) -> QWidget:
        """Create toolbar with scale and export controls."""
        toolbar = QWidget()
        layout = QHBoxLayout(toolbar)
        set_toolbar_margins(layout)

        # Scale selector
        self._scale_combo = RheoComboBox()
        self._scale_combo.set_items_safely(["Log-Log", "Lin-Lin", "Log-Lin", "Lin-Log"])
        self._scale_combo.currentTextChanged.connect(self._on_scale_changed)
        layout.addWidget(self._scale_combo)
        # set_items_safely() populates the combo (defaulting to "Log-Log")
        # before currentTextChanged is connected above, so that initial
        # selection never actually applied setLogMode -- the plot stayed
        # lin-lin while the combo claimed log-log. Sync once, explicitly.
        self._syncing_scale = True
        try:
            self._on_scale_changed(self._scale_combo.currentText())
        finally:
            self._syncing_scale = False

        # Auto-range button
        auto_btn = QPushButton("Auto Range")
        auto_btn.setToolTip("Reset zoom/pan to fit all plotted data")
        auto_btn.clicked.connect(self._plot_widget.autoRange)
        layout.addWidget(auto_btn)

        # Clear button
        clear_btn = QPushButton("Clear")
        clear_btn.setToolTip("Remove all curves from this chart")
        clear_btn.clicked.connect(self.clear)
        layout.addWidget(clear_btn)

        # Export button
        # "Chart" (not bare "Export"): the wizard's own Export step writes a
        # full CSV/NetCDF/JSON bundle -- this button only saves this one
        # chart as an image, a different scope that a same-labeled button
        # elsewhere in the same flow could easily be mistaken for.
        export_btn = QPushButton("Export Chart...")
        export_btn.setToolTip("Save this chart as an image file")
        export_btn.clicked.connect(self._on_export)
        layout.addWidget(export_btn)

        layout.addStretch()
        return toolbar

    def _on_scale_changed(self, scale_text: str) -> None:
        """Handle scale selection change (user choice unless synced from data)."""
        if not self._syncing_scale:
            self._user_scale = True
        log_x = "Log" in scale_text.split("-")[0]
        log_y = "Log" in scale_text.split("-")[1]
        self._plot_item.setLogMode(x=log_x, y=log_y)
        logger.debug("Scale set", log_x=log_x, log_y=log_y)

    def set_log_scale(self, x: bool = True, y: bool = True) -> None:
        """Set logarithmic scale for axes (an explicit choice; data no longer
        changes it).

        Parameters
        ----------
        x : bool
            Use log scale for X axis
        y : bool
            Use log scale for Y axis
        """
        self._user_scale = True
        self._scale_combo.setCurrentText(
            f"{'Log' if x else 'Lin'}-{'Log' if y else 'Lin'}"
        )
        # The combo does not re-emit when the text is unchanged
        self._plot_item.setLogMode(x=x, y=y)
        logger.debug("Scale set", log_x=x, log_y=y)

    def _auto_scale(self) -> None:
        """Pick log/linear axes the plotted data can be shown on.

        A log axis drops non-positive samples (zero time, oscillating
        stress), so an axis is logarithmic only if every finite value on it,
        across all curves, is positive. No-op once the user chose a scale.
        """
        if self._user_scale or not self._item_data:
            return

        def _all_positive(values: list[np.ndarray]) -> bool:
            finite = [v[np.isfinite(v)] for v in values]
            finite = [v for v in finite if v.size]
            return bool(finite) and all(np.all(v > 0) for v in finite)

        log_x = _all_positive([x for x, _ in self._item_data])
        log_y = _all_positive([y for _, y in self._item_data])
        self._syncing_scale = True
        try:
            self._scale_combo.setCurrentText(
                f"{'Log' if log_x else 'Lin'}-{'Log' if log_y else 'Lin'}"
            )
        finally:
            self._syncing_scale = False
        self._plot_item.setLogMode(x=log_x, y=log_y)

    def _track(self, item: Any, x: np.ndarray, y: np.ndarray) -> None:
        """Register a plotted item and re-evaluate the axis scales."""
        self._data_items.append(item)
        self._item_data.append(
            (np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel())
        )
        self._auto_scale()

    def plot_data(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        name: str = "Data",
        color: str | None = None,
        symbol: str = "o",
        symbol_size: int = 6,
        line_width: int = 0,
    ) -> pg.PlotDataItem:
        """Plot data points.

        Parameters
        ----------
        x : NDArray
            X values
        y : NDArray
            Y values
        name : str
            Series name for legend
        color : str, optional
            Color (hex or name). Auto-assigned if None.
        symbol : str
            Point symbol ('o', 's', 't', 'd', '+', etc.)
        symbol_size : int
            Symbol size in pixels
        line_width : int
            Line width (0 for scatter only)

        Returns
        -------
        PlotDataItem
            The created plot item
        """
        # Convert any JAX/non-NumPy arrays to NumPy before pyqtgraph.
        # np.asarray() is a no-op for plain NumPy arrays and is future-proof
        # against JAX >=0.4.14 where hasattr(.devices) no longer works reliably.
        x = np.asarray(x)
        y = np.asarray(y)

        if color is None:
            color = self.COLORS[self._color_index % len(self.COLORS)]
            self._color_index += 1

        pen = mkPen(color, width=line_width) if line_width > 0 else None
        brush = mkBrush(color)

        item = self._plot_widget.plot(
            x,
            y,
            name=name,
            pen=pen,
            symbol=symbol,
            symbolSize=symbol_size,
            symbolPen=mkPen(color),
            symbolBrush=brush,
        )
        self._track(item, x, y)

        logger.debug(
            "Data plotted",
            name=name,
            n_points=len(x),
            color=color,
        )
        return item

    def plot_line(
        self,
        x: NDArray[np.floating],
        y: NDArray[np.floating],
        name: str = "Fit",
        color: str | None = None,
        line_width: int = 2,
        line_style: str = "solid",
    ) -> pg.PlotDataItem:
        """Plot a line (typically for fits/predictions).

        Parameters
        ----------
        x : NDArray
            X values
        y : NDArray
            Y values
        name : str
            Series name for legend
        color : str, optional
            Color (hex or name). Auto-assigned if None.
        line_width : int
            Line width in pixels
        line_style : str
            Line style: 'solid', 'dash', 'dot', 'dashdot'

        Returns
        -------
        PlotDataItem
            The created plot item
        """
        # Convert any JAX/non-NumPy arrays to NumPy before pyqtgraph.
        # np.asarray() is a no-op for plain NumPy arrays and is future-proof
        # against JAX >=0.4.14 where hasattr(.devices) no longer works reliably.
        x = np.asarray(x)
        y = np.asarray(y)

        if color is None:
            color = self.COLORS[self._color_index % len(self.COLORS)]
            self._color_index += 1

        # Map line style to Qt pen style. Must be a real Qt.PenStyle enum
        # member, not a bare int -- newer PySide6 (6.11+) QPen.setStyle()
        # rejects plain ints (this was never exercised end-to-end until fit
        # results carried real x/y data through to the overlay).
        style_map = {
            "solid": Qt.PenStyle.SolidLine,
            "dash": Qt.PenStyle.DashLine,
            "dot": Qt.PenStyle.DotLine,
            "dashdot": Qt.PenStyle.DashDotLine,
        }
        style = style_map.get(line_style, Qt.PenStyle.SolidLine)

        pen = mkPen(color, width=line_width, style=style)
        item = self._plot_widget.plot(x, y, name=name, pen=pen)
        self._track(item, x, y)

        logger.debug(
            "Line plotted",
            name=name,
            n_points=len(x),
            color=color,
        )
        return item

    def clear(self) -> None:
        """Clear all plot data."""
        for item in self._data_items:
            self._plot_widget.removeItem(item)
        self._data_items.clear()
        self._item_data.clear()
        self._color_index = 0
        self._legend.clear()
        logger.debug("Plot cleared")

    def set_labels(
        self,
        x_label: str | None = None,
        y_label: str | None = None,
        title: str | None = None,
    ) -> None:
        """Set axis labels and title.

        Parameters
        ----------
        x_label : str, optional
            X axis label
        y_label : str, optional
            Y axis label
        title : str, optional
            Plot title
        """
        if x_label:
            self._plot_item.setLabel("bottom", x_label)
        if y_label:
            self._plot_item.setLabel("left", y_label)
        if title:
            self._plot_item.setTitle(title)

    def _on_mouse_moved(self, pos) -> None:
        """Handle mouse movement for crosshair and coordinates."""
        if self._plot_item.sceneBoundingRect().contains(pos):
            mouse_point = self._plot_item.vb.mapSceneToView(pos)
            x, y = mouse_point.x(), mouse_point.y()

            # Update crosshair
            self._crosshair_v.setPos(x)
            self._crosshair_h.setPos(y)
            self._crosshair_v.show()
            self._crosshair_h.show()

            # Convert from log10 space back to data coordinates for display
            display_x, display_y = x, y
            log_x, log_y = self._plot_item.vb.state["logMode"]
            if log_x:
                display_x = 10**x
            if log_y:
                display_y = 10**y

            # Update coordinate label
            self._coord_label.setText(f"x={display_x:.4g}, y={display_y:.4g}")
            self._coord_label.setPos(x, y)
            self._coord_label.show()
        else:
            self._crosshair_v.hide()
            self._crosshair_h.hide()
            self._coord_label.hide()

    def _on_export(self) -> None:
        """Export plot to file."""
        from rheojax.gui.compat import QFileDialog

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Plot",
            "",
            "PNG Image (*.png);;SVG Vector (*.svg);;All Files (*)",
        )
        if file_path:
            if file_path.lower().endswith(".svg"):
                exporter = pg.exporters.SVGExporter(self._plot_item)
            else:
                exporter = pg.exporters.ImageExporter(self._plot_item)
            exporter.export(file_path)
            logger.info("Plot exported", path=file_path)

    def get_plot_widget(self) -> PlotWidget:
        """Get the underlying PlotWidget for advanced customization."""
        return self._plot_widget


def is_pyqtgraph_available() -> bool:
    """Check if PyQtGraph is available.

    Returns
    -------
    bool
        True if pyqtgraph can be imported
    """
    return PYQTGRAPH_AVAILABLE


__all__ = ["PyQtGraphCanvas", "is_pyqtgraph_available", "PYQTGRAPH_AVAILABLE"]
