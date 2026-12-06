"""
About Dialog
===========

Application information and credits.
"""

import importlib.metadata as importlib_metadata
import webbrowser

from rheojax import __version__
from rheojax.gui.compat import (
    QDialog,
    QDialogButtonBox,
    QFont,
    QLabel,
    Qt,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)
from rheojax.gui.resources.styles.tokens import Typography, themed
from rheojax.logging import get_logger

logger = get_logger(__name__)

# (distribution name, display name, role) of the dependencies listed in the dialog.
_KEY_DEPENDENCIES = (
    ("jax", "JAX", "GPU-accelerated computation"),
    ("nlsq", "NLSQ", "Fast nonlinear least squares"),
    ("numpyro", "NumPyro", "Bayesian inference with NUTS"),
    ("arviz", "ArviZ", "Bayesian diagnostics and visualization"),
    ("numpy", "NumPy", "Array computing"),
    ("scipy", "SciPy", "Scientific algorithms"),
    ("pandas", "pandas", "Tabular data"),
    ("matplotlib", "Matplotlib", "Visualization"),
    ("PySide6", "PySide6", "Qt6 GUI framework"),
)


def _minimum_versions() -> dict[str, str]:
    """Lower version bounds declared in the installed rheojax metadata."""
    from packaging.requirements import Requirement

    try:
        requires = importlib_metadata.requires("rheojax") or []
    except importlib_metadata.PackageNotFoundError:
        return {}
    minimums: dict[str, str] = {}
    for line in requires:
        req = Requirement(line)
        if req.marker is not None:
            continue
        for spec in req.specifier:
            if spec.operator == ">=":
                minimums[req.name.lower()] = spec.version
    return minimums


def _dependency_html() -> str:
    """List items for the key dependencies, from the package metadata."""
    minimums = _minimum_versions()
    items = []
    for dist, display, role in _KEY_DEPENDENCIES:
        minimum = minimums.get(dist.lower())
        version = f" ≥{minimum}" if minimum else ""
        items.append(f"<li><b>{display}</b>{version} - {role}</li>")
    return "\n".join(items)


class AboutDialog(QDialog):
    """About dialog with version info.

    Content:
        - RheoJAX version and logo
        - Description
        - Key dependencies
        - License information
        - Links (Documentation, GitHub, Issues)
        - Credits

    Example
    -------
    >>> dialog = AboutDialog()  # doctest: +SKIP
    >>> dialog.exec()  # doctest: +SKIP
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize about dialog.

        Parameters
        ----------
        parent : QWidget, optional
            Parent widget
        """
        super().__init__(parent)
        logger.debug("Initializing", class_name=self.__class__.__name__)

        self.setWindowTitle("About RheoJAX")
        self.setMinimumSize(550, 600)

        self._setup_ui()

        logger.debug(
            "Dialog initialized",
            dialog=self.__class__.__name__,
            version=__version__,
        )

    def _setup_ui(self) -> None:
        """Set up user interface."""
        layout = QVBoxLayout()

        # Logo/Title section
        title_layout = QVBoxLayout()
        title_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # App name
        app_name = QLabel("RheoJAX")
        app_name_font = QFont()
        app_name_font.setPointSize(Typography.SIZE_HEADING)
        app_name_font.setBold(True)
        app_name.setFont(app_name_font)
        app_name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_layout.addWidget(app_name)

        # Version
        version_label = QLabel(f"Version {__version__}")
        version_font = QFont()
        version_font.setPointSize(Typography.SIZE_BASE)
        version_label.setFont(version_font)
        version_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_layout.addWidget(version_label)

        layout.addLayout(title_layout)
        layout.addSpacing(20)

        # Description
        description = QLabel(
            "JAX-accelerated rheological analysis package with 2-10x "
            "performance improvements through JAX + GPU acceleration."
        )
        description.setWordWrap(True)
        description.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(description)

        layout.addSpacing(10)

        # Info text browser
        info_browser = QTextBrowser()
        # anchorClicked opens links in the system browser (_on_link_clicked);
        # the built-in navigation would also try to load the URL as a document
        # and blank the dialog.
        info_browser.setOpenLinks(False)
        info_browser.setOpenExternalLinks(False)
        info_browser.anchorClicked.connect(self._on_link_clicked)

        info_html = f"""
<html>
<body>
<h3>Key Features</h3>
<ul>
<li><b>Rheological Models:</b> Classical, Fractional, Flow, Multi-Mode, SGR, and more (see the documentation for the full list)</li>
<li><b>Fast Optimization:</b> NLSQ with 5-270x speedup vs scipy</li>
<li><b>Bayesian Inference:</b> NumPyro NUTS with comprehensive diagnostics</li>
<li><b>Advanced Transforms:</b> Mastercurve (TTS), SRFS, FFT, derivatives</li>
<li><b>Multi-Format I/O:</b> TRIOS, CSV, Excel, HDF5, Anton Paar</li>
</ul>

<h3>Key Dependencies</h3>
<ul>
{_dependency_html()}
</ul>

<h3>License</h3>
<p>
RheoJAX is released under the <b>MIT License</b>.<br>
Copyright (c) 2024 Wei Chen
</p>

<h3>Links</h3>
<p>
<a href="https://rheojax.readthedocs.io">Documentation</a> |
<a href="https://github.com/imewei/rheojax">GitHub Repository</a> |
<a href="https://github.com/imewei/rheojax/issues">Report Issues</a>
</p>

<h3>Credits</h3>
<p>
<b>Author:</b> Wei Chen (wchen@anl.gov)<br>
<b>Institution:</b> Argonne National Laboratory
</p>

<p style="font-size: 10px; color: {themed("TEXT_MUTED")};">
Built with Python 3.12+, JAX, NumPyro, and Qt6
</p>
</body>
</html>
        """

        info_browser.setHtml(info_html)
        layout.addWidget(info_browser)

        # Close button
        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        button_box.rejected.connect(self._on_close)
        layout.addWidget(button_box)

        self.setLayout(layout)

    def showEvent(self, event) -> None:
        """Handle dialog show event."""
        super().showEvent(event)
        logger.debug("Dialog opened", dialog=self.__class__.__name__)

    def _on_close(self) -> None:
        """Handle dialog close."""
        logger.debug("Dialog closed", dialog=self.__class__.__name__)
        self.accept()

    def _on_link_clicked(self, url) -> None:
        """Handle link clicks.

        Parameters
        ----------
        url : QUrl
            Clicked URL
        """
        url_str = url.toString()
        logger.debug(
            "Link clicked",
            dialog=self.__class__.__name__,
            url=url_str,
        )
        try:
            webbrowser.open(url_str)
        except Exception as e:
            logger.error(
                "Failed to open link",
                dialog=self.__class__.__name__,
                url=url_str,
                error=str(e),
                exc_info=True,
            )


# Alias for backward compatibility
About = AboutDialog
