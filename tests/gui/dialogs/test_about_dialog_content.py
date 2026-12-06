"""AboutDialog: link handling and metadata-derived content."""

from __future__ import annotations

import importlib.metadata as md

import pytest

pytest.importorskip("PySide6")

from rheojax.gui.compat import QTextBrowser  # noqa: E402
from rheojax.gui.dialogs.about import AboutDialog  # noqa: E402

pytestmark = pytest.mark.gui


def _browser(qtbot) -> tuple[AboutDialog, QTextBrowser]:
    dialog = AboutDialog()
    qtbot.addWidget(dialog)
    return dialog, dialog.findChild(QTextBrowser)


def test_link_click_does_not_navigate_the_browser(qtbot, monkeypatch):
    import webbrowser

    from PySide6.QtCore import QUrl

    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", opened.append)
    _, tb = _browser(qtbot)
    before = tb.toPlainText()

    # Built-in navigation would load the URL as a document and blank the dialog.
    assert tb.openLinks() is False
    tb.anchorClicked.emit(QUrl("https://github.com/imewei/rheojax"))

    assert opened == ["https://github.com/imewei/rheojax"]
    assert tb.toPlainText() == before


def test_text_has_no_hardcoded_model_count_and_matches_project_metadata(qtbot):
    _, tb = _browser(qtbot)
    text = tb.toPlainText()

    assert "23 Rheological Models" not in text
    assert "ArviZ ≥0.22.0" not in text and "PySide6 ≥6.6.0" not in text
    reqs = {
        r.split(">")[0].split("<")[0].split("=")[0].strip(): r
        for r in md.requires("rheojax") or []
    }
    # Specifiers shown come from the installed package metadata.
    from packaging.requirements import Requirement

    for dist in ("PySide6", "arviz", "numpyro", "nlsq"):
        spec = str(Requirement(reqs[dist]).specifier)
        lower = [p for p in spec.split(",") if p.startswith(">=")][0][2:]
        assert f"≥{lower}" in text, dist
