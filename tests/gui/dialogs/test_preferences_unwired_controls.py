"""PreferencesDialog: only settings the application applies are editable."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from rheojax.gui.compat import QLabel  # noqa: E402
from rheojax.gui.dialogs.preferences import PreferencesDialog  # noqa: E402

pytestmark = pytest.mark.gui

_UNWIRED = (
    "worker_isolation_combo",
    "max_undo_spin",
    "autosave_check",
    "autosave_spin",
    "recent_count_spin",
    "device_combo",
    "float64_warning_check",
    "auto_enable_float64_check",
    "memory_limit_spin",
    "preallocate_check",
    "plot_style_combo",
    "color_palette_combo",
    "font_size_slider",
    "show_grid_check",
    "show_legend_check",
    "tight_layout_check",
)


def test_only_theme_is_editable(qtbot):
    dialog = PreferencesDialog()
    qtbot.addWidget(dialog)

    assert dialog.theme_combo.isEnabled()
    for name in _UNWIRED:
        widget = getattr(dialog, name)
        assert not widget.isEnabled(), name
        assert "not yet applied" in widget.toolTip().lower(), name


def test_dialog_states_that_other_settings_are_not_applied(qtbot):
    dialog = PreferencesDialog()
    qtbot.addWidget(dialog)

    notes = [
        label.text()
        for label in dialog.findChildren(QLabel)
        if "not yet applied" in label.text().lower()
    ]
    assert notes


def test_autosave_toggle_does_not_reenable_the_interval(qtbot):
    dialog = PreferencesDialog()
    qtbot.addWidget(dialog)

    dialog.autosave_check.setChecked(False)
    dialog.autosave_check.setChecked(True)

    assert not dialog.autosave_spin.isEnabled()


def test_get_preferences_keeps_all_keys(qtbot):
    dialog = PreferencesDialog()
    qtbot.addWidget(dialog)

    prefs = dialog.get_preferences()

    assert "theme" in prefs and len(prefs) == 17
