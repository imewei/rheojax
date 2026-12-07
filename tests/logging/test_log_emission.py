"""Emission-level tests: what configure_logging() actually writes out."""

import json
import logging

import pytest

from rheojax.logging import (
    configure_logging,
    get_logger,
    log_fit,
    reset_config,
)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    import os

    for k in list(os.environ):
        if k.startswith("RHEOJAX_LOG_"):
            monkeypatch.delenv(k)
    reset_config()
    yield
    reset_config()


def _read(path):
    for h in logging.getLogger("rheojax").handlers:
        h.flush()
    return path.read_text(encoding="utf-8")


class TestSubsystemDebugOverride:
    """LOG-1: a subsystem level below the global level must reach handlers."""

    def test_subsystem_debug_emitted_below_global_info(self, tmp_path):
        log = tmp_path / "a.log"
        configure_logging(
            level="INFO",
            file=str(log),
            colorize=False,
            subsystem_levels={"rheojax.models": "DEBUG"},
        )
        get_logger("rheojax.models.maxwell").debug("MODEL-DEBUG")
        get_logger("rheojax.core.x").debug("CORE-DEBUG")
        get_logger("rheojax.core.x").info("CORE-INFO")
        text = _read(log)
        assert "MODEL-DEBUG" in text  # nosec B101
        assert "CORE-DEBUG" not in text  # nosec B101
        assert "CORE-INFO" in text  # nosec B101

    def test_default_subsystem_does_not_lower_higher_global(self, tmp_path):
        log = tmp_path / "b.log"
        configure_logging(level="WARNING", file=str(log), colorize=False)
        get_logger("rheojax.models.maxwell").info("MODEL-INFO")
        get_logger("rheojax.models.maxwell").warning("MODEL-WARN")
        text = _read(log)
        assert "MODEL-INFO" not in text  # nosec B101
        assert "MODEL-WARN" in text  # nosec B101

    def test_default_quiet_subsystem_still_restricts(self, tmp_path):
        log = tmp_path / "c.log"
        configure_logging(level="INFO", file=str(log), colorize=False)
        get_logger("rheojax.gui.widgets.w").info("WIDGET-INFO")
        get_logger("rheojax.gui.widgets.w").warning("WIDGET-WARN")
        text = _read(log)
        assert "WIDGET-INFO" not in text  # nosec B101
        assert "WIDGET-WARN" in text  # nosec B101


class TestFileHandlerIsPlain:
    """LOG-2: no ANSI escapes in the log file."""

    @pytest.mark.parametrize("fmt", ["standard", "detailed", "scientific", "json"])
    def test_no_ansi_in_file(self, tmp_path, fmt):
        log = tmp_path / f"{fmt}.log"
        configure_logging(level="INFO", format=fmt, file=str(log), colorize=True)
        get_logger("rheojax.core.x").info("hello", value=1.5)
        text = _read(log)
        assert "hello" in text  # nosec B101
        assert "\x1b[" not in text  # nosec B101
        if fmt == "json":
            assert json.loads(text.splitlines()[-1])["message"] == "hello"  # nosec B101


class TestStdlibLoggerContext:
    """LOG-3: log_fit with a stdlib logger keeps structured context."""

    def test_log_fit_stdlib_logger_keeps_context(self, tmp_path):
        log = tmp_path / "d.log"
        configure_logging(level="INFO", file=str(log), colorize=False)
        std = logging.getLogger("rheojax.models.stdlib_user")
        with log_fit(std, "Maxwell", data_shape=(10,)) as ctx:
            ctx["R2"] = 0.99
        text = _read(log)
        assert "model=Maxwell" in text  # nosec B101
        assert "elapsed_seconds=" in text  # nosec B101
        assert "R2=" in text  # nosec B101


class TestExplicitLevelEqualToDefault:
    """TPL-3: an explicit level equal to the built-in default is not lifted."""

    def test_keyword_override_equal_to_default_is_kept(self, tmp_path):
        log = tmp_path / "e.log"
        configure_logging(
            level="WARNING",
            file=str(log),
            colorize=False,
            subsystem_levels={"rheojax.models": "INFO"},
        )
        get_logger("rheojax.models.m").info("MODEL-INFO")
        assert "MODEL-INFO" in _read(log)  # nosec B101

    def test_env_override_equal_to_default_is_kept(self, tmp_path, monkeypatch):
        log = tmp_path / "f.log"
        monkeypatch.setenv("RHEOJAX_LOG_LEVEL", "WARNING")
        monkeypatch.setenv("RHEOJAX_LOG_MODELS", "INFO")
        configure_logging(file=str(log), colorize=False)
        get_logger("rheojax.models.m").info("MODEL-INFO")
        get_logger("rheojax.core.m").info("CORE-INFO")
        text = _read(log)
        assert "MODEL-INFO" in text  # nosec B101
        assert "CORE-INFO" not in text  # nosec B101

    def test_no_override_is_still_lifted_to_global(self, tmp_path):
        log = tmp_path / "g.log"
        configure_logging(level="WARNING", file=str(log), colorize=False)
        get_logger("rheojax.models.m").info("MODEL-INFO")
        assert "MODEL-INFO" not in _read(log)  # nosec B101
