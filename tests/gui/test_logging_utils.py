"""Logging utilities tests for RheoJAX GUI."""

import logging

import pytest

from rheojax.gui.utils.logging import (
    install_gui_log_handler,
    uninstall_gui_log_handler,
)

pytestmark = pytest.mark.gui


@pytest.fixture
def rheojax_logger_state():
    """Snapshot/restore the 'rheojax' logger so configure_logging() is test-local."""
    from rheojax.logging import config as log_config

    logger = logging.getLogger("rheojax")
    saved = (list(logger.handlers), logger.propagate, logger.level)
    saved_cfg = (log_config._config, log_config._configured)
    yield logger
    for h in list(logger.handlers):
        logger.removeHandler(h)
    for h in saved[0]:
        logger.addHandler(h)
    logger.propagate, logger.level = saved[1], saved[2]
    log_config._config, log_config._configured = saved_cfg


def test_install_gui_log_handler_forwards_records() -> None:
    """Log records should reach the GUI append callback with their level."""
    captured: list[tuple[int, str]] = []
    handler = install_gui_log_handler(
        lambda levelno, message: captured.append((levelno, message)),
        level=logging.DEBUG,
    )

    root_logger = logging.getLogger()
    original_level = root_logger.level
    root_logger.setLevel(logging.DEBUG)

    try:
        root_logger.info("hello gui logger")
    finally:
        uninstall_gui_log_handler(handler)
        root_logger.setLevel(original_level)

    assert any(
        levelno == logging.INFO and "hello gui logger" in message
        for levelno, message in captured
    )


def test_rheojax_records_reach_gui_handler_after_configure_logging(
    rheojax_logger_state,
) -> None:
    """configure_logging() makes 'rheojax' non-propagating; records from
    rheojax.* loggers must still reach the GUI dock."""
    from rheojax.logging import configure_logging, get_logger

    configure_logging(level="INFO", format="standard", colorize=False)
    assert rheojax_logger_state.propagate is False

    captured: list[tuple[int, str]] = []
    handler = install_gui_log_handler(
        lambda levelno, message: captured.append((levelno, message)),
        level=logging.INFO,
    )
    try:
        get_logger("rheojax.gui.services.model_service").warning("fit failed XYZ")
        logging.getLogger("rheojax.core.base").info("core info")
        logging.getLogger("thirdparty").warning("third party")
    finally:
        uninstall_gui_log_handler(handler)

    messages = [m for _, m in captured]
    assert any("fit failed XYZ" in m for m in messages)
    assert any("core info" in m for m in messages)
    assert any("third party" in m for m in messages)


def test_record_is_delivered_once_when_rheojax_propagates(
    rheojax_logger_state,
) -> None:
    rheojax_logger_state.propagate = True
    rheojax_logger_state.setLevel(logging.INFO)
    captured: list[tuple[int, str]] = []
    handler = install_gui_log_handler(
        lambda levelno, message: captured.append((levelno, message)),
        level=logging.INFO,
    )
    try:
        logging.getLogger("rheojax.core.base").warning("only once")
    finally:
        uninstall_gui_log_handler(handler)

    assert [m for _, m in captured if "only once" in m].__len__() == 1


def test_uninstall_detaches_from_every_logger() -> None:
    handler = install_gui_log_handler(lambda *_: None)
    uninstall_gui_log_handler(handler)
    assert handler not in logging.getLogger().handlers
    assert handler not in logging.getLogger("rheojax").handlers
