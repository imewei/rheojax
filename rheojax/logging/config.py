"""
RheoJAX Logging Configuration.

Centralized configuration management for the RheoJAX logging system.
Supports environment variable configuration and programmatic setup.

Environment Variables:
    RHEOJAX_LOG_LEVEL: Global log level (DEBUG, INFO, WARNING, ERROR)
    RHEOJAX_LOG_FILE: Path to log file (enables file logging)
    RHEOJAX_LOG_FORMAT: Output format (standard, detailed, json)
    RHEOJAX_LOG_<SUBSYSTEM>: Per-subsystem level override
"""

import logging
import os
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

_VALID_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


class LogFormat(Enum):
    """Available log output formats."""

    STANDARD = "standard"
    DETAILED = "detailed"
    JSON = "json"
    SCIENTIFIC = "scientific"


# Default log levels by subsystem
DEFAULT_SUBSYSTEM_LEVELS: dict[str, str] = {
    # Core modules
    "rheojax.models": "INFO",
    "rheojax.core": "INFO",
    "rheojax.core.bayesian": "INFO",
    "rheojax.transforms": "INFO",
    "rheojax.io": "WARNING",
    "rheojax.pipeline": "INFO",
    "rheojax.utils": "INFO",
    "rheojax.utils.optimization": "INFO",
    "rheojax.visualization": "WARNING",
    # GUI modules - hierarchical for fine-grained control
    "rheojax.gui": "INFO",
    "rheojax.gui.services": "INFO",
    "rheojax.gui.jobs": "INFO",
    "rheojax.gui.widgets": "WARNING",  # Verbose at DEBUG, quiet by default
    "rheojax.gui.dialogs": "WARNING",  # Verbose at DEBUG, quiet by default
    "rheojax.gui.utils": "WARNING",
}


@dataclass
class LogConfig:
    """RheoJAX logging configuration.

    Attributes:
        level: Global log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format: Output format (standard, detailed, json, scientific)
        console: Enable console output
        file: Path to log file (None disables file logging)
        file_max_bytes: Maximum log file size before rotation (default 10MB)
        file_backup_count: Number of backup files to keep (default 5)
        subsystem_levels: Per-subsystem log level overrides
        explicit_subsystems: Subsystems whose level was set by the user
            (keyword or environment) rather than taken from the built-in
            defaults; only these may be more verbose than a stricter global
            level.
        lazy_formatting: Enable lazy evaluation of log arguments
        include_timestamps: Include timestamps in log output
        include_thread: Include thread name in log output
        colorize: Enable colored console output
    """

    level: str = "INFO"
    format: LogFormat | str = LogFormat.STANDARD
    console: bool = True
    file: Path | str | None = None
    file_max_bytes: int = 10_000_000  # 10MB
    file_backup_count: int = 5
    subsystem_levels: dict[str, str] = field(
        default_factory=lambda: DEFAULT_SUBSYSTEM_LEVELS.copy()
    )
    explicit_subsystems: frozenset[str] = frozenset()
    lazy_formatting: bool = True
    include_timestamps: bool = True
    include_thread: bool = False
    colorize: bool = True

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        # Convert string format to enum if needed
        if isinstance(self.format, str):
            self.format = LogFormat(self.format.lower())

        # Convert string path to Path if needed
        if isinstance(self.file, str):
            self.file = Path(self.file)

        # Validate log level
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.level.upper() not in valid_levels:
            raise ValueError(
                f"Invalid log level: {self.level}. "
                f"Must be one of: {', '.join(valid_levels)}"
            )
        self.level = self.level.upper()

    @classmethod
    def from_env(cls) -> "LogConfig":
        """Create configuration from environment variables.

        Reads the following environment variables:
            - RHEOJAX_LOG_LEVEL: Global log level
            - RHEOJAX_LOG_FILE: Path to log file
            - RHEOJAX_LOG_FORMAT: Output format
            - RHEOJAX_LOG_COLORIZE: Enable colors (true/false)
            - RHEOJAX_LOG_<SUBSYSTEM>: Per-subsystem levels

        Returns:
            LogConfig instance with environment-based settings.
        """
        # Get subsystem levels from environment using targeted lookups
        # instead of scanning the full os.environ dict.
        subsystem_levels = DEFAULT_SUBSYSTEM_LEVELS.copy()
        explicit: set[str] = set()
        for subsystem_key in DEFAULT_SUBSYSTEM_LEVELS:
            # rheojax.gui.widgets -> RHEOJAX_LOG_GUI_WIDGETS
            env_suffix = subsystem_key.replace("rheojax.", "").replace(".", "_").upper()
            env_key = f"RHEOJAX_LOG_{env_suffix}"
            value = os.environ.get(env_key)
            if value is not None:
                level_upper = value.upper()
                if level_upper in _VALID_LEVELS:
                    subsystem_levels[subsystem_key] = level_upper
                    explicit.add(subsystem_key)

        # Parse file path
        file_path = os.environ.get("RHEOJAX_LOG_FILE")
        file = Path(file_path) if file_path else None

        # Parse colorize
        colorize_str = os.environ.get("RHEOJAX_LOG_COLORIZE", "true").lower()
        colorize = colorize_str in ("true", "1", "yes")

        # Parse format
        format_str = os.environ.get("RHEOJAX_LOG_FORMAT", "standard").lower()
        try:
            log_format = LogFormat(format_str)
        except ValueError:
            log_format = LogFormat.STANDARD

        # Unknown level strings must not crash every CLI/GUI start-up.
        level = os.environ.get("RHEOJAX_LOG_LEVEL", "INFO").strip().upper()
        if level not in _VALID_LEVELS:
            level = "INFO"

        return cls(
            level=level,
            format=log_format,
            file=file,
            subsystem_levels=subsystem_levels,
            explicit_subsystems=frozenset(explicit),
            colorize=colorize,
        )

    def get_level(self, logger_name: str) -> int:
        """Get the effective log level for a logger.

        Args:
            logger_name: Full logger name (e.g., "rheojax.models.maxwell")

        Returns:
            Logging level as integer.
        """
        # Check for exact match first
        if logger_name in self.subsystem_levels:
            return getattr(
                logging, self.subsystem_levels[logger_name].upper(), logging.INFO
            )

        # Check for parent matches (most specific first)
        parts = logger_name.split(".")
        for i in range(len(parts) - 1, 0, -1):
            parent = ".".join(parts[:i])
            if parent in self.subsystem_levels:
                return getattr(
                    logging, self.subsystem_levels[parent].upper(), logging.INFO
                )

        # Fall back to global level
        return getattr(logging, self.level.upper(), logging.INFO)


# Global configuration instance (protected by _config_lock)
_config: LogConfig | None = None
_configured: bool = False
_config_lock = threading.Lock()


def get_config() -> LogConfig:
    """Get the current logging configuration.

    Returns:
        Current LogConfig instance.
    """
    global _config
    with _config_lock:
        if _config is None:
            _config = LogConfig.from_env()
        return _config


def configure_logging(
    level: str | None = None,
    format: str | LogFormat | None = None,
    file: str | None = None,
    colorize: bool | None = None,
    **kwargs,
) -> LogConfig:
    """Configure the RheoJAX logging system.

    This function should be called once at application startup.
    Subsequent calls will reconfigure the logging system.

    Arguments left as ``None`` fall back to the ``RHEOJAX_LOG_*`` environment
    variables (see :meth:`LogConfig.from_env`), then to the built-in defaults;
    explicit arguments win over the environment.

    Args:
        level: Global log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format: Output format (standard, detailed, json, scientific)
        file: Path to log file (None: ``RHEOJAX_LOG_FILE`` or no file logging)
        colorize: Enable colored console output
        **kwargs: Additional LogConfig parameters

    Returns:
        The configured LogConfig instance.

    Example:
        >>> from rheojax.logging import configure_logging
        >>> configure_logging(level="DEBUG", file="rheojax.log")
    """
    global _config, _configured

    env = LogConfig.from_env()
    if "subsystem_levels" in kwargs:
        # Every key the caller passes is a user choice, even when its value
        # equals the built-in default.
        kwargs.setdefault("explicit_subsystems", frozenset(kwargs["subsystem_levels"]))
    else:
        kwargs["subsystem_levels"] = env.subsystem_levels
        kwargs.setdefault("explicit_subsystems", env.explicit_subsystems)

    # Create configuration (don't assign to _config yet — _apply_config may raise)
    _fmt = format if format is not None else env.format
    new_config = LogConfig(
        level=level if level is not None else env.level,
        format=LogFormat(_fmt.lower()) if isinstance(_fmt, str) else _fmt,
        file=Path(file) if file else env.file,
        colorize=colorize if colorize is not None else env.colorize,
        **kwargs,
    )

    # Apply configuration to logging system
    with _config_lock:
        _apply_config(new_config)
        _config = new_config
        _configured = True

    return new_config


def _apply_config(config: LogConfig) -> None:
    """Apply configuration to the Python logging system.

    Args:
        config: LogConfig instance to apply.
    """
    from rheojax.logging.formatters import get_formatter
    from rheojax.logging.handlers import create_handlers

    global_level = getattr(logging, config.level.upper(), logging.INFO)

    # Filtering is done on logger levels, not handler levels: a handler
    # threshold at the global level would drop subsystem overrides that are
    # more verbose than it (RHEOJAX_LOG_<SUBSYSTEM>=DEBUG with global INFO).
    # Records propagate to the handlers below without any ancestor-level check.
    root_logger = logging.getLogger("rheojax")
    root_logger.setLevel(global_level)

    # Build replacement handlers before touching the existing ones: if
    # construction fails (e.g. bad log file path), the current handlers stay
    # intact instead of already being removed, which would silently disable
    # logging.
    handlers = create_handlers(config)
    log_format = (
        config.format
        if isinstance(config.format, LogFormat)
        else LogFormat(config.format)
    )
    for handler in handlers:
        # Files never get ANSI escapes. Handler levels are left as created.
        colorize = config.colorize and not isinstance(handler, logging.FileHandler)
        handler.setFormatter(get_formatter(log_format, colorize=colorize))

    # Atomically swap: remove old handlers, add new ones, then close the old.
    old_handlers = list(root_logger.handlers)
    for h in old_handlers:
        root_logger.removeHandler(h)
    for handler in handlers:
        root_logger.addHandler(handler)
    for h in old_handlers:
        h.close()

    # Configure subsystem loggers. A built-in default level never lowers the
    # global threshold (it can only restrict it above INFO); a user-specified
    # level wins in either direction.
    for subsystem, level in config.subsystem_levels.items():
        sub_level = getattr(logging, level.upper(), logging.INFO)
        if subsystem not in config.explicit_subsystems:
            # Built-in defaults must not silence an explicit global DEBUG.
            sub_level = (
                global_level
                if global_level < logging.INFO
                else max(sub_level, global_level)
            )
        logging.getLogger(subsystem).setLevel(sub_level)

    # Prevent propagation to root logger
    root_logger.propagate = False


def is_configured() -> bool:
    """Check if logging has been explicitly configured.

    Returns:
        True if configure_logging() has been called.
    """
    return _configured


def reset_config() -> None:
    """Reset logging configuration to defaults.

    Primarily useful for testing.
    """
    global _config, _configured

    with _config_lock:
        _config = None
        _configured = False

        # Clear cached loggers to prevent stale adapters
        from rheojax.logging.logger import clear_logger_cache

        clear_logger_cache()

        # Reset root logger safely (uses the logging module's internal lock).
        # Kept under _config_lock so a concurrent configure_logging() can't
        # install handlers between the state reset above and this removal.
        root_logger = logging.getLogger("rheojax")
        for h in list(root_logger.handlers):
            root_logger.removeHandler(h)
            h.close()
        root_logger.setLevel(logging.WARNING)
        # Subsystem levels set by _apply_config would otherwise leak into the
        # next configuration (or test).
        for subsystem in DEFAULT_SUBSYSTEM_LEVELS:
            logging.getLogger(subsystem).setLevel(logging.NOTSET)
