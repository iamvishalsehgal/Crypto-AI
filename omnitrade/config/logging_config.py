"""
Logging configuration for the AI Crypto Trading Bot.

Provides a ``setup_logging`` function that wires up console and rotating-file
handlers with consistent formatting across the entire application.
"""

import logging
import os
from logging.handlers import RotatingFileHandler

# Guard against repeated re-initialisation.
_configured: bool = False
_configured_structured: bool = False
_configured_name: str = ""

# Directory where log files are written.
_LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "logs")

# Shared format string.
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(module)s:%(lineno)d | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Rotating-file limits.
_MAX_BYTES = 10 * 1024 * 1024  # 10 MB
_BACKUP_COUNT = 5


class StructuredFormatter(logging.Formatter):
    """Formatter that passes through structured records as-is (JSON).

    Detects records with ``extra={"structured": True}``.  Structured records
    output the message directly (the already-serialised JSON string) without
    any prefix wrapping.  All other records are formatted using the configured
    ``fmt`` / ``datefmt`` just like the standard :class:`logging.Formatter`.
    """

    def format(self, record: logging.LogRecord) -> str:
        if getattr(record, "structured", False):
            return record.getMessage()
        return super().format(record)


def setup_logging(
    name: str = "omnitrade",
    console_level: int | None = None,
    file_level: int = logging.DEBUG,
    log_dir: str | None = None,
    structured: bool = False,
) -> logging.Logger:
    """
    Configure and return a logger with console and rotating-file handlers.

    Args:
        name: Logger name (usually the package or module name).
        console_level: Minimum severity for the console handler.
            Defaults to INFO in dev, or the ``OMNITRADE_CONSOLE_LOG_LEVEL``
            env var (e.g. ``WARNING`` for production to avoid leaking trade
            details into container/CI stdout capture).
        file_level: Minimum severity for the file handler.
        log_dir: Directory for log files.  Defaults to ``<project_root>/logs``.

    Returns:
        A fully configured :class:`logging.Logger` instance.
    """
    global _configured, _configured_structured, _configured_name

    # Skip re-init if already configured with same name and structured mode
    if _configured and _configured_structured == structured and _configured_name == name:
        return logging.getLogger(name)

    log_dir = log_dir or _LOG_DIR
    os.makedirs(log_dir, exist_ok=True)

    if console_level is None:
        env_level = os.environ.get("OMNITRADE_CONSOLE_LOG_LEVEL", "")
        if env_level:
            console_level = getattr(logging, env_level.upper(), logging.INFO)
        else:
            console_level = logging.INFO

    logger = logging.getLogger(name)

    # Remove existing handlers to ensure consistent formatter application
    # (e.g. when get_logger() was called before setup_logging()).
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    logger.setLevel(logging.DEBUG)  # Let handlers decide what to emit.

    if structured:
        formatter = StructuredFormatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)
        console_formatter = StructuredFormatter(
            "%(asctime)s | %(levelname)-8s | %(message)s", datefmt=_DATE_FORMAT,
        )
    else:
        formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)
        console_formatter = formatter

    # --- Console handler ---
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # --- Rotating file handler ---
    log_file = os.path.join(log_dir, f"{name}.log")
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(file_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    _configured = True
    _configured_structured = structured
    _configured_name = name

    logger.debug("Logger '%s' initialised (console=%s, file=%s)", name, console_level, file_level)

    return logger
