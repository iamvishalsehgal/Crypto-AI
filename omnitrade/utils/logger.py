"""
Convenience wrapper around the project logging configuration.

Usage::

    from omnitrade.utils.logger import get_logger, get_structured_logger

    logger = get_logger(__name__)
    logger.info("Starting data collection")

    slog = get_structured_logger(__name__)
    slog.log_event("trade_filled", symbol="TSLA", side="buy", pnl=42.50)
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from omnitrade.config.logging_config import setup_logging


def get_logger(name: str = "omnitrade") -> logging.Logger:
    """
    Return a configured logger for the given *name*.

    On the first call the root project logger is initialised via
    :func:`omnitrade.config.logging_config.setup_logging`.  Subsequent calls
    return child loggers that inherit the same handlers.

    Args:
        name: Dot-delimited logger name, typically ``__name__``.

    Returns:
        A ready-to-use :class:`logging.Logger`.
    """
    # Ensure the root project logger is set up once.
    setup_logging()

    return logging.getLogger(name)


class StructuredLogger:
    """
    Logger that emits JSON-serialisable structured log records.

    Wraps a :class:`logging.Logger` instance.  Every record is written with
    ``extra={"structured": True}`` so that the :class:`StructuredFormatter`
    passes the JSON string through without prefix wrapping.
    """

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def log_event(self, event: str, **kwargs: Any) -> None:
        """Log a named event with optional key-value context."""
        record: dict[str, Any] = {
            "type": "event",
            "event": event,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        record.update(kwargs)
        self._logger.info(json.dumps(record, default=str), extra={"structured": True})

    def log_metric(
        self, name: str, value: float, tags: Optional[Dict[str, str]] = None
    ) -> None:
        """Log a numeric metric for dashboards / monitoring."""
        record: dict[str, Any] = {
            "type": "metric",
            "name": name,
            "value": value,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if tags:
            record["tags"] = tags
        self._logger.info(json.dumps(record, default=str), extra={"structured": True})

    def log_timing(self, name: str, duration_ms: float, **tags: str) -> None:
        """Log a timing / latency measurement."""
        record: dict[str, Any] = {
            "type": "timing",
            "name": name,
            "duration_ms": duration_ms,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        record.update(tags)
        self._logger.info(json.dumps(record, default=str), extra={"structured": True})


def get_structured_logger(name: str) -> StructuredLogger:
    """
    Return a :class:`StructuredLogger` for the given *name*.

    The underlying :class:`logging.Logger` is initialised via
    :func:`omnitrade.config.logging_config.setup_logging` with structured
    formatting enabled so JSON lines are written cleanly (no prefix wrapping).
    Call this *before* :func:`get_logger` if you want the structured formatter
    to be active for the first handler setup.

    Args:
        name: Dot-delimited logger name, typically ``__name__``.

    Returns:
        A :class:`StructuredLogger` instance.
    """
    setup_logging(structured=True)
    return StructuredLogger(logging.getLogger(name))


def export_metrics(metrics_dict: Dict[str, float], filepath: Path) -> None:
    """
    Dump a metrics dictionary as JSON lines to *filepath*.

    Each line is a JSON object with ``{"name": ..., "value": ..., "timestamp": ...}``.
    Useful for CI pipeline ingestion or external dashboards.

    Args:
        metrics_dict: Flat mapping of metric names to numeric values.
        filepath: Destination file path (created / overwritten).
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    with open(filepath, "w") as f:
        for name, value in metrics_dict.items():
            f.write(json.dumps({"name": name, "value": value, "timestamp": timestamp}) + "\n")
