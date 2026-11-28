"""Central logging configuration.

The application writes to both the terminal and a rotating local log file.
Log entries must never include secrets, credentials, or uploaded file contents.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from app.config import APP_LOGGER_NAME, LOG_FILE, LOG_LEVEL, LOGS_DIR

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _coerce_level(level: int | str) -> int:
    if isinstance(level, int):
        return level
    resolved = logging.getLevelName(str(level).upper())
    return resolved if isinstance(resolved, int) else logging.INFO


def configure_logging(level: int | str = LOG_LEVEL) -> logging.Logger:
    """Configure the application logger once and return it.

    Repeated calls (for example, during Streamlit reruns) are safe and do not
    add duplicate handlers.
    """
    logger = logging.getLogger(APP_LOGGER_NAME)
    logger.setLevel(_coerce_level(level))
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes=1_048_576,
            backupCount=3,
            encoding="utf-8",
        )
    except OSError:
        logger.warning("File logging is unavailable; continuing with console logging only.")
    else:
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger under the shared application logger."""
    suffix = f".{name}" if name else ""
    return logging.getLogger(f"{APP_LOGGER_NAME}{suffix}")
