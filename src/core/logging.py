"""
Logging module for configuring application logging.

Module contains:
- setup_logging(): function to initialize logging handlers for DEBUG, INFO, and ERROR levels
  with rotating file handlers and proper formatting
"""

import logging
from pathlib import Path
from logging.handlers import RotatingFileHandler

NOISY_LOGGERS = [
   "httpx",
   "httpcore",
    "urllib3",
   "sentence_transformers"
]

def setup_logging(log_dir: Path) -> None:
    """
    Configures the root logger with multiple file handlers.
    
    Sets up three logging handlers:
    - DEBUG handler: writes to debug.log with file rotation (max 1MB, 1 backup)
    - INFO handler: writes to app.log with all INFO+ level messages
    - ERROR handler: writes to error.log with ERROR+ level messages only
    
    Each handler uses consistent formatting with timestamp, logger name, level, and message.
    Logger level is set to DEBUG to capture all messages.
    
    Note:
        - If handlers already exist, function returns early to prevent duplicate handlers
        - All handlers use UTF-8 encoding
        - Thread-safe for multiple invocations
    """
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    if root.handlers:
        return

    log_dir.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
    )

    # DEBUG (с ротацией)
    debug_handler = RotatingFileHandler(
        log_dir / "debug.log",
        maxBytes=1_000_000,
        backupCount=1,
        encoding="utf-8"
    )
    debug_handler.setLevel(logging.DEBUG)
    debug_handler.setFormatter(formatter)

    # INFO+
    info_handler = RotatingFileHandler(
        log_dir / "app.log",
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8"
    )
    info_handler.setLevel(logging.INFO)
    info_handler.setFormatter(formatter)

    # ERROR+
    error_handler = RotatingFileHandler(
        log_dir / "error.log",
        maxBytes=1_000_000,
        backupCount=5,
        encoding="utf-8"
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)

    root.addHandler(debug_handler)
    root.addHandler(info_handler)
    root.addHandler(error_handler)

   

    
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.CRITICAL)


def inspect_logger(logger_name: str = "root") -> None:
    """
    Prints full diagnostic info about a logger.
    Useful for debugging logging configuration.
    """
    logger = logging.getLogger(logger_name)

    print("=== LOGGER ===")
    print("name:", logger.name)
    print("level:", logging.getLevelName(logger.level))
    print("effective:", logging.getLevelName(logger.getEffectiveLevel()))
    print("disabled:", logger.disabled)
    print("handlers:", len(logger.handlers))
    print("filters:", len(logger.filters))
    print("hasHandlers:", logger.hasHandlers())

    for i, h in enumerate(logger.handlers):
        print(f"\n--- HANDLER {i} ---")
        print("type:", type(h))
        print("level:", logging.getLevelName(h.level))
        print("format:", getattr(h.formatter, "_fmt", None))    
