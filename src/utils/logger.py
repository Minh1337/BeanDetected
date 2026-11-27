"""Unified logging utility with console and file handlers."""

import logging
from pathlib import Path
from typing import Optional

from .config import get_project_root


def get_logger(
    name: str,
    log_file: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Create or retrieve a configured logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is None:
        log_dir = get_project_root() / "results" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        target_log = log_dir / "project.log"
    else:
        target_log = Path(log_file)
        if not target_log.is_absolute():
            target_log = get_project_root() / "results" / "logs" / target_log
        target_log.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(target_log, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger
