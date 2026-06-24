"""
Logging setup for Multi-Agent News Analyzer.
Provides structured logging with levels: DEBUG, INFO, WARNING, ERROR.
Also provides an in-memory recovery log for the UI.
"""

import logging
import os
from datetime import datetime
from utils.config import LOGS_DIR


def setup_logger(name: str, level: int = logging.DEBUG) -> logging.Logger:
    """Create and configure a logger with file and console handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter(
        "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(console_fmt)
    logger.addHandler(console_handler)

    # File handler
    log_file = os.path.join(LOGS_DIR, "system.log")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_fmt)
    logger.addHandler(file_handler)

    return logger


class RecoveryLog:
    """In-memory recovery log for the Streamlit UI.
    
    Stores structured log entries with types: INFO, WARNING, ACTION, SUCCESS, ERROR.
    """

    def __init__(self):
        self._entries: list[dict] = []

    def add(self, level: str, message: str, agent: str = ""):
        """Add a log entry."""
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "level": level.upper(),
            "agent": agent,
            "message": message,
        }
        self._entries.append(entry)

    def info(self, message: str, agent: str = ""):
        self.add("INFO", message, agent)

    def warning(self, message: str, agent: str = ""):
        self.add("WARNING", message, agent)

    def action(self, message: str, agent: str = ""):
        self.add("ACTION", message, agent)

    def success(self, message: str, agent: str = ""):
        self.add("SUCCESS", message, agent)

    def error(self, message: str, agent: str = ""):
        self.add("ERROR", message, agent)

    @property
    def entries(self) -> list[dict]:
        return self._entries.copy()

    def clear(self):
        self._entries.clear()

    def get_recovery_actions(self) -> list[str]:
        """Return only ACTION-level entries as strings."""
        return [
            f"[{e['agent']}] {e['message']}"
            for e in self._entries
            if e["level"] == "ACTION"
        ]
