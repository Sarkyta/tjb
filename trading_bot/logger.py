"""Настройка логирования: консоль + ротация файла.

Исправления прошлой версии: FileHandler создавался до существования каталога logs
(в старом коде директория log_dir не создавалась — падало на старте).
"""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config import CONFIG

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def get_logger(name: str = "trading_bot") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:  # не дублируем обработчики при повторных вызовах
        return logger

    level = logging.DEBUG if CONFIG.debug_mode else logging.INFO
    logger.setLevel(level)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(console)

    Path(CONFIG.log_dir).mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        Path(CONFIG.log_dir) / "trading_bot.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger


logger = get_logger()
