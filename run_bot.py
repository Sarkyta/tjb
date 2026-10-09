#!/usr/bin/env python3
"""Точка входа торгового бота v2.

Запуск:
    python run_bot.py            # непрерывный цикл (paper по умолчанию)
    python run_bot.py --once     # один цикл (для проверки / cron)
    python -m trading_bot.train  # только обучение модели
"""
from __future__ import annotations

import asyncio
import sys

from trading_bot.bot import main

if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except KeyboardInterrupt:
        print("\nПрервано пользователем")
        sys.exit(130)
