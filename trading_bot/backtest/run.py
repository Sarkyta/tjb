"""CLI бэктеста: ``python -m trading_bot.backtest.run --symbol BTCUSDT --wfa``.

Использует ТУ ЖЕ стратегию и ТУ ЖЕ модель, что live-бот (requirement 3.2):
  * data — из DuckDB-кэша / AsyncDataFeed (или локального CSV для оффлайна);
  * strategy — factory из trading_bot.strategy по config/settings.yaml;
  * risk — trading_bot.risk.RiskManager (тот же класс).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from ..data.async_feed import AsyncDataFeed
from ..indicators import build_features
from ..ml_model import TradingModel
from ..settings import Settings, load_settings
from ..strategy.core import MLStrategy, make_strategy
from .engine import Backtester

logger = logging.getLogger("trading_bot")


def _load_history(settings: Settings, symbol: str, csv: str | None) -> pd.DataFrame:
    if csv:
        df = pd.read_csv(csv, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index, utc=True)
        return df
    feed = AsyncDataFeed(base_url="https://api.binance.com",
                         interval=settings.universe.interval,
                         store_path=Path(settings.storage.db_path))
    try:
        return asyncio.run(feed.fetch_history(symbol, bars=settings.universe.history_bars))
    finally:
        asyncio.run(feed.close())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest + Walk-Forward Analysis")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--settings", default=None, help="путь к YAML")
    parser.add_argument("--csv", default=None, help="оффлайн-источник OHLCV")
    parser.add_argument("--strategy", default=None, help="rsi_reversion | ml_ensemble")
    parser.add_argument("--wfa", action="store_true", help="режим walk-forward")
    parser.add_argument("--splits", type=int, default=4)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    settings: Settings = load_settings(args.settings)
    name = args.strategy or settings.strategy.name

    symbol = args.symbol.upper()
    df = _load_history(settings, symbol, args.csv)
    if df is None or len(df) < 400:
        logger.error("Недостаточно истории (%s баров) для бэктеста", 0 if df is None else len(df))
        return 2
    features = build_features(df)

    if name == "ml_ensemble":
        model = TradingModel()
        if not model.load():
            logger.error("Модель не найдена — сначала: python -m trading_bot.train")
            return 2
        strategy = MLStrategy(settings, model)
    else:
        strategy = make_strategy(name, settings)

    bt = Backtester(settings, strategy)
    if args.wfa and name == "ml_ensemble":
        from ..train import build_dataset

        def retrain_fn(df_tr: pd.DataFrame, _labels_unused: pd.Series):
            X, y = build_dataset(df_tr)
            m = TradingModel(feature_names=strategy.feature_names or None)
            split_idx = int(len(X) * (1 - settings.model.walk_forward_splits ** -1))
            m.fit(X, y, split_idx=max(200, split_idx), use_lstm=False)
            return MLStrategy(settings, m)

        from ..indicators import make_labels
        labels = make_labels(df, settings.strategy.label_horizon,
                             settings.strategy.label_threshold)
        result = bt.walk_forward(df, features, labels, n_splits=args.splits,
                                 retrain_fn=retrain_fn, train_min_bars=800)
    else:
        result = bt.run(df, features)

    report = {"symbol": symbol, "strategy": name, "mode": "wfa" if args.wfa else "single",
              "metrics": result.metrics, "wf_windows": result.wf_windows,
              "trades_count": len(result.trades)}
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    out = Path("data") / f"backtest_{symbol}_{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"report": report, "trades": result.trades},
                              ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    logger.info("Отчёт сохранён: %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
