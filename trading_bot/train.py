"""Подготовка датасета и обучение модели без утечек данных.

Исправления прошлой версии:
  * метки строятся по будущим барам, и последние `horizon` баров ИСКЛЮЧАЮТСЯ из обучения
    (в старом коде они попадали в выборку — lookahead bias);
  * train/test разделение строго хронологическое (без случайного shuffle);
  *_scaler fit только на train (см. ml_model.TradingModel.fit).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import CONFIG
from .data_feed import DataFeed, normalize_symbol
from .indicators import build_features, make_labels
from .logger import logger
from .ml_model import TradingModel

HORIZON = 3          # горизонт метки (в барах)
LABEL_THRESHOLD = 0.004


def build_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Возвращает (признаки, метки) с обрезанным хвостом под метку."""
    feats = build_features(df)
    labels = make_labels(df, horizon=HORIZON, threshold=LABEL_THRESHOLD)
    # хвост из HORIZON баров не имеет корректной метки -> отбрасываем
    usable = len(feats) - HORIZON
    feats = feats.iloc[:usable]
    labels = labels.iloc[:usable]
    mask = np.isfinite(feats.to_numpy(dtype=np.float64)).all(axis=1)
    return feats[mask], labels[mask]


def train_for_symbol(feed: DataFeed, model: TradingModel, symbol: str,
                     use_lstm: bool = True) -> Optional[dict]:
    df = feed.fetch(symbol)
    if df is None or len(df) < 200:
        logger.error("Недостаточно данных для обучения по %s", symbol)
        return None
    X, y = build_dataset(df)
    split_idx = int(len(X) * (1 - CONFIG.test_size))
    metrics = model.fit(X, y, split_idx=split_idx, use_lstm=use_lstm)
    metrics["symbol"] = normalize_symbol(symbol)
    metrics["bars"] = int(len(X))
    logger.info("%s: метрики валидации %s", symbol,
                {k: v for k, v in metrics.items() if k != "per_class_f1"})
    return metrics


def save_metrics(metrics: dict) -> None:
    path = Path(CONFIG.data_dir) / f"metrics_{metrics['symbol']}.json"
    payload = dict(metrics, saved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    feed = DataFeed()
    primary = normalize_symbol(CONFIG.symbols[0])
    logger.info("Обучение основной модели по %s ...", primary)
    model = TradingModel()
    m = train_for_symbol(feed, model, primary, use_lstm=True)
    if m:
        save_metrics(m)
        model.save()
        last_df = feed.fetch(primary)
        feats = build_features(last_df).dropna()
        sig = model.predict_latest(feats)
        logger.info("Сигнал по последнему бару: %s", sig)
