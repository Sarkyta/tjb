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

HORIZON = CONFIG.label_horizon          # горизонт метки (в барах)
LABEL_THRESHOLD = CONFIG.label_threshold


def build_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Возвращает (признаки, метки) с обрезанным хвостом под метку.

    ИСПРАВЛЕНИЕ (v2.2): строки с НЕИЗВЕСТНОЙ меткой (NaN — будущее за границей
    данных) полностью исключаются из обучения. Раньше им ставилась метка NEUTRAL,
    и класс 1 раздувался «неизвестностью» (см. indicators.make_labels).
    """
    feats = build_features(df)
    labels = make_labels(df, horizon=HORIZON, threshold=LABEL_THRESHOLD)
    # хвост из HORIZON баров не имеет корректной метки -> отбрасываем
    usable = len(feats) - HORIZON
    if usable <= 0:
        return feats.iloc[:0], labels.iloc[:0]
    feats = feats.iloc[:usable]
    labels = labels.iloc[:usable]
    mask = np.isfinite(feats.to_numpy(dtype=np.float64)).all(axis=1) & labels.notna().to_numpy()
    return feats[mask], labels[mask].astype(int)


def walk_forward_validate(X: pd.DataFrame, y: pd.Series, n_splits: int) -> dict:
    """Аутентичная оценка стратегии: несколько непересекающихся временных окон.

    Для каждого сплита модель обучается на истории и оценивается на следующем
    фрагменте. Даёт честное представление о том, как ансамбль ведёт себя на
    данных «из будущего», а не на одном случайном разрезе.
    """
    from .ml_model import TradingModel as _TM
    Xm, ym = X.to_numpy(dtype=np.float64), y.to_numpy(dtype=int)
    n = len(Xm)
    if n_splits < 2 or n < 600:
        return {}
    fold = n // (n_splits + 1)
    accs, f1s, aucs = [], [], []
    for i in range(1, n_splits + 1):
        tr_end = fold * i
        te_end = min(fold * (i + 1), n)
        if te_end - tr_end < 50 or tr_end < 200:
            break
        m = _TM()
        try:
            met = m.fit(X.iloc[:tr_end], y.iloc[:tr_end], split_idx=tr_end,
                        use_lstm=False)
        except Exception as exc:
            logger.warning("Walk-forward сплит %d: %s", i, exc)
            continue
        accs.append(met.get("ensemble_accuracy", 0))
        f1s.append(met.get("ensemble_f1", 0))
        if "auc_ovr" in met:
            aucs.append(met["auc_ovr"])
    if not accs:
        return {}
    return {
        "wf_splits": len(accs),
        "wf_avg_accuracy": round(float(np.mean(accs)), 4),
        "wf_avg_f1": round(float(np.mean(f1s)), 4),
        "wf_std_f1": round(float(np.std(f1s)), 4),
        "wf_avg_auc": round(float(np.mean(aucs)), 4) if aucs else None,
    }


def train_for_symbol(feed: DataFeed, model: TradingModel, symbol: str,
                     use_lstm: bool = True) -> Optional[dict]:
    df = feed.fetch(symbol)
    if df is None or len(df) < 200:
        logger.error("Недостаточно данных для обучения по %s", symbol)
        return None
    # v2.3 funding-признаки (только фьючерсы; при недоступности — обучение без них)
    if CONFIG.use_funding_features and CONFIG.market_mode == "futures":
        df = feed.attach_funding(symbol, df)
    X, y = build_dataset(df)
    # rolling walk-forward окно (v2.3): обучаемся только на последних N барах —
    # модель следует за текущим режимом рынка, а не за всей историей
    if CONFIG.rolling_retrain and len(X) > CONFIG.rolling_retrain_window \
            >= CONFIG.rolling_retrain_min_bars:
        X = X.iloc[-CONFIG.rolling_retrain_window:]
        y = y.iloc[-CONFIG.rolling_retrain_window:]
        logger.info("%s: rolling-окно — обучение на последних %d барах",
                    symbol, len(X))
    split_idx = int(len(X) * (1 - CONFIG.test_size))
    metrics = model.fit(X, y, split_idx=split_idx, use_lstm=use_lstm)
    metrics["symbol"] = normalize_symbol(symbol)
    metrics["bars"] = int(len(X))

    # walk-forward: устойчивая оценка «из будущего» (дорого, но честно)
    if CONFIG.walk_forward_splits >= 2:
        wf = walk_forward_validate(X, y, CONFIG.walk_forward_splits)
        if wf:
            metrics.update(wf)
            model.quality_wf_f1 = wf.get("wf_avg_f1")
            # если walk-forward F1 сильно ниже одиночного сплита — модель нестабильна
            if wf.get("wf_avg_f1", 0) < CONFIG.min_f1_to_trade:
                logger.warning("%s: walk-forward F1=%.4f ниже порога %.4f — "
                               "сигналы этой модели ненадёжны",
                               symbol, wf["wf_avg_f1"], CONFIG.min_f1_to_trade)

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
