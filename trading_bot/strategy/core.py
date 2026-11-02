"""Стратегии с единым интерфейсом для live и бэктеста (ЭТАПЫ 2.3, 3.x).

Принцип: **один и тот же код** генерирует сигналы в бэктестере и в живом цикле.
Стратегия — чистая функция над историческими барами: на баре ``i`` она видит
исключительно ``df.iloc[:i+1]`` (без lookahead по построению).

Реализации:
  * :class:`MLStrategy`   — ансамбль-модель (обёртка над TradingModel.predict_latest);
  * :class:`RSIStrategy`  — простой реверс-вход (базовая линия / тесты бэктестера);
  * :func:`make_strategy` — фабрика с dependency injection (DI) по имени из YAML.

Фильтр режима рынка (:class:`RegimeFilter`, ЭТАП 3.3) применяется внутри стратегий
и одинаков в бэктесте и live.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Protocol

import pandas as pd

from ..settings import Settings
from .regime import RegimeFilter

logger = logging.getLogger("trading_bot")


@dataclass(frozen=True)
class Signal:
    """Торговый сигнал на закрытии бара ``bar_ts``."""

    action: str                 # "BUY" | "EXIT" | "HOLD"
    confidence: float           # 0..1
    bar_ts: pd.Timestamp
    reason: str = ""

    @staticmethod
    def hold(bar_ts: pd.Timestamp, reason: str = "") -> "Signal":
        return Signal("HOLD", 0.0, bar_ts, reason)


class ModelLike(Protocol):
    """DI-интерфейс модели: стратегия не знает про sklearn/xgboost напрямую."""

    trained: bool

    def predict_latest(self, features: pd.DataFrame) -> dict:
        ...


class Strategy(ABC):
    """Базовый класс стратегии. Никогда не хранит состояние рынка — только параметры."""

    name: str = "base"

    def __init__(self, settings: Settings, regime: Optional[RegimeFilter] = None):
        self.s = settings
        self.regime = regime or RegimeFilter(settings.regime)

    @abstractmethod
    def signal_at(self, df: pd.DataFrame, i: int, features: pd.DataFrame) -> Signal:
        """Сигнал на баре ``i``; в распоряжении только данные до ``i`` включительно."""

    def warmup_bars(self) -> int:
        """Минимальная история для корректных индикаторов (EMA200 + запас)."""
        return max(250, self.s.indicators.ema_spans[-1] + 50)


class RSIStrategy(Strategy):
    """Оверб/oversold реверс: BUY при RSI < low, EXIT при RSI > high или по стопу вне стратегии.

    Служит базовой линией бэктестера: позволяет валидировать механику движка
    (комиссии/проскальзывание/WFA) без зависимости от ML-модели.
    """

    name = "rsi_reversion"

    def __init__(self, settings: Settings, rsi_low: float = 30.0, rsi_high: float = 60.0,
                 regime: Optional[RegimeFilter] = None):
        super().__init__(settings, regime)
        self.rsi_low = rsi_low
        self.rsi_high = rsi_high

    def signal_at(self, df: pd.DataFrame, i: int, features: pd.DataFrame) -> Signal:
        ts = df.index[i]
        try:
            rsi_now = float(features["RSI"].iloc[i])
        except (KeyError, IndexError, ValueError):
            return Signal.hold(ts, "no RSI")
        if not self.regime.allows_entry(df, features, i):
            return Signal.hold(ts, "regime block")
        if rsi_now <= self.rsi_low:
            return Signal("BUY", min(1.0, (self.rsi_low - rsi_now) / 30 + 0.5), ts,
                          f"RSI={rsi_now:.1f} oversold")
        if rsi_now >= self.rsi_high:
            return Signal("EXIT", 1.0, ts, f"RSI={rsi_now:.1f} exit zone")
        return Signal.hold(ts)


class MLStrategy(Strategy):
    """Вход по вероятности ансамбля UP; выход по обратному сигналу DOWN.

    Модель инжектируется через конструктор (DI) — live-бот подставляет обученную
    TradingModel, бэктестер — ту же модель, обученную на train-окне сплита WFA.
    """

    name = "ml_ensemble"

    def __init__(self, settings: Settings, model: ModelLike,
                 regime: Optional[RegimeFilter] = None):
        super().__init__(settings, regime)
        self.model = model

    def signal_at(self, df: pd.DataFrame, i: int, features: pd.DataFrame) -> Signal:
        ts = df.index[i]
        if not getattr(self.model, "trained", False):
            return Signal.hold(ts, "model untrained")
        if not self.regime.allows_entry(df, features, i):
            return Signal.hold(ts, "regime block")
        feats_i = features.iloc[: i + 1].dropna()
        if feats_i.empty:
            return Signal.hold(ts, "insufficient features")
        try:
            sig = self.model.predict_latest(feats_i)
        except Exception as exc:  # модель не должна ронять ни цикл, ни бэктест
            logger.exception("predict_latest failed at %s: %s", ts, exc)
            return Signal.hold(ts, f"model error: {exc}")
        conf = float(sig.get("confidence", 0.0))
        cls = sig.get("predicted_class", "NEUTRAL")
        thr = self.s.strategy.signal_threshold
        if conf < thr:
            return Signal.hold(ts, f"conf {conf:.2f} < {thr}")
        # фильтр «эдж поверх издержек»: ожидаемое движение должно перекрывать round-trip
        if self.s.strategy.min_edge_over_costs:
            expected = float(sig.get("expected_move", float("nan")))
            costs = 2 * self.s.risk.taker_fee + self.s.risk.slippage
            if expected == expected and expected <= costs:  # NaN-safe
                return Signal.hold(ts, f"edge {expected:.4f} <= costs {costs:.4f}")
        if cls == "UP":
            return Signal("BUY", conf, ts, "ML UP")
        if cls == "DOWN":
            return Signal("EXIT", conf, ts, "ML DOWN")
        return Signal.hold(ts, "neutral")


def make_strategy(name: str, settings: Settings,
                  model: Optional[ModelLike] = None) -> Strategy:
    """Фабрика стратегий (dependency injection по конфигу YAML)."""
    if name == "ml_ensemble":
        if model is None:
            raise ValueError("MLStrategy требует model (DI)")
        return MLStrategy(settings, model)
    if name == "rsi_reversion":
        return RSIStrategy(settings)
    raise ValueError(f"Неизвестная стратегия: {name!r}")
