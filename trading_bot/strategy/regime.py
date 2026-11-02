"""Фильтр режима рынка (ЭТАП 3.3).

Отключает входы в неблагоприятных фазах:

  * **флэт/шум**: ADX ниже порога — long-only статистика вырождается в подбрасывание;
  * **экстремальная волатильность**: ATR/Close выше потолка — стопы выбивает шумом,
    проскальзывание растёт;
  * **«мёртвый» рынок**: ATR/Close ниже пола — движение меньше издержек round-trip.

Все три проверки работают одинаково в бэктесте и live, потому что читают только
строки ``<= i`` переданного DataFrame (lookahead отсутствует по построению).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from ..settings import RegimeCfg

logger = logging.getLogger("trading_bot")


@dataclass(frozen=True)
class RegimeDecision:
    allowed: bool
    reason: str
    adx: Optional[float] = None
    atr_ratio: Optional[float] = None


class RegimeFilter:
    """Чистый предикат: можно ли открывать новую позицию на баре ``i``."""

    def __init__(self, cfg: RegimeCfg):
        self.cfg = cfg

    def evaluate(self, features: pd.DataFrame, i: int) -> RegimeDecision:
        if not self.cfg.enabled:
            return RegimeDecision(True, "filter disabled")
        row = features.iloc[i]
        adx_val: Optional[float] = None
        atr_ratio: Optional[float] = None
        try:
            adx_val = float(row.get("ADX"))
        except (TypeError, ValueError):
            adx_val = None
        try:
            atr_ratio = float(row.get("ATR_RATIO"))
        except (TypeError, ValueError):
            atr_ratio = None

        if adx_val is not None and adx_val == adx_val:  # NaN-safe
            if adx_val < self.cfg.adx_min:
                return RegimeDecision(False, f"ADX {adx_val:.1f} < {self.cfg.adx_min}",
                                      adx_val, atr_ratio)
        if atr_ratio is not None and atr_ratio == atr_ratio:
            if atr_ratio > self.cfg.atr_ratio_max:
                return RegimeDecision(False,
                                      f"ATR/Close {atr_ratio:.4f} > {self.cfg.atr_ratio_max}",
                                      adx_val, atr_ratio)
            if atr_ratio < self.cfg.atr_ratio_min:
                return RegimeDecision(False,
                                      f"ATR/Close {atr_ratio:.4f} < {self.cfg.atr_ratio_min}",
                                      adx_val, atr_ratio)
        return RegimeDecision(True, "trend regime ok", adx_val, atr_ratio)

    def allows_entry(self, df: pd.DataFrame, features: pd.DataFrame, i: int) -> bool:
        """Совместимый с вызовами стратегий булев предикат (+лог причины в DEBUG)."""
        decision = self.evaluate(features, i)
        if not decision.allowed:
            logger.debug("regime block @%s: %s", df.index[i], decision.reason)
        return decision.allowed
