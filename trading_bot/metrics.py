"""Метрики качества стратегии/предсказаний в реальном времени (ЭТАП 3.4).

Единый калькулятор для live-бота и бэктестера:

  * точность входа (win rate) — доля закрытых сделок с PnL > 0;
  * profit factor — сумма прибылей / сумма убытков;
  * max drawdown — по кривой equity (по закрытым сделкам);
  * средний удерживаемый бар, ожидание (avg pnl), Sharpe-like по сделкам;
  * метрики предсказания: accuracy/precision UP по «разрешённым» сигналам
    (signal resolution: сравнение направления входа с результатом через horizon).

Класс не использует глобальное состояние — экземпляр живёт вместе с ботом/бэктестом.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class PredictionRecord:
    """Запись о выданном сигнале до его разрешения (для метрик предсказания)."""

    ts: str
    symbol: str
    direction: str          # UP | DOWN
    confidence: float
    entry_price: float
    resolved: bool = False
    correct: Optional[bool] = None   # задан при resolution


@dataclass
class MetricsCalculator:
    """Инкрементальные метрики по закрытым сделкам + неразрешённые предсказания."""

    trades: list[dict[str, Any]] = field(default_factory=list)
    predictions: list[PredictionRecord] = field(default_factory=list)
    starting_balance: float = 1.0

    # ------------------------------------------------------------- records
    def record_trade(self, trade: dict[str, Any]) -> None:
        """Ожидает dict с ключами pnl/fees/reason/entry/exit/opened_at/closed_at."""
        if "pnl" not in trade:
            raise ValueError("trade must contain 'pnl'")
        self.trades.append(trade)

    def record_prediction(self, rec: PredictionRecord) -> None:
        self.predictions.append(rec)

    def resolve_prediction(self, index: int, exit_price: float,
                           horizon_bars: int = 1) -> None:
        """Разрешает предсказание: верно ли направление относительно цены входа."""
        rec = self.predictions[index]
        move = (exit_price - rec.entry_price) / rec.entry_price
        rec.correct = (move > 0) if rec.direction == "UP" else (move < 0)
        rec.resolved = True

    # ------------------------------------------------------------ metrics
    def win_rate(self) -> Optional[float]:
        if not self.trades:
            return None
        wins = sum(1 for t in self.trades if t["pnl"] > 0)
        return round(wins / len(self.trades), 4)

    def profit_factor(self) -> Optional[float]:
        gross_win = sum(t["pnl"] for t in self.trades if t["pnl"] > 0)
        gross_loss = abs(sum(t["pnl"] for t in self.trades if t["pnl"] <= 0))
        if gross_loss == 0:
            return None if gross_win == 0 else float("inf")
        return round(gross_win / gross_loss, 3)

    def max_drawdown_pct(self) -> float:
        peak = equity = self.starting_balance
        mdd = 0.0
        for t in self.trades:
            equity += t["pnl"]
            peak = max(peak, equity)
            if peak > 0:
                mdd = max(mdd, (peak - equity) / peak)
        return round(mdd * 100, 2)

    def expectancy(self) -> Optional[float]:
        if not self.trades:
            return None
        return round(sum(t["pnl"] for t in self.trades) / len(self.trades), 2)

    def sharpe_per_trade(self) -> Optional[float]:
        """Sharpe-like: mean/std по PnL закрытых сделок (порядок величины риска)."""
        pnls = [t["pnl"] for t in self.trades]
        if len(pnls) < 3:
            return None
        mean = sum(pnls) / len(pnls)
        var = sum((p - mean) ** 2 for p in pnls) / (len(pnls) - 1)
        std = math.sqrt(var)
        return round(mean / std, 3) if std > 0 else None

    def prediction_accuracy(self) -> Optional[float]:
        resolved = [p for p in self.predictions if p.resolved and p.correct is not None]
        if not resolved:
            return None
        return round(sum(1 for p in resolved if p.correct) / len(resolved), 4)

    def avg_confidence_of_correct(self) -> Optional[float]:
        ok = [p.confidence for p in self.predictions if p.resolved and p.correct]
        return round(sum(ok) / len(ok), 4) if ok else None

    # --------------------------------------------------------------- report
    def snapshot(self) -> dict[str, Any]:
        """Итог для логирования/EventBus/DuckDB — один вызов, все метрики."""
        return {
            "trades": len(self.trades),
            "win_rate": self.win_rate(),
            "profit_factor": self.profit_factor(),
            "max_drawdown_pct": self.max_drawdown_pct(),
            "expectancy": self.expectancy(),
            "sharpe_per_trade": self.sharpe_per_trade(),
            "pred_accuracy": self.prediction_accuracy(),
            "pred_resolved": sum(1 for p in self.predictions if p.resolved),
            "total_pnl": round(sum(t["pnl"] for t in self.trades), 2),
        }
