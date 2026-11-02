"""Event-driven движок бэктеста (ЭТАП 3.2).

Гарантии честности:
  * вход/выход исполняются по **следующему** бару после сигнала (close_i -> open_{i+1}),
    как в реальности: сигнал формируется на закрытии свечи, ордер уходит позже;
  * комиссии (taker) и проскальзывание применяются к каждой ноге сделки;
  * SL/TP проверяются внутри бара по High/Low (консервативно: если в баре были
    и TP, и SL — засчитывается SL);
  * гэп сквозь стоп исполняется по цене открытия (худшей для позиции), а не по стопу;
  * риск-сайзинг — тот же :class:`trading_bot.risk.RiskManager`, что в live;
  * Walk-Forward Analysis: модель переобучается на расширяющемся train-окне,
    торгует только на следующем out-of-sample окне.

Стратегия инжектируется (:class:`trading_bot.strategy.core.Strategy`) — тот же код,
что исполняется вживую.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import pandas as pd

from ..metrics import PredictionRecord
from ..risk import RiskManager
from ..settings import Settings
from ..strategy.core import Strategy

logger = logging.getLogger("trading_bot")


@dataclass
class BTPosition:
    entry_price: float
    qty_base: float
    qty_usdt: float
    stop_loss: float
    take_profit: float
    opened_idx: int
    fee_paid: float


@dataclass
class BacktestResult:
    trades: list[dict[str, Any]] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    wf_windows: list[dict[str, Any]] = field(default_factory=list)


class Backtester:
    """Бар-за-баром симуляция поверх DataFrame OHLCV с единым RiskManager."""

    def __init__(self, settings: Settings, strategy: Strategy,
                 risk: Optional[RiskManager] = None):
        self.s = settings
        self.strategy = strategy
        # DI: риск-менеджер тот же класс, что в live; баланс старта — из конфига
        self.risk = risk or RiskManager(starting_balance=settings.execution.paper_balance,
                                        settings=settings)

    # ------------------------------------------------------------- engine
    def run(self, df: pd.DataFrame, features: pd.DataFrame,
            start_idx: int = 0, end_idx: Optional[int] = None) -> BacktestResult:
        """Симулирует стратегию на [start_idx, end_idx). Возвращает результат окна."""
        n = len(df)
        end_idx = min(end_idx if end_idx is not None else n, n - 1)
        pos: Optional[BTPosition] = None
        res = BacktestResult()
        res.equity_curve.append(self.risk.balance)

        for i in range(max(start_idx, self.strategy.warmup_bars()), end_idx):
            price_open = float(df["Open"].iloc[i])
            high, low = float(df["High"].iloc[i]), float(df["Low"].iloc[i])

            # -------- 1) внутрибаровые SL/TP по открытой позиции (консервативно: SL раньше TP)
            if pos is not None and low <= pos.stop_loss:
                exit_price = min(pos.stop_loss, price_open)  # гэп сквозь стоп -> худшая цена
                pos, trade = self._close(pos, exit_price, i, "stop_loss", df)
                res.trades.append(trade)
            elif pos is not None and high >= pos.take_profit:
                exit_price = max(pos.take_profit, price_open)
                pos, trade = self._close(pos, exit_price, i, "take_profit", df)
                res.trades.append(trade)

            # -------- 2) сигнал стратегии на ЗАКРЫТИИ предыдущего бара -> исполнение по open_i
            sig = self.strategy.signal_at(df, i - 1, features) if i > 0 else None
            if sig is not None and sig.action == "BUY" and pos is None:
                atr_val = self._atr(i - 1, features, df)
                params = self.risk.position_params("BT", price_open, atr_val, sig.confidence)
                if params is not None:
                    exec_price = price_open * (1 + self.s.risk.slippage)
                    fee = params["qty_usdt"] * self.s.risk.taker_fee
                    cost = params["qty_usdt"] + fee
                    if cost <= self.risk.balance:
                        self.risk.balance -= cost
                        pos = BTPosition(exec_price, params["qty_usdt"] / exec_price,
                                         params["qty_usdt"], params["stop_loss"],
                                         params["take_profit"], i, fee)
                        self.risk.metrics.record_prediction(PredictionRecord(
                            ts=str(df.index[i]), symbol="BT", direction="UP",
                            confidence=sig.confidence, entry_price=exec_price))
            elif sig is not None and sig.action == "EXIT" and pos is not None:
                exec_price = price_open * (1 - self.s.risk.slippage)
                pos, trade = self._close(pos, exec_price, i, f"signal:{sig.reason}", df)
                res.trades.append(trade)

            mark = (self.risk.balance if pos is None
                    else self.risk.balance + pos.qty_base * float(df["Close"].iloc[i]))
            res.equity_curve.append(mark)

        # принудительное закрытие хвоста позиции на последнем баре окна
        if pos is not None:
            last_close = float(df["Close"].iloc[max(end_idx - 1, 0)])
            pos, trade = self._close(pos, last_close, end_idx - 1, "end_of_window", df)
            res.trades.append(trade)

        res.metrics = self.risk.metrics.snapshot()
        logger.info("Бэктест окна [%d,%d): сделок=%d, метрики=%s",
                    start_idx, end_idx, len(res.trades), res.metrics)
        return res

    # ------------------------------------------------------------ helpers
    def _atr(self, i: int, features: pd.DataFrame, df: pd.DataFrame) -> float:
        try:
            return float(features["ATR_RATIO"].iloc[i]) * float(df["Close"].iloc[i])
        except (KeyError, IndexError, ValueError):
            return 0.0

    def _close(self, pos: BTPosition, price: float, idx: int, reason: str,
               df: pd.DataFrame) -> tuple[None, dict[str, Any]]:
        exec_price = price * (1 - self.s.risk.slippage)
        fee = pos.qty_base * exec_price * self.s.risk.taker_fee
        gross = (exec_price - pos.entry_price) * pos.qty_base
        pnl = gross - fee - pos.fee_paid
        # возмещаем вложение ровно один раз: cost входа уже списан при BUY,
        # здесь возвращаем qty_usdt и начисляем чистый PnL (см. исторический баг v2.0)
        self.risk.balance += pos.qty_usdt + pnl
        trade = {
            "symbol": "BT", "side": "LONG", "entry": pos.entry_price, "exit": exec_price,
            "qty_base": pos.qty_base, "gross": gross, "fees": fee + pos.fee_paid,
            "pnl": pnl, "reason": reason,
            "opened_at": str(df.index[pos.opened_idx]), "closed_at": str(df.index[idx]),
        }
        self.risk.metrics.record_trade(trade)
        if pnl < 0:
            self.risk.consecutive_losses += 1
        else:
            self.risk.consecutive_losses = 0
        return None, trade

    # ------------------------------------------------ walk-forward (3.2)
    def walk_forward(self, df: pd.DataFrame, features: pd.DataFrame,
                     labels: pd.Series, n_splits: int,
                     retrain_fn: Callable[[pd.DataFrame, pd.Series], Strategy],
                     train_min_bars: int = 800) -> BacktestResult:
        """Walk-Forward Analysis: retrain на истории, торговля строго на OOS-окне.

        :param retrain_fn: фабрика ``(df_train, labels_train) -> Strategy`` —
            вызывающий код решает, КАК обучать (live-модель = та же TradingModel).
        """
        total = len(df)
        if n_splits < 2:
            raise ValueError("walk_forward требует n_splits >= 2")
        window = (total - train_min_bars) // n_splits
        if window < 50:
            raise ValueError(f"истории не хватает для WFA: окно {window} баров")
        combined = BacktestResult()
        balance = self.risk.balance
        for k in range(n_splits):
            tr_end = train_min_bars + k * window
            te_start, te_end = tr_end, min(tr_end + window, total)
            if te_end - te_start < 20:
                break
            logger.info("WFA сплит %d/%d: train=[0,%d) test=[%d,%d)",
                        k + 1, n_splits, tr_end, te_start, te_end)
            new_strategy = retrain_fn(df.iloc[:tr_end], labels.iloc[:tr_end])
            self.strategy = new_strategy          # DI: меняем стратегию, движок тот же
            self.risk = RiskManager(starting_balance=balance, settings=self.s)
            part = self.run(df, features, start_idx=max(te_start, self.strategy.warmup_bars()),
                            end_idx=te_end)
            combined.trades.extend(part.trades)
            combined.equity_curve.extend(part.equity_curve[1:])
            combined.wf_windows.append({"split": k + 1, "test_start": str(df.index[te_start]),
                                        "test_end": str(df.index[te_end - 1]),
                                        "trades": len(part.trades), **part.metrics})
            balance = self.risk.balance
        combined.metrics = self.risk.metrics.snapshot()
        return combined
