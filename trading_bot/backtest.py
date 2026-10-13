"""Event-driven backtester v2.3 — честная проверка стратегии на истории.

Архитектура: скользящее (walk-forward rolling) переобучение + бар-за-баром
симуляция с реалистичными издержками. Ключевые свойства:

  * НЕТ LOOKAHEAD: модель на баре t обучается только на данных <= t-horizon-1
    (метки последних `horizon` баров физически неизвестны в момент решения);
    инференс по фичам бара t; вход по OPEN бара t+1 (решение принимается после
    закрытия t, исполняется на следующем баре).
  * Выходы внутри бара проверяются по High/Low консервативно: если SL и TP
    оба «задеты» в одном баре — сначала срабатывает стоп (худший случай).
  * Издержки: комиссия (maker для лимитных тейков/входов, taker для стопов),
    проскальзывание, для шортов — периодический funding (упрощённо: раз в 6 баров).
  * Переобучение каждые `retrain_bars` баров на скользящем окне (model champion:
    новая модель принимает решение о сигналах, старая не «подглядывает»).
  * Метрики: total return, CAGR-like, Sharpe (по барам), max drawdown, win rate,
    profit factor, expectancy, сравнение с buy&hold.

Использование:
    python -m trading_bot.backtest                      # по CONFIG.symbols
    python -m trading_bot.backtest --symbols BTCUSDT --interval 4h --days 730
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import CONFIG
from .data_feed import DataFeed, normalize_symbol
from .indicators import build_features, make_labels
from .logger import logger
from .ml_model import TradingModel


# ---------------------------------------------------------------- positions
@dataclass
class BTPosition:
    symbol: str
    side: str                    # LONG | SHORT
    entry_price: float
    qty_base: float
    stop_loss: float
    take_profit: float
    extreme_price: float = 0.0   # highest для лонга / lowest для шорта (трейлинг)
    opened_bar: int = 0
    fee_paid: float = 0.0

    def gross_pnl(self, price: float) -> float:
        d = price - self.entry_price if self.side == "LONG" else self.entry_price - price
        return d * self.qty_base


@dataclass
class BTResult:
    symbol: str
    trades: list[dict] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    bars: int = 0
    signals: int = 0
    retraining_events: int = 0


def _apply_exit_rules(pos: BTPosition, bar: pd.Series, atr_val: float,
                      balance: float) -> tuple[Optional[str], float]:
    """Консервативный порядок проверок внутри бара: стоп всегда раньше тейка."""
    hi, lo = float(bar["High"]), float(bar["Low"])
    costs_pct = 2 * CONFIG.taker_fee + CONFIG.slippage
    if pos.side == "LONG":
        pos.extreme_price = max(pos.extreme_price, hi)
        if CONFIG.trailing_stop and atr_val > 0:
            new_sl = pos.extreme_price - CONFIG.trailing_atr_mult * atr_val
            be = pos.entry_price * (1 + 2 * CONFIG.taker_fee)
            if pos.extreme_price >= be + atr_val:
                new_sl = max(new_sl, be)
            if new_sl > pos.stop_loss:
                pos.stop_loss = new_sl
        if lo <= pos.stop_loss:
            return "stop_loss", pos.stop_loss
        eff_tp = pos.take_profit * (1 + costs_pct)
        if hi >= eff_tp:
            return "take_profit", eff_tp
    else:
        pos.extreme_price = min(pos.extreme_price if pos.extreme_price > 0 else lo, lo)
        if CONFIG.trailing_stop and atr_val > 0:
            new_sl = pos.extreme_price + CONFIG.trailing_atr_mult * atr_val
            be = pos.entry_price * (1 - 2 * CONFIG.taker_fee)
            if pos.extreme_price <= be - atr_val:
                new_sl = min(new_sl, be)
            if new_sl < pos.stop_loss:
                pos.stop_loss = new_sl
        if hi >= pos.stop_loss:
            return "stop_loss", pos.stop_loss
        eff_tp = pos.take_profit * (1 - costs_pct)
        if lo <= eff_tp:
            return "take_profit", eff_tp
    return None, 0.0


def run_backtest(symbol: str, df: pd.DataFrame, initial_balance: Optional[float] = None,
                 train_window: Optional[int] = None, retrain_bars: Optional[int] = None,
                 warmup: Optional[int] = None, use_lstm: bool = False) -> BTResult:
    """Бар-за-баром симуляция одной стратегии на одной паре.

    Логика входа идентична боевому циклу bot.py (порог уверенности, margin, ADX-режим,
    edge-over-costs, риск-сайзинг, SL/TP/трейлинг/time-stop/кулдаун) — поэтому
    результат бэктеста переносится в paper/live без сюрпризов.
    """
    symbol = normalize_symbol(symbol)
    balance = float(initial_balance or CONFIG.bt_initial_balance)
    train_window = int(train_window or CONFIG.bt_train_window)
    retrain_bars = int(retrain_bars or CONFIG.bt_retrain_bars)
    warmup = int(warmup or CONFIG.bt_warmup_bars)
    res = BTResult(symbol=symbol)

    feats_all = build_features(df)
    labels_all = make_labels(df, horizon=CONFIG.label_horizon,
                             threshold=CONFIG.label_threshold)
    n = len(df)
    if n < warmup + CONFIG.label_horizon + 200:
        raise ValueError(f"{symbol}: недостаточно баров для бэктеста ({n} < {warmup + 200})")

    model: Optional[TradingModel] = None
    last_train_end = -10**9
    position: Optional[BTPosition] = None
    cooldown = 0
    consec_losses = 0
    daily_pnl = 0.0
    cur_day = None
    day_start_balance = balance
    pending_entry: Optional[dict] = None   # сигнал бара t -> исполнение на open t+1
    fees_total = 0.0
    funding_total = 0.0

    def train_up_to(end_excl: int) -> Optional[TradingModel]:
        """Walk-forward: обучение строго на данных до end_excl (метки урезаются на horizon)."""
        usable = end_excl - CONFIG.label_horizon
        start = max(0, usable - train_window)
        if usable - start < 400:
            return None
        Xw = feats_all.iloc[start:usable].dropna()
        yw = labels_all.iloc[start:usable]
        common = Xw.index.intersection(yw.dropna().index)
        Xw, yw = Xw.loc[common], yw.loc[common].astype(int)
        if len(Xw) < 400 or yw.nunique() < 2:
            return None
        split = int(len(Xw) * (1 - CONFIG.test_size))
        m = TradingModel()
        try:
            m.fit(Xw.reset_index(drop=True), yw.reset_index(drop=True),
                  split_idx=split, use_lstm=use_lstm)
        except Exception as exc:
            logger.warning("BT %s: переобучение не удалось: %s", symbol, exc)
            return None
        return m

    for i in range(warmup, n):
        bar = df.iloc[i]
        ts = df.index[i]
        # --- новый день: сброс дневного PnL (как в RiskManager._roll_day)
        d = ts.date()
        if d != cur_day:
            cur_day, daily_pnl, day_start_balance = d, 0.0, balance

        # --- 1. ИСПОЛНЕНИЕ отложенного входа по OPEN текущего бара
        if pending_entry is not None and position is None:
            pe = pending_entry
            pending_entry = None
            o = float(bar["Open"])
            slip = CONFIG.slippage
            if pe["side"] == "LONG":
                exec_price = o * (1 + slip)
                fee_rate = CONFIG.maker_fee if CONFIG.order_type == "LIMIT" else CONFIG.taker_fee
            else:
                exec_price = o * (1 - slip)
                fee_rate = CONFIG.maker_fee if CONFIG.order_type == "LIMIT" else CONFIG.taker_fee
            qty_base = pe["qty_usdt"] / exec_price
            fee = pe["qty_usdt"] * fee_rate
            if fee > balance:
                continue
            balance -= fee
            fees_total += fee
            position = BTPosition(symbol=symbol, side=pe["side"], entry_price=exec_price,
                                  qty_base=qty_base, stop_loss=pe["stop_loss"],
                                  take_profit=pe["take_profit"], extreme_price=exec_price,
                                  opened_bar=i, fee_paid=fee)

        # --- 2. управление открытой позицией (стопы/тейки/трейлинг/time-stop)
        if position is not None:
            atr_row = feats_all["ATR_RATIO"].iloc[i] if "ATR_RATIO" in feats_all else np.nan
            atr_val = float(atr_row) * float(bar["Close"]) if np.isfinite(atr_row) else 0.0
            reason, exit_price = _apply_exit_rules(position, bar, atr_val, balance)
            hold_bars = i - position.opened_bar
            if not reason and CONFIG.max_hold_hours:
                bars_per_hour = {"1m": 60, "5m": 12, "15m": 4, "30m": 2, "1h": 1, "2h": 0.5,
                                 "4h": 0.25, "6h": 1/6, "8h": 0.125, "12h": 1/12,
                                 "1d": 1/24, "1w": 1/168}.get(CONFIG.interval, 1)
                if hold_bars / max(bars_per_hour, 1e-9) > CONFIG.max_hold_hours:
                    pnl_now = position.gross_pnl(float(bar["Close"]))
                    if pnl_now <= 0:
                        reason, exit_price = "time_stop", float(bar["Close"])
            # funding для шортов/лонгов (futures): каждые ~6 баров по 4h = 8h
            if CONFIG.market_mode == "futures" and hold_bars > 0 and hold_bars % 6 == 0:
                fr_col = df["FUTURES_FUNDING"].iloc[i] if "FUTURES_FUNDING" in df.columns else 0.0
                fr = float(fr_col) if np.isfinite(fr_col) else 0.0
                f_cost = -fr * position.qty_base * float(bar["Close"]) \
                    if position.side == "SHORT" else fr * position.qty_base * float(bar["Close"])
                balance -= f_cost
                funding_total += abs(f_cost)
            if reason:
                slip = CONFIG.slippage
                if (position.side == "LONG" and reason == "stop_loss") or \
                   (position.side == "SHORT" and reason == "stop_loss"):
                    px = exit_price * (1 - slip) if position.side == "LONG" else exit_price * (1 + slip)
                    fee_rate = CONFIG.taker_fee          # стоп исполняется как market/taker
                else:
                    px = exit_price
                    fee_rate = CONFIG.maker_fee if CONFIG.order_type == "LIMIT" else CONFIG.taker_fee
                gross = position.gross_pnl(px)
                exit_fee = abs(gross + position.qty_base * position.entry_price) * fee_rate \
                    if position.side == "LONG" else abs(position.qty_base * px) * fee_rate
                pnl = gross - exit_fee - position.fee_paid
                balance += pnl
                fees_total += exit_fee
                daily_pnl += pnl
                res.trades.append({
                    "symbol": symbol, "side": position.side, "entry": position.entry_price,
                    "exit": px, "qty_base": position.qty_base, "pnl": pnl, "reason": reason,
                    "opened_at": str(df.index[position.opened_bar]), "closed_at": str(ts),
                    "hold_bars": hold_bars,
                })
                consec_losses = consec_losses + 1 if pnl < 0 else 0
                if consec_losses >= 3:
                    cooldown = CONFIG.cooldown_bars_after_loss
                    consec_losses = 0
                position = None

        # --- 3. сигнал по ЗАКРЫТОМУ бару i -> вход на баре i+1
        if model is None or (i - last_train_end) >= retrain_bars:
            new_m = train_up_to(i)
            if new_m is not None:
                # champion: не роняем качество внезапно — принимаем новую модель всегда,
                # но логируем деградацию (в проде гейт по F1 решит, торговать ли вообще)
                if model is not None and new_m.quality_f1 < model.quality_f1 - 0.02:
                    logger.info("BT %s bar %d: новая модель хуже (F1 %.3f -> %.3f)",
                                symbol, i, model.quality_f1, new_m.quality_f1)
                model = new_m
                res.retraining_events += 1
                last_train_end = i

        if model is not None and cooldown == 0 and position is None:
            row = feats_all.iloc[[i]].dropna()
            if not row.empty:
                sig_ok = True
                gate_f1 = model.quality_wf_f1 if (model.quality_wf_f1 and model.quality_wf_f1 > 0) \
                    else model.quality_f1
                if not gate_f1 or gate_f1 <= 0 or gate_f1 < CONFIG.min_f1_to_trade:
                    sig_ok = False
                if not model.quality_auc or model.quality_auc < CONFIG.min_auc_to_trade:
                    sig_ok = False
                if sig_ok:
                    try:
                        sig = model.predict_latest(row)
                    except Exception:
                        sig = None
                    if sig and sig["confidence"] >= CONFIG.signal_threshold \
                            and sig.get("margin", 1.0) >= CONFIG.min_margin_to_trade:
                        res.signals += 1
                        side = {"UP": "LONG", "DOWN": "SHORT"}.get(sig["predicted_class"])
                        adx_ok = True
                        if CONFIG.regime_filter and "ADX" in row:
                            adx_ok = float(row["ADX"].iloc[-1]) >= CONFIG.adx_min
                        if side and adx_ok:
                            if side == "SHORT" and not CONFIG.shorting_allowed \
                                    and CONFIG.market_mode != "futures":
                                side = None      # spot-шорт невозможен
                            if side:
                                close_px = float(bar["Close"])
                                atr_row = float(feats_all["ATR_RATIO"].iloc[i]) * close_px \
                                    if "ATR_RATIO" in feats_all else 0.0
                                stop_dist = CONFIG.atr_stop_mult * atr_row
                                # edge over costs
                                if CONFIG.min_edge_over_costs:
                                    costs_pct = 2 * CONFIG.taker_fee + CONFIG.slippage
                                    if close_px > 0 and \
                                            CONFIG.take_profit_rr * stop_dist / close_px < 2 * costs_pct:
                                        side = None
                                if side:
                                    conf_scale = min(1.0, max(0.0, (sig["confidence"]
                                                    - CONFIG.signal_threshold)
                                                    / (1.0 - CONFIG.signal_threshold))) * 0.5 + 0.5
                                    risk_amount = balance * CONFIG.risk_per_trade * conf_scale
                                    if consec_losses >= 2:
                                        risk_amount *= 0.5
                                    stop_pct = stop_dist / close_px if close_px > 0 else 1.0
                                    qty_usdt = min(risk_amount / stop_pct if stop_pct > 0 else 0.0,
                                                   balance * 0.5)
                                    if qty_usdt >= CONFIG.min_notional_usdt:
                                        if side == "LONG":
                                            sl, tp = close_px - stop_dist, \
                                                close_px + CONFIG.take_profit_rr * stop_dist
                                        else:
                                            sl, tp = close_px + stop_dist, \
                                                close_px - CONFIG.take_profit_rr * stop_dist
                                        pending_entry = {"side": side, "qty_usdt": qty_usdt,
                                                       "stop_loss": sl, "take_profit": tp}
        if cooldown > 0:
            cooldown -= 1

        res.equity_curve.append(balance)
        res.bars += 1

    # закрыть позицию на последнем баре
    if position is not None:
        px = float(df["Close"].iloc[-1])
        gross = position.gross_pnl(px)
        exit_fee = position.qty_base * px * CONFIG.taker_fee
        pnl = gross - exit_fee - position.fee_paid
        balance += pnl
        res.trades.append({"symbol": symbol, "side": position.side, "entry": position.entry_price,
                           "exit": px, "qty_base": position.qty_base, "pnl": pnl,
                           "reason": "end_of_test", "hold_bars": n - position.opened_bar,
                           "opened_at": str(df.index[position.opened_bar]),
                           "closed_at": str(df.index[-1])})
        res.equity_curve[-1] = balance

    return res


# ---------------------------------------------------------------- metrics
def compute_metrics(result: BTResult, df: pd.DataFrame, initial_balance: float) -> dict:
    eq = np.asarray(result.equity_curve, dtype=float)
    trades = result.trades
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    gross_win = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    peak = np.maximum.accumulate(eq) if len(eq) else np.array([initial_balance])
    dd = (peak - eq) / np.where(peak > 0, peak, 1.0)
    rets = np.diff(eq) / np.where(eq[:-1] > 0, eq[:-1], 1.0) if len(eq) > 1 else np.array([0.0])
    sharpe = float(np.mean(rets) / np.std(rets) * math.sqrt(365 * 24 / _bar_hours())) \
        if np.std(rets) > 1e-12 else 0.0
    bh_ret = float(df["Close"].iloc[-1] / df["Close"].iloc[max(1, len(df) - len(eq))] - 1.0) \
        if len(eq) else 0.0
    days = max(1.0, len(eq) * _bar_hours() / 24.0)
    cagr = (eq[-1] / initial_balance) ** (365.0 / days) - 1.0 if len(eq) and initial_balance > 0 else 0.0
    return {
        "symbol": result.symbol,
        "bars_tested": result.bars,
        "days": round(days, 1),
        "initial_balance": round(initial_balance, 2),
        "final_balance": round(float(eq[-1]) if len(eq) else initial_balance, 2),
        "total_return_pct": round((float(eq[-1]) / initial_balance - 1) * 100, 2) if len(eq) else 0.0,
        "cagr_pct": round(cagr * 100, 2),
        "sharpe_annualized": round(sharpe, 2),
        "max_drawdown_pct": round(float(dd.max()) * 100, 2) if len(eq) else 0.0,
        "trades": len(trades),
        "win_rate": round(len(wins) / len(trades), 4) if trades else None,
        "profit_factor": round(gross_win / gross_loss, 3) if gross_loss > 0 else None,
        "expectancy_per_trade": round(sum(t["pnl"] for t in trades) / len(trades), 2) if trades else 0.0,
        "avg_hold_bars": round(sum(t.get("hold_bars", 0) for t in trades) / len(trades), 1) if trades else 0.0,
        "long_trades": sum(1 for t in trades if t["side"] == "LONG"),
        "short_trades": sum(1 for t in trades if t["side"] == "SHORT"),
        "signals": result.signals,
        "retraining_events": result.retraining_events,
        "buy_and_hold_return_pct": round(bh_ret * 100, 2),
    }


def _bar_hours() -> float:
    return {"1m": 1/60, "5m": 1/12, "15m": 0.25, "30m": 0.5, "1h": 1, "2h": 2, "4h": 4,
            "6h": 6, "8h": 8, "12h": 12, "1d": 24, "1w": 168}.get(CONFIG.interval, 1)


# ---------------------------------------------------------------- CLI
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Walk-forward event-driven backtest")
    ap.add_argument("--symbols", default=",".join(CONFIG.symbols))
    ap.add_argument("--interval", default=CONFIG.interval)
    ap.add_argument("--days", type=int, default=730, help="глубина тестирования в днях")
    ap.add_argument("--balance", type=float, default=CONFIG.bt_initial_balance)
    ap.add_argument("--lstm", action="store_true", help="включить LSTM в переобучениях (медленно)")
    args = ap.parse_args(argv)

    import os
    os.environ["TB_INTERVAL"] = args.interval
    # CONFIG — синглтон, перечитаем интервал напрямую (только для теста)
    CONFIG.interval = args.interval
    feed = DataFeed()
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.days)
    report: dict = {"generated_at": end.isoformat(timespec="seconds"),
                    "interval": CONFIG.interval, "params": {
                        "signal_threshold": CONFIG.signal_threshold,
                        "min_f1_to_trade": CONFIG.min_f1_to_trade,
                        "label_horizon": CONFIG.label_horizon,
                        "risk_per_trade": CONFIG.risk_per_trade,
                        "order_type": CONFIG.order_type,
                        "market_mode": CONFIG.market_mode,
                        "allow_short": CONFIG.allow_short},
                    "per_symbol": {}, "aggregate": {}}
    all_trades: list[dict] = []
    for sym in [s.strip() for s in args.symbols.split(",") if s.strip()]:
        sym = normalize_symbol(sym)
        df = feed.fetch(sym, include_unclosed=False)
        if df is None or len(df) < 1000:
            logger.error("BT %s: недостаточно данных (%s баров)", sym, 0 if df is None else len(df))
            continue
        df_bt = df[(df.index >= start) & (df.index <= end)]
        if len(df_bt) < CONFIG.bt_warmup_bars + 400:
            df_bt = df.tail(max(len(df_bt) + 500, CONFIG.bt_warmup_bars + 1000))
        logger.info("BT %s: %d баров (%s .. %s)", sym, len(df_bt),
                    df_bt.index[0], df_bt.index[-1])
        r = run_backtest(sym, df_bt, initial_balance=args.balance, use_lstm=args.lstm)
        m = compute_metrics(r, df_bt, args.balance)
        report["per_symbol"][sym] = m
        all_trades.extend(r.trades)
        logger.info("BT %s: %+0.2f%% за %s дн., сделок=%s, WR=%s, PF=%s, MaxDD=%s%%",
                    sym, m["total_return_pct"], m["days"], m["trades"],
                    m["win_rate"], m["profit_factor"], m["max_drawdown_pct"])

    if all_trades:
        pnls = [t["pnl"] for t in all_trades]
        wins = [p for p in pnls if p > 0]
        report["aggregate"] = {
            "trades": len(pnls),
            "win_rate": round(len(wins) / len(pnls), 4),
            "total_pnl": round(sum(pnls), 2),
            "profit_factor": round(sum(wins) / abs(sum(p for p in pnls if p <= 0)), 3)
            if any(p <= 0 for p in pnls) else None,
        }
    out = Path(CONFIG.bt_report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nОтчёт сохранён: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
