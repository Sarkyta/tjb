"""Риск-менеджмент: сайзинг позиций, стопы/тейки, трейлинг, дневной лимит убытков.

Исправления прошлой версии:
  * в старом коде `calculate_position_size` была определена дважды (глобальная функция и метод
    RiskManager) с разной сигнатурой — вызов из main падал с TypeError; здесь одна реализация;
  * стоп-лосс считается от фактической цены входа через ATR (а не «pips», которых в крипте нет);
  * учёт дневного лимита убытков и максимального числа позиций;
  * PnL включает комиссии; закрытие позиции возможно только при наличии открытой.

v2.1 (критические исправления):
  * close_position больше НЕ начисляет вложенную сумму дважды: баланс восстанавливается
    ровно на PnL (раньше `balance += qty_usdt + gross - fee` при уже списанном qty_usdt
    раздувал капитал и ломал и дневной лимит, и сайзинг);
  * TP/трейлинг учитывают издержки round-trip (комиссии+проскальзывание), трейлинг
    подтягивается к безубытку;
  * добавлена персистентность состояния (save_state/load_state) — рестарт бота больше
    не обнуляет баланс и не теряет открытые позиции.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

from .config import CONFIG
from .logger import logger

STATE_FILE = "risk_state.json"   # в CONFIG.data_dir — восстановление после рестарта


@dataclass
class Position:
    symbol: str
    side: str                    # LONG | SHORT (short только на фьючерсах)
    entry_price: float
    qty_base: float              # количество базовой монеты
    qty_usdt: float              # вложенная сумма (номинал)
    stop_loss: float
    take_profit: float
    highest_price: float = field(default=0.0)   # лонг: max; шорт: не используется
    lowest_price: float = field(default=0.0)    # v2.3: шорт: min (для трейлинга шорта)
    opened_at: str = ""
    fee_paid: float = 0.0

    def __post_init__(self) -> None:
        if self.side == "SHORT" and not self.lowest_price:
            self.lowest_price = self.entry_price

    def direction(self) -> int:
        return 1 if self.side == "LONG" else -1

    def unrealized_pnl(self, price: float) -> float:
        # комиссии выхода ещё не было — вычитаем входную и оценку выходной,
        # чтобы «плавающий» PnL был нетто (как при реальном закрытии)
        exit_fee = price * self.qty_base * CONFIG.taker_fee
        gross = (price - self.entry_price) * self.qty_base * self.direction()
        return gross - self.fee_paid - exit_fee

    def breakeven_exit(self) -> float:
        """Цена, при которой сделка выходит в ноль с учётом комиссий обеих ног."""
        total_costs = self.fee_paid + self.qty_base * self.entry_price * CONFIG.taker_fee
        return self.entry_price + self.direction() * total_costs / max(self.qty_base, 1e-12)


class RiskManager:
    def __init__(self, starting_balance: Optional[float] = None):
        self.starting_balance: float = float(starting_balance if starting_balance is not None
                                             else CONFIG.paper_balance)
        self.balance: float = self.starting_balance
        self.start_of_day: date = date.today()
        self.daily_pnl: float = 0.0
        self.positions: dict[str, Position] = {}
        self.closed_trades: list[dict] = []
        self.consecutive_losses: int = 0     # серия убытков -> кулдаун и снижение риска
        self.cooldown_remaining: int = 0     # циклов бота до разрешения новых входов

    # ------------------------------------------------------------- limits
    def _roll_day(self) -> None:
        today = date.today()
        if today != self.start_of_day:
            logger.info("Новый торговый день %s (вчерашний PnL: %.2f)", today, self.daily_pnl)
            self.start_of_day = today
            self.daily_pnl = 0.0

    def set_balance(self, balance: float) -> None:
        """Внешняя синхронизация баланса (live: реальные средства с биржи).

        ИСПРАВЛЕНИЕ (v2.2): раньше RiskManager в live-режиме жил с вымышленным
        paper-балансом (CONFIG.paper_balance), и сайзинг risk_per_trade × balance
        считался от него. Теперь бот при старте и после каждой сделки подтягивает
        фактический баланс USDT через ExchangeClient.get_account_balance().
        """
        balance = float(balance)
        if balance < 0:
            logger.warning("set_balance(%0.2f) — отрицательный баланс проигнорирован", balance)
            return
        if abs(balance - self.balance) > 1e-9:
            logger.info("Баланс риск-менеджера синхронизирован: %.2f -> %.2f",
                        self.balance, balance)
        self.balance = balance
        if self.starting_balance <= 0:
            self.starting_balance = balance

    def total_exposure_usdt(self) -> float:
        return sum(p.qty_usdt for p in self.positions.values())

    def in_cooldown(self) -> bool:
        """True, если после серии убытков действует пауза перед новыми входами."""
        if self.cooldown_remaining > 0:
            return True
        return False

    def tick_cooldown(self) -> None:
        """Вызывается раз за цикл бота — уменьшает счётчик паузы."""
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

    def can_open(self) -> tuple[bool, str]:
        self._roll_day()
        if self.in_cooldown():
            return False, f"кулдаун после серии убытков ({self.cooldown_remaining} циклов)"
        if len(self.positions) >= CONFIG.max_open_positions:
            return False, f"достигнут максимум открытых позиций ({CONFIG.max_open_positions})"
        # лимит суммарной экспозиции (v2.2): BTC/ETH высокоскоррелированы —
        # 3 позиции по 20% капитала это фактически одна ставка на ~60% рынка
        exposure = self.total_exposure_usdt()
        max_exposure = self.balance * CONFIG.max_total_exposure
        if exposure >= max_exposure:
            return False, (f"суммарная экспозиция исчерпана "
                           f"({exposure:.2f} >= {max_exposure:.2f} USDT)")
        max_loss = self.balance * CONFIG.max_daily_loss
        if self.daily_pnl <= -max_loss:
            return False, f"дневной лимит убытков исчерпан ({self.daily_pnl:.2f})"
        return True, ""

    # ------------------------------------------------------------ sizing
    def position_params(self, symbol: str, price: float, atr_value: float,
                        confidence: float, side: str = "LONG") -> Optional[dict]:
        """Возвращает расчёт позиции или None, если риск-правила запрещают сделку.

        v2.3: параметр side (LONG|SHORT). SHORT разрешён только на фьючерсах
        (CONFIG.market_mode == futures и TB_ALLOW_SHORT=true) — spot-шорт физически
        невозможен.
        """
        ok, reason = self.can_open()
        if not ok:
            logger.info("Сделка %s запрещена риск-менеджером: %s", symbol, reason)
            return None
        if price <= 0 or atr_value <= 0:
            logger.warning("Некорректные цена/ATR для %s: %s / %s", symbol, price, atr_value)
            return None
        if symbol in self.positions:
            logger.info("Позиция по %s уже открыта — пропуск", symbol)
            return None
        side = side.upper()
        if side == "SHORT" and not CONFIG.shorting_allowed:
            logger.info("SHORT %s отклонён: шортирование недоступно "
                        "(нужен TB_MARKET_MODE=futures + TB_ALLOW_SHORT=true)", symbol)
            return None

        stop_distance = CONFIG.atr_stop_mult * atr_value
        stop_pct = stop_distance / price
        # уверенность линейно масштабирует риск: conf=threshold -> 50% риска, conf=1 -> 100%
        conf_scale = min(1.0, max(0.0, (confidence - CONFIG.signal_threshold)
                                  / (1.0 - CONFIG.signal_threshold))) * 0.5 + 0.5
        risk_amount = self.balance * CONFIG.risk_per_trade * conf_scale
        # анти-тильт: после 2+ убытков подряд режем риск вдвое
        if self.consecutive_losses >= 2:
            risk_amount *= 0.5
            logger.info("Серия убытков (%d) — риск сделки снижен вдвое",
                        self.consecutive_losses)
        qty_usdt = risk_amount / stop_pct
        qty_usdt = min(qty_usdt, self.balance * 0.5)  # не более половины капитала на сделку
        # вписываемся в лимит суммарной экспозиции (v2.2)
        room = max(0.0, self.balance * CONFIG.max_total_exposure - self.total_exposure_usdt())
        qty_usdt = min(qty_usdt, room)
        if qty_usdt < CONFIG.min_notional_usdt:  # минимальный размер Binance spot ~10 USDT
            logger.info("Слишком малая позиция по %s (%.2f USDT) — пропуск", symbol, qty_usdt)
            return None

        d = 1 if side == "LONG" else -1
        return {
            "symbol": symbol,
            "side": side,
            "qty_usdt": round(qty_usdt, 2),
            "stop_loss": round(price - d * stop_distance, 8),
            "take_profit": round(price + d * CONFIG.take_profit_rr * stop_distance, 8),
            "risk_amount": round(risk_amount, 2),
            "stop_pct": round(stop_pct, 6),
        }

    # ------------------------------------------------------- bookkeeping
    def open_position(self, symbol: str, params: dict, exec_price: float,
                      qty_base: float, fee: float, opened_at: str) -> Position:
        side = str(params.get("side", "LONG")).upper()
        pos = Position(
            symbol=symbol, side=side,
            entry_price=exec_price, qty_base=qty_base, qty_usdt=params["qty_usdt"],
            stop_loss=params["stop_loss"], take_profit=params["take_profit"],
            highest_price=exec_price, lowest_price=exec_price,
            opened_at=opened_at, fee_paid=fee,
        )
        self.positions[symbol] = pos
        logger.info("Открыта позиция %s (%s): entry=%.2f qty=%.6f SL=%.2f TP=%.2f",
                    symbol, side, exec_price, qty_base, pos.stop_loss, pos.take_profit)
        return pos

    def update_and_check_exit(self, symbol: str, price: float,
                              atr_value: Optional[float] = None) -> Optional[str]:
        """Обновляет трейлинг-стоп; возвращает причину выхода или None.

        ВАЖНОЕ ИСПРАВЛЕНИЕ: TP/трейлинг теперь учитывают издержки (комиссии обеих
        ног + проскальзывание). Было: порог метки 0.4% при издержках ~0.3% —
        «прибыльные» по логике выходы реально уходили в ноль/минус, а стоп и
        тейк были симметричны нулю, а не безубытку.
        """
        pos = self.positions.get(symbol)
        if pos is None:
            return None
        costs_pct = 2 * CONFIG.taker_fee + CONFIG.slippage
        breakeven = pos.breakeven_exit()
        if pos.side == "LONG":
            pos.highest_price = max(pos.highest_price, price)
            if CONFIG.trailing_stop and atr_value:
                new_sl = pos.highest_price - CONFIG.trailing_atr_mult * atr_value
                # трейлинг никогда не опускается ниже безубытка после достаточного движения
                if pos.highest_price >= breakeven + atr_value:
                    new_sl = max(new_sl, breakeven)
                if new_sl > pos.stop_loss:
                    pos.stop_loss = round(new_sl, 8)
            if price <= pos.stop_loss:
                return "stop_loss"
            # тейк-профит сдвинут на величину издержек: выход только если реально в плюсе
            if price >= pos.take_profit * (1 + costs_pct):
                return "take_profit"
        else:
            # v2.3 SHORT: экстремум — минимум цены, стоп опускается сверху вниз
            pos.lowest_price = min(pos.lowest_price or price, price)
            if CONFIG.trailing_stop and atr_value:
                new_sl = pos.lowest_price + CONFIG.trailing_atr_mult * atr_value
                if pos.lowest_price <= breakeven - atr_value:
                    new_sl = min(new_sl, breakeven)
                if new_sl < pos.stop_loss:
                    pos.stop_loss = round(new_sl, 8)
            if price >= pos.stop_loss:
                return "stop_loss"
            if price <= pos.take_profit * (1 - costs_pct):
                return "take_profit"
        return None

    def close_position(self, symbol: str, exec_price: float, fee: float,
                       reason: str, closed_at: str) -> dict:
        pos = self.positions.pop(symbol, None)
        if pos is None:
            raise KeyError(f"Нет открытой позиции по {symbol}")
        gross = (exec_price - pos.entry_price) * pos.qty_base * pos.direction()
        total_fee = fee + pos.fee_paid
        pnl = gross - total_fee
        # КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: баланс восстанавливается ровно на PnL.
        # Было: `balance += qty_usdt + gross - fee` — при этом qty_usdt уже был
        # списан с баланса в момент BUY (paper-режим), т.е. вложенная сумма
        # начислялась ДВАЖДЫ: PnL и баланс расходились, сайзинг раздувался,
        # а дневной лимит убытков никогда не срабатывал корректно.
        self.balance += pnl
        self._roll_day()
        self.daily_pnl += pnl
        trade = {
            "symbol": symbol, "side": pos.side, "entry": pos.entry_price, "exit": exec_price,
            "qty_base": pos.qty_base, "gross": gross, "fees": total_fee, "pnl": pnl,
            "reason": reason, "opened_at": pos.opened_at, "closed_at": closed_at,
        }
        self.closed_trades.append(trade)
        # анти-тильт: серия из 3 убытков подряд -> кулдаун на N циклов;
        # после 2 убытков подряд риск следующей сделки снижается вдвое
        if pnl < 0:
            self.consecutive_losses += 1
            if self.consecutive_losses >= 3:
                self.cooldown_remaining = CONFIG.cooldown_bars_after_loss
                self.consecutive_losses = 0
                logger.warning("Серия из 3 убытков — кулдаун %d цикл(ов)",
                               self.cooldown_remaining)
        else:
            self.consecutive_losses = 0
        logger.info("Закрыта %s (%s): PnL=%.2f, баланс=%.2f", symbol, reason, pnl, self.balance)
        return trade

    # -------------------------------------------------------- statistics
    def stats(self) -> dict:
        trades = self.closed_trades
        if not trades:
            return {"trades": 0, "win_rate": None, "total_pnl": 0.0,
                    "profit_factor": None, "balance": self.balance}
        wins = [t for t in trades if t["pnl"] > 0]
        losses = [t for t in trades if t["pnl"] <= 0]
        gross_win = sum(t["pnl"] for t in wins)
        gross_loss = abs(sum(t["pnl"] for t in losses))
        # максимальная просадка по кривой капитала закрытых сделок
        peak = equity = self.starting_balance
        max_dd = 0.0
        for t in trades:
            equity += t["pnl"]
            peak = max(peak, equity)
            max_dd = max(max_dd, (peak - equity) / peak if peak > 0 else 0.0)
        return {
            "trades": len(trades),
            "win_rate": round(len(wins) / len(trades), 4),
            "total_pnl": round(sum(t["pnl"] for t in trades), 2),
            "profit_factor": round(gross_win / gross_loss, 3) if gross_loss else None,
            "max_drawdown_pct": round(max_dd * 100, 2),
            "avg_win": round(gross_win / len(wins), 2) if wins else 0.0,
            "avg_loss": round(-gross_loss / len(losses), 2) if losses else 0.0,
            "daily_pnl": round(self.daily_pnl, 2),
            "balance": round(self.balance, 2),
        }

    # -------------------------------------------------- persistence (v2.1)
    def save_state(self) -> None:
        """Атомарная запись состояния: баланс, позиции, счётчики — для рестартов."""
        try:
            path = Path(CONFIG.data_dir) / STATE_FILE
            payload = {
                "version": 2,
                "balance": self.balance,
                "starting_balance": self.starting_balance,
                "start_of_day": self.start_of_day.isoformat(),
                "daily_pnl": self.daily_pnl,
                "consecutive_losses": self.consecutive_losses,
                "cooldown_remaining": self.cooldown_remaining,
                "positions": [asdict(p) for p in self.positions.values()],
                "closed_trades": self.closed_trades[-500:],  # не раздуваем файл
            }
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            logger.warning("Не удалось сохранить состояние риск-менеджера: %s", exc)

    def load_state(self) -> bool:
        """Восстановление после рестарта. True, если состояние загружено."""
        path = Path(CONFIG.data_dir) / STATE_FILE
        if not path.exists():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.balance = float(data["balance"])
            self.starting_balance = float(data.get("starting_balance", self.balance))
            self.start_of_day = date.fromisoformat(data["start_of_day"])
            self.daily_pnl = float(data["daily_pnl"])
            self.consecutive_losses = int(data.get("consecutive_losses", 0))
            self.cooldown_remaining = int(data.get("cooldown_remaining", 0))
            positions = {}
            for raw in data["positions"]:
                # совместимость со старым форматом без новых полей (lowest_price)
                known = {f for f in Position.__dataclass_fields__}
                p = Position(**{k: v for k, v in raw.items() if k in known})
                # ИСПРАВЛЕНИЕ (v2.2): в старом формате highest_price мог отсутствовать
                # (default 0.0) — первый трейлинг-шаг завышал new_sl от нуля и
                # занижал стоп. Гарантируем экстремумы >= / <= entry_price.
                if not p.highest_price or p.highest_price < p.entry_price:
                    p.highest_price = p.entry_price
                if p.side == "SHORT" and (not p.lowest_price or p.lowest_price > p.entry_price):
                    p.lowest_price = p.entry_price
                positions[p.symbol] = p
            self.positions = positions
            self.closed_trades = list(data.get("closed_trades", []))
            logger.info("Состояние риск-менеджера восстановлено: баланс=%.2f, позиций=%d",
                        self.balance, len(self.positions))
            return True
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Состояние %s повреждено (%s) — старт с нуля", path, exc)
            return False
