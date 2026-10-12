"""Основной цикл торгового бота v2.

Архитектура (коммуникация между подсистемами через EventBus):

    DataFeed ──> train/инференс (TradingModel) ──> SignalEvent
    SignalEvent ──> RiskManager (сайзинг/лимиты) ──> ExchangeClient (paper|live)
    OrderResult  ──> PositionBook (RiskManager) ──> ExitCheck по живым ценам (PriceStream WS)
    Все ключевые события ──> JSONL-журнал + webhook-уведомления.

Исправления прошлой версии:
  * CONFIG['symbol'] -> CONFIG.symbols (KeyError на старте);
  * ордер-цикл не падает при отсутствии данных/модели — деградация с повтором;
  * graceful shutdown по SIGINT/SIGTERM (в старом коде обработчики signal импортировались,
    но не использовались);
  * закрытие позиций проверяется КАЖДЫЙ цикл по live-цене, а не только в момент сигнала.
"""
from __future__ import annotations

import asyncio
import contextlib
import signal
import sys
from datetime import datetime, timezone
from typing import Optional

from .config import CONFIG
from .data_feed import DataFeed, normalize_symbol
from .exchange import ExchangeClient, OrderResult
from .indicators import build_features
from .logger import logger
from .messaging import BotEvent, EventBus
from .ml_model import TradingModel
from .risk import RiskManager
from .train import train_for_symbol, save_metrics
from .websocket_feed import PriceStream


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TradingBot:
    def __init__(self) -> None:
        self.bus = EventBus()
        self.feed = DataFeed()
        self.exchange = ExchangeClient()          # paper, если нет ключей/флага
        self.risk = RiskManager(starting_balance=self.exchange.paper_balance
                                if not self.exchange.live else None)
        self.model = TradingModel()               # общая модель по первому (маркет-лидер) символу
        self.stream = PriceStream(CONFIG.symbols)
        self._stop = asyncio.Event()
        self.loop_count = 0
        self.bus.on("*", lambda ev: logger.debug("EVENT %s %s %s", ev.kind, ev.symbol, ev.data))

    # ------------------------------------------------------------ helpers
    def _features(self, symbol: str) -> Optional[tuple]:
        """Возвращает (df_ohlcv, feats_clean, atr_value) или None."""
        df = self.feed.fetch(symbol)
        if df is None or len(df) < 120:
            return None
        feats = build_features(df).dropna()
        if feats.empty:
            return None
        # ATR в ценовых единицах на последнем баре признаков
        atr_val = float((feats["ATR_RATIO"] * df["Close"].reindex(feats.index)).iloc[-1])
        return df, feats, atr_val

    def _live_price(self, symbol: str) -> Optional[float]:
        price = self.stream.get_price(symbol)
        if price is None:
            price = self.exchange.get_price(symbol)
        return price

    # ----------------------------------------------------------- training
    async def ensure_model(self) -> bool:
        if self.model.trained:
            return True
        primary = normalize_symbol(CONFIG.symbols[0])
        if self.model.load():
            logger.info("Модель загружена из %s", CONFIG.model_dir)
            return True
        logger.info("Модель не найдена/несовместима — обучение по %s", primary)
        loop = asyncio.get_running_loop()
        metrics = await loop.run_in_executor(
            None, train_for_symbol, self.feed, self.model, primary, True)
        if metrics is None:
            self.bus.emit("error", primary, "Обучение не удалось: нет данных")
            return False
        save_metrics(metrics)
        self.model.save()
        self.bus.emit("info", primary, "Модель обучена", **{k: v for k, v in metrics.items()
                                                            if isinstance(v, (int, float))})
        return True

    def _model_ok_to_trade(self) -> bool:
        """Запрет торговли слабой моделью: F1 ниже порога = шум, а не сигнал."""
        f1 = self.model.quality_f1
        if f1 and f1 < CONFIG.min_f1_to_trade:
            return False
        return True

    # -------------------------------------------------------------- exits
    def check_exits(self) -> None:
        # время жизни позиции: дольше max_hold_hours без профита — выход (time stop)
        max_hold_sec = CONFIG.max_hold_hours * 3600 if hasattr(CONFIG, "max_hold_hours") else 0
        for symbol in list(self.risk.positions.keys()):
            pos = self.risk.positions[symbol]
            price = self._live_price(symbol)
            if price is None:
                continue
            atr_now = None
            f = self._features(symbol)
            if f:
                atr_now = f[2]
            reason = self.risk.update_and_check_exit(symbol, price, atr_now)
            if not reason and max_hold_sec:
                try:
                    from datetime import datetime
                    opened = datetime.fromisoformat(pos.opened_at)
                    age = (datetime.now(opened.tzinfo) - opened).total_seconds()
                    if age > max_hold_sec and price <= pos.entry_price:
                        reason = "time_stop"
                except Exception:
                    pass
            if not reason:
                continue
            qty_usdt = pos.qty_base * price
            res: OrderResult = self.exchange.create_order(symbol, "SELL", qty_usdt, price)
            if res.filled:
                trade = self.risk.close_position(symbol, res.price or price, res.fee,
                                                 reason, now_iso())
                self.bus.emit("position_close", symbol, f"Выход: {reason}",
                              exit_price=res.price, pnl=round(trade["pnl"], 2), reason=reason)
            else:
                self.bus.emit("error", symbol, f"Не удалось закрыть позицию ({reason})",
                              status=res.status)

    # ------------------------------------------------------------ signals
    async def process_symbol(self, symbol: str) -> None:
        sym = normalize_symbol(symbol)
        data = self._features(sym)
        if data is None:
            self.bus.emit("error", sym, "Нет данных — пропуск цикла")
            return
        _, feats, atr_val = data

        if not self.model.trained:
            return
        loop = asyncio.get_running_loop()
        try:
            sig = await loop.run_in_executor(None, self.model.predict_latest, feats)
        except Exception as exc:
            logger.exception("Ошибка инференса %s: %s", sym, exc)
            self.bus.emit("error", sym, f"Ошибка модели: {exc}")
            return

        self.bus.emit("signal", sym, f"{sig['predicted_class']} conf={sig['confidence']}",
                      confidence=sig["confidence"], margin=sig.get("margin"),
                      **sig["probabilities"])

        # фильтр качества: слабая модель (низкий F1 на hold-out) не торгует —
        # лучше пропустить сделку, чем торговать шум
        if not self._model_ok_to_trade():
            logger.info("%s: сигнал %s пропущен — качество модели ниже порога (F1=%.4f)",
                        sym, sig["predicted_class"], self.model.quality_f1)
            return
        # cooldown после убыточных сделок — защита от «тильта»/серии шумовых выходов
        if self.risk.in_cooldown():
            logger.info("%s: сигнал пропущен — активен кулдаун после убытка", sym)
            return

        price = self._live_price(sym)
        if price is None or price <= 0:
            df_raw = self.feed.fetch(sym)
            price = float(df_raw["Close"].iloc[-1]) if df_raw is not None and not df_raw.empty else None
        if price is None or price <= 0:
            self.bus.emit("error", sym, "Нет актуальной цены — пропуск сигнала")
            return

        # выход по сигналу, если модель развернулась против позиции
        if sym in self.risk.positions and sig["predicted_class"] == "DOWN" \
                and sig["confidence"] >= CONFIG.signal_threshold:
            qty_usdt = self.risk.positions[sym].qty_base * price
            res = self.exchange.create_order(sym, "SELL", qty_usdt, price)
            if res.filled:
                trade = self.risk.close_position(sym, res.price or price, res.fee,
                                                 "signal_reverse", now_iso())
                self.bus.emit("position_close", sym, "Закрыто по обратному сигналу",
                              exit_price=res.price, pnl=round(trade["pnl"], 2),
                              reason="signal_reverse")
            return

        if sig["predicted_class"] != "UP" or sig["confidence"] < CONFIG.signal_threshold:
            return

        params = self.risk.position_params(sym, price, atr_val, sig["confidence"])
        if params is None:
            return
        res = self.exchange.create_order(sym, "BUY", params["qty_usdt"], price)
        self.bus.emit("order", sym, f"{'LIVE' if self.exchange.live else 'PAPER'} BUY",
                      side="BUY", qty_usdt=params["qty_usdt"], status=res.status,
                      confidence=sig["confidence"])
        if res.filled:
            self.risk.open_position(sym, params, res.price or price, res.raw.get("base_qty",
                                          params["qty_usdt"] / (res.price or price)),
                                    res.fee, now_iso())
            self.bus.emit("position_open", sym, "Позиция открыта",
                          side="LONG", entry_price=res.price, qty_usdt=params["qty_usdt"],
                          stop_loss=params["stop_loss"], take_profit=params["take_profit"],
                          confidence=sig["confidence"])

    # --------------------------------------------------------------- loop
    async def run_cycle(self) -> None:
        self.loop_count += 1
        logger.info("========== Цикл #%d (%s) ==========", self.loop_count, now_iso())
        ok = await self.ensure_model()
        for symbol in CONFIG.symbols:
            try:
                if ok:
                    await self.process_symbol(symbol)
            except Exception as exc:
                logger.exception("Цикл по %s: %s", symbol, exc)
                self.bus.emit("error", symbol, f"Сбой цикла: {exc}")
        self.check_exits()
        self.risk.tick_cooldown()
        stats = self.risk.stats()
        logger.info("Итоги: сделок=%s win_rate=%s PnL=%s баланс=%s",
                    stats["trades"], stats["win_rate"], stats["total_pnl"], stats["balance"])

    async def run_forever(self) -> None:
        if self.stream is not None and CONFIG.use_websocket:
            with contextlib.suppress(Exception):
                await self.stream.start()
        # периодическое переобучение
        while not self._stop.is_set():
            try:
                await self.run_cycle()
                if self.loop_count % CONFIG.retrain_every_loops == 0:
                    logger.info("Плановое переобучение модели")
                    old_f1 = self.model.quality_f1
                    new_model = TradingModel(feature_names=self.model.feature_names or None)
                    loop = asyncio.get_running_loop()
                    primary = normalize_symbol(CONFIG.symbols[0])
                    metrics = await loop.run_in_executor(
                        None, train_for_symbol, self.feed, new_model, primary, True)
                    # модель-чемпион: новая модель заменяет старую ТОЛЬКО если не хуже
                    if metrics and new_model.quality_f1 >= old_f1 - 1e-9:
                        self.model = new_model
                        save_metrics(metrics)
                        self.model.save()
                        self.bus.emit("info", primary,
                                      f"Переобучение принято (F1 {old_f1:.4f} -> "
                                      f"{new_model.quality_f1:.4f})")
                    else:
                        self.bus.emit("warning", primary,
                                      f"Переобучение отклонено: F1 новой модели "
                                      f"{(metrics or {}).get('ensemble_f1', 'n/a')} < "
                                      f"текущей {old_f1:.4f} — оставляем старую")
            except Exception as exc:
                logger.exception("Критический сбой цикла: %s", exc)
                self.bus.emit("error", "", f"Критический сбой: {exc}")
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=CONFIG.update_interval_sec)
        await self.shutdown()

    async def shutdown(self) -> None:
        logger.info("Остановка бота...")
        with contextlib.suppress(Exception):
            await self.stream.stop()
        self.exchange.close()
        self.bus.emit("info", "", f"Бот остановлен. Статистика: {self.risk.stats()}")
        logger.info("Бот остановлен. Итоги: %s", self.risk.stats())

    def request_stop(self, *_: object) -> None:
        self._stop.set()


async def main() -> int:
    bot = TradingBot()
    loop = asyncio.get_running_loop()
    for sig_name in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig_name, bot.request_stop)

    mode = "LIVE" if bot.exchange.live else "PAPER"
    logger.info("Запуск торговой системы v2 | режим=%s | символы=%s | интервал=%s",
                mode, ", ".join(CONFIG.symbols), CONFIG.interval)
    bot.bus.emit("info", "", f"Старт бота, режим {mode}")

    once = "--once" in sys.argv  # один цикл (для проверки/cron)
    if once:
        await bot.run_cycle()
        await bot.shutdown()
        return 0
    await bot.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
