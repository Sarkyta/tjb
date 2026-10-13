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
        # восстановление состояния после рестарта (paper): баланс/позиции не теряются
        if not self.exchange.live:
            self.risk.load_state()
        self.model = TradingModel()               # общая модель по первому (маркет-лидер) символу
        self.stream = PriceStream(CONFIG.symbols)
        self._stop = asyncio.Event()
        self.loop_count = 0
        self._last_signal_bar: dict[str, object] = {}   # защита от повторного входа в рамках бара
        self._model_gate_logged = False                 # не спамить в лог каждый цикл
        self.bus.on("*", lambda ev: logger.debug("EVENT %s %s %s", ev.kind, ev.symbol, ev.data))

    # ------------------------------------------------------------ helpers
    def _features(self, symbol: str) -> Optional[tuple]:
        """Возвращает (df_ohlcv, feats_clean, atr_value) или None.

        Данные берутся только по ЗАКРЫТЫМ свечам (см. DataFeed.drop_unclosed):
        инференс по незакрытому бару давал «плывущий» сигнал и вход по цене,
        которая ещё могла измениться внутри часа.
        """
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

    def _sync_live_balance(self) -> None:
        """Live-режим: подтянуть фактический баланс USDT с биржи в риск-менеджер.

        ИСПРАВЛЕНИЕ (v2.2): раньше сайзинг в live считался от вымышленного
        paper_balance (CONFIG.paper_balance); get_account_balance() существовал,
        но не вызывался. Теперь после каждого исполнения (и при старте) баланс
        синхронизируется с реальным счётом.
        """
        if not (self.exchange.live and CONFIG.sync_live_balance):
            return
        try:
            bal = self.exchange.get_account_balance()
            if bal is not None and bal >= 0:
                self.risk.set_balance(bal)
        except Exception as exc:
            logger.warning("Не удалось синхронизировать live-баланс: %s", exc)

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
        """Запрет торговли слабой моделью: качество ниже порога = шум, а не сигнал.

        ИСПРАВЛЕНИЕ (v2.2, критическое): раньше условие `if gate_f1 and gate_f1 < порог`
        при gate_f1 == 0.0 (метрики не посчитаны / повреждён meta.json) давало bad=False —
        модель БЕЗ подтверждённого качества допускалась к торговле. Теперь отсутствие
        или нулевые метрики однозначно блокируют торговлю.

        Приоритет у walk-forward среднего F1 (если он посчитан), как устойчивой оценке
        «из будущего»; одиночный hold-out F1 — только fallback.
        """
        f1 = self.model.quality_f1
        wf_f1 = self.model.quality_wf_f1
        auc = self.model.quality_auc
        gate_f1 = wf_f1 if wf_f1 and wf_f1 > 0 else f1
        bad = False
        # метрика отсутствует/не посчитана = торговать нельзя (а не «разрешено»)
        if not gate_f1 or gate_f1 <= 0 or gate_f1 < CONFIG.min_f1_to_trade:
            bad = True
        # AUC ~0.5 означает отсутствие различимости классов даже у вероятностей;
        # отсутствующая AUC также трактуется как «качество не подтверждено»
        if not auc or auc <= 0 or auc < 0.52:
            bad = True
        if bad and not self._model_gate_logged:
            # emit ровно один раз на эпизод блокировки (EventBus пишет в JSONL и шлёт
            # webhook — раньше это повторялось КАЖДЫЙ цикл по каждому символу)
            self.bus.emit("warning", "",
                          f"Торговля заблокирована: качество модели ниже порога или "
                          f"не подтверждено (F1={f1:.4f}, WF F1={wf_f1}, AUC={auc:.4f}; "
                          f"минимум {CONFIG.min_f1_to_trade}). Требуется переобучение.")
            self._model_gate_logged = True
        elif not bad:
            self._model_gate_logged = False
        return not bad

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
                    opened = datetime.fromisoformat(pos.opened_at)
                    age = (datetime.now(opened.tzinfo) - opened).total_seconds()
                    if age > max_hold_sec and price <= pos.entry_price:
                        reason = "time_stop"
                except (ValueError, TypeError):
                    pass  # повреждённый opened_at — не роняем цикл проверок
            if not reason:
                continue
            qty_usdt = pos.qty_base * price
            res: OrderResult = self.exchange.create_order(
                symbol, "SELL", qty_usdt, price,
                client_order_id=self._coid(f"exit-{reason}"))
            if res.filled:
                trade = self.risk.close_position(symbol, res.price or price, res.fee,
                                                 reason, now_iso())
                self.risk.save_state()
                self.bus.emit("position_close", symbol, f"Выход: {reason}",
                              exit_price=res.price, pnl=round(trade["pnl"], 2), reason=reason)
            else:
                self.bus.emit("error", symbol, f"Не удалось закрыть позицию ({reason})",
                              status=res.status)

    # ------------------------------------------------------------ idempotency
    def _coid(self, symbol: str, action: str) -> str:
        """Детерминированный идемпотентный clientOrderId.

        ИСПРАВЛЕНИЕ (v2.2): раньше сюда подмешивался uuid — при ретрае того же
        логического ордера генерировался НОВЫЙ id и биржа не распознавала дубль
        (идемпотентность была фиктивной). Теперь id = hash(цикл, символ, действие):
        повторная отправка одного и того же ордера имеет тот же newClientOrderId.
        """
        import hashlib
        key = f"tb{self.loop_count:06d}-{symbol}-{action}".encode()
        digest = hashlib.sha1(key).hexdigest()[:16]
        return f"tb-{symbol[:12].lower()}-{action[:8]}-{digest}"  # <=36 символов

    # ------------------------------------------------------------ signals
    async def process_symbol(self, symbol: str) -> None:
        sym = normalize_symbol(symbol)
        data = self._features(sym)
        if data is None:
            self.bus.emit("error", sym, "Нет данных — пропуск цикла")
            return
        df, feats, atr_val = data

        # ИСПРАВЛЕНИЕ (v2.1): один сигнал на один закрытый бар. Без этого при
        # сокращённом update_interval (или после ручного рестарта) бот мог
        # повторно «входить» в тот же бар и плодить сделки-дубликаты.
        bar_ts = feats.index[-1]
        if self._last_signal_bar.get(sym) == bar_ts and sym not in self.risk.positions:
            logger.debug("%s: бар %s уже обработан — пропуск", sym, bar_ts)
            return

        if not self.model.trained:
            return
        loop = asyncio.get_running_loop()
        try:
            sig = await loop.run_in_executor(None, self.model.predict_latest, feats)
        except Exception as exc:
            logger.exception("Ошибка инференса %s: %s", sym, exc)
            self.bus.emit("error", sym, f"Ошибка модели: {exc}")
            return
        self._last_signal_bar[sym] = bar_ts

        self.bus.emit("signal", sym, f"{sig['predicted_class']} conf={sig['confidence']}",
                      confidence=sig["confidence"], margin=sig.get("margin"),
                      **sig["probabilities"])

        # фильтр качества: слабая модель (низкий walk-forward/F1) не торгует —
        # лучше пропустить сделку, чем торговать шум
        if not self._model_ok_to_trade():
            logger.info("%s: сигнал %s пропущен — качество модели ниже порога "
                        "(F1=%.4f, WF F1=%s)", sym, sig["predicted_class"],
                        self.model.quality_f1, self.model.quality_wf_f1)
            return
        # cooldown после убыточных сделок — защита от «тильта»/серии шумовых выходов
        if self.risk.in_cooldown():
            logger.info("%s: сигнал пропущен — активен кулдаун после убытка", sym)
            return

        # --- фильтр режима рынка (v2.1): long-only стратегия убыточна во флэте ---
        # ADX ниже порога = рынок без тренда, статистика UP-сигналов там ~= подбрасыванию
        if CONFIG.regime_filter:
            try:
                adx_now = float(feats["ADX"].iloc[-1])
            except (KeyError, ValueError, IndexError):
                adx_now = None
            if adx_now is not None and adx_now < CONFIG.adx_min:
                logger.info("%s: сигнал %s пропущен — режим рынка без тренда (ADX=%.1f < %.1f)",
                            sym, sig["predicted_class"], adx_now, CONFIG.adx_min)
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
            res = self.exchange.create_order(sym, "SELL", qty_usdt, price,
                                             client_order_id=self._coid(sym, "reverse"))
            if res.filled:
                trade = self.risk.close_position(sym, res.price or price, res.fee,
                                                 "signal_reverse", now_iso())
                self.risk.save_state()
                self._sync_live_balance()
                self.bus.emit("position_close", sym, "Закрыто по обратному сигналу",
                              exit_price=res.price, pnl=round(trade["pnl"], 2),
                              reason="signal_reverse")
            return

        if sig["predicted_class"] != "UP" or sig["confidence"] < CONFIG.signal_threshold:
            return

        # --- фильтр «минимальное преимущество над издержками» (v2.1 флаг, реализован в v2.2) ---
        # Сигнал должен перекрывать round-trip издержки (2*taker + slippage) с запасом,
        # иначе сделка гарантированно уходит в минус ещё до рыночного шума.
        # Ожидаемое движение оцениваем через риск-цель: take_profit - entry = RR * ATR-стоп.
        if CONFIG.min_edge_over_costs:
            costs_pct = 2 * CONFIG.taker_fee + CONFIG.slippage
            stop_dist = abs(price - (price - CONFIG.atr_stop_mult * atr_val))
            expected_move_pct = (CONFIG.take_profit_rr * stop_dist) / price if price > 0 else 0.0
            if expected_move_pct < 2.0 * costs_pct:
                logger.info("%s: сигнал UP пропущен — ожидаемое движение %.3f%% не "
                            "перекрывает издержки round-trip %.3f%% (нужно >= %.3f%%)",
                            sym, expected_move_pct * 100, costs_pct * 100, 2 * costs_pct * 100)
                return

        params = self.risk.position_params(sym, price, atr_val, sig["confidence"])
        if params is None:
            return
        res = self.exchange.create_order(sym, "BUY", params["qty_usdt"], price,
                                         client_order_id=self._coid(sym, "entry"))
        self.bus.emit("order", sym, f"{'LIVE' if self.exchange.live else 'PAPER'} BUY",
                      side="BUY", qty_usdt=params["qty_usdt"], status=res.status,
                      confidence=sig["confidence"])
        if res.filled:
            self.risk.open_position(sym, params, res.price or price, res.raw.get("base_qty",
                                          params["qty_usdt"] / (res.price or price)),
                                    res.fee, now_iso())
            self.risk.save_state()
            self._sync_live_balance()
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
        # live: стартуем с реального баланса биржи, а не с paper-константы (v2.2)
        self._sync_live_balance()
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
