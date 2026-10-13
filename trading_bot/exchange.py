"""Общение с биржей: live (Binance) и paper-режим.

Исправления прошлой версии:
  * ф-string `{execution_price:.2f if ... }` — синтаксическая ошибка, код падал на импорте;
    здесь весь код валиден и покрыт smoke-тестом;
  * `aiohttp.ClientSession()` больше не создаётся вне event loop и не утекает —
    используется один переиспользуемый httpx/requests-клиент с явным закрытием;
  * подпись Binance корректна: query string сортируется ровно так, как отправляется aiohttp/requests
    (params передаются одним словарём, подпись считается по тому же urlencode);
  * Kraken/Bybit подписи вынесены за пределы критического пути: неподдерживаемая биржа —
    явное исключение вместо «заглушки с неверной подписью»;
  * live-ордера невозможны без ключей и явного флага (защита от случайного трейдинга);
  * paper-режим детерминированный: проскальзывание и комиссии применяются к цене исполнения,
    баланс обновляется реально, PnL считается по исполненным объёмам.
"""
from __future__ import annotations

import hashlib
import hmac
import time
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlencode

import requests

from .config import CONFIG
from .data_feed import normalize_symbol
from .logger import logger


@dataclass
class OrderResult:
    client_order_id: str
    symbol: str
    side: str
    order_type: str
    requested_qty: float
    executed_qty: float
    price: Optional[float]
    status: str            # FILLED / NEW / REJECTED
    fee: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def filled(self) -> bool:
        return self.status == "FILLED" and self.executed_qty > 0


class ExchangeClient:
    """Единый интерфейс исполнения ордеров для live и paper режимов."""

    def __init__(self, live: Optional[bool] = None):
        self.exchange = CONFIG.exchange.lower()
        self.api_key = CONFIG.binance_api_key
        self.api_secret = CONFIG.binance_api_secret.encode("utf-8")
        self.base_url = CONFIG.binance_base_url
        self.live = bool(live) if live is not None else CONFIG.live_trading_enabled
        if self.live and self.exchange != "binance":
            raise ValueError(f"Live-торговля реализована только для binance, получено: {self.exchange}")
        if self.live and not (self.api_key and self.api_secret):
            raise ValueError("Live-режим запрошен, но BINANCE_API_KEY/BINANCE_API_SECRET не заданы")
        self.session = requests.Session()
        if self.api_key:
            self.session.headers.update({"X-MBX-APIKEY": self.api_key})
        # paper state
        self.paper_balance: float = CONFIG.paper_balance
        # --- exchangeInfo / trading filters (v2.1) -------------------------------
        # LOT_SIZE (min notional, stepSize) и PRICE_FILTER (tickSize) Binance.
        # Без них ордер может быть отклонён биржей (code -1013) или исполнен
        # с неверным округлением объёма/цены.
        self._filters: dict[str, dict[str, float]] = {}
        self._filters_ts: float = 0.0
        # идемпотентность live/paper ордеров: уже отправленные clientOrderId сессии
        self._sent_coids: set[str] = set()
        logger.info("ExchangeClient инициализирован: режим=%s, биржа=%s",
                    "LIVE" if self.live else "PAPER", self.exchange)

    # ------------------------------------------------------- symbol filters
    def get_filters(self, symbol: str, max_age_sec: int = 6 * 3600) -> dict[str, float]:
        """Ленивый кэш exchangeInfo: minNotional, stepSize, tickSize по символу."""
        sym = normalize_symbol(symbol)
        fresh = time.time() - self._filters_ts < max_age_sec
        if fresh and sym in self._filters:
            return self._filters[sym]
        defaults = {"min_notional": CONFIG.min_notional_usdt,
                    "step_size": 1e-8, "tick_size": 1e-8}
        try:
            resp = self.session.get(f"{self.base_url}/api/v3/exchangeInfo",
                                    params={"symbol": sym}, timeout=15)
            resp.raise_for_status()
            info = resp.json()["symbols"][0]
            if info.get("status") != "TRADING":
                logger.warning("%s: статус %s — торговля запрещена", sym, info.get("status"))
            f = dict(defaults)
            for flt in info.get("filters", []):
                if flt["filterType"] == "LOT_SIZE":
                    f["step_size"] = float(flt["stepSize"]) or f["step_size"]
                    f["min_qty"] = float(flt.get("minQty", 0) or 0)
                elif flt["filterType"] == "NOTIONAL":
                    f["min_notional"] = max(f["min_notional"], float(flt.get("minNotional", 0) or 0))
                elif flt["filterType"] == "PRICE_FILTER":
                    f["tick_size"] = float(flt["tickSize"]) or f["tick_size"]
            self._filters[sym] = f
            self._filters_ts = time.time()
            return f
        except Exception as exc:
            logger.warning("exchangeInfo(%s) недоступен (%s) — использую дефолты", sym, exc)
            return defaults

    def round_step(self, value: float, step: float) -> float:
        """Округление вниз до шага лота (требование Binance).

        ИСПРАВЛЕНИЕ (v2.2): `int(value/step + 1e-9) * step` возвращал float-артефакты
        вида 0.7000000000000001 для (0.7, 0.001) — Binance отклоняет такие qty
        (ошибки -1111/-1013 «not multiple of stepSize»). Теперь результат
        дополнительно округляется до числа знаков stepSize.
        """
        if step <= 0:
            return value
        import math
        n_steps = int(value / step + 1e-9)
        prec = int(round(-math.log10(step))) if step < 1 else 0
        return round(n_steps * step, min(prec, 12))

    # ------------------------------------------------------------- signing
    def _sign(self, params: dict[str, Any]) -> dict[str, Any]:
        """Binance HMAC SHA256 подпись: подпись = хэш ровно той query-строки, что отправляется."""
        p = dict(params)
        p["timestamp"] = int(time.time() * 1000)
        p["recvWindow"] = 5000
        query = urlencode(p)
        signature = hmac.new(self.api_secret, query.encode("utf-8"), hashlib.sha256).hexdigest()
        p["signature"] = signature
        return p

    # ------------------------------------------------------------ requests
    def _signed_request(self, method: str, path: str, params: dict[str, Any]) -> dict:
        if self.exchange != "binance":
            raise NotImplementedError(f"Подписанные запросы для {self.exchange} не поддерживаются v2")
        signed = self._sign(params)
        resp = self.session.request(method, f"{self.base_url}{path}", params=signed, timeout=20)
        data = self._parse(resp)
        if resp.status_code != 200:
            raise RuntimeError(f"Binance API error {resp.status_code}: {data}")
        return data

    @staticmethod
    def _parse(resp: requests.Response) -> dict:
        try:
            return resp.json()
        except ValueError:
            return {"msg": resp.text[:300]}

    # ------------------------------------------------------------- market data
    def get_account_balance(self) -> float:
        if self.live:
            data = self._signed_request("GET", "/api/v3/account", {})
            for b in data.get("balances", []):
                if b.get("asset") == "USDT":
                    return float(b["free"]) + float(b["locked"])
            return 0.0
        return self.paper_balance

    def get_price(self, symbol: str) -> Optional[float]:
        try:
            resp = self.session.get(f"{self.base_url}/api/v3/ticker/price",
                                    params={"symbol": normalize_symbol(symbol)}, timeout=10)
            resp.raise_for_status()
            return float(resp.json()["price"])
        except Exception as exc:
            logger.warning("Не удалось получить цену %s: %s", symbol, exc)
            return None

    # ---------------------------------------------------------------- orders
    def create_order(self, symbol: str, side: str, quantity: float,
                     ref_price: float, order_type: str = "MARKET",
                     client_order_id: Optional[str] = None) -> OrderResult:
        """quantity — для BUY это сумма USDT (quoteOrderQty), для SELL тоже USDT-эквивалент.

        Идемпотентность (v2.1): client_order_id передаётся на Binance параметром
        newClientOrderId — при ретрае после таймаута сеть не породит дубль ордера.
        """
        side = side.upper()
        order_type = order_type.upper()
        symbol_norm = normalize_symbol(symbol)
        if quantity <= 0:
            return OrderResult("-", symbol_norm, side, order_type, quantity, 0, None, "REJECTED",
                               raw={"reason": "quantity<=0"})

        # проверка minNotional по правилам биржи (защита от -1013 в live и мусора в paper)
        filters = self.get_filters(symbol_norm)
        if quantity < filters.get("min_notional", CONFIG.min_notional_usdt):
            return OrderResult("-", symbol_norm, side, order_type, quantity, 0, None, "REJECTED",
                               raw={"reason": f"below minNotional {filters}"})

        # идемпотентность: если ордер с таким clientOrderId уже отправлялся в этой
        # сессии — не дублируем запрос (защита от ретраев после таймаута сети)
        if client_order_id and client_order_id in self._sent_coids:
            logger.warning("Ордер %s уже отправлен — повтор подавлен (идемпотентность)",
                           client_order_id)
            return OrderResult(client_order_id, symbol_norm, side, order_type, quantity, 0,
                               None, "REJECTED", raw={"reason": "duplicate clientOrderId"})

        if self.live:
            res = self._live_order(symbol_norm, side, quantity, order_type, client_order_id)
        else:
            res = self._paper_order(symbol_norm, side, quantity, ref_price, order_type,
                                    client_order_id)
        if client_order_id:
            self._sent_coids.add(client_order_id)
        return res

    def _live_order(self, symbol: str, side: str, quantity: float, order_type: str,
                    client_order_id: Optional[str] = None) -> OrderResult:
        params: dict[str, Any] = {"symbol": symbol, "side": side, "type": order_type}
        if order_type == "MARKET":
            params["quoteOrderQty"] = round(quantity, 8)  # покупка на сумму USDT
        else:
            raise NotImplementedError("v2 поддерживает live MARKET ордера; LIMIT — в плане развития")
        if client_order_id:
            params["newClientOrderId"] = client_order_id[:36]
        try:
            data = self._signed_request("POST", "/api/v3/order", params)
            executed = float(data.get("executedQty", 0) or 0)
            avg_price = float(data.get("avgPrice", 0) or 0) or None
            status = data.get("status", "NEW")
            fee = sum(float(f.get("commission", 0) or 0) for f in data.get("fills", [])
                      if isinstance(f, dict))
            logger.info("LIVE ордер %s %s qty=%s status=%s", symbol, side, executed, status)
            return OrderResult(str(data.get("orderId", "-")), symbol, side, "MARKET",
                               quantity, executed, avg_price, status, fee=fee, raw=data)
        except Exception as exc:
            logger.error("LIVE ордер отклонён: %s", exc)
            return OrderResult(client_order_id or "-", symbol, side, "MARKET", quantity, 0, None,
                               "REJECTED", raw={"error": str(exc)})

    def _paper_order(self, symbol: str, side: str, quantity_usdt: float,
                     ref_price: float, order_type: str,
                     client_order_id: Optional[str] = None) -> OrderResult:
        """Детерминированная симуляция: спред+проскальзывание+комиссия, честный учёт баланса."""
        if ref_price is None or ref_price <= 0:
            return OrderResult("-", symbol, side, order_type, quantity_usdt, 0, None, "REJECTED",
                               raw={"reason": "no reference price"})
        slip = CONFIG.slippage
        exec_price = ref_price * (1 + slip) if side == "BUY" else ref_price * (1 - slip)
        base_qty = quantity_usdt / exec_price
        # округление объёма до шага лота (как на реальной бирже) + повторная проверка notional
        filters = self.get_filters(symbol)
        step = filters.get("step_size", 0)
        if step and step > 0:
            base_qty = self.round_step(base_qty, step)
        if base_qty <= 0 or base_qty * exec_price < filters.get("min_notional", 10.0):
            return OrderResult("-", symbol, side, order_type, quantity_usdt, 0, None, "REJECTED",
                               raw={"reason": "qty below lot/minNotional after rounding"})
        fee = quantity_usdt * CONFIG.taker_fee

        if side == "BUY":
            cost = quantity_usdt + fee
            if cost > self.paper_balance:
                logger.warning("PAPER: недостаточно средств (%.2f < %.2f)", self.paper_balance, cost)
                return OrderResult("paper", symbol, side, order_type, quantity_usdt, 0, None,
                                   "REJECTED", raw={"reason": "insufficient balance"})
            self.paper_balance -= cost
        else:
            self.paper_balance += quantity_usdt - fee

        oid = client_order_id or f"paper_{int(time.time() * 1000)}"
        logger.info("PAPER %s %s: qty=%.6f баз. ед. @ %.2f (комиссия %.4f)",
                    side, symbol, base_qty, exec_price, fee)
        return OrderResult(oid, symbol, side, order_type, quantity_usdt, base_qty,
                           exec_price, "FILLED", fee=fee,
                           raw={"base_qty": base_qty, "mode": "paper"})

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "ExchangeClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
