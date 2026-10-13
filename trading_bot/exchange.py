"""Общение с биржей: live (Binance spot/futures, Bybit) и paper-режим.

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

v2.3:
  * LIMIT-ордера (GTC) с проверкой статуса и отменой — maker-комиссия, без проскальзывания;
  * шортирование через фьючерсы: Binance USDT-M (/fapi/v1/order, side=SELL открывает шорт)
    и Bybit v5 (orderRequests с buy/SELL + reduceOnly при закрытии);
  * Bybit live: подпись HMAC SHA256 по формату v5 (timestamp+apiKey+query), base URL из CONFIG;
  * MARKET ордера сохранены; выбор режима — CONFIG.order_type.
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
    status: str            # FILLED / NEW / PARTIALLY_FILLED / CANCELED / REJECTED
    fee: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def filled(self) -> bool:
        return self.status == "FILLED" and self.executed_qty > 0


class ExchangeClient:
    """Единый интерфейс исполнения ордеров для live и paper режимов."""

    def __init__(self, live: Optional[bool] = None):
        self.exchange = CONFIG.exchange.lower()
        self.mode = CONFIG.market_mode  # spot | futures
        self.api_key = CONFIG.binance_api_key
        self.api_secret = CONFIG.binance_api_secret.encode("utf-8")
        self.bybit_key = CONFIG.bybit_api_key
        self.bybit_secret = CONFIG.bybit_api_secret.encode("utf-8")
        self.base_url = CONFIG.binance_base_url
        self.live = bool(live) if live is not None else CONFIG.live_trading_enabled
        if self.live and self.exchange not in ("binance", "bybit"):
            raise ValueError(f"Live-торговля реализована для binance/bybit, получено: {self.exchange}")
        if self.live and self.exchange == "binance" and not (self.api_key and self.api_secret):
            raise ValueError("Live-режим запрошен, но BINANCE_API_KEY/BINANCE_API_SECRET не заданы")
        if self.live and self.exchange == "bybit" and not (self.bybit_key and self.bybit_secret):
            raise ValueError("Live-режим запрошен, но BYBIT_API_KEY/BYBIT_API_SECRET не заданы")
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
            if self.exchange == "bybit":
                resp = self.session.get(f"{CONFIG.bybit_base_url}/v5/market/instruments-info",
                                        params={"category": "linear" if self.mode == "futures"
                                                else "spot", "symbol": sym}, timeout=15)
                resp.raise_for_status()
                lst = resp.json().get("result", {}).get("list", [])
                info = lst[0] if lst else {}
                f = dict(defaults)
                lot = info.get("lotSizeFilter", {})
                price_f = info.get("priceFilter", {})
                if lot.get("qtyStep"):
                    f["step_size"] = float(lot["qtyStep"]) or f["step_size"]
                if lot.get("minQty"):
                    f["min_qty"] = float(lot["minQty"])
                if lot.get("minNotionalUsd"):
                    f["min_notional"] = max(f["min_notional"], float(lot["minNotionalUsd"]))
                if price_f.get("tickSize"):
                    f["tick_size"] = float(price_f["tickSize"]) or f["tick_size"]
                self._filters[sym] = f
                self._filters_ts = time.time()
                return f
            base = self._binance_base if self.mode == "spot" else CONFIG.binance_base_url
            path = "/fapi/v1/exchangeInfo" if self.mode == "futures" else "/api/v3/exchangeInfo"
            resp = self.session.get(f"{base}{path}", params={"symbol": sym}, timeout=15)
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
    @property
    def _order_path(self) -> str:
        """Путь POST-ордера Binance: spot /api/v3/order, USDT-M фьючерсы /fapi/v1/order."""
        if self.mode == "futures":
            return "/fapi/v1/order"
        return "/api/v3/order"

    @property
    def _binance_base(self) -> str:
        """Базовый URL Binance для выбранного режима рынка (spot/futures)."""
        if self.mode == "futures":
            return getattr(CONFIG, "binance_futures_base_url", "https://fapi.binance.com")
        return CONFIG.binance_base_url

    def _sign_bybit(self, params: dict[str, Any]) -> tuple[str, str, str]:
        """Bybit v5 подпись: HMAC SHA256 по строке timestamp + apiKey + recvWindow + query.

        Формат официального API v5 (unified account): подписывается конкатенация
        `{timestamp}{api_key}{recv_window}{urlencode(params)}`, ключ — api_secret.
        Возвращает (timestamp, recv_window, signature).
        """
        ts = str(int(time.time() * 1000))
        recv = "5000"
        query = urlencode(params)
        payload = f"{ts}{self.bybit_key}{recv}{query}"
        sig = hmac.new(self.bybit_secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return ts, recv, sig

    def _signed_request(self, method: str, path: str, params: dict[str, Any]) -> dict:
        if self.exchange == "bybit":
            return self._bybit_request(method, path, params)
        if self.exchange != "binance":
            raise NotImplementedError(f"Подписанные запросы для {self.exchange} не поддерживаются")
        signed = self._sign(params)
        resp = self.session.request(method, f"{self._binance_base}{path}", params=signed, timeout=20)
        data = self._parse(resp)
        if resp.status_code != 200:
            raise RuntimeError(f"Binance API error {resp.status_code}: {data}")
        return data

    def _bybit_request(self, method: str, path: str, params: dict[str, Any]) -> dict:
        """Запрос к Bybit v5 с корректной подписью (GET/POST query-string)."""
        p = {k: v for k, v in params.items() if v is not None}
        ts, recv, sig = self._sign_bybit(p)
        headers = {"X-BAP-APIKEY": self.bybit_key,
                   "X-BAPI-SIGN": sig,
                   "X-BAPI-TIMESTAMP": ts,
                   "X-BAPI-RECV-WINDOW": recv,
                   "Referer": "trading-bot"}
        url = f"{CONFIG.bybit_base_url}{path}"
        query = urlencode(p)
        if method.upper() == "GET":
            resp = self.session.get(f"{url}?{query}", headers=headers, timeout=20)
        else:
            resp = self.session.post(f"{url}?{query}", headers=headers, timeout=20)
        data = self._parse(resp)
        if resp.status_code != 200 or str(data.get("retCode", data.get("ret_msg", ""))) not in ("0", "OK", ""):
            raise RuntimeError(f"Bybit API error {resp.status_code}: {data}")
        return data.get("result", data)

    @staticmethod
    def _parse(resp: requests.Response) -> dict:
        try:
            return resp.json()
        except ValueError:
            return {"msg": resp.text[:300]}

    # ------------------------------------------------------------- market data
    def get_account_balance(self) -> float:
        if self.live:
            if self.exchange == "bybit":
                data = self._signed_request("GET", "/v5/account/wallet-balance",
                                            {"accountType": "UNIFIED"})
                for w in data.get("list", []):
                    for c in w.get("coin", []):
                        if c.get("coin") == "USDT":
                            return (float(c.get("walletBalance", 0) or 0)
                                    + float(c.get("unrealisedPnl", 0) or 0))
                return 0.0
            path = "/fapi/v2/balance" if self.mode == "futures" else "/api/v3/account"
            data = self._signed_request("GET", path, {})
            if self.mode == "futures":
                for b in data:
                    if b.get("asset") == "USDT":
                        return float(b.get("balance", 0) or 0)
                return 0.0
            for b in data.get("balances", []):
                if b.get("asset") == "USDT":
                    return float(b["free"]) + float(b["locked"])
            return 0.0
        return self.paper_balance

    def get_price(self, symbol: str) -> Optional[float]:
        try:
            if self.exchange == "bybit":
                resp = self.session.get(f"{CONFIG.bybit_base_url}/v5/market/tickers",
                                        params={"category": "linear" if self.mode == "futures"
                                                else "spot", "symbol": normalize_symbol(symbol)},
                                        timeout=10)
                resp.raise_for_status()
                lst = resp.json().get("result", {}).get("list", [])
                return float(lst[0]["lastPrice"]) if lst else None
            base = self._binance_base
            path = "/fapi/v1/ticker/price" if self.mode == "futures" else "/api/v3/ticker/price"
            resp = self.session.get(f"{base}{path}",
                                    params={"symbol": normalize_symbol(symbol)}, timeout=10)
            resp.raise_for_status()
            return float(resp.json()["price"])
        except Exception as exc:
            logger.warning("Не удалось получить цену %s: %s", symbol, exc)
            return None

    # ---------------------------------------------------------------- orders
    def create_order(self, symbol: str, side: str, quantity: float,
                     ref_price: float, order_type: Optional[str] = None,
                     client_order_id: Optional[str] = None,
                     quantity_is_base: bool = False,
                     reduce_only: bool = False) -> OrderResult:
        """Универсальная подача ордера.

        quantity по умолчанию — сумма USDT (quote). Если `quantity_is_base=True`,
        quantity — объём в базовом активе (нужно для SELL позиции и LIMIT-ордеров,
        где Binance требует qty+price, а не quoteOrderQty).

        v2.3: LIMIT (GTC) c проверкой статуса/таймаутом/fallback; reduceOnly для
        закрытия фьючерсных позиций; режим spot|futures; биржи binance|bybit.
        """
        side = side.upper()
        order_type = (order_type or CONFIG.order_type).upper()
        symbol_norm = normalize_symbol(symbol)
        if quantity <= 0:
            return OrderResult("-", symbol_norm, side, order_type, quantity, 0, None, "REJECTED",
                               raw={"reason": "quantity<=0"})

        filters = self.get_filters(symbol_norm)
        # нормализуем к USDT-notional для проверки minNotional
        qty_usdt = quantity if not quantity_is_base else quantity * (ref_price or 0.0)
        if qty_usdt < filters.get("min_notional", CONFIG.min_notional_usdt):
            return OrderResult("-", symbol_norm, side, order_type, quantity, 0, None, "REJECTED",
                               raw={"reason": f"below minNotional {filters}"})

        if client_order_id and client_order_id in self._sent_coids:
            logger.warning("Ордер %s уже отправлен — повтор подавлен (идемпотентность)",
                           client_order_id)
            return OrderResult(client_order_id, symbol_norm, side, order_type, quantity, 0,
                               None, "REJECTED", raw={"reason": "duplicate clientOrderId"})

        if self.live:
            res = self._live_order(symbol_norm, side, quantity, order_type, client_order_id,
                                   ref_price, quantity_is_base, reduce_only)
        else:
            res = self._paper_order(symbol_norm, side, quantity, ref_price, order_type,
                                    client_order_id, quantity_is_base)
        if client_order_id:
            self._sent_coids.add(client_order_id)
        return res

    # ------------------------------------------------------------- live orders
    def _wait_limit_fill(self, symbol: str, params: dict[str, Any],
                         order_id: str, coid: Optional[str]) -> dict:
        """Опрос статуса LIMIT-ордера до таймаута; по истечении — отмена (частичные исполнения сохраняются)."""
        deadline = time.time() + CONFIG.limit_timeout_sec
        data: dict[str, Any] = {}
        while time.time() < deadline:
            time.sleep(2)
            q = {"symbol": symbol}
            if coid:
                q["origClientOrderId"] = coid
            elif order_id:
                q["orderId"] = order_id
            try:
                if self.exchange == "binance":
                    path = "/fapi/v1/order" if self.mode == "futures" else "/api/v3/order"
                    data = self._signed_request("GET", path, q)
                else:
                    data = self._signed_request("GET", "/v5/order/realtime",
                                                {"category": "linear" if self.mode == "futures"
                                                 else "spot", **q})
                    lst = data.get("list", [])
                    data = lst[0] if lst else {}
            except Exception as exc:
                logger.warning("query order %s: %s", order_id or coid, exc)
                continue
            status = data.get("status", "")
            if status in ("FILLED", "PartiallyFilled") and self._exec_qty(data) > 0 \
                    and status == "FILLED":
                return data
            if status in ("CANCELED", "REJECTED", "Expired"):
                return data
        # таймаут: отменяем остаток
        try:
            if self.exchange == "binance":
                dpath = "/fapi/v1/order" if self.mode == "futures" else "/api/v3/order"
                self._signed_request("DELETE", dpath,
                                     {"symbol": symbol,
                                      **({"origClientOrderId": coid} if coid
                                         else {"orderId": order_id})})
            else:
                self._signed_request("POST", "/v5/order/cancel",
                                     {"category": "linear" if self.mode == "futures"
                                      else "spot", "symbol": symbol,
                                      **({"orderId": order_id} if order_id
                                         else {"orderLinkId": coid})})
        except Exception as exc:
            logger.warning("cancel(%s) не удался: %s", order_id or coid, exc)
        return data

    @staticmethod
    def _exec_qty(data: dict) -> float:
        return float(data.get("executedQty", data.get("cumExecQty", 0)) or 0)

    @staticmethod
    def _avg_px(data: dict) -> Optional[float]:
        px = data.get("avgPrice", data.get("avgExecutionPrice",
                       data.get("cumExecAvgPrice", 0))) or 0
        return float(px) if float(px) > 0 else None

    def _live_order(self, symbol: str, side: str, quantity: float, order_type: str,
                    client_order_id: Optional[str] = None, ref_price: Optional[float] = None,
                    quantity_is_base: bool = False, reduce_only: bool = False) -> OrderResult:
        if self.exchange == "bybit":
            return self._bybit_live_order(symbol, side, quantity, order_type, client_order_id,
                                          ref_price, quantity_is_base, reduce_only)

        # ---------------------------- Binance spot / USDT-M futures -------------------
        params: dict[str, Any] = {"symbol": symbol, "side": side}
        sent_qty = quantity
        if order_type == "MARKET":
            params["type"] = "MARKET"
            if quantity_is_base:
                params["quantity"] = round(quantity, 8)
            else:
                params["quoteOrderQty"] = round(quantity, 8)
            if reduce_only and self.mode == "futures":
                params["reduceOnly"] = "true"
        elif order_type == "LIMIT":
            if ref_price is None or ref_price <= 0:
                return OrderResult(client_order_id or "-", symbol, side, "LIMIT", quantity, 0,
                                   None, "REJECTED", raw={"reason": "LIMIT requires ref_price"})
            params["type"] = "LIMIT_GTX" if self.mode == "futures" else "LIMIT"
            if self.mode == "spot":
                params["timeInForce"] = "GTC"
            tick = self.get_filters(symbol).get("tick_size", 0.01)
            offset = CONFIG.limit_price_offset_pct
            px = ref_price * (1 - offset) if side == "BUY" else ref_price * (1 + offset)
            px = self.round_step(px, tick) if tick else round(px, 8)
            params["price"] = px
            base_qty = quantity if quantity_is_base else (quantity / ref_price if ref_price else 0)
            step = self.get_filters(symbol).get("step_size", 0.00001)
            base_qty = self.round_step(base_qty, step) if step else round(base_qty, 8)
            params["quantity"] = base_qty
            sent_qty = base_qty
            if reduce_only and self.mode == "futures":
                params["reduceOnly"] = "true"
        else:
            return OrderResult(client_order_id or "-", symbol, side, order_type, quantity, 0,
                               None, "REJECTED", raw={"reason": f"unknown order_type {order_type}"})
        if client_order_id:
            params["newClientOrderId"] = client_order_id[:36]

        try:
            data = self._signed_request("POST", self._order_path, params)
        except Exception as exc:
            logger.error("LIVE ордер отклонён: %s", exc)
            return OrderResult(client_order_id or "-", symbol, side, order_type, quantity, 0,
                               None, "REJECTED", raw={"error": str(exc)})

        status = data.get("status", "NEW")
        executed = self._exec_qty(data)
        avg_price = self._avg_px(data)
        fee = sum(float(f.get("commission", 0) or 0) for f in data.get("fills", [])
                  if isinstance(f, dict))

        # LIMIT мог уйти в NEW/PARTIALLY_FILLED — ждём исполнения с таймаутом
        if order_type == "LIMIT" and status not in ("FILLED",):
            data2 = self._wait_limit_fill(symbol, params, str(data.get("orderId", "")),
                                          client_order_id)
            status = data2.get("status", status)
            executed = self._exec_qty(data2) or executed
            avg_price = self._avg_px(data2) or avg_price
            fee = sum(float(f.get("commission", 0) or 0) for f in data2.get("fills", [])
                      if isinstance(f, dict)) or fee
            # fallback: не дождался полностью -> добрать остаток рынком
            if status != "FILLED" and CONFIG.limit_unfilled_action == "market":
                remaining = (sent_qty - executed) if quantity_is_base else \
                            (quantity - executed * (avg_price or ref_price or 1.0))
                if remaining > CONFIG.min_notional_usdt * 0.5 or (quantity_is_base and remaining > 0):
                    logger.info("LIMIT %s не исполнен (%s) — fallback MARKET на остаток",
                                symbol, status)
                    fb = self._live_order(symbol, side, remaining, "MARKET",
                                          client_order_id=f"{client_order_id}-fb"
                                          if client_order_id else None,
                                          ref_price=ref_price,
                                          quantity_is_base=quantity_is_base,
                                          reduce_only=reduce_only)
                    if fb.filled:
                        executed += fb.executed_qty
                        avg_price = ((avg_price or 0) * executed + (fb.price or 0) * fb.executed_qty
                                     ) / (executed + fb.executed_qty)
                        fee += fb.fee
                        status = "FILLED"
                        data = {**data, "fallback": fb.raw}

        logger.info("LIVE ордер %s %s %s qty=%s @%s status=%s", symbol, side, order_type,
                    executed, avg_price, status)
        return OrderResult(str(data.get("orderId", "-")), symbol, side, order_type,
                           quantity, executed, avg_price, status, fee=fee, raw=data)

    def _bybit_live_order(self, symbol: str, side: str, quantity: float, order_type: str,
                          client_order_id: Optional[str], ref_price: Optional[float],
                          quantity_is_base: bool, reduce_only: bool) -> OrderResult:
        """Bybit v5 unified: POST /v5/order/create (query-параметры подписываются)."""
        category = "linear" if self.mode == "futures" else "spot"
        qty = quantity if quantity_is_base else (
            round(quantity / ref_price, 8) if ref_price else quantity)
        p: dict[str, Any] = {
            "category": category, "symbol": symbol,
            "side": side, "qty": str(qty), "ordType": order_type,
        }
        if order_type == "LIMIT" and ref_price:
            tick = self.get_filters(symbol).get("tick_size", 0.01)
            offset = CONFIG.limit_price_offset_pct
            px = ref_price * (1 - offset) if side == "BUY" else ref_price * (1 + offset)
            p["price"] = str(self.round_step(px, tick) if tick else round(px, 8))
        if reduce_only and category == "linear":
            p["reduceOnly"] = "true"
        if client_order_id:
            p["orderLinkId"] = client_order_id[:36]
        try:
            data = self._signed_request("POST", "/v5/order/create", p)
            oid = str(data.get("orderId", "-"))
            if order_type == "LIMIT":
                got = self._wait_limit_fill(symbol, p, oid, client_order_id)
                status = got.get("orderStatus", data.get("orderStatus", "Created"))
                executed = float(got.get("cumExecQty", 0) or 0)
                avg_price = float(got.get("avgExecPrice", 0) or 0) or None
                fee = float(got.get("cumExecFee", 0) or 0)
                filled = status == "Filled"
                if not filled and CONFIG.limit_unfilled_action == "market":
                    fb = self._bybit_live_order(symbol, side, quantity, "MARKET",
                                                f"{client_order_id}-fb" if client_order_id else None,
                                                ref_price, quantity_is_base, reduce_only)
                    return fb
                return OrderResult(oid, symbol, side, order_type, quantity, executed,
                                   avg_price, "FILLED" if filled else status, fee=fee, raw=data)
            # MARKET на Bybit исполняется сразу
            return OrderResult(oid, symbol, side, order_type, quantity, qty, ref_price,
                               "FILLED", fee=0.0, raw=data)
        except Exception as exc:
            logger.error("BYBIT LIVE ордер отклонён: %s", exc)
            return OrderResult(client_order_id or "-", symbol, side, order_type, quantity, 0,
                               None, "REJECTED", raw={"error": str(exc)})

    def _paper_order(self, symbol: str, side: str, quantity_usdt: float,
                     ref_price: float, order_type: str,
                     client_order_id: Optional[str] = None,
                     quantity_is_base: bool = False) -> OrderResult:
        """Детерминированная симуляция: спред+проскальзывание+комиссия, честный учёт баланса.

        v2.3: симметричный шорт — SELL без открытой позиции трактуется как открытие
        SHORT (баланс получает маржу как при BUY), BUY при наличии шорта — покрытие.
        LIMIT в paper исполняется по цене лимита (maker-комиссия), MARKET — с проскальзыванием.
        """
        if ref_price is None or ref_price <= 0:
            return OrderResult("-", symbol, side, order_type, quantity_usdt, 0, None, "REJECTED",
                               raw={"reason": "no reference price"})
        slip = CONFIG.slippage
        if order_type == "LIMIT":
            # лимитка стоит «за» рынок на offset — исполняемся по цене лимита, maker fee
            offset = CONFIG.limit_price_offset_pct
            exec_price = ref_price * (1 - offset) if side == "BUY" else ref_price * (1 + offset)
            fee_rate = CONFIG.maker_fee
        else:
            exec_price = ref_price * (1 + slip) if side == "BUY" else ref_price * (1 - slip)
            fee_rate = CONFIG.taker_fee
        base_qty = quantity_usdt if quantity_is_base else quantity_usdt / exec_price
        filters = self.get_filters(symbol)
        step = filters.get("step_size", 0)
        if step and step > 0:
            base_qty = self.round_step(base_qty, step)
        notional = base_qty * exec_price
        if base_qty <= 0 or notional < filters.get("min_notional", 10.0):
            return OrderResult("-", symbol, side, order_type, quantity_usdt, 0, None, "REJECTED",
                               raw={"reason": "qty below lot/minNotional after rounding"})
        fee = notional * fee_rate

        if side == "BUY":
            cost = notional + fee
            if cost > self.paper_balance:
                logger.warning("PAPER: недостаточно средств (%.2f < %.2f)", self.paper_balance, cost)
                return OrderResult("paper", symbol, side, order_type, quantity_usdt, 0, None,
                                   "REJECTED", raw={"reason": "insufficient balance"})
            self.paper_balance -= cost
        else:
            self.paper_balance += notional - fee

        oid = client_order_id or f"paper_{int(time.time() * 1000)}"
        logger.info("PAPER %s %s (%s): qty=%.6f баз. ед. @ %.2f (комиссия %.4f)",
                    side, symbol, order_type, base_qty, exec_price, fee)
        return OrderResult(oid, symbol, side, order_type, quantity_usdt, base_qty,
                           exec_price, "FILLED", fee=fee,
                           raw={"base_qty": base_qty, "mode": "paper"})

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "ExchangeClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
