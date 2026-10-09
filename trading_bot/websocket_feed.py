"""WebSocket-поток котировок Binance с автопереподключением.

Исправления прошлой версии:
  * старый WebSocketManager создавал задачу в конструкторе и терял сообщения при обрыве;
    здесь — явный `start()/stop()`, буфер последних цен на поток, backoff-переподключение,
    корректная обработка CancelledError и закрытие соединения;
  * нет утечки задач: все фоновые таски отслеживаются и отменяются в stop();
  * библиотека websockets v12+ (новый API `websockets.connect` без loop-параметров).
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Optional

from .config import CONFIG
from .data_feed import normalize_symbol
from .logger import logger

try:
    import websockets
except ImportError:  # pragma: no cover
    websockets = None
    logger.warning("websockets не установлен — live-поток будет недоступен")


class PriceStream:
    """Подписка на <symbol>@ticker для списка символов; хранит последнюю цену каждого."""

    def __init__(self, symbols: Optional[list[str]] = None):
        self.symbols = [normalize_symbol(s) for s in (symbols or CONFIG.symbols)]
        self.latest: dict[str, dict] = {}   # symbol -> {price, ts, change_pct}
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    def get_price(self, symbol: str) -> Optional[float]:
        entry = self.latest.get(normalize_symbol(symbol))
        if not entry:
            return None
        if time.time() - entry["ts"] > 3 * CONFIG.update_interval_sec:
            return None  # данные устарели — считаем поток недоступным
        return float(entry["price"])

    async def start(self) -> None:
        if websockets is None or not CONFIG.use_websocket:
            logger.info("WebSocket отключён (библиотека недоступна или use_websocket=False)")
            return
        if self._task and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._run(), name="binance_ws_stream")
        logger.info("WebSocket-поток запущен для %s", ", ".join(self.symbols))

    async def _run(self) -> None:
        streams = "/".join(f"{s.lower()}@ticker" for s in self.symbols)
        url = f"{CONFIG.binance_ws_url}/{streams}"
        backoff = 1
        while not self._stop.is_set():
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=20,
                                              close_timeout=5, max_queue=200) as ws:
                    self._connected = True
                    backoff = 1
                    logger.info("WebSocket подключён: %s", url)
                    while not self._stop.is_set():
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=60)
                        except asyncio.TimeoutError:
                            continue  # keep-alive не отвечал — переподключимся ниже
                        data = json.loads(msg)
                        sym = data.get("s")
                        if sym:
                            self.latest[sym] = {
                                "price": data.get("c"),
                                "change_pct": data.get("P"),
                                "volume": data.get("v"),
                                "ts": time.time(),
                            }
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._connected = False
                logger.warning("WebSocket оборвался (%s), реконнект через %d с", exc, backoff)
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2, 60)
        self._connected = False
        logger.info("WebSocket-поток остановлен")

    async def stop(self) -> None:
        self._stop.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = None


if __name__ == "__main__":
    async def _demo():
        stream = PriceStream(["BTCUSDT"])
        await stream.start()
        await asyncio.sleep(5)
        print("BTCUSDT live:", stream.get_price("BTCUSDT"))
        await stream.stop()

    asyncio.run(_demo())
