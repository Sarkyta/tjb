"""Межсистемная коммуникация: шина событий + внешние уведомления.

Улучшения против прошлой версии:
  * единый структурированный журнал событий (JSONL) — любой внешний сервис
    (дашборд, Telegram-бот, аналитика) может читать один формат;
  * webhook-уведомления (Telegram/Discord/Slack совместимый payload) с ретраями и
    graceful-degradation: нет URL или нет сети — бот продолжает работать;
  * подписчики событий внутри процесса (модули развязаны: risk не знает про exchange и наоборот);
  * никакого «огоня» asyncio+threading+Queue из старого кода — одна понятная шина.
"""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from .config import CONFIG
from .logger import logger

Listener = Callable[["BotEvent"], None]


@dataclass
class BotEvent:
    kind: str                      # signal | order | position_open | position_close | error | info
    symbol: str = ""
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EventBus:
    """Локальная шина + персистентный JSONL-лог + внешний webhook."""

    def __init__(self, events_log: Optional[str] = None, webhook_url: Optional[str] = None):
        self._listeners: dict[str, list[Listener]] = defaultdict(list)
        self._lock = threading.Lock()
        self.events_log = Path(events_log or CONFIG.events_log)
        self.webhook_url = webhook_url if webhook_url is not None else CONFIG.notify_webhook_url
        self.events_log.parent.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------- subscribe
    def on(self, kind: str, listener: Listener) -> None:
        """Подписка на события определённого типа ('*' — все)."""
        with self._lock:
            self._listeners[kind].append(listener)

    # ------------------------------------------------------------ publish
    def publish(self, event: BotEvent) -> None:
        self._append_jsonl(event)
        listeners: list[Listener] = []
        with self._lock:
            listeners = list(self._listeners.get(event.kind, [])) + \
                        list(self._listeners.get("*", []))
        for fn in listeners:
            try:
                fn(event)
            except Exception as exc:  # слушатель не должен ронять ядро
                logger.warning("Ошибка слушателя события %s: %s", event.kind, exc)
        if event.kind in ("order", "position_open", "position_close", "error"):
            self._notify_async(event)

    def emit(self, kind: str, symbol: str = "", message: str = "", **data: Any) -> BotEvent:
        ev = BotEvent(kind=kind, symbol=symbol, message=message, data=data)
        self.publish(ev)
        return ev

    # -------------------------------------------------------------- jsonl
    def _append_jsonl(self, event: BotEvent) -> None:
        try:
            with self.events_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.warning("Не удалось записать событие в JSONL: %s", exc)

    # ------------------------------------------------------------ webhook
    def _notify_async(self, event: BotEvent) -> None:
        if not self.webhook_url:
            return
        threading.Thread(target=self._send_webhook, args=(event,), daemon=True).start()

    def _send_webhook(self, event: BotEvent, max_attempts: int = 3) -> None:
        text = self._format_message(event)
        payload_candidates = [
            {"text": text},                                   # generic / Slack-style
            {"content": text[:1900]},                        # Discord
        ]
        body = payload_candidates[0]
        # для Telegram нужен {"text": ...}; если URL телеграмный — оставляем как есть
        if "telegram" in self.webhook_url or "sendMessage" in self.webhook_url:
            body = {"text": text}
        for attempt in range(1, max_attempts + 1):
            try:
                resp = requests.post(self.webhook_url, json=body, timeout=8)
                if resp.status_code < 300:
                    return
                logger.warning("Webhook ответ %d (попытка %d/%d)", resp.status_code,
                               attempt, max_attempts)
            except requests.RequestException as exc:
                logger.warning("Webhook ошибка (попытка %d/%d): %s", attempt, max_attempts, exc)
            time.sleep(min(2 ** attempt, 15))
        logger.error("Webhook недоступен — уведомление потеряно (не критично для бота)")

    @staticmethod
    def _format_message(event: BotEvent) -> str:
        d = event.data
        icon = {"signal": "📊", "order": "🧾", "position_open": "🟢",
                "position_close": "🔴", "error": "⚠️", "info": "ℹ️"}.get(event.kind, "•")
        parts = [f"{icon} [{event.kind.upper()}] {event.symbol}".strip()]
        if event.message:
            parts.append(event.message)
        for key in ("side", "qty_usdt", "entry_price", "exit_price", "pnl", "confidence",
                    "stop_loss", "take_profit", "reason"):
            if key in d and d[key] is not None:
                val = d[key]
                parts.append(f"{key}: {val:.4f}" if isinstance(val, float) else f"{key}: {val}")
        parts.append(f"_({event.ts})_")
        return "\n".join(parts)
