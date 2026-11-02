"""Устойчивость сети: экспоненциальный backoff + retry для всех вызовов биржи.

ЭТАП 1.2: единый механизм повторов вместо разрозненных ``time.sleep`` в модулях.

Правила:
  * повторляются только «сетевые» и временные ошибки транспорта
    (:class:`NetworkError`, HTTP 5xx, HTTP 429/418 с ``Retry-After``);
  * бизнес-ошибки API (4xx кроме 429) НЕ ретраятся — они не проходят
    бесконечно долго, а означают отвергнутый запрос;
  * backoff экспоненциальный с джиттером, ограничен ``max_delay``;
  * синхронная (:func:`retry_sync`) и асинхронная (:func:`retry_async`) версии —
    одна политика повторов для REST и WS стеков.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from dataclasses import dataclass
from functools import wraps
from typing import Any, Awaitable, Callable, Iterable, Optional, TypeVar

logger = logging.getLogger("trading_bot")

T = TypeVar("T")


class NetworkError(Exception):
    """Ошибка транспорта (timeout / DNS / connection reset). Подлежит ретраю."""


class RetryableHTTPError(NetworkError):
    """HTTP 5xx или rate-limit (429/418). Подлежит ретраю, уважает Retry-After."""

    def __init__(self, status: int, message: str = "", retry_after: Optional[float] = None):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.retry_after = retry_after


class NonRetryableHTTPError(RuntimeError):
    """HTTP 4xx (кроме 429/418): запрос отвергнут биржей — повтор бессмысленен."""


@dataclass
class RetryPolicy:
    """Конфигурация политики повторов.

    :param max_attempts: общее число попыток (1 = без ретраев).
    :param base_delay: стартовая задержка, сек.
    :param factor: множитель backoff.
    :param max_delay: потолок задержки, сек.
    :param jitter: доля случайного джиттера (0..1) — защита от thundering herd.
    """

    max_attempts: int = 5
    base_delay: float = 0.5
    factor: float = 2.0
    max_delay: float = 60.0
    jitter: float = 0.25

    def delay(self, attempt: int) -> float:
        """Задержка перед попыткой ``attempt`` (1-based), с джиттером."""
        raw = min(self.base_delay * (self.factor ** (attempt - 1)), self.max_delay)
        if self.jitter > 0:
            raw *= 1.0 + random.uniform(-self.jitter, self.jitter)
        return max(0.0, raw)


def _retry_after(err: BaseException) -> Optional[float]:
    return getattr(err, "retry_after", None)


def retry_sync(policy: RetryPolicy,
               on_retry: Optional[Callable[[int, float, BaseException], None]] = None,
               retry_on: tuple[type[BaseException], ...] = (NetworkError,)):
    """Декоратор: ретраи с backoff для синхронных функций (requests-стек, legacy)."""

    def deco(fn: Callable[..., T]) -> Callable[..., T]:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last: BaseException | None = None
            for attempt in range(1, policy.max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except retry_on as exc:  # noqa: PERF203
                    last = exc
                    if attempt >= policy.max_attempts:
                        break
                    wait = _retry_after(exc) or policy.delay(attempt)
                    if on_retry:
                        on_retry(attempt, wait, exc)
                    else:
                        logger.warning("%s: попытка %d/%d (%s), пауза %.1f c",
                                       fn.__name__, attempt, policy.max_attempts, exc, wait)
                    time.sleep(wait)
            assert last is not None
            raise last
        return wrapper
    return deco


def retry_async(policy: RetryPolicy,
                on_retry: Optional[Callable[[int, float, BaseException], None]] = None,
                retry_on: tuple[type[BaseException], ...] = (NetworkError,)):
    """Декоратор: ретраи с backoff для корутин (aiohttp / ccxt.pro)."""

    def deco(fn: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        @wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            last: BaseException | None = None
            for attempt in range(1, policy.max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except asyncio.CancelledError:
                    raise
                except retry_on as exc:  # noqa: PERF203
                    last = exc
                    if attempt >= policy.max_attempts:
                        break
                    wait = _retry_after(exc) or policy.delay(attempt)
                    if on_retry:
                        on_retry(attempt, wait, exc)
                    else:
                        logger.warning("%s: попытка %d/%d (%s), пауза %.1f c",
                                       fn.__name__, attempt, policy.max_attempts, exc, wait)
                    await asyncio.sleep(wait)
            assert last is not None
            raise last
        return wrapper
    return deco


def classify_http_error(status: int, body: str = "",
                        retry_after_header: Optional[str] = None) -> Exception:
    """Превращает HTTP-статус в ошибку с правильной стратегией повтора.

    * 429/418 -> :class:`RetryableHTTPError` (+ Retry-After, если задан);
    * 5xx      -> :class:`RetryableHTTPError`;
    * иначе    -> :class:`NonRetryableHTTPError` (не ретраится).
    """
    ra: Optional[float] = None
    if retry_after_header:
        try:
            ra = float(retry_after_header)
        except ValueError:
            ra = None
    if status in (429, 418) or status >= 500:
        return RetryableHTTPError(status, body[:200], retry_after=ra)
    return NonRetryableHTTPError(f"HTTP {status}: {body[:200]}")


def with_retries(fn: Callable[[], T], policy: RetryPolicy,
                 retry_on: Iterable[type[BaseException]] = (NetworkError,),
                 sleep_fn: Callable[[float], Any] = time.sleep) -> T:
    """Процедурная версия ретраев (удобна для точечных вызовов и тестов)."""
    retry_on = tuple(retry_on)
    last: BaseException | None = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return fn()
        except retry_on as exc:  # noqa: PERF203
            last = exc
            if attempt >= policy.max_attempts:
                break
            wait = _retry_after(exc) or policy.delay(attempt)
            logger.warning("повтор %d/%d через %.1f c: %s",
                           attempt, policy.max_attempts, wait, exc)
            sleep_fn(wait)
    assert last is not None
    raise last
