"""Загрузка рыночных данных с каскадом источников и кэшем.

Исправления прошлой версии:
  * yfinance больше не обязателен (в старом коде падал на импорте); Binance REST — основной
    источник, yfinance — запасной, локальный CSV-кэш — страховка при отсутствии сети;
  * добавлена обработка лимитов (HTTP 429/418) с экспоненциальным ожиданием и Retry-After;
  * символы нормализуются (BTC-USD -> BTCUSDT), интервалы картируются корректно;
  * единый формат OHLCV: DatetimeIndex UTC + колонки Open/High/Low/Close/Volume (+taker).
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from .config import CONFIG
from .logger import logger

_INTERVAL_MAP = {  # нативные интервалы Binance
    "1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m",
    "1h": "1h", "2h": "2h", "4h": "4h", "6h": "6h", "8h": "8h", "12h": "12h",
    "1d": "1d", "1w": "1w",
}

_PANDAS_FREQ = {  # длительность бара для проверки «свеча закрыта?»
    "1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min",
    "1h": "1h", "2h": "2h", "4h": "4h", "6h": "6h", "8h": "8h", "12h": "12h",
    "1d": "1D", "1w": "7D",
}


def normalize_symbol(symbol: str) -> str:
    """'BTC-USD' / 'btcusdt' / 'BTC/USDT' -> 'BTCUSDT' (для Binance)."""
    s = symbol.upper().replace("-", "").replace("/", "").replace("_", "")
    if s.endswith("USD") and not s.endswith("USDT"):  # BTCUSD -> BTCUSDT (spot-пара Binance)
        s = s + "T"
    return s


def to_yahoo_symbol(symbol: str) -> str:
    """Обратное преобразование для Yahoo Finance: BTCUSDT -> BTC-USD."""
    s = normalize_symbol(symbol)
    for quote in ("USDT", "BUSD", "FDUSD", "USDC"):
        if s.endswith(quote) and len(s) > len(quote):
            return f"{s[: -len(quote)]}-USD"
    return s


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Сортировка, дедупликация, удаление пустых строк, мягкая интерполяция пропусков."""
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    num_cols = [c for c in df.columns if c != "taker_buy_base"]
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.dropna(subset=["Open", "High", "Low", "Close"], how="all", inplace=True)
    df[num_cols] = df[num_cols].interpolate(limit_direction="both")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    return df


class DataFeed:
    """Каскад источников: Binance REST -> yfinance -> локальный кэш."""

    def __init__(self, cache_dir: Optional[str] = None, timeout: int = 20,
                 max_retries: int = 5):
        self.cache_dir = Path(cache_dir or CONFIG.data_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "trading-bot/2.0"})

    # ------------------------------------------------------------------ cache
    def _cache_path(self, symbol: str) -> Path:
        return self.cache_dir / f"{normalize_symbol(symbol)}_{CONFIG.interval}.csv"

    def _save_cache(self, symbol: str, df: pd.DataFrame) -> None:
        try:
            df.to_csv(self._cache_path(symbol))
        except OSError as exc:  # pragma: no cover
            logger.warning("Не удалось сохранить кэш %s: %s", symbol, exc)

    def _load_cache(self, symbol: str) -> Optional[pd.DataFrame]:
        path = self._cache_path(symbol)
        if not path.exists():
            return None
        try:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            df.index = pd.to_datetime(df.index, utc=True)
            logger.info("Данные %s загружены из локального кэша (%d баров)",
                        normalize_symbol(symbol), len(df))
            return clean_ohlcv(df)
        except Exception as exc:
            logger.warning("Кэш %s повреждён: %s", path, exc)
            return None

    # --------------------------------------------------------------- binance
    def fetch_binance(self, symbol: str, limit: Optional[int] = None) -> Optional[pd.DataFrame]:
        sym = normalize_symbol(symbol)
        interval = _INTERVAL_MAP.get(CONFIG.interval, "1h")
        limit = min(int(limit or CONFIG.history_bars), 1000)
        # v2.3: фьючерсный режим — данные с fapi.binance.com (API v1)
        if CONFIG.market_mode == "futures":
            url = f"{CONFIG.binance_futures_base_url}/fapi/v1/klines"
        else:
            url = f"{CONFIG.binance_base_url}/api/v3/klines"

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(
                    url, params={"symbol": sym, "interval": interval, "limit": limit},
                    timeout=self.timeout,
                )
                if resp.status_code in (429, 418):  # rate limit
                    wait = int(resp.headers.get("Retry-After", 2 ** attempt))
                    logger.warning("Binance rate limit (%d), пауза %d с", resp.status_code, wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                raw = resp.json()
                cols = ["open_time", "Open", "High", "Low", "Close", "Volume",
                        "close_time", "quote_volume", "trades", "taker_buy_base",
                        "taker_buy_quote", "ignore"]
                df = pd.DataFrame(raw, columns=cols)
                df.index = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
                df = df[["Open", "High", "Low", "Close", "Volume", "taker_buy_base"]]
                return clean_ohlcv(df)
            except requests.RequestException as exc:
                wait = min(2 ** attempt, 30)
                logger.warning("Binance REST попытка %d/%d: %s (пауза %d с)",
                               attempt, self.max_retries, exc, wait)
                time.sleep(wait)
        return None

    # -------------------------------------------------------------- yfinance
    def fetch_yfinance(self, symbol: str) -> Optional[pd.DataFrame]:
        try:
            import yfinance as yf  # опциональная зависимость
        except ImportError:
            logger.debug("yfinance не установлен — пропускаем этот источник")
            return None
        yahoo_sym = to_yahoo_symbol(symbol)
        period_map = {"1m": "7d", "5m": "60d", "15m": "60d", "30m": "60d"}
        try:
            kwargs = ({"period": period_map.get(CONFIG.interval, "60d")}
                      if CONFIG.interval in period_map
                      else {"period": "max"})
            df = yf.download(yahoo_sym, interval=CONFIG.interval, progress=False, **kwargs)
            if df is None or df.empty:
                return None
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.rename(columns=str.title)[["Open", "High", "Low", "Close", "Volume"]]
            df.index = pd.to_datetime(df.index, utc=True)
            return clean_ohlcv(df)
        except Exception as exc:
            logger.warning("yfinance(%s) ошибка: %s", yahoo_sym, exc)
            return None

    def fetch_bybit(self, symbol: str, limit: Optional[int] = None) -> Optional[pd.DataFrame]:
        """v2.3: второй источник — Bybit public klines (spot linear). Без ключей."""
        sym = normalize_symbol(symbol)
        interval = _INTERVAL_MAP.get(CONFIG.interval, "1h")
        limit = min(int(limit or CONFIG.history_bars), 1000)
        try:
            resp = self.session.get(f"{CONFIG.bybit_base_url}/v5/market/kline",
                                    params={"category": "linear" if CONFIG.market_mode == "futures"
                                            else "spot",
                                            "symbol": sym, "interval": interval, "limit": limit},
                                    timeout=self.timeout)
            resp.raise_for_status()
            rows = resp.json().get("result", {}).get("list", [])
            if not rows:
                return None
            cols = ["start", "Open", "High", "Low", "Close", "Volume", "turnover"]
            df = pd.DataFrame(list(reversed(rows)), columns=cols)
            df.index = pd.to_datetime(df["start"].astype("int64"), unit="ms", utc=True)
            df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
            return clean_ohlcv(df)
        except Exception as exc:
            logger.warning("Bybit REST (%s): %s", sym, exc)
            return None

    # ------------------------------------------------------------- funding
    def fetch_funding_history(self, symbol: str, days: int = 120) -> Optional[pd.Series]:
        """v2.3: история funding rate (Binance USDT-M futures, публичный endpoint).

        Funding обновляется каждые 8 часов; серия приводится к барам forward-fill'ом.
        Используется как признак позиции рынка (перегретый лонг/шорт-контент).
        """
        if CONFIG.market_mode != "futures" and not CONFIG.use_funding_features:
            return None
        sym = normalize_symbol(symbol)
        end_ms = int(time.time() * 1000)
        start_ms = end_ms - days * 86_400_000
        url = f"{CONFIG.binance_futures_base_url}/fapi/v1/fundingRate"
        try:
            all_rows: list = []
            cur = start_ms
            while cur < end_ms:
                resp = self.session.get(url, params={"symbol": sym, "startTime": cur,
                                                     "endTime": end_ms, "limit": 1000},
                                        timeout=self.timeout)
                resp.raise_for_status()
                rows = resp.json()
                if not rows:
                    break
                all_rows.extend(rows)
                nxt = int(rows[-1]["fundingTime"]) + 1
                if nxt <= cur:
                    break
                cur = nxt
                if len(rows) < 1000:
                    break
            if not all_rows:
                return None
            s = pd.DataFrame(all_rows)
            idx = pd.to_datetime(s["fundingTime"].astype("int64"), unit="ms", utc=True)
            series = pd.Series(s["fundingRate"].astype(float).values, index=idx)
            series = series[~series.index.duplicated(keep="last")].sort_index()
            return series
        except Exception as exc:
            logger.debug("Funding history %s недоступен: %s", sym, exc)
            return None

    def attach_funding(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        """Привязывает funding rate к OHLCV-барам (ffill; нейтрально=0 при нет данных)."""
        if df is None or df.empty or not CONFIG.use_funding_features:
            return df
        fr = self.fetch_funding_history(symbol)
        if fr is None or fr.empty:
            return df
        aligned = fr.reindex(df.index, method="ffill").fillna(0.0)
        out = df.copy()
        out["FUTURES_FUNDING"] = aligned.values
        return out

    # ------------------------------------------------------------- aggregate
    @staticmethod
    def drop_unclosed(df: pd.DataFrame, interval: Optional[str] = None) -> pd.DataFrame:
        """Удаляет последнюю свечу, если она ещё НЕ закрылась.

        КРИТИЧЕСКОЕ ИСПРАВЛЕНИЕ: Binance klines возвращает текущую (открытую)
        свечу. Обучение/инференс по ней = торговля по незакрытым данным:
        признаки (RSI/ATR/MACD...) «плывут» до конца часа, сигнал на открытой
        свече нестабичен и противоречит бэктесту, где метки считаются по
        закрытым барам.
        """
        if df is None or df.empty:
            return df
        interval = interval or CONFIG.interval
        try:
            step = pd.Timedelta(_PANDAS_FREQ.get(interval, "1h"))
        except Exception:
            return df
        last_open = df.index[-1]
        if pd.Timestamp.now(tz="UTC") < last_open + step:
            return df.iloc[:-1]
        return df

    def fetch(self, symbol: str, use_cache_fallback: bool = True,
              include_unclosed: bool = False) -> Optional[pd.DataFrame]:
        """Основной метод: пытается каждый источник по порядку, затем кэш.

        По умолчанию возвращает ТОЛЬКО закрытые свечи (include_unclosed=False).
        v2.3: каскад Binance REST -> Bybit public -> yfinance -> локальный кэш;
        к закрытым барам подмешивается funding rate (если включён TB_USE_FUNDING).
        """
        df = self.fetch_binance(symbol)
        source = "binance"
        if df is None or len(df) < 50:
            df2 = self.fetch_bybit(symbol)
            if df2 is not None and len(df2) >= 50:
                df, source = df2, "bybit"
        if df is None or len(df) < 50:
            df2 = self.fetch_yfinance(symbol)
            if df2 is not None and len(df2) >= 50:
                df, source = df2, "yfinance"

        if df is not None and not df.empty:
            if not include_unclosed:
                df = self.drop_unclosed(df)
            df = self.attach_funding(symbol, df)   # v2.3: funding-признаки
            self._save_cache(symbol, df)
            logger.info("%s: %d баров получено из %s", normalize_symbol(symbol), len(df), source)
            return df

        if use_cache_fallback:
            cached = self._load_cache(symbol)
            if cached is not None and not cached.empty:
                return cached if include_unclosed else self.drop_unclosed(cached)
        logger.error("Не удалось получить данные по %s ни из одного источника", symbol)
        return None

    def get_last_price(self, symbol: str) -> Optional[float]:
        """Текущая цена через публичный endpoint ticker (без подписи)."""
        try:
            resp = self.session.get(
                (f"{CONFIG.binance_futures_base_url}/fapi/v1/ticker/price"
                 if CONFIG.market_mode == "futures"
                 else f"{CONFIG.binance_base_url}/api/v3/ticker/price"),
                params={"symbol": normalize_symbol(symbol)}, timeout=10,
            )
            resp.raise_for_status()
            return float(resp.json()["price"])
        except Exception as exc:
            logger.debug("ticker/price %s: %s — беру Close из данных", symbol, exc)
            df = self.fetch_binance(symbol, limit=2)
            return float(df["Close"].iloc[-1]) if df is not None and not df.empty else None


if __name__ == "__main__":  # быстрая проверка источника данных
    feed = DataFeed()
    now = datetime.now(timezone.utc).isoformat()
    print(f"[{now}] Проверка загрузки данных...")
    for s in CONFIG.symbols:
        data = feed.fetch(s)
        print(s, "->", "OK" if data is not None else "FAIL",
              (f"{len(data)} bars, last close={data['Close'].iloc[-1]:.2f}" if data is not None else ""))
