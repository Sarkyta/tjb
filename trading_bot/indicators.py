"""Технические индикаторы.

Исправления прошлой версии:
  * убрана жёсткая зависимость от TA-Lib (нативная C-библиотека не ставится pip'ом —
    старый код падал с ImportError). При наличии talib используется он,
    иначе — точные реализации на pandas/numpy;
  * все индикаторы возвращают DataFrame с фиксированным порядком колонок;
    пропуски на начальных барах заполняются централизовано в data_feed.clean_ohlcv
    и train.build_dataset (NaN больше не попадают в модель, как в старой версии).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:  # опционально
    import talib  # type: ignore
    HAS_TALIB = True
except Exception:  # pragma: no cover
    talib = None
    HAS_TALIB = False


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    if HAS_TALIB:
        return pd.Series(talib.RSI(close.values.astype(float), timeperiod=period), index=close.index)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.fillna(50.0)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    if HAS_TALIB:
        return pd.Series(
            talib.ATR(high.values.astype(float), low.values.astype(float),
                      close.values.astype(float), timeperiod=period),
            index=close.index,
        )
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    macd_line = _ema(close, fast) - _ema(close, slow)
    signal_line = _ema(macd_line, signal)
    hist = macd_line - signal_line
    return pd.DataFrame({"MACD": macd_line, "MACD_signal": signal_line, "MACD_hist": hist})


def bollinger(close: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper, lower = mid + num_std * std, mid - num_std * std
    width = (upper - lower) / mid
    pct_b = (close - lower) / (upper - lower).replace(0.0, np.nan)
    return pd.DataFrame({"BB_upper": upper, "BB_mid": mid, "BB_lower": lower,
                         "BB_width": width, "BB_pctb": pct_b})


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
               k_period: int = 14, d_period: int = 3) -> pd.DataFrame:
    ll = low.rolling(k_period).min()
    hh = high.rolling(k_period).max()
    k = 100 * (close - ll) / (hh - ll).replace(0.0, np.nan)
    d = k.rolling(d_period).mean()
    return pd.DataFrame({"STOCH_K": k, "STOCH_D": d})


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    if HAS_TALIB:
        return pd.Series(
            talib.ADX(high.values.astype(float), low.values.astype(float),
                      close.values.astype(float), timeperiod=period),
            index=close.index,
        )
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_ = atr(high, low, close, period)
    plus_di = 100 * pd.Series(plus_dm, index=close.index).ewm(alpha=1 / period, adjust=False).mean() / atr_
    minus_di = 100 * pd.Series(minus_dm, index=close.index).ewm(alpha=1 / period, adjust=False).mean() / atr_
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False).mean().fillna(0.0)


def williams_r(high: pd.Series, low: pd.Series, close: pd.Series,
               period: int = 14) -> pd.Series:
    ll = low.rolling(period).min()
    hh = high.rolling(period).max()
    wr = -100 * (hh - close) / (hh - ll).replace(0.0, np.nan)
    return wr.fillna(-50.0)


def cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    tp = (high + low + close) / 3.0
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return ((tp - sma) / (0.015 * mad.replace(0.0, np.nan))).clip(-300, 300).fillna(0.0)


def roc(close: pd.Series, period: int = 10) -> pd.Series:
    return close.pct_change(period)


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Возвращает DataFrame признаков по OHLCV-входу (колонки Open/High/Low/Close/Volume)."""
    out = pd.DataFrame(index=df.index)
    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]

    out["RSI"] = rsi(close)
    out["WILLIAMS_R"] = williams_r(high, low, close)
    out["CCI"] = cci(high, low, close)
    out["ROC_10"] = roc(close, 10)
    out["ATR"] = atr(high, low, close)
    out = out.join(macd(close))
    out = out.join(bollinger(close))
    out = out.join(stochastic(high, low, close))
    out["ADX"] = adx(high, low, close)

    # скользящие и их отношения
    for span in (5, 10, 20, 50, 200):
        ma = _ema(close, span)
        out[f"EMA_{span}"] = ma
        out[f"CLOSE_EMA_{span}_RATIO"] = close / ma - 1.0
    out["VOL_MA_20"] = vol.rolling(20).mean()
    out["VOL_RATIO"] = vol / out["VOL_MA_20"].replace(0.0, np.nan)

    # доходности и волатильность
    ret = close.pct_change()
    out["RET_1"] = ret
    out["RET_3"] = close.pct_change(3)
    out["RET_12"] = close.pct_change(12)
    out["VOLATILITY_20"] = ret.rolling(20).std()
    out["HL_RANGE"] = (high - low) / close
    out["ATR_RATIO"] = out["ATR"] / close

    # объёмный дисбаланс (при наличии taker-колонок из Binance)
    if "taker_buy_base" in df.columns:
        taker = pd.to_numeric(df["taker_buy_base"], errors="coerce")
        out["TAKER_IMBALANCE"] = (2 * taker / vol.replace(0.0, np.nan)) - 1.0

    # OBV как нормализованный осциллятор (кумулятивный объём сам по себе нестационарен)
    obv_series = obv(close, vol)
    out["OBV_NORM"] = (obv_series - obv_series.rolling(50).mean()) / \
        obv_series.rolling(50).std().replace(0.0, np.nan)

    # лаги доходности — модель учитывает автокорреляцию рынка
    for lag in (1, 2, 3):
        out[f"RET_LAG_{lag}"] = ret.shift(lag)
    out["RSI_LAG_1"] = out["RSI"].shift(1) / 100.0
    out["MACD_HIST_LAG_1"] = out["MACD_hist"].shift(1)

    # режим рынка: сила тренда / шум (эффективность Кауфмана-подобная мера)
    eff = ret.rolling(20).sum().abs() / ret.abs().rolling(20).sum().replace(0.0, np.nan)
    out["TREND_EFFICIENCY"] = eff

    # v2.3: funding rate (FUTURES_FUNDING колонка от DataFeed, если подключена).
    # Экстремальный positive funding = перегретый лонг-контент (риск отката),
    # negative = шорт-контент (риск шорт-сквиза). Даёт модели информацию о позиционировании.
    if "FUTURES_FUNDING" in df.columns:
        fr = pd.to_numeric(df["FUTURES_FUNDING"], errors="coerce")
        out["FUNDING"] = fr.fillna(0.0)
        out["FUNDING_MA_3"] = fr.rolling(3, min_periods=1).mean().fillna(0.0)
        # z-score funding относительно собственного распределения (нестационарен по биржам)
        out["FUNDING_Z"] = ((fr - fr.rolling(50, min_periods=10).mean())
                            / fr.rolling(50, min_periods=10).std().replace(0.0, np.nan)).fillna(0.0)

    # календарные признаки цикличности
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        hour = idx.hour + idx.minute / 60.0
        dow = idx.dayofweek
        out["HOUR_SIN"] = np.sin(2 * np.pi * hour / 24.0)
        out["HOUR_COS"] = np.cos(2 * np.pi * hour / 24.0)
        out["DOW_SIN"] = np.sin(2 * np.pi * dow / 7.0)
        out["DOW_COS"] = np.cos(2 * np.pi * dow / 7.0)

    return out


def make_labels(df: pd.DataFrame, horizon: int = 3, threshold: float = 0.004) -> pd.Series:
    """Метка направления: 0 = вниз / флэт-шорт, 1 = нейтрально, 2 = вверх.

    Метка смотрит в БУДУЩЕЕ на `horizon` баров (returns shifted(-horizon)),
    при этом обучать можно только строки до len-horizon (см. train.py — урезание хвоста).

    ИСПРАВЛЕНИЕ (v2.2): раньше для строк с неизвестным будущим (first rows и хвост)
    ставилась метка NEUTRAL (`labels[future_ret.isna()] = 1`) — класс «нейтрально»
    искусственно раздувался «неизвестностью» вместо реальных наблюдений флэта.
    Теперь такие строки помечаются как NaN, а train.build_dataset исключает их
    из обучения полностью.
    """
    future_ret = df["Close"].pct_change(horizon).shift(-horizon)
    labels = pd.Series(np.nan, index=df.index, dtype=float)
    labels[future_ret > threshold] = 2.0
    labels[future_ret < -threshold] = 0.0
    labels[(future_ret >= -threshold) & (future_ret <= threshold)] = 1.0
    return labels
