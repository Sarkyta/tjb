"""Smoke-тест event-driven бэктестера на синтетике (без сети)."""
import numpy as np
import pandas as pd

from trading_bot.backtest import run_backtest, compute_metrics


def _synthetic_df(n=1500, seed=7):
    """Ценовой ряд со слабым трендовым сигналом: close = случайное блуждание + MA-эффект."""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0002, 0.01, n)
    close = 100 * np.exp(np.cumsum(ret))
    high = close * (1 + rng.uniform(0.001, 0.006, n))
    low = close * (1 - rng.uniform(0.001, 0.006, n))
    open_ = np.concatenate([[close[0]], close[:-1]])
    vol = rng.uniform(100, 1000, n)
    idx = pd.date_range("2023-01-01", periods=n, freq="4h")
    return pd.DataFrame({"Open": open_, "High": high, "Low": low,
                         "Close": close, "Volume": vol}, index=idx)


def test_backtest_runs_and_reports():
    df = _synthetic_df()
    res = run_backtest("SYNTHUSDT", df, initial_balance=10_000.0)
    m = compute_metrics(res, df, initial_balance=10_000.0)
    # инварианты, не зависящие от удачи модели:
    assert m["final_balance"] > 0
    assert abs(m["total_return_pct"]) < 1000          # адекватный масштаб
    assert len(res.equity_curve) == len(df)            # кривая на каждый бар
    for t in res.trades:
        # стоп/тейк внутри бара High/Low — PnL сделки ограничен сверху волатильностью бара*запас
        assert abs(t["pnl"]) < t.get("qty_base", 1) * df["Close"].max() * 0.5
        assert t["side"] in ("LONG", "SHORT")
    assert m["trades"] == len(res.trades)


def test_backtest_requires_enough_bars():
    import pytest
    with pytest.raises(ValueError):
        run_backtest("SYNTHUSDT", _synthetic_df(n=100))
