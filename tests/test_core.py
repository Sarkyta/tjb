"""Юнит-тесты ядра: метки без lookahead, округление лота, риск-шорт/трейлинг."""
import numpy as np
import pandas as pd
import pytest

from trading_bot.indicators import make_labels
from trading_bot.exchange import ExchangeClient
from trading_bot.risk import RiskManager, Position
from trading_bot.config import CONFIG


# ------------------------------------------------------------- make_labels
def _df(closes):
    idx = pd.date_range("2024-01-01", periods=len(closes), freq="h")
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999,
                         "Close": c, "Volume": np.ones(len(c))}, index=idx)


def test_make_labels_no_lookahead_at_head():
    """Метка бара t использует только бары t+1..t+horizon (shift(-h)), а не прошлое."""
    closes = [100.0] * 5 + [110.0]          # рост на последнем баре
    lab = make_labels(_df(closes), horizon=2, threshold=0.01)
    # хвост (последние horizon баров) — неизвестное будущее -> NaN, НЕ нейтраль
    assert np.isnan(lab.iloc[-1]) and np.isnan(lab.iloc[-2])
    # бар за 3 до скачка: future_ret через 2 бара = 10% -> UP(2)
    assert lab.iloc[2] == 2.0


def test_make_labels_unknown_is_nan_not_neutral():
    lab = make_labels(_df([100.0] * 10), horizon=3, threshold=0.01)
    assert lab.iloc[-3:].isna().all()        # неизвестные метки = NaN
    assert (lab.iloc[:-3] == 1.0).all()      # флэт = реальный NEUTRAL


def test_make_labels_down_class():
    closes = [100.0] * 5 + [88.0]
    lab = make_labels(_df(closes), horizon=2, threshold=0.01)
    assert lab.iloc[2] == 0.0


# ------------------------------------------------------------- round_step
@pytest.fixture()
def client():
    return ExchangeClient(live=False)


def test_round_step_no_float_artifacts(client):
    assert client.round_step(0.30000000000000004, 0.01) == 0.30
    assert client.round_step(1.23456789, 0.001) == 1.234
    assert client.round_step(99.999999999, 100.0) == 0.0   # вниз до нуля, не вверх
    assert client.round_step(0.1 + 0.2, 0.1) == 0.3        # классический float-баг


def test_round_step_zero_step(client):
    assert client.round_step(1.23456789, 0) == 1.23456789


# ------------------------------------------------------------- risk: short/trailing
def test_short_rejected_on_spot():
    rm = RiskManager(starting_balance=10_000)
    old_mode, old_allow = CONFIG.market_mode, CONFIG.allow_short
    try:
        CONFIG.market_mode = "spot"
        CONFIG.allow_short = True
        assert CONFIG.shorting_allowed is False
        assert rm.position_params("BTCUSDT", 50_000, 500, 0.7, side="SHORT") is None
    finally:
        CONFIG.market_mode, CONFIG.allow_short = old_mode, old_allow


def test_short_pnl_symmetry():
    """Шорт зарабатывает при падении и теряет при росте (зеркально лонгу)."""
    rm = RiskManager(starting_balance=10_000)
    pos = Position(symbol="BTCUSDT", side="SHORT", entry_price=100.0, qty_base=1.0,
                   stop_price=105.0, take_price=90.0, opened_at="x", fee_paid=0.1)
    assert pos.direction() == -1
    assert pos.unrealized_pnl(90.0) == pytest.approx(10.0 - 0.1)
    assert pos.unrealized_pnl(110.0) == pytest.approx(-10.0 - 0.1)
    rm.positions["BTCUSDT"] = pos
    b0 = rm.balance
    tr = rm.close_position("BTCUSDT", exec_price=90.0, fee=0.1, reason="TP", closed_at="y")
    assert tr["pnl"] == pytest.approx(9.8)
    assert rm.balance == pytest.approx(b0 + 9.8)
    assert tr["side"] == "SHORT"


def test_trailing_short_uses_lowest_price():
    rm = RiskManager(starting_balance=10_000)
    pos = Position(symbol="ETHUSDT", side="SHORT", entry_price=3000.0, qty_base=1.0,
                   stop_price=3100.0, take_price=2800.0, opened_at="x", fee_paid=0.0)
    pos.highest_price = 3000.0
    rm.positions["ETHUSDT"] = pos
    atr = 30.0
    exit_reason, _ = rm.update_and_check_exit("ETHUSDT", price=2850.0, atr_value=atr)
    assert pos.lowest_price == 2850.0
    # трейлинг шорта подтянул стоп ниже цены входа
    assert pos.stop_price < 3000.0
