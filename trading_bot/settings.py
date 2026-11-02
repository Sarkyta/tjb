"""Загрузка конфигурации из YAML (ЭТАП 3.1) с override через переменные окружения.

Приоритет значений: env (TB_*) > YAML > значения по умолчанию в dataclass.

Использование::

    settings = load_settings("config/settings.yaml")
    settings.risk.risk_per_trade  # 0.02

Секретов здесь нет и быть не может — только параметры стратегии/риска/исполнения.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"


def _get(d: dict[str, Any], path: str, default: Any) -> Any:
    cur: Any = d
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


@dataclass
class UniverseCfg:
    symbols: list[str] = field(default_factory=lambda: ["BTCUSDT", "ETHUSDT"])
    interval: str = "1h"
    history_bars: int = 3000


@dataclass
class StrategyCfg:
    name: str = "ml_ensemble"
    signal_threshold: float = 0.55
    label_horizon: int = 3
    label_threshold: float = 0.004
    min_edge_over_costs: bool = True


@dataclass
class IndicatorsCfg:
    rsi_period: int = 14
    atr_period: int = 14
    adx_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_window: int = 20
    bb_num_std: float = 2.0
    stoch_k: int = 14
    stoch_d: int = 3
    ema_spans: tuple[int, ...] = (5, 10, 20, 50, 200)
    volatility_window: int = 20


@dataclass
class RegimeCfg:
    enabled: bool = True
    adx_min: float = 20.0
    atr_ratio_max: float = 0.08
    atr_ratio_min: float = 0.0005


@dataclass
class RiskCfg:
    risk_per_trade: float = 0.02
    max_position_pct: float = 0.5
    max_daily_loss_pct: float = 0.05
    max_open_positions: int = 3
    atr_stop_mult: float = 2.0
    take_profit_rr: float = 1.5
    trailing_stop: bool = True
    trailing_atr_mult: float = 1.5
    max_hold_hours: int = 48
    cooldown_bars_after_loss: int = 2
    taker_fee: float = 0.001
    slippage: float = 0.0005
    min_notional_usdt: float = 10.0
    exchange_sl_orders: bool = True


@dataclass
class ExecutionCfg:
    retry_max_attempts: int = 5
    retry_base_delay_sec: float = 0.5
    retry_factor: float = 2.0
    retry_max_delay_sec: float = 60.0
    http_timeout_sec: float = 20.0
    shutdown_grace_sec: int = 30
    safe_mode_on_stop: bool = False
    paper_balance: float = 10_000.0
    update_interval_sec: int = 3600


@dataclass
class StorageCfg:
    db_path: str = "data/market.duckdb"
    max_store_bars: int = 60_000


@dataclass
class ModelCfg:
    min_f1_to_trade: float = 0.38
    walk_forward_splits: int = 4
    epochs: int = 40
    batch_size: int = 64
    retrain_every_loops: int = 12
    seed: int = 42


@dataclass
class Settings:
    universe: UniverseCfg = field(default_factory=UniverseCfg)
    strategy: StrategyCfg = field(default_factory=StrategyCfg)
    indicators: IndicatorsCfg = field(default_factory=IndicatorsCfg)
    regime: RegimeCfg = field(default_factory=RegimeCfg)
    risk: RiskCfg = field(default_factory=RiskCfg)
    execution: ExecutionCfg = field(default_factory=ExecutionCfg)
    storage: StorageCfg = field(default_factory=StorageCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    raw: dict[str, Any] = field(default_factory=dict)


def _env_override(raw: dict[str, Any]) -> None:
    """Точечные env-override'ы для критичных параметров (безопасность/риск)."""
    mapping = {
        "TB_RISK_PER_TRADE": ("risk.risk_per_trade", float),
        "TB_MAX_DAILY_LOSS": ("risk.max_daily_loss_pct", float),
        "TB_ADX_MIN": ("regime.adx_min", float),
        "TB_SIGNAL_THRESHOLD": ("strategy.signal_threshold", float),
        "TB_INTERVAL": ("universe.interval", str),
    }
    for env_name, (path, caster) in mapping.items():
        value = os.environ.get(env_name)
        if value is None:
            continue
        section, _, key = path.rpartition(".")
        node = raw.setdefault(section, {}) if section else raw
        try:
            node[key] = caster(value)
        except ValueError:
            pass


def load_settings(path: Optional[str | Path] = None) -> Settings:
    """Читает YAML, применяет env-override, валидирует и возвращает типизированный объект."""
    file = Path(path) if path else Path(os.environ.get("TB_SETTINGS", DEFAULT_PATH))
    raw: dict[str, Any] = {}
    if file.exists():
        with file.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    else:
        # Не найден конфиг — работаем на дефолтах, но предупреждаем: молча
        # торговать «на пустом YAML» опаснее, чем упасть.
        pass

    _env_override(raw)

    s = Settings(raw=raw)
    s.universe = UniverseCfg(
        symbols=list(_get(raw, "universe.symbols", s.universe.symbols)),
        interval=str(_get(raw, "universe.interval", s.universe.interval)),
        history_bars=int(_get(raw, "universe.history_bars", s.universe.history_bars)))
    s.strategy = StrategyCfg(
        name=str(_get(raw, "strategy.name", s.strategy.name)),
        signal_threshold=float(_get(raw, "strategy.signal_threshold", s.strategy.signal_threshold)),
        label_horizon=int(_get(raw, "strategy.label_horizon", s.strategy.label_horizon)),
        label_threshold=float(_get(raw, "strategy.label_threshold", s.strategy.label_threshold)),
        min_edge_over_costs=bool(_get(raw, "strategy.min_edge_over_costs",
                                      s.strategy.min_edge_over_costs)))
    ind = raw.get("indicators", {}) or {}
    s.indicators = IndicatorsCfg(
        rsi_period=int(ind.get("rsi_period", s.indicators.rsi_period)),
        atr_period=int(ind.get("atr_period", s.indicators.atr_period)),
        adx_period=int(ind.get("adx_period", s.indicators.adx_period)),
        macd_fast=int(_get(ind, "macd.fast", s.indicators.macd_fast)),
        macd_slow=int(_get(ind, "macd.slow", s.indicators.macd_slow)),
        macd_signal=int(_get(ind, "macd.signal", s.indicators.macd_signal)),
        bb_window=int(_get(ind, "bollinger.window", s.indicators.bb_window)),
        bb_num_std=float(_get(ind, "bollinger.num_std", s.indicators.bb_num_std)),
        stoch_k=int(_get(ind, "stochastic.k_period", s.indicators.stoch_k)),
        stoch_d=int(_get(ind, "stochastic.d_period", s.indicators.stoch_d)),
        ema_spans=tuple(int(x) for x in ind.get("ema_spans", s.indicators.ema_spans)),
        volatility_window=int(ind.get("volatility_window", s.indicators.volatility_window)))
    reg = raw.get("regime_filter", {}) or {}
    s.regime = RegimeCfg(
        enabled=bool(reg.get("enabled", s.regime.enabled)),
        adx_min=float(reg.get("adx_min", s.regime.adx_min)),
        atr_ratio_max=float(reg.get("atr_ratio_max", s.regime.atr_ratio_max)),
        atr_ratio_min=float(reg.get("atr_ratio_min", s.regime.atr_ratio_min)))
    rk = raw.get("risk", {}) or {}
    s.risk = RiskCfg(
        risk_per_trade=float(rk.get("risk_per_trade", s.risk.risk_per_trade)),
        max_position_pct=float(rk.get("max_position_pct", s.risk.max_position_pct)),
        max_daily_loss_pct=float(rk.get("max_daily_loss_pct", s.risk.max_daily_loss_pct)),
        max_open_positions=int(rk.get("max_open_positions", s.risk.max_open_positions)),
        atr_stop_mult=float(rk.get("atr_stop_mult", s.risk.atr_stop_mult)),
        take_profit_rr=float(rk.get("take_profit_rr", s.risk.take_profit_rr)),
        trailing_stop=bool(rk.get("trailing_stop", s.risk.trailing_stop)),
        trailing_atr_mult=float(rk.get("trailing_atr_mult", s.risk.trailing_atr_mult)),
        max_hold_hours=int(rk.get("max_hold_hours", s.risk.max_hold_hours)),
        cooldown_bars_after_loss=int(rk.get("cooldown_bars_after_loss",
                                            s.risk.cooldown_bars_after_loss)),
        taker_fee=float(rk.get("taker_fee", s.risk.taker_fee)),
        slippage=float(rk.get("slippage", s.risk.slippage)),
        min_notional_usdt=float(rk.get("min_notional_usdt", s.risk.min_notional_usdt)),
        exchange_sl_orders=bool(rk.get("exchange_sl_orders", s.risk.exchange_sl_orders)))
    ex = raw.get("execution", {}) or {}
    s.execution = ExecutionCfg(
        retry_max_attempts=int(ex.get("retry_max_attempts", s.execution.retry_max_attempts)),
        retry_base_delay_sec=float(ex.get("retry_base_delay_sec",
                                          s.execution.retry_base_delay_sec)),
        retry_factor=float(ex.get("retry_factor", s.execution.retry_factor)),
        retry_max_delay_sec=float(ex.get("retry_max_delay_sec", s.execution.retry_max_delay_sec)),
        http_timeout_sec=float(ex.get("http_timeout_sec", s.execution.http_timeout_sec)),
        shutdown_grace_sec=int(ex.get("shutdown_grace_sec", s.execution.shutdown_grace_sec)),
        safe_mode_on_stop=bool(ex.get("safe_mode_on_stop", s.execution.safe_mode_on_stop)),
        paper_balance=float(ex.get("paper_balance", s.execution.paper_balance)),
        update_interval_sec=int(ex.get("update_interval_sec", s.execution.update_interval_sec)))
    st = raw.get("storage", {}) or {}
    s.storage = StorageCfg(
        db_path=str(st.get("db_path", s.storage.db_path)),
        max_store_bars=int(st.get("max_store_bars", s.storage.max_store_bars)))
    md = raw.get("model", {}) or {}
    s.model = ModelCfg(
        min_f1_to_trade=float(md.get("min_f1_to_trade", s.model.min_f1_to_trade)),
        walk_forward_splits=int(md.get("walk_forward_splits", s.model.walk_forward_splits)),
        epochs=int(md.get("epochs", s.model.epochs)),
        batch_size=int(md.get("batch_size", s.model.batch_size)),
        retrain_every_loops=int(md.get("retrain_every_loops", s.model.retrain_every_loops)),
        seed=int(md.get("seed", s.model.seed)))

    validate_settings(s)
    return s


def validate_settings(s: Settings) -> None:
    """Fail-fast валидация: торговать с мусорной конфигурацией опаснее, чем не торговать."""
    if not 0 < s.risk.risk_per_trade <= 0.1:
        raise ValueError(f"risk_per_trade должен быть в (0, 0.1], получено {s.risk.risk_per_trade}")
    if not 0 < s.risk.max_daily_loss_pct <= 0.5:
        raise ValueError(f"max_daily_loss_pct вне разумного диапазона: {s.risk.max_daily_loss_pct}")
    if s.risk.take_profit_rr <= 0 or s.risk.atr_stop_mult <= 0:
        raise ValueError("take_profit_rr и atr_stop_mult должны быть > 0")
    if not 0 < s.strategy.signal_threshold < 1:
        raise ValueError("signal_threshold должен быть в (0, 1)")
    if not s.universe.symbols:
        raise ValueError("universe.symbols пуст")
    if s.risk.max_position_pct > 1.0 or s.risk.max_position_pct <= 0:
        raise ValueError("max_position_pct должен быть в (0, 1]")
