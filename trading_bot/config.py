"""Конфигурация торговой системы v2.

Исправления прошлой версии:
  * единый источник конфигурации (было: CONFIG['symbols'] и обращение к CONFIG['symbol'] — KeyError);
  * ключи API только из переменных окружения / .env, а не пустые строки в коде;
  * явные типы значений и приведение env-переменных.

v2.1:
  * добавлены фильтры качества входа (режим рынка по ADX, минимальный notional,
    торговля только по закрытым свечам) — см. соответствующие поля ниже.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_str(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _load_dotenv_if_present() -> None:
    """Минимальный загрузчик .env (без внешних зависимостей)."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        os.environ.setdefault(key, value)


_load_dotenv_if_present()


def _env_list(name: str, default: str) -> list[str]:
    """Список через запятую: 'BTCUSDT,ETHUSDT,SOLUSDT'."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        raw = default
    return [s.strip().upper() for s in raw.split(",") if s.strip()]


@dataclass
class Config:
    # --- Инструменты и данные -------------------------------------------------
    # v2.3: список пар настраивается через TB_SYMBOLS (было захардкожено 2 пары)
    symbols: list[str] = field(default_factory=lambda: _env_list(
        "TB_SYMBOLS", "BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT"))
    interval: str = _env_str("TB_INTERVAL", "4h")
    history_bars: int = _env_int("TB_HISTORY_BARS", 5000)   # глубина истории (в свечах)
    seq_length: int = _env_int("TB_SEQ_LENGTH", 36)         # окно признаков для LSTM
    test_size: float = _env_float("TB_TEST_SIZE", 0.15)

    # --- Пути ------------------------------------------------------------------
    model_dir: str = _env_str("TB_MODEL_DIR", "models")
    data_dir: str = _env_str("TB_DATA_DIR", "data")
    log_dir: str = _env_str("TB_LOG_DIR", "logs")

    # --- Обучение ----------------------------------------------------------------
    epochs: int = _env_int("TB_EPOCHS", 40)
    batch_size: int = _env_int("TB_BATCH_SIZE", 64)
    retrain_every_loops: int = _env_int("TB_RETRAIN_EVERY", 12)  # переобучение раз в N циклов
    # v2.3: ПЛАНОВОЕ переобучение по расписанию (раньше — только раз в N циклов,
    # и только для запущенного процесса; рестарт сбрасывал счётчик -> модель «старела»).
    retrain_max_age_hours: int = _env_int("TB_RETRAIN_MAX_AGE_HOURS", 24)
    # v2.3: скользящее (walk-forward rolling) переобучение перед инференсом:
    # модель дообучается на окне истории, предшествующем торговому бару.
    rolling_retrain: bool = _env_bool("TB_ROLLING_RETRAIN", True)
    rolling_retrain_window: int = _env_int("TB_ROLLING_WINDOW", 1500)   # окно обучения (баров)
    rolling_retrain_min_bars: int = _env_int("TB_ROLLING_MIN_BARS", 600)  # порог данных в окне
    # Порог качества: модель с F1 ниже этого значения не допускается к торговле.
    # v2.3: поднят с 0.38 (для 3 классов random baseline F1 ~= 0.33 — старый порог
    # пропускал модель, не отличающую классы лучше случайного угадывания).
    min_f1_to_trade: float = _env_float("TB_MIN_F1_TO_TRADE", 0.40)
    min_auc_to_trade: float = _env_float("TB_MIN_AUC_TO_TRADE", 0.53)  # было захардкожено 0.52
    walk_forward_splits: int = _env_int("TB_WALK_FORWARD_SPLITS", 4)  # 0 = выключено
    # v2.3: ГОРИЗОНТ МЕТКИ. Было: 3 бара по 1ч = ~3 часа — на эффективном рынке
    # BTC/USDT это почти чистый шум. Стало по умолчанию: 12 баров по 4ч = 2 суток
    # направленного движения, которое перекрывает издержки (2*taker+slip ~0.25%).
    label_horizon: int = _env_int("TB_LABEL_HORIZON", 12)     # горизонт метки (бары)
    label_threshold: float = _env_float("TB_LABEL_THRESHOLD", 0.015)

    # --- Торговля -----------------------------------------------------------------
    use_live_trading: bool = _env_bool("TB_LIVE_TRADING", False)   # по умолчанию ЗАПРЕЩЕН
    paper_balance: float = _env_float("TB_PAPER_BALANCE", 10_000.0)
    # v2.3: порог уверенности поднят с 0.55 — при 3 классах 55% почти не отсекает шум;
    # меньше порога торгуем только сигналы с существенным отрывом (margin).
    signal_threshold: float = _env_float("TB_SIGNAL_THRESHOLD", 0.60)
    min_margin_to_trade: float = _env_float("TB_MIN_MARGIN", 0.12)  # отрыв 1-го класса от 2-го
    update_interval_sec: int = _env_int("TB_UPDATE_INTERVAL", 3600)
    # v2.3: исполнение — LIMIT вместо MARKET: дешевле (maker-комиссия), без проскальзывания,
    # с таймаутом ожидания исполнения и доразбором по рынку.
    order_type: str = _env_str("TB_ORDER_TYPE", "LIMIT").upper()    # MARKET | LIMIT
    limit_price_offset_pct: float = _env_float("TB_LIMIT_OFFSET_PCT", 0.001)  # 0.1% за пределы цены
    limit_timeout_sec: int = _env_int("TB_LIMIT_TIMEOUT", 180)      # не исполнился -> отмена/рынок
    limit_unfilled_action: str = _env_str("TB_LIMIT_UNFILLED", "market")  # market | cancel
    maker_fee: float = _env_float("TB_MAKER_FEE", 0.0002)           # Binance spot maker 0.02%
    # v2.3: шортирование. Spot-шорт невозможен — требуется режим futures (Binance USDT-M):
    # TB_MARKET_MODE=futures + TB_ALLOW_SHORT=true. В paper оба режима доступны всегда.
    market_mode: str = _env_str("TB_MARKET_MODE", "spot").lower()   # spot | futures
    allow_short: bool = _env_bool("TB_ALLOW_SHORT", False)
    # funding rate как признак/фильтр (futures data feed, публичные endpoints)
    use_funding_features: bool = _env_bool("TB_USE_FUNDING", True)
    funding_filter: bool = _env_bool("TB_FUNDING_FILTER", True)     # экстремальный funding = риск
    funding_extreme: float = _env_float("TB_FUNDING_EXTREME", 0.0005)  # 0.05%/8h — против входа

    # --- Риск-менеджмент -------------------------------------------------------------
    risk_per_trade: float = _env_float("TB_RISK_PER_TRADE", 0.02)
    max_daily_loss: float = _env_float("TB_MAX_DAILY_LOSS", 0.05)
    max_open_positions: int = _env_int("TB_MAX_POSITIONS", 3)
    atr_stop_mult: float = _env_float("TB_ATR_STOP_MULT", 2.0)
    take_profit_rr: float = _env_float("TB_TAKE_PROFIT_RR", 1.5)
    trailing_stop: bool = _env_bool("TB_TRAILING_STOP", True)
    trailing_atr_mult: float = _env_float("TB_TRAILING_ATR_MULT", 1.5)
    max_hold_hours: int = _env_int("TB_MAX_HOLD_HOURS", 48)   # time-stop для «зависших» позиций
    cooldown_bars_after_loss: int = _env_int("TB_COOLDOWN_BARS", 2)  # пауза после убытка
    taker_fee: float = _env_float("TB_TAKER_FEE", 0.001)      # комиссия Binance spot
    slippage: float = _env_float("TB_SLIPPAGE", 0.0005)
    min_notional_usdt: float = _env_float("TB_MIN_NOTIONAL", 10.0)  # minNotional Binance spot
    # суммарная экспозиция всех открытых позиций (доля капитала) — лимит концентрации
    max_total_exposure: float = _env_float("TB_MAX_TOTAL_EXPOSURE", 0.6)
    # live: запрашивать реальный баланс биржи при старте и после каждой сделки
    sync_live_balance: bool = _env_bool("TB_SYNC_LIVE_BALANCE", True)

    # --- Фильтры качества входа (v2.1) ------------------------------------------
    # Порог уверенности должен перекрывать издержки round-trip: сигнал с ожидаемым
    # движением меньше (2*taker + slippage) гарантированно убыточен до шума.
    min_edge_over_costs: bool = _env_bool("TB_MIN_EDGE_FILTER", True)
    regime_filter: bool = _env_bool("TB_REGIME_FILTER", True)   # торговать только в тренде
    adx_min: float = _env_float("TB_ADX_MIN", 20.0)             # порог силы тренда
    only_closed_candles: bool = _env_bool("TB_ONLY_CLOSED_CANDLES", True)

    # --- Биржа / API -------------------------------------------------------------
    exchange: str = _env_str("TB_EXCHANGE", "binance")
    binance_api_key: str = _env_str("BINANCE_API_KEY")
    binance_api_secret: str = _env_str("BINANCE_API_SECRET")
    binance_base_url: str = _env_str("BINANCE_BASE_URL", "https://api.binance.com")
    binance_ws_url: str = _env_str("BINANCE_WS_URL", "wss://stream.binance.com:9443/ws")
    # v2.3: Binance USDT-M futures (для шортирования) — отдельные endpoints
    binance_futures_base_url: str = _env_str(
        "BINANCE_FUTURES_BASE_URL", "https://fapi.binance.com")
    binance_futures_ws_url: str = _env_str(
        "BINANCE_FUTURES_WS_URL", "wss://fstream.binance.com/ws")
    # v2.3: Bybit (spot+perpetual, поддержка шортов) — ключи отдельно от Binance
    bybit_api_key: str = _env_str("BYBIT_API_KEY")
    bybit_api_secret: str = _env_str("BYBIT_API_SECRET")
    bybit_base_url: str = _env_str("BYBIT_BASE_URL", "https://api.bybit.com")

    # --- Backtesting (v2.3) --------------------------------------------------------
    bt_start: str = _env_str("TB_BT_START", "")          # ISO date, '' = вся доступная история
    bt_end: str = _env_str("TB_BT_END", "")
    bt_initial_balance: float = _env_float("TB_BT_BALANCE", 10_000.0)
    bt_train_window: int = _env_int("TB_BT_TRAIN_WINDOW", 1500)   # скользящее окно обучения
    bt_retrain_bars: int = _env_int("TB_BT_RETRAIN_BARS", 300)    # переобучение каждые N баров
    bt_warmup_bars: int = _env_int("TB_BT_WARMUP", 800)           # до этого не торгуем
    bt_report_path: str = _env_str("TB_BT_REPORT", "data/backtest_report.json")

    # --- Внешние данные -----------------------------------------------------------
    alpha_vantage_api_key: str = _env_str("ALPHA_VANTAGE_API_KEY")
    newsapi_key: str = _env_str("NEWSAPI_KEY")

    # --- Коммуникация между системами ----------------------------------------------
    use_websocket: bool = _env_bool("TB_USE_WEBSOCKET", True)
    notify_webhook_url: str = _env_str("TB_NOTIFY_WEBHOOK_URL")  # Telegram/Discord/Slack webhook
    events_log: str = _env_str("TB_EVENTS_LOG", "logs/events.jsonl")

    # --- Прочее -------------------------------------------------------------------
    debug_mode: bool = _env_bool("TB_DEBUG", False)
    seed: int = _env_int("TB_SEED", 42)

    def ensure_dirs(self) -> None:
        for d in (self.model_dir, self.data_dir, self.log_dir):
            Path(d).mkdir(parents=True, exist_ok=True)
        Path(self.events_log).parent.mkdir(parents=True, exist_ok=True)

    @property
    def live_trading_enabled(self) -> bool:
        """Live-торговля возможна ТОЛЬКО при флаге и наличии ключей нужной биржи."""
        if not self.use_live_trading:
            return False
        ex = self.exchange.lower()
        if ex == "binance":
            return bool(self.binance_api_key and self.binance_api_secret)
        if ex == "bybit":
            return bool(self.bybit_api_key and self.bybit_api_secret)
        return False

    @property
    def shorting_allowed(self) -> bool:
        """Шорт возможен только на фьючерсах (spot-шорт физически невозможен)."""
        return bool(self.allow_short and self.market_mode == "futures")


CONFIG = Config()
CONFIG.ensure_dirs()
