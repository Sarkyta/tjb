"""Trading Bot v2 — переписанная с нуля торговая система.

Структура:
    config.py         — конфигурация (override через переменные окружения)
    logger.py         — логирование в консоль и файл
    indicators.py     — технические индикаторы (TA-Lib с fallback на чистый pandas)
    data_feed.py      — загрузка OHLCV: Binance REST -> yfinance -> локальный кэш CSV
    exchange.py       — клиент биржи: Binance API-подписи + честный paper-trading
    websocket_feed.py — live-поток котировок с автопереподключением
    messaging.py      — межсистемная коммуникация: шина событий + webhook-уведомления
    risk.py           — риск-менеджмент: сайзинг, SL/TP, трейлинг, дневной лимит убытков
    ml_model.py       — ансамбль XGBoost + RandomForest (+ LSTM на PyTorch если доступен)
    train.py          — обучение без утечек данных (корректная временная подготовка)
    bot.py            — основной цикл: сигнал -> риск -> ордер -> журнал событий
"""

__version__ = "2.0.0"
