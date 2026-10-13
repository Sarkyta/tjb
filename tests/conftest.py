import os
# Тесты не должны трогать реальные ключи/сети и писать в рабочие файлы состояния.
os.environ.setdefault("TB_PAPER", "true")
os.environ.setdefault("TB_API_KEY", "")
os.environ.setdefault("TB_API_SECRET", "")
os.environ.setdefault("TB_STATE_FILE", "/tmp/tb_test_state.json")
os.environ.setdefault("TB_METRICS_FILE", "/tmp/tb_test_metrics.json")
