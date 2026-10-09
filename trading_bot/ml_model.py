"""ML-модели: ансамбль XGBoost + RandomForest (+ опциональная LSTM на PyTorch).

Исправления прошлой версии:
  * убраны TensorFlow/Keras/tensorflow_addons/CosineDecayRestarts (устаревший API) —
    тяжёлые модели теперь опциональны и реализованы на PyTorch, который уже в окружении;
  * scaler обучается ТОЛЬКО на тренировочной выборке (в старом коде RobustScaler
    fit'ился на всех данных — утечка данных);
  * предсказание возвращает вероятности классов + агрегированную уверенность;
  * сериализация через joblib с атомарной записью и версионированием признаков
    (несовместимая модель не «тихо» гадит, а перегенерируется).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from .config import CONFIG
from .logger import logger

try:
    import torch
    from torch import nn
    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    HAS_TORCH = False

CLASSES = {0: "DOWN", 1: "NEUTRAL", 2: "UP"}


class SequenceLSTM:
    """Небольшая BiLSTM для последовательностей признаков (опционально)."""

    def __init__(self, n_features: int, seq_len: int, hidden: int = 64, epochs: int = 15):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch недоступен")
        self.n_features, self.seq_len, self.epochs = n_features, seq_len, epochs
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = nn.Sequential(
            nn.LSTM(n_features, hidden, batch_first=True, bidirectional=True),
            _LSTMPool(),
            nn.LayerNorm(hidden * 2),
            nn.Dropout(0.3),
            nn.Linear(hidden * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        ).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        self.loss_fn = torch.nn.CrossEntropyLoss()

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        ds_x = torch.tensor(X, dtype=torch.float32, device=self.device)
        ds_y = torch.tensor(y, dtype=torch.long, device=self.device)
        n = len(ds_x)
        bs = max(32, min(CONFIG.batch_size, n // 4 or 32))
        self.model.train()
        for epoch in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            total = 0.0
            nb = 0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                xb, yb = ds_x[idx], ds_y[idx]
                self.opt.zero_grad()
                out, _ = self.model(xb)
                loss = self.loss_fn(out, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()
                total += float(loss.item())
                nb += 1
            logger.debug("LSTM epoch %d loss=%.4f", epoch + 1, total / max(1, nb))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            x = torch.tensor(X, dtype=torch.float32, device=self.device)
            logits, _ = self.model(x)
            return torch.softmax(logits, dim=-1).cpu().numpy()

    def save(self, path: str) -> None:
        torch.save({"state": self.model.state_dict(), "n_features": self.n_features,
                    "seq_len": self.seq_len}, path)

    @classmethod
    def load(cls, path: str) -> "SequenceLSTM":
        obj = cls.__new__(cls)
        data = torch.load(path, map_location="cpu", weights_only=True)
        obj.__init__(data["n_features"], data["seq_len"])  # type: ignore[misc]
        obj.model.load_state_dict(data["state"])
        return obj


if HAS_TORCH:
    class _LSTMPool(nn.Module):
        """LSTM возвращает (out, (h, c)); берём concat hidden состояний."""
        def forward(self, lstm_out):  # type: ignore[override]
            out, (h, _) = lstm_out
            h_fwd, h_bwd = h[0], h[1]
            return torch.cat([h_fwd, h_bwd], dim=-1)
else:  # заглушка для аннотаций
    class _LSTMPool:  # type: ignore
        pass


class TradingModel:
    """Ансамбль: табличные модели обязательны, LSTM — по возможности."""

    def __init__(self, feature_names: Optional[list[str]] = None):
        self.scaler = RobustScaler()
        self.xgb = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, objective="multi:softprob", num_class=3,
            eval_metric="mlogloss", random_state=CONFIG.seed, n_jobs=-1,
        )
        self.rf = RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=4,
            class_weight="balanced_subsample", random_state=CONFIG.seed, n_jobs=-1,
        )
        self.lstm: Optional[SequenceLSTM] = None
        self.feature_names: list[str] = feature_names or []
        self.trained = False

    # ----------------------------------------------------------- training
    def fit(self, df: pd.DataFrame, labels: pd.Series,
            split_idx: int, use_lstm: bool = True) -> dict:
        """df — признаки, labels — метки той же длины. Разделение строго по времени:
        [0:split_idx] train, [split_idx:] test. Scaler fit только на train."""
        X = df.to_numpy(dtype=np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        y = labels.to_numpy(dtype=int)

        X_train_raw, X_test_raw = X[:split_idx], X[split_idx:]
        X_train = self.scaler.fit_transform(X_train_raw)   # <-- только train!
        X_test = self.scaler.transform(X_test_raw)
        y_train, y_test = y[:split_idx], y[split_idx:]

        sample_w = self._class_weights(y_train)
        self.xgb.fit(X_train, y_train, sample_weight=sample_w)
        self.rf.fit(X_train, y_train, sample_weight=sample_w)

        metrics = self._tabular_metrics(X_test, y_test)

        if use_lstm and HAS_TORCH and CONFIG.seq_length > 1:
            try:
                seqs_tr = self._make_sequences(X_train, y_train, CONFIG.seq_length)
                if seqs_tr is not None:
                    sx, sy = seqs_tr
                    self.lstm = SequenceLSTM(X_train.shape[1], CONFIG.seq_length)
                    self.lstm.fit(sx, sy)
                    seqs_te = self._make_sequences(X_test, y_test, CONFIG.seq_length)
                    if seqs_te is not None:
                        lx, ly = seqs_te
                        lp = self.lstm.predict_proba(lx).argmax(axis=1)
                        metrics["lstm_accuracy"] = round(float(accuracy_score(ly, lp)), 4)
                        metrics["lstm_f1"] = round(float(f1_score(ly, lp, average="weighted")), 4)
            except Exception as exc:
                logger.warning("LSTM пропущена из-за ошибки: %s", exc)
                self.lstm = None

        self.feature_names = list(df.columns)
        self.trained = True
        return metrics

    @staticmethod
    def _class_weights(y: np.ndarray) -> np.ndarray:
        counts = np.bincount(y, minlength=3).astype(float)
        counts[counts == 0] = 1.0
        w_per_class = counts.sum() / (3.0 * counts)
        return w_per_class[y]

    @staticmethod
    def _make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int):
        if len(X) <= seq_len + 10:
            return None
        n = len(X) - seq_len
        xs = np.lib.stride_tricks.sliding_window_view(X, seq_len, axis=0).transpose(1, 0, 2)
        ys = y[seq_len - 1:]
        return xs[:n].astype(np.float32), ys[:n]

    def _tabular_metrics(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        p1 = self.xgb.predict(X_test)
        p2 = self.rf.predict(X_test)
        ens = (p1 + p2 >= 3).astype(int)  # простое согласование голосов
        rep = classification_report(y_test, p1, output_dict=True, zero_division=0)
        return {
            "test_size": int(len(y_test)),
            "xgb_accuracy": round(float(accuracy_score(y_test, p1)), 4),
            "xgb_f1": round(float(f1_score(y_test, p1, average="weighted")), 4),
            "rf_accuracy": round(float(accuracy_score(y_test, p2)), 4),
            "ensemble_accuracy": round(float(accuracy_score(y_test, ens)), 4),
            "per_class_f1": {CLASSES.get(int(k), k): round(v["f1-score"], 4)
                             for k, v in rep.items()
                             if str(k).isdigit() and isinstance(v, dict)},
        }

    # -------------------------------------------------------- prediction
    def predict_latest(self, df: pd.DataFrame) -> dict:
        """Вероятности по последнему бару. Возвращает signal/confidence/классы."""
        if not self.trained:
            raise RuntimeError("Модель не обучена — сначала вызовите fit() или load()")
        X_raw = np.nan_to_num(df.to_numpy(dtype=np.float64), nan=0.0,
                              posinf=0.0, neginf=0.0)
        Xs_all = self.scaler.transform(X_raw)          # scaler уже обучен (fit только на train)
        proba = 0.6 * self.xgb.predict_proba(Xs_all[-1:])[0] \
              + 0.4 * self.rf.predict_proba(Xs_all[-1:])[0]

        lstm_conf = None
        if self.lstm is not None and len(Xs_all) >= CONFIG.seq_length:
            seqs = self._make_sequences(
                Xs_all, np.zeros(len(Xs_all), dtype=int), CONFIG.seq_length)
            if seqs is not None:
                lp = self.lstm.predict_proba(seqs[0][-1:])
                proba = 0.75 * proba + 0.25 * lp[0]
                lstm_conf = float(lp[0].max())

        up, down, neutral = float(proba[2]), float(proba[0]), float(proba[1])
        confidence = float(max(proba))
        pred_class = int(np.argmax(proba))
        return {
            "probabilities": {"DOWN": round(down, 4), "NEUTRAL": round(neutral, 4),
                              "UP": round(up, 4)},
            "predicted_class": CLASSES[pred_class],
            "confidence": round(confidence, 4),
            "up_probability": round(up, 4),
            "down_probability": round(down, 4),
            "lstm_confidence": lstm_conf,
        }

    # ------------------------------------------------------- persistence
    def _meta_path(self, model_dir: str) -> Path:
        return Path(model_dir) / "model_meta.json"

    def save(self, model_dir: Optional[str] = None) -> None:
        import joblib
        model_dir = model_dir or CONFIG.model_dir
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        payload = {"scaler": self.scaler, "xgb": self.xgb, "rf": self.rf}
        tmp = Path(model_dir) / "trading_model.pkl.tmp"
        joblib.dump(payload, tmp)
        os.replace(tmp, Path(model_dir) / "trading_model.pkl")
        meta = {"feature_names": self.feature_names, "trained": self.trained,
                "has_lstm": self.lstm is not None, "seed": CONFIG.seed}
        self._meta_path(model_dir).write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
        if self.lstm is not None:
            try:
                self.lstm.save(str(Path(model_dir) / "lstm.pt"))
            except Exception as exc:
                logger.warning("LSTM не сохранена: %s", exc)
        logger.info("Модель сохранена в %s (%d признаков)", model_dir, len(self.feature_names))

    def load(self, model_dir: Optional[str] = None) -> bool:
        """True, если модель загружена и совместима по признакам."""
        import joblib
        model_dir = model_dir or CONFIG.model_dir
        pkl = Path(model_dir) / "trading_model.pkl"
        if not pkl.exists():
            return False
        try:
            payload = joblib.load(pkl)
            self.scaler, self.xgb, self.rf = payload["scaler"], payload["xgb"], payload["rf"]
            meta = json.loads(self._meta_path(model_dir).read_text(encoding="utf-8"))
            if meta.get("feature_names") != self.feature_names and self.feature_names:
                logger.warning("Набор признаков изменился — требуется переобучение")
                return False
            self.feature_names = meta.get("feature_names", self.feature_names)
            self.trained = bool(meta.get("trained"))
            if meta.get("has_lstm") and HAS_TORCH:
                lpath = Path(model_dir) / "lstm.pt"
                if lpath.exists():
                    self.lstm = SequenceLSTM.load(str(lpath))
            logger.info("Модель загружена из %s", model_dir)
            return self.trained
        except Exception as exc:
            logger.error("Загрузка модели не удалась (%s) — нужно переобучение", exc)
            return False
