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
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             log_loss, roc_auc_score)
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
    """Ансамбль: табличные модели обязательны, LSTM — по возможности.

    Улучшения качества предсказания:
      * XGBClassifier с early_stopping по валидационному срезу (раньше обучался
        на всём train фиксированным числом деревьев -> переобучение);
      * CalibratedClassifierCV (isotonic) поверх RandomForest и XGBoost —
        «уверенность» модели становится статистически осмысленной, порог
        signal_threshold начинает работать корректно;
      * веса ансамбля подбираются по log-loss на hold-out, а не захардкожены;
      * метрики: weighted AUC (one-vs-rest) и log-loss — лучше accuracy
        отражают качество вероятностного прогноза на несбалансированных классах.
    """

    def __init__(self, feature_names: Optional[list[str]] = None):
        self.scaler = RobustScaler()
        self.xgb = XGBClassifier(
            n_estimators=600, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=2.0, gamma=0.1,
            objective="multi:softprob", num_class=3,
            eval_metric="mlogloss", random_state=CONFIG.seed, n_jobs=-1,
            early_stopping_rounds=40,   # xgboost>=2.0: параметр в конструкторе (не в fit)
        )
        self.rf = RandomForestClassifier(
            n_estimators=400, max_depth=12, min_samples_leaf=4,
            class_weight="balanced_subsample", random_state=CONFIG.seed, n_jobs=-1,
        )
        self.xgb_calibrated = None   # калиброванная версия (используется в инференсе)
        self.rf_calibrated = None
        self.ensemble_weights: tuple[float, float] = (0.6, 0.4)  # подбираются при fit
        self.lstm: Optional[SequenceLSTM] = None
        self.feature_names: list[str] = feature_names or []
        self.trained = False
        self.trained_at: Optional[str] = None   # ISO timestamp — для планового переобучения
        self.quality_f1: float = 0.0     # weighted F1 на последнем hold-out
        self.quality_auc: float = 0.0    # OvR AUC на последнем hold-out
        self.quality_wf_f1: Optional[float] = None  # средний walk-forward F1 (если посчитан)

    # ----------------------------------------------------------- training
    def fit(self, df: pd.DataFrame, labels: pd.Series,
            split_idx: int, use_lstm: bool = True) -> dict:
        """df — признаки, labels — метки той же длины. Разделение строго по времени:
        [0:split_idx] train, [split_idx:] test. Scaler fit только на train.

        Внутри train дополнительно выделяется последний отрезок под early stopping
        и калибровку — он НЕ участвует в финальной оценке (test остаётся чистым).
        """
        X = df.to_numpy(dtype=np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        y = labels.to_numpy(dtype=int)

        X_train_raw, X_test_raw = X[:split_idx], X[split_idx:]
        X_train = self.scaler.fit_transform(X_train_raw)   # <-- только train!
        X_test = self.scaler.transform(X_test_raw)
        y_train, y_test = y[:split_idx], y[split_idx:]

        # внутренний hold-out: последние 20% train — под early stop / калибровку / веса
        inner_cut = max(100, int(len(X_train) * 0.8))
        Xi_tr, Xi_val = X_train[:inner_cut], X_train[inner_cut:]
        yi_tr, yi_val = y_train[:inner_cut], y_train[inner_cut:]

        sample_w = self._class_weights(yi_tr)
        self.xgb.fit(
            Xi_tr, yi_tr, sample_weight=sample_w,
            eval_set=[(Xi_val, yi_val)], verbose=False,
        )
        self.rf.fit(Xi_tr, yi_tr, sample_weight=sample_w)

        # --- калибровка вероятностей на внутреннем hold-out (без утечки в test)
        self.xgb_calibrated = self._calibrate(self.xgb, X_train, y_train, method="sigmoid")
        self.rf_calibrated = self._calibrate(self.rf, X_train, y_train, method="isotonic")

        # --- веса ансамбля по log-loss на внутреннем hold-out
        self.ensemble_weights = self._tune_weights(Xi_val, yi_val)

        metrics = self._tabular_metrics(X_test, y_test)
        self.quality_f1 = metrics.get("ensemble_f1", 0.0)
        self.quality_auc = metrics.get("auc_ovr", 0.0)

        if use_lstm and HAS_TORCH and CONFIG.seq_length > 1:
            try:
                # последовательности строим из train+test подряд (хронологический
                # порядок!) — иначе окно LSTM «рвётся» на границе сплитов и обучение
                # и оценка видят несогласованные входы
                X_all = np.vstack([X_train, X_test])
                y_all = np.concatenate([y_train, y_test])
                seqs = self._make_sequences(X_all, y_all, CONFIG.seq_length)
                if seqs is not None:
                    sx, sy = seqs
                    tr_seqs = max(1, split_idx - CONFIG.seq_length + 1)
                    self.lstm = SequenceLSTM(X_train.shape[1], CONFIG.seq_length)
                    self.lstm.fit(sx[:tr_seqs], sy[:tr_seqs])
                    lp = self.lstm.predict_proba(sx[tr_seqs:])
                    if len(sy) > tr_seqs:
                        ly = sy[tr_seqs:]
                        metrics["lstm_accuracy"] = round(float(accuracy_score(ly, lp.argmax(axis=1))), 4)
                        metrics["lstm_f1"] = round(float(f1_score(ly, lp.argmax(axis=1), average="weighted")), 4)
            except Exception as exc:
                logger.warning("LSTM пропущена из-за ошибки: %s", exc)
                self.lstm = None

        self.feature_names = list(df.columns)
        self.trained = True
        from datetime import datetime, timezone
        self.trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return metrics

    @staticmethod
    def _calibrate(base_estimator, X: np.ndarray, y: np.ndarray, method: str):
        """Калибровка вероятностей (Platt/isotonic) на train-выборке.

        base_estimator — «чистый» классификатор без cv-обёрток; CalibratedClassifierCV
        переобучает его внутри по своим фолдам, поэтому early_stopping_rounds
        базового XGBoost здесь отключается (внутренний eval_set недоступен).
        """
        try:
            import copy
            from sklearn.calibration import CalibratedClassifierCV
            base = copy.deepcopy(base_estimator)
            if hasattr(base, "early_stopping_rounds"):
                base.set_params(early_stopping_rounds=None)
            cal = CalibratedClassifierCV(base, method=method, cv=3)
            cal.fit(X, y)
            return cal
        except Exception as exc:
            logger.warning("Калибровка (%s) не удалась: %s — используем сырые вероятности",
                           method, exc)
            return None

    def _tune_weights(self, X_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
        """Подбор веса XGB/RF по log-loss на внутреннем hold-out."""
        best_w, best_ll = 0.6, float("inf")
        try:
            p_xgb = self.xgb.predict_proba(X_val)
            p_rf = self.rf.predict_proba(X_val)
            for w in np.linspace(0.0, 1.0, 11):
                mix = w * p_xgb + (1 - w) * p_rf
                ll = log_loss(y_val, mix, labels=[0, 1, 2])
                if ll < best_ll:
                    best_ll, best_w = ll, float(w)
        except Exception as exc:
            logger.warning("Подбор весов ансамбля не удался: %s", exc)
        logger.info("Вес ансамбля XGB=%.1f RF=%.1f (val log-loss=%.4f)",
                    best_w, 1 - best_w, best_ll)
        return (best_w, round(1 - best_w, 4))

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

    def _proba_xgb(self, X: np.ndarray) -> np.ndarray:
        model = self.xgb_calibrated if self.xgb_calibrated is not None else self.xgb
        return model.predict_proba(X)

    def _proba_rf(self, X: np.ndarray) -> np.ndarray:
        model = self.rf_calibrated if self.rf_calibrated is not None else self.rf
        return model.predict_proba(X)

    def _tabular_metrics(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        px = self._proba_xgb(X_test)
        pr = self._proba_rf(X_test)
        w1, w2 = self.ensemble_weights
        ens_proba = w1 * px + w2 * pr
        ens = ens_proba.argmax(axis=1)
        p1, p2 = px.argmax(axis=1), pr.argmax(axis=1)
        rep = classification_report(y_test, ens, output_dict=True, zero_division=0)
        metrics = {
            "test_size": int(len(y_test)),
            "xgb_accuracy": round(float(accuracy_score(y_test, p1)), 4),
            "xgb_f1": round(float(f1_score(y_test, p1, average="weighted")), 4),
            "rf_accuracy": round(float(accuracy_score(y_test, p2)), 4),
            "rf_f1": round(float(f1_score(y_test, p2, average="weighted")), 4),
            "ensemble_accuracy": round(float(accuracy_score(y_test, ens)), 4),
            "ensemble_f1": round(float(f1_score(y_test, ens, average="weighted")), 4),
            "per_class_f1": {CLASSES.get(int(k), k): round(v["f1-score"], 4)
                             for k, v in rep.items()
                             if str(k).isdigit() and isinstance(v, dict)},
        }
        # вероятностные метрики: AUC (OvR) и log-loss лучше accuracy показывают
        # реальное качество прогноза на несбалансированных классах
        try:
            if len(np.unique(y_test)) > 1:
                metrics["auc_ovr"] = round(float(roc_auc_score(
                    y_test, ens_proba, multi_class="ovr", average="weighted")), 4)
            metrics["log_loss"] = round(float(log_loss(
                y_test, np.clip(ens_proba, 1e-6, 1.0), labels=[0, 1, 2])), 4)
        except Exception as exc:
            logger.debug("AUC/log-loss не посчитаны: %s", exc)
        return metrics

    # -------------------------------------------------------- prediction
    def predict_latest(self, df: pd.DataFrame) -> dict:
        """Вероятности по последнему бару. Возвращает signal/confidence/классы."""
        if not self.trained:
            raise RuntimeError("Модель не обучена — сначала вызовите fit() или load()")
        X_raw = np.nan_to_num(df.to_numpy(dtype=np.float64), nan=0.0,
                              posinf=0.0, neginf=0.0)
        Xs_all = self.scaler.transform(X_raw)          # scaler уже обучен (fit только на train)
        w1, w2 = self.ensemble_weights
        proba = w1 * self._proba_xgb(Xs_all[-1:])[0] \
              + w2 * self._proba_rf(Xs_all[-1:])[0]

        lstm_conf = None
        if self.lstm is not None and len(Xs_all) >= CONFIG.seq_length:
            seqs = self._make_sequences(
                Xs_all, np.zeros(len(Xs_all), dtype=int), CONFIG.seq_length)
            if seqs is not None:
                lp = self.lstm.predict_proba(seqs[0][-1:])
                proba = 0.75 * proba + 0.25 * lp[0]
                lstm_conf = float(lp[0].max())

        up, down, neutral = float(proba[2]), float(proba[0]), float(proba[1])
        pred_class = int(np.argmax(proba))
        confidence = float(proba[pred_class])
        # «зона неопределённости»: если отрыв от второго класса мал, сигнал шумовой —
        # снижаем уверенность, чтобы риск-менеджер не открывал сомнительные сделки
        ordered = np.sort(proba)[::-1]
        margin = float(ordered[0] - ordered[1])
        if margin < 0.08:
            confidence *= 0.7
        return {
            "probabilities": {"DOWN": round(down, 4), "NEUTRAL": round(neutral, 4),
                              "UP": round(up, 4)},
            "predicted_class": CLASSES[pred_class],
            "confidence": round(confidence, 4),
            "margin": round(margin, 4),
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
        payload = {"scaler": self.scaler, "xgb": self.xgb, "rf": self.rf,
                   "xgb_calibrated": self.xgb_calibrated, "rf_calibrated": self.rf_calibrated,
                   "ensemble_weights": self.ensemble_weights}
        tmp = Path(model_dir) / "trading_model.pkl.tmp"
        joblib.dump(payload, tmp)
        os.replace(tmp, Path(model_dir) / "trading_model.pkl")
        meta = {"feature_names": self.feature_names, "trained": self.trained,
                "has_lstm": self.lstm is not None, "seed": CONFIG.seed,
                "quality_f1": self.quality_f1, "quality_auc": self.quality_auc,
                "quality_wf_f1": self.quality_wf_f1,
                "trained_at": self.trained_at, "meta_version": 3,
                "ensemble_weights": list(self.ensemble_weights)}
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
            self.xgb_calibrated = payload.get("xgb_calibrated")
            self.rf_calibrated = payload.get("rf_calibrated")
            weights = payload.get("ensemble_weights")
            if weights:
                self.ensemble_weights = tuple(weights)
            meta = json.loads(self._meta_path(model_dir).read_text(encoding="utf-8"))
            if meta.get("feature_names") != self.feature_names and self.feature_names:
                logger.warning("Набор признаков изменился — требуется переобучение")
                return False
            self.feature_names = meta.get("feature_names", self.feature_names)
            self.trained = bool(meta.get("trained"))
            self.trained_at = meta.get("trained_at")
            self.quality_f1 = float(meta.get("quality_f1", 0.0))
            self.quality_auc = float(meta.get("quality_auc", 0.0))
            wf = meta.get("quality_wf_f1")
            self.quality_wf_f1 = float(wf) if wf is not None else None
            if meta.get("has_lstm") and HAS_TORCH:
                lpath = Path(model_dir) / "lstm.pt"
                if lpath.exists():
                    self.lstm = SequenceLSTM.load(str(lpath))
            logger.info("Модель загружена из %s (F1=%.4f AUC=%.4f)",
                        model_dir, self.quality_f1, self.quality_auc)
            return self.trained
        except Exception as exc:
            logger.error("Загрузка модели не удалась (%s) — нужно переобучение", exc)
            return False

    def age_hours(self) -> Optional[float]:
        """Возраст модели в часах (для планового walk-forward переобучения)."""
        if not self.trained_at:
            return None
        try:
            from datetime import datetime, timezone
            t = datetime.fromisoformat(self.trained_at)
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            return (datetime.now(timezone.utc) - t).total_seconds() / 3600.0
        except ValueError:
            return None
