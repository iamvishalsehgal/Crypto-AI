"""
Sentiment-to-signal model trained on forward returns.

Unlike the FinBERT sentiment_model.py which classifies text tone,
this model predicts directional trading signals from sentiment features
by training on actual forward price returns. Designed to register as
an ensemble member with JANUS-adapted weight.

Council recommendation: sentiment features -> forward-return target ->
BUY/SELL/HOLD prediction -> ensemble member.
"""

from __future__ import annotations

import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from omnitrade.utils.logger import get_logger

# Restricted unpickler — only safe sklearn/numpy/builtins modules allowed
import builtins as _builtins_mod

SAFE_BUILTINS: set = {"list", "dict", "float", "int", "str", "bool", "bytes", "tuple", "set", "frozenset"}

class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(("sklearn.", "numpy")):
            return super().find_class(module, name)
        if module == "builtins" and name in SAFE_BUILTINS:
            return getattr(_builtins_mod, name)
        raise pickle.UnpicklingError(f"Blocked unsafe module: {module}.{name}")

logger = get_logger(__name__)

_BUY = 1
_HOLD = 0
_SELL = -1

_SIGNAL_MAP: Dict[int, str] = {_BUY: "BUY", _HOLD: "HOLD", _SELL: "SELL"}
_LABEL_MAP: Dict[str, int] = {"BUY": _BUY, "HOLD": _HOLD, "SELL": _SELL}

MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "saved"
try:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
except FileExistsError:
    # Broken symlink — remove and retry
    MODEL_DIR.unlink(missing_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


class SentimentSignalModel:
    """Predict BUY/SELL/HOLD from sentiment features via trained classifier.

    Uses sentiment feature columns (sentiment MAs, volume ratios,
    fear/greed values) as input X and forward-return-derived labels as
    target y.  Trains a lightweight classifier.  Exposes the ``predict``
    interface the ensemble voter expects.
    """

    def __init__(
        self,
        feature_cols: Optional[List[str]] = None,
        label_threshold: float = 0.02,
    ) -> None:
        self._feature_cols = feature_cols or [
            "reddit_sentiment_ma",
            "reddit_bullish_ratio",
            "twitter_sentiment_ma",
            "news_sentiment_ma",
            "news_impact_score",
            "fear_greed_value",
            "fear_greed_change",
        ]
        self._label_threshold = label_threshold
        self._model: Any = None
        self._scaler: Any = None
        self._accuracy: float = 0.5

    # ------------------------------------------------------------------
    # Label construction from forward returns
    # ------------------------------------------------------------------

    @staticmethod
    def build_labels(
        returns: pd.Series,
        forward_periods: int = 1,
        threshold: float = 0.02,
    ) -> pd.Series:
        """Convert forward returns to BUY/HOLD/SELL labels.

        BUY  if forward_return > +threshold
        SELL if forward_return < -threshold
        HOLD otherwise

        Args:
            returns: Price return series.
            forward_periods: Periods to look ahead.
            threshold: Minimum return magnitude for non-HOLD signal.
        """
        forward_returns = returns.shift(-forward_periods)
        labels = pd.Series(_HOLD, index=returns.index, dtype=int)
        labels[forward_returns > threshold] = _BUY
        labels[forward_returns < -threshold] = _SELL
        return labels[forward_returns.notna()]

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        features: pd.DataFrame,
        returns: pd.Series,
        forward_periods: int = 1,
    ) -> Dict[str, Any]:
        """Train on sentiment features + forward returns.

        Args:
            features: DataFrame with sentiment feature columns.
            returns: Aligned price return series.
            forward_periods: Look-ahead periods for label construction.
        """
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        available_cols = [c for c in self._feature_cols if c in features.columns]
        if not available_cols:
            raise ValueError(
                f"No feature columns found. Expected: {self._feature_cols}"
            )
        missing_cols = set(self._feature_cols) - set(available_cols)
        if missing_cols:
            logger.warning(
                "SentimentSignalModel: %d requested features missing from data: %s",
                len(missing_cols), missing_cols,
            )
        self._feature_cols = available_cols
        logger.info("Training SentimentSignalModel on %d features", len(available_cols))

        X = features[available_cols].copy()
        X = X.ffill().fillna(0)

        y = self.build_labels(returns, forward_periods, self._label_threshold)
        common_idx = X.index.intersection(y.index)
        X = X.loc[common_idx]
        y = y.loc[common_idx]

        if len(X) < 20:
            logger.warning("Insufficient data for sentiment signal model (%d rows)", len(X))
            self._model = None
            return {"status": "skipped", "rows": len(X)}

        # Sort chronologically by index before splitting
        X = X.sort_index()
        y = y.loc[X.index]  # align y to sorted X

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=False
        )

        self._scaler = StandardScaler()
        X_train_scaled = self._scaler.fit_transform(X_train)
        X_test_scaled = self._scaler.transform(X_test)

        self._model = GradientBoostingClassifier(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
        )
        self._model.fit(X_train_scaled, y_train)

        train_acc = self._model.score(X_train_scaled, y_train)
        test_acc = self._model.score(X_test_scaled, y_test)
        self._accuracy = test_acc

        self._save()

        logger.info(
            "SentimentSignalModel trained: %d rows, train_acc=%.4f, test_acc=%.4f",
            len(X),
            train_acc,
            test_acc,
        )

        return {
            "status": "trained",
            "rows": len(X),
            "features": len(available_cols),
            "train_accuracy": round(train_acc, 4),
            "test_accuracy": round(test_acc, 4),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    # ------------------------------------------------------------------
    # Prediction (ensemble-compatible interface)
    # ------------------------------------------------------------------

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Predict integer signals: -1 (SELL), 0 (HOLD), 1 (BUY).

        Compatible with EnsembleVoter.register_model().
        """
        if self._model is None:
            return np.full(len(features), _HOLD, dtype=np.int64)

        available_cols = [c for c in self._feature_cols if c in features.columns]
        if not available_cols:
            return np.full(len(features), _HOLD, dtype=np.int64)

        X = features[available_cols].copy()
        # Pad missing columns with zeros to match training feature count
        missing = set(self._feature_cols) - set(available_cols)
        for col in missing:
            X[col] = 0.0
        X = X[self._feature_cols]
        X = X.ffill().fillna(0)

        if self._scaler is not None:
            X = pd.DataFrame(
                self._scaler.transform(X),
                columns=self._feature_cols,
                index=X.index,
            )

        preds = self._model.predict(X)
        return preds.astype(int)

    def predict_signal(self, features: pd.DataFrame) -> str:
        """Return string signal: BUY, HOLD, or SELL."""
        preds = self.predict(features)
        if len(preds) == 0:
            return "HOLD"
        return _SIGNAL_MAP.get(int(preds[-1]), "HOLD")

    @property
    def accuracy(self) -> float:
        return self._accuracy

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    MODEL_FILE = MODEL_DIR / "sentiment_signal_model.pkl"

    def _save(self) -> None:
        payload = {
            "model": self._model,
            "scaler": self._scaler,
            "feature_cols": self._feature_cols,
            "accuracy": self._accuracy,
        }
        with open(self.MODEL_FILE, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls) -> "SentimentSignalModel":
        inst = cls()
        if not cls.MODEL_FILE.exists():
            logger.warning("No saved SentimentSignalModel found")
            return inst
        try:
            with open(cls.MODEL_FILE, "rb") as f:
                payload = _RestrictedUnpickler(f).load()
            inst._model = payload["model"]
            inst._scaler = payload["scaler"]
            inst._feature_cols = payload.get("feature_cols", inst._feature_cols)
            inst._accuracy = payload.get("accuracy", 0.5)
            logger.info("SentimentSignalModel loaded (accuracy=%.4f)", inst._accuracy)
        except Exception:
            logger.exception("Failed to load SentimentSignalModel — using untrained instance")
        return inst
