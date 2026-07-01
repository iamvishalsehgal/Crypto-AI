"""
LightGBM classification model for generating trading signals.

Wraps :class:`lightgbm.LGBMClassifier` with project-aware configuration,
early-stopping on a validation set, feature importance reporting, and
model persistence.  Mirrors the XGBoostTrader API for drop-in use in
the ensemble voting system.

Usage::

    from omnitrade.config.settings import Settings
    from omnitrade.models.lightgbm_model import LightGBMTrader

    trader = LightGBMTrader(Settings())
    metrics = trader.train(X_train, y_train, X_val, y_val)
    predictions = trader.predict(X_test)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import pandas as pd
import lightgbm as lgb
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

from omnitrade.config.settings import Settings
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

_SIGNAL_MAP: Dict[int, str] = {0: "SELL", 1: "HOLD", 2: "BUY"}
_SIGNAL_INT: Dict[str, int] = {"SELL": -1, "HOLD": 0, "BUY": 1}


class LightGBMTrader:
    """LightGBM-based classifier that produces BUY / HOLD / SELL signals.

    LightGBM often outperforms XGBoost on tabular financial data due to
    leaf-wise tree growth and native categorical feature support.
    Internally encodes classes as ``{0: SELL, 1: HOLD, 2: BUY}`` and
    maps back to ``{-1, 0, 1}`` for the project convention.

    Parameters
    ----------
    settings:
        Project-wide settings.  Uses ``settings.model.lightgbm_*`` fields.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

        n_estimators: int = getattr(
            settings.model, "lightgbm_n_estimators", 500
        )
        max_depth: int = getattr(
            settings.model, "lightgbm_max_depth", 6
        )
        learning_rate: float = getattr(
            settings.model, "lightgbm_learning_rate", 0.1
        )

        self._model = LGBMClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=1.0,
            min_child_samples=20,
            min_child_weight=5.0,
            objective="multiclass",
            num_class=3,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

        self._is_fitted: bool = False
        self._feature_names: Optional[list[str]] = None

        logger.info(
            "LightGBMTrader initialised (n_estimators=%d, max_depth=%d, lr=%.3f)",
            n_estimators, max_depth, learning_rate,
        )

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        X_train: Union[np.ndarray, pd.DataFrame],
        y_train: Union[np.ndarray, pd.Series],
        X_val: Union[np.ndarray, pd.DataFrame],
        y_val: Union[np.ndarray, pd.Series],
    ) -> Dict[str, Any]:
        """Train with early stopping on the validation set.

        Labels in ``{-1, 0, 1}`` are remapped to ``{0, 1, 2}`` internally.

        Returns:
            Dict with accuracy, f1_macro, val_accuracy, val_f1_macro,
            best_iteration, and classification_report.
        """
        if isinstance(X_train, pd.DataFrame):
            self._feature_names = X_train.columns.tolist()

        y_train_mapped = self._remap_labels(y_train)
        y_val_mapped = self._remap_labels(y_val)

        # Compute balanced sample weights from class distribution.
        # Initialize for all 3 classes (0, 1, 2) with default weight 1.0
        # so absent classes don't cause KeyError downstream.
        class_weight: Dict[int, float] = {0: 1.0, 1: 1.0, 2: 1.0}
        classes, counts = np.unique(y_train_mapped, return_counts=True)
        class_weight.update({c: len(y_train_mapped) / (len(classes) * cnt) for c, cnt in zip(classes, counts)})
        sample_weight = np.array([class_weight[y] for y in y_train_mapped])

        logger.info(
            "Training LightGBM: %d train, %d val, %d features (class weights: %s)",
            len(y_train_mapped), len(y_val_mapped),
            X_train.shape[1] if hasattr(X_train, "shape") else "?",
            {k: round(v, 2) for k, v in class_weight.items()},
        )

        self._model.fit(
            X_train,
            y_train_mapped,
            sample_weight=sample_weight,
            eval_set=[(X_val, y_val_mapped)],
            eval_metric="multi_logloss",
            callbacks=[lgb.early_stopping(25, verbose=False), lgb.log_evaluation(0)],
        )
        self._is_fitted = True

        train_preds = self._model.predict(X_train)
        val_preds = self._model.predict(X_val)

        train_acc = float(accuracy_score(y_train_mapped, train_preds))
        val_acc = float(accuracy_score(y_val_mapped, val_preds))
        train_f1 = float(f1_score(y_train_mapped, train_preds, average="macro", zero_division=0))
        val_f1 = float(f1_score(y_val_mapped, val_preds, average="macro", zero_division=0))

        best_iter = (
            int(self._model.best_iteration_)
            if hasattr(self._model, "best_iteration_") and self._model.best_iteration_ is not None
            else self._model.n_estimators
        )

        report = classification_report(
            y_val_mapped, val_preds,
            target_names=["SELL", "HOLD", "BUY"],
            zero_division=0,
        )

        metrics: Dict[str, Any] = {
            "accuracy": round(train_acc, 4),
            "f1_macro": round(train_f1, 4),
            "val_accuracy": round(val_acc, 4),
            "val_f1_macro": round(val_f1, 4),
            "best_iteration": best_iter,
            "classification_report": report,
        }

        logger.info(
            "LightGBM training complete -- val_accuracy=%.4f, val_f1=%.4f, best_iter=%d",
            val_acc, val_f1, best_iter,
        )
        return metrics

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Return trading signals in {-1, 0, 1}."""
        self._check_fitted()
        if not isinstance(X, pd.DataFrame):
            X_arr = np.asarray(X, dtype=np.float64)
            if not np.issubdtype(X_arr.dtype, np.number):
                raise ValueError(f"X contains non-numeric dtype: {X_arr.dtype}")
            if not np.isfinite(X_arr).all():
                raise RuntimeError("LightGBMTrader.predict received NaN or Inf values")
            X = X_arr
        else:
            X_array = X.values
            if not np.isfinite(X_array).all():
                raise RuntimeError("LightGBMTrader.predict received NaN or Inf values")
        internal_preds = self._model.predict(X)
        return self._unmap_labels(internal_preds)

    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Return class probabilities, columns [SELL, HOLD, BUY]."""
        self._check_fitted()
        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = np.asarray(X, dtype=np.float64)
        if not np.isfinite(X_array).all():
            raise RuntimeError("LightGBMTrader.predict_proba received NaN or Inf values")
        return self._model.predict_proba(X)

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def get_feature_importance(self) -> pd.DataFrame:
        """Return feature importances sorted descending."""
        self._check_fitted()

        importances = self._model.feature_importances_
        names = (
            self._feature_names
            if self._feature_names
            else [f"feature_{i}" for i in range(len(importances))]
        )

        df = pd.DataFrame({"feature": names, "importance": importances})
        df = df.sort_values("importance", ascending=False).reset_index(drop=True)
        return df

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_model(self, path: Union[str, Path]) -> None:
        """Save model to *path* using LightGBM native text format.

        Native format is safe from pickle arbitrary-code-execution.
        A companion ``.meta.json`` file stores the sklearn wrapper metadata
        (feature names, classes, etc.) for faithful round-trip reconstruction.
        """
        self._check_fitted()
        import json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save booster in native text format (no pickle → no RCE)
        self._model.booster_.save_model(str(path))

        # Persist sklearn wrapper metadata for faithful reconstruction
        meta = {
            "n_features_in_": int(self._model.n_features_in_),
            "n_classes_": int(self._model.n_classes_),
            "classes_": self._model.classes_.tolist(),
            "objective": getattr(self._model, "_objective", "multiclass"),
            "feature_names_": self._feature_names or [],
        }
        meta_path = path.with_suffix(path.suffix + ".meta.json")
        meta_path.write_text(json.dumps(meta, indent=2))
        logger.info("LightGBM model saved to %s (native format)", path)

    def load_model(self, path: Union[str, Path]) -> None:
        """Load model from *path*.

        Prefers LightGBM native text format (``.meta.json`` companion detected
        → safe, no pickle).  Falls back to joblib for legacy ``.pkl`` files
        with a loud warning — re-save those models to migrate to native format.
        """
        import json
        import lightgbm as lgb
        from sklearn.preprocessing import LabelEncoder

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        meta_path = path.with_suffix(path.suffix + ".meta.json")

        # ── Native format (safe) ──────────────────────────────────────
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            n_classes = meta["n_classes_"]
            booster = lgb.Booster(model_file=str(path))
            # n_estimators: multiclass uses n_classes trees per round
            trees_per_round = max(1, n_classes) if n_classes > 2 else 1
            self._model = LGBMClassifier(
                n_estimators=booster.num_trees() // trees_per_round,
                verbose=-1, random_state=42, n_jobs=-1,
            )
            self._model._Booster = booster
            self._model._n_features = meta["n_features_in_"]
            self._model._n_features_in = meta["n_features_in_"]
            self._model._n_classes = n_classes
            self._model._classes = np.array(meta["classes_"])
            self._model._objective = meta.get("objective", "multiclass")
            le = LabelEncoder()
            le.classes_ = np.array(meta["classes_"])
            self._model._le = le
            self._feature_names = meta.get("feature_names_", [])
            if hasattr(self._model, "feature_name_"):
                self._model.feature_name_ = self._feature_names
            self._model.fitted_ = True
            self._is_fitted = True
            logger.info("LightGBM model loaded from %s (native format)", path)
            return

        # ── Legacy joblib fallback (UNSAFE — pickle RCE) ──────────────
        import joblib

        logger.warning(
            "LightGBM model loaded via joblib (pickle) — UNSAFE for "
            "untrusted files. Re-save the model to migrate to native format."
        )
        try:
            self._model = joblib.load(str(path))
            self._is_fitted = True
            if hasattr(self._model, "feature_name_"):
                self._feature_names = list(self._model.feature_name_)
            logger.info("LightGBM model loaded from %s (joblib legacy)", path)
            return
        except Exception as exc:
            logger.debug(
                "Not a valid joblib file (%s: %s), trying booster text format: %s",
                type(exc).__name__, exc, path,
            )

        # ── Bare booster (no metadata) ────────────────────────────────
        logger.warning(
            "LightGBM fallback load: reconstructing wrapper from booster text. "
            "Hyperparameters may differ from training. "
            "Prefer saving in native LightGBM format with metadata."
        )
        booster = lgb.Booster(model_file=str(path))
        self._model = LGBMClassifier(
            n_estimators=booster.num_trees() // 3,  # multiclass: 3 trees per round
            verbose=-1, random_state=42, n_jobs=-1,
        )
        self._model._Booster = booster
        self._model._n_features = booster.num_feature()
        self._model._n_features_in = booster.num_feature()
        self._model._n_classes = 3
        self._model._classes = np.array([0, 1, 2])
        self._model._objective = "multiclass"
        le = LabelEncoder()
        le.classes_ = np.array([0, 1, 2])
        self._model._le = le
        self._model.fitted_ = True
        self._is_fitted = True
        logger.info("LightGBM model loaded from %s (bare booster)", path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "LightGBMTrader model is not fitted. Call train() or load_model() first."
            )

    @staticmethod
    def _remap_labels(y: Union[np.ndarray, pd.Series]) -> np.ndarray:
        """Map {-1, 0, 1} -> {0, 1, 2}."""
        arr = np.asarray(y, dtype=float)
        if np.isnan(arr).any():
            raise ValueError("Labels contain NaN values")
        arr = arr.astype(int)
        if not set(np.unique(arr)).issubset({-1, 0, 1}):
            raise ValueError(
                f"Labels must be in {{-1, 0, 1}}, got {sorted(set(np.unique(arr)))}"
            )
        return arr + 1

    @staticmethod
    def _unmap_labels(y: np.ndarray) -> np.ndarray:
        """Map {0, 1, 2} -> {-1, 0, 1}."""
        return y.astype(int) - 1
