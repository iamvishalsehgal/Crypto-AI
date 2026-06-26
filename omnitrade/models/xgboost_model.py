"""
XGBoost classification model for generating trading signals.

Wraps :class:`xgboost.XGBClassifier` with project-aware configuration,
early-stopping on a validation set, feature importance reporting, and
model persistence.

Usage::

    from omnitrade.config.settings import Settings
    from omnitrade.models.xgboost_model import XGBoostTrader

    trader = XGBoostTrader(Settings())
    metrics = trader.train(X_train, y_train, X_val, y_val)
    predictions = trader.predict(X_test)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from xgboost import XGBClassifier

from omnitrade.config.settings import Settings
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

class XGBoostTrader:
    """XGBoost-based classifier that produces BUY / HOLD / SELL signals.

    The model is a multi-class XGBClassifier trained with log-loss and
    early stopping.  Internally, the three classes are encoded as
    ``{0: SELL, 1: HOLD, 2: BUY}``; public methods map results back to
    the ``{-1, 0, 1}`` convention expected by the rest of the system.

    Parameters
    ----------
    settings:
        Project-wide settings.  ``settings.model.xgboost_n_estimators``
        controls the maximum boosting rounds.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

        n_estimators: int = getattr(settings.model, "xgboost_n_estimators", 100)

        self._model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=1.0,
            min_child_weight=5,
            gamma=0.1,
            eval_metric="mlogloss",
            objective="multi:softprob",
            num_class=3,
            random_state=42,
            n_jobs=-1,
        )

        self._is_fitted: bool = False
        self._feature_names: Optional[list[str]] = None
        self._n_estimators: int = n_estimators

        logger.info(
            "XGBoostTrader initialised (n_estimators=%d, max_depth=%d, lr=%.2f)",
            n_estimators, self._model.max_depth, self._model.learning_rate,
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
        """Train the classifier with early stopping on the validation set.

        Labels in *y_train* / *y_val* should use the project convention
        ``{-1: SELL, 0: HOLD, 1: BUY}``.  They are remapped internally
        to ``{0, 1, 2}`` for XGBoost.

        Parameters
        ----------
        X_train, y_train:
            Training features and labels.
        X_val, y_val:
            Validation features and labels (used for early stopping).

        Returns
        -------
        dict
            Training metrics including ``accuracy``, ``f1_macro``,
            ``val_accuracy``, ``val_f1_macro``, ``best_iteration``, and
            the full ``classification_report`` string.
        """
        # Preserve feature names when a DataFrame is supplied.
        if isinstance(X_train, pd.DataFrame):
            self._feature_names = X_train.columns.tolist()

        # Remap labels: {-1, 0, 1} -> {0, 1, 2}.
        y_train_mapped = self._remap_labels(y_train)
        y_val_mapped = self._remap_labels(y_val)

        # Compute balanced sample weights from class distribution
        classes, counts = np.unique(y_train_mapped, return_counts=True)
        class_weight = {c: len(y_train_mapped) / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
        sample_weight = np.array([class_weight[y] for y in y_train_mapped])

        logger.info(
            "Training XGBoost: %d train, %d val, %d features (class weights: %s)",
            len(y_train_mapped),
            len(y_val_mapped),
            X_train.shape[1] if hasattr(X_train, "shape") else "?",
            {k: round(v, 2) for k, v in class_weight.items()},
        )

        fit_kwargs = {
            "sample_weight": sample_weight,
            "verbose": False,
        }
        try:
            # xgboost < 2.1: early_stopping_rounds in fit()
            self._model.fit(
                X_train, y_train_mapped,
                eval_set=[(X_val, y_val_mapped)],
                early_stopping_rounds=25,
                **fit_kwargs,
            )
        except TypeError:
            # xgboost >= 2.1: use callback for early stopping
            try:
                from xgboost.callback import EarlyStopping
                self._model.fit(
                    X_train, y_train_mapped,
                    eval_set=[(X_val, y_val_mapped)],
                    callbacks=[EarlyStopping(rounds=25)],
                    **fit_kwargs,
                )
            except Exception:
                logger.warning(
                    "XGBoost: early stopping unavailable — training without "
                    "validation guard (overfitting risk). Model will use all "
                    "%d estimators.", self._n_estimators)
                self._model.fit(X_train, y_train_mapped, **fit_kwargs)
        self._is_fitted = True

        # Compute metrics on training and validation sets.
        train_preds_internal = self._model.predict(X_train)
        val_preds_internal = self._model.predict(X_val)

        train_acc = float(accuracy_score(y_train_mapped, train_preds_internal))
        val_acc = float(accuracy_score(y_val_mapped, val_preds_internal))
        train_f1 = float(
            f1_score(y_train_mapped, train_preds_internal, average="macro", zero_division=0)
        )
        val_f1 = float(
            f1_score(y_val_mapped, val_preds_internal, average="macro", zero_division=0)
        )

        best_iter = getattr(self._model, "best_iteration", None)
        if best_iter is None:
            best_iter = getattr(self._model, "best_ntree_limit", None)
        if best_iter is None:
            best_iter = self._model.n_estimators
        best_iteration = int(best_iter)

        report = classification_report(
            y_val_mapped,
            val_preds_internal,
            target_names=["SELL", "HOLD", "BUY"],
            zero_division=0,
        )

        metrics: Dict[str, Any] = {
            "accuracy": round(train_acc, 4),
            "f1_macro": round(train_f1, 4),
            "val_accuracy": round(val_acc, 4),
            "val_f1_macro": round(val_f1, 4),
            "best_iteration": best_iteration,
            "classification_report": report,
        }

        logger.info(
            "Training complete -- val_accuracy=%.4f, val_f1_macro=%.4f, best_iter=%d",
            val_acc,
            val_f1,
            best_iteration,
        )

        return metrics

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Return trading signal predictions.

        Parameters
        ----------
        X:
            Feature matrix.

        Returns
        -------
        np.ndarray
            Integer array with values in ``{-1, 0, 1}`` corresponding to
            SELL, HOLD, BUY respectively.

        Raises
        ------
        RuntimeError
            If the model has not been trained or loaded yet, or if input
            contains NaN/Inf values.
        """
        self._check_fitted()
        if not isinstance(X, pd.DataFrame):
            X = np.asarray(X, dtype=np.float64)
            if not np.isfinite(X).all():
                raise RuntimeError("XGBoostTrader.predict received NaN or Inf values")
        else:
            X_array = X.values
            if not np.isfinite(X_array).all():
                raise RuntimeError("XGBoostTrader.predict received NaN or Inf values")
        internal_preds = self._model.predict(X)
        return self._unmap_labels(internal_preds)

    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Return class probabilities for each sample.

        Parameters
        ----------
        X:
            Feature matrix.

        Returns
        -------
        np.ndarray
            Array of shape ``(n_samples, 3)`` with columns ordered as
            ``[SELL, HOLD, BUY]``.
        """
        self._check_fitted()
        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = np.asarray(X, dtype=np.float64)
        if not np.isfinite(X_array).all():
            raise RuntimeError("XGBoostTrader.predict_proba received NaN or Inf values")
        return self._model.predict_proba(X)

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def get_feature_importance(self) -> pd.DataFrame:
        """Return feature importances sorted descending.

        Returns
        -------
        pd.DataFrame
            Columns: ``feature``, ``importance``.

        Raises
        ------
        RuntimeError
            If the model has not been trained or loaded yet.
        """
        self._check_fitted()

        importances = self._model.feature_importances_
        if self._feature_names and len(self._feature_names) != len(importances):
            logger.warning(
                "Feature name count (%d) != importance count (%d); using generic names",
                len(self._feature_names), len(importances),
            )
            self._feature_names = None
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
        """Persist the trained model to disk.

        Parameters
        ----------
        path:
            Destination file path (typically ``*.json`` or ``*.ubj``).
        """
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._model.save_model(str(path))
        logger.info("Model saved to %s", path)

    def load_model(self, path: Union[str, Path]) -> None:
        """Load a previously saved model from disk.

        Parameters
        ----------
        path:
            Path to the saved model file.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        self._model.load_model(str(path))
        self._is_fitted = True
        # Restore feature names from booster (saved by XGBoost when fit on DataFrame)
        try:
            booster_names = self._model.get_booster().feature_names
            if booster_names:
                self._feature_names = booster_names
        except AttributeError:
            logger.warning("Could not read feature names from booster (not saved or incompatible format).")
        logger.info("Model loaded from %s", path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        """Raise if the model has not been trained or loaded."""
        if not self._is_fitted:
            raise RuntimeError(
                "XGBoostTrader model is not fitted. "
                "Call train() or load_model() first."
            )

    @staticmethod
    def _remap_labels(y: Union[np.ndarray, pd.Series]) -> np.ndarray:
        """Map project labels ``{-1, 0, 1}`` to XGBoost classes ``{0, 1, 2}``."""
        arr = np.asarray(y, dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError("Labels contain NaN or Inf values")
        arr = arr.astype(int)
        if not set(np.unique(arr)).issubset({-1, 0, 1}):
            raise ValueError(
                f"Labels must be in {{-1, 0, 1}}, got {sorted(set(np.unique(arr)))}"
            )
        return arr + 1  # -1 -> 0, 0 -> 1, 1 -> 2

    @staticmethod
    def _unmap_labels(y: np.ndarray) -> np.ndarray:
        """Map XGBoost classes ``{0, 1, 2}`` back to ``{-1, 0, 1}``."""
        return y.astype(int) - 1
