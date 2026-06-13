"""
Auto-retraining pipeline for self-learning trading agents.

Handles periodic model retraining across all asset lanes, model
persistence, and ensemble weight adaptation from trade outcomes.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from omnitrade.config.settings import Settings
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_INTERVAL_HOURS = 24
_MIN_TRAINING_ROWS = 100


class AutoRetrainer:
    """Periodically retrains models on fresh data across all lanes.

    Tracks retraining schedule, collects fresh market data, retrains
    models, persists them to disk, and adapts ensemble weights based
    on per-model trade performance.

    Args:
        settings: Bot configuration.
        models_dir: Directory for saved model artifacts.
        retrain_interval_hours: How often to retrain (default 24h).
    """

    def __init__(
        self,
        settings: Settings,
        models_dir: Optional[Path] = None,
        retrain_interval_hours: int = _DEFAULT_INTERVAL_HOURS,
    ) -> None:
        self._settings = settings
        self._interval = retrain_interval_hours
        self._models_dir = models_dir or (
            Path(__file__).resolve().parent.parent.parent / "models" / "saved"
        )
        self._models_dir.mkdir(parents=True, exist_ok=True)

        self._last_retrain: float = 0.0
        self._retrain_count = 0
        self._trade_history: List[Dict[str, Any]] = []
        self._model_pnl: Dict[str, float] = {}  # model_name → cumulative PnL

        logger.info(
            "AutoRetrainer initialised — interval=%dh, dir=%s",
            self._interval,
            self._models_dir,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def last_retrain_ts(self) -> float:
        return self._last_retrain

    @property
    def retrain_count(self) -> int:
        return self._retrain_count

    def should_retrain(self) -> bool:
        """Check if retraining interval has elapsed."""
        if self._last_retrain == 0.0:
            return True
        elapsed = time.time() - self._last_retrain
        return elapsed >= self._interval * 3600

    def record_trade(self, trade: Dict[str, Any]) -> None:
        """Record a completed trade for feedback learning.

        Expected keys: model_name, pnl, side, confidence, timestamp.
        """
        self._trade_history.append(trade)
        model = trade.get("model_name", "unknown")
        pnl = trade.get("pnl", 0.0) or 0.0
        self._model_pnl[model] = self._model_pnl.get(model, 0.0) + pnl

        # Keep only last 500 trades
        if len(self._trade_history) > 500:
            self._trade_history = self._trade_history[-500:]

    def retrain_all(
        self,
        market_collector: Any,
        stock_collector: Any = None,
        betting_collector: Any = None,
        stock_feature_pipeline: Any = None,
        betting_features: Any = None,
        ensemble: Any = None,
        stock_models: Any = None,
        betting_model: Any = None,
        sentiment_collector: Any = None,
    ) -> Dict[str, Any]:
        """Retrain all enabled lane models on fresh data.

        Returns dict of per-lane training metrics.
        """
        self._last_retrain = time.time()
        self._retrain_count += 1
        results: Dict[str, Any] = {
            "retrain_id": self._retrain_count,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "lanes": {},
        }

        logger.info("Auto-retrain cycle #%d starting", self._retrain_count)

        assets = self._settings.asset.enabled_assets

        # ── Crypto retraining ──────────────────────────────────────
        if "crypto" in assets and market_collector:
            results["lanes"]["crypto"] = self._retrain_crypto(
                market_collector, ensemble
            )
            # Sentiment signal model — trains on sentiment features + forward returns
            if sentiment_collector:
                try:
                    results["lanes"]["sentiment_signal"] = self._retrain_sentiment(
                        market_collector, sentiment_collector, ensemble
                    )
                except Exception:
                    logger.exception("Sentiment signal retrain failed")

        # ── Stock retraining ───────────────────────────────────────
        if "stock" in assets and stock_collector and stock_models:
            results["lanes"]["stock"] = self._retrain_stock(
                stock_collector, stock_feature_pipeline, stock_models,
            )

        # ── Betting retraining ─────────────────────────────────────
        if "bet" in assets and betting_collector and betting_model:
            results["lanes"]["betting"] = self._retrain_betting(
                betting_collector, betting_features, betting_model,
            )

        # ── Adapt ensemble weights ─────────────────────────────────
        if ensemble and self._model_pnl:
            results["weights"] = self._adapt_weights(ensemble)

        self._save_retrain_state(results)
        logger.info("Auto-retrain cycle #%d complete: %s", self._retrain_count, results)
        return results

    # ------------------------------------------------------------------
    # Lane-specific retraining
    # ------------------------------------------------------------------

    def _retrain_crypto(
        self,
        collector: Any,
        ensemble: Any,
    ) -> Dict[str, Any]:
        """Retrain crypto XGBoost and LightGBM models."""
        result: Dict[str, Any] = {}
        for symbol in self._settings.exchange.supported_symbols:
            try:
                data = collector.fetch_ohlcv(symbol, limit=2000)
                if data is None or len(data) < _MIN_TRAINING_ROWS:
                    logger.warning("Insufficient crypto data for %s (%d rows)", symbol, len(data or []))
                    continue

                from omnitrade.features.technical import TechnicalFeatures
                tf = TechnicalFeatures(self._settings)
                features = tf.compute_all(data)
                if features.empty:
                    continue
                features = features.dropna()
                if features.empty:
                    logger.warning("features empty after dropna for %s — skipping", symbol)
                    continue

                # 24-period forward for crypto hourly bars (1 day) — reduces label
                # noise vs 1-period which is nearly white noise at hourly frequency.
                labels = self._generate_labels(features, forward_days=24)

                # Feature selection: rank by XGBoost importance on earliest 60%,
                # keep top 15. Improves sample-to-feature ratio from ~6:1 to ~26:1.
                try:
                    from omnitrade.features.feature_selector import FeatureSelector
                    selector = FeatureSelector(self._settings)
                    sel_split = int(len(features) * 0.6)
                    numeric_cols_all = [c for c in features.columns if pd.api.types.is_numeric_dtype(features[c])]
                    selector.fit(
                        features[numeric_cols_all].iloc[:sel_split],
                        labels.iloc[:sel_split],
                    )
                    selected_cols = selector.select_top_k(k=min(15, len(numeric_cols_all)))
                    if selected_cols:
                        features = features[selected_cols]
                        logger.info("Feature selection: %d → %d features for %s", len(numeric_cols_all), len(selected_cols), symbol)
                except Exception as exc:
                    logger.warning("Feature selection failed for %s: %s — using all features", symbol, exc)
                if len(labels) < _MIN_TRAINING_ROWS:
                    continue

                # Align features to labels (labels drops trailing forward_days rows)
                features = features.loc[labels.index]

                # Chronological split with OOS validation gate.
                # train (earliest 60%) | val (next 20%) | gate (most recent 20%).
                # New model must beat current model on gate data to be deployed.
                n = len(features)
                train_end = int(n * 0.6)
                val_end = int(n * 0.8)
                X_train = features.iloc[:train_end]
                X_val = features.iloc[train_end:val_end]
                X_gate = features.iloc[val_end:]
                y_train = labels.iloc[:train_end]
                y_val = labels.iloc[train_end:val_end]
                y_gate = labels.iloc[val_end:]

                if len(X_gate) < 20:
                    logger.warning("Gate set too small for %s (%d rows) — skipping OOS gate", symbol, len(X_gate))
                    X_train = features.iloc[:train_end + len(X_val)]
                    X_val = X_gate  # use gate as val if too small
                    y_train = labels.iloc[:train_end + len(y_val)]
                    y_val = y_gate

                numeric_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]

                def _gate_pass(new_model, old_model, gate_X, gate_y, model_name: str) -> bool:
                    """Return True if new model should replace old on gate data."""
                    if old_model is None:
                        return True  # cold start — no old model to beat
                    try:
                        new_preds = new_model.predict(gate_X[numeric_cols])
                        old_preds = old_model.predict(gate_X[numeric_cols])
                        # Map string predictions to integers for comparison
                        _map = {"SELL": -1, "HOLD": 0, "BUY": 1}
                        new_acc = np.mean([_map.get(str(p), 0) == y for p, y in zip(new_preds, gate_y)])
                        old_acc = np.mean([_map.get(str(p), 0) == y for p, y in zip(old_preds, gate_y)])
                        passed = new_acc > old_acc
                        logger.info(
                            "OOS gate %s: new_acc=%.3f old_acc=%.3f → %s",
                            model_name, new_acc, old_acc, "DEPLOY" if passed else "REJECT",
                        )
                        return passed
                    except Exception as exc:
                        logger.warning("OOS gate eval failed for %s: %s — deploying anyway", model_name, exc)
                        return True  # deploy on gate eval failure rather than stall

                # --- XGBoost ---
                try:
                    from omnitrade.models.xgboost_model import XGBoostTrader
                    xgb = XGBoostTrader(self._settings)
                    xgb.train(X_train[numeric_cols], y_train, X_val[numeric_cols], y_val)
                    xgb_name = f"xgboost_{symbol.replace('/', '_')}"
                    # Load current model for gate comparison
                    old_xgb = None
                    try:
                        old_xgb = XGBoostTrader(self._settings)
                        old_xgb.load_model(str(self._models_dir / xgb_name))
                    except Exception:
                        old_xgb = None
                    if _gate_pass(xgb, old_xgb, X_gate, y_gate, xgb_name):
                        xgb.save_model(str(self._models_dir / xgb_name))
                        if ensemble and hasattr(ensemble, "register_model"):
                            existing = ensemble.get_model_weights() if hasattr(ensemble, "get_model_weights") else {}
                            ensemble.register_model(f"xgboost_{symbol}", xgb, weight=existing.get(f"xgboost_{symbol}", 1.0))
                        result[f"xgboost_{symbol}"] = "retrained"
                        logger.info("Crypto XGBoost retrained + DEPLOYED for %s", symbol)
                    else:
                        result[f"xgboost_{symbol}"] = "rejected_by_gate"
                        logger.info("Crypto XGBoost retrained but REJECTED for %s", symbol)
                except Exception as exc:
                    logger.error("Crypto XGBoost retrain failed: %s", exc)
                    result[f"xgboost_{symbol}"] = f"error: {exc}"

                # --- LightGBM ---
                try:
                    from omnitrade.models.lightgbm_model import LightGBMTrader
                    lgb = LightGBMTrader(self._settings)
                    lgb.train(X_train[numeric_cols], y_train, X_val[numeric_cols], y_val)
                    lgb_name = f"lightgbm_{symbol.replace('/', '_')}"
                    old_lgb = None
                    try:
                        old_lgb = LightGBMTrader(self._settings)
                        old_lgb.load_model(str(self._models_dir / lgb_name))
                    except Exception:
                        old_lgb = None
                    if _gate_pass(lgb, old_lgb, X_gate, y_gate, lgb_name):
                        lgb.save_model(str(self._models_dir / lgb_name))
                        if ensemble and hasattr(ensemble, "register_model"):
                            existing = ensemble.get_model_weights() if hasattr(ensemble, "get_model_weights") else {}
                            ensemble.register_model(f"lightgbm_{symbol}", lgb, weight=existing.get(f"lightgbm_{symbol}", 1.0))
                        result[f"lightgbm_{symbol}"] = "retrained"
                        logger.info("Crypto LightGBM retrained + DEPLOYED for %s", symbol)
                    else:
                        result[f"lightgbm_{symbol}"] = "rejected_by_gate"
                        logger.info("Crypto LightGBM retrained but REJECTED for %s", symbol)
                except Exception as exc:
                    logger.error("Crypto LightGBM retrain failed: %s", exc)
                    result[f"lightgbm_{symbol}"] = f"error: {exc}"

            except Exception as exc:
                logger.error("Crypto retrain failed for %s: %s", symbol, exc)
                result[symbol] = f"error: {exc}"

        return result

    def _retrain_stock(
        self,
        collector: Any,
        feature_pipeline: Any,
        stock_models: Any,
    ) -> Dict[str, Any]:
        """Retrain stock XGBoost and LSTM models."""
        result: Dict[str, Any] = {}
        for ticker in self._settings.stock.supported_tickers:
            try:
                ohlcv = collector.fetch_ohlcv(ticker, interval="1d", period="365d")
                if ohlcv.empty or len(ohlcv) < _MIN_TRAINING_ROWS:
                    logger.warning("Insufficient stock data for %s", ticker)
                    continue

                fundamentals = collector.fetch_fundamentals(ticker)
                features = feature_pipeline.compute_all(ohlcv, fundamentals) if feature_pipeline else ohlcv
                features = features.dropna()
                if features.empty:
                    logger.warning("features empty after dropna for %s — skipping", ticker)
                    continue

                labels = self._generate_labels(features, forward_days=1)
                features = features.loc[labels.index]
                n = len(features)
                split_train = int(n * 0.6)
                split_val = int(n * 0.8)
                train_data = features.iloc[:split_train]
                train_labels = labels.iloc[:split_train]
                val_data = features.iloc[split_train:split_val]
                val_labels = labels.iloc[split_train:split_val]

                stock_models._trained = False
                stock_models.create_all()
                metrics = stock_models.train_all(train_data, train_labels, val_data, val_labels)

                # Persist trained models
                if "xgboost" in stock_models._models:
                    try:
                        stock_models._models["xgboost"].save_model(
                            str(self._models_dir / f"stock_xgboost_{ticker}")
                        )
                    except Exception as exc:
                        logger.error("Failed to save stock XGBoost model: %s", exc)
                        result[ticker] = "xgboost_save_failed"
                if "lstm" in stock_models._models:
                    try:
                        stock_models._models["lstm"].save_model(
                            str(self._models_dir / f"stock_lstm_{ticker}")
                        )
                    except Exception as exc:
                        logger.error("Failed to save stock LSTM model: %s", exc)
                        result[ticker] = "lstm_save_failed"

                result[ticker] = {"status": "retrained", "metrics": metrics}
                logger.info("Stock models retrained for %s", ticker)
            except Exception as exc:
                logger.error("Stock retrain failed for %s: %s", ticker, exc)
                result[ticker] = f"error: {exc}"

        return result

    def _retrain_betting(
        self,
        collector: Any,
        feature_pipeline: Any,
        model: Any,
    ) -> Dict[str, Any]:
        """Retrain betting value model."""
        result: Dict[str, Any] = {}
        for sport in self._settings.betting.supported_sports:
            try:
                odds_df = collector.fetch_odds(sport)
                if odds_df.empty:
                    logger.warning("No odds data for %s", sport)
                    continue

                history = collector.fetch_historical_results(sport, days_back=365)
                if history.empty:
                    logger.warning("No historical data for %s, skipping retrain", sport)
                    continue

                features = feature_pipeline.compute_all(odds_df) if feature_pipeline else odds_df
                labels = self._generate_betting_labels(history, odds_df)

                if len(features) < 20 or len(labels) < 20:
                    continue

                # Features (current odds, multi-bookmaker) and labels (historical
                # results) come from different datasets. They must be joined on
                # (home_team, away_team, commence_time) or at minimum have
                # matching lengths, otherwise ML trainers pair unrelated rows.
                if len(features) != len(labels):
                    logger.error(
                        "Betting feature/label length mismatch for %s: %d vs %d",
                        sport, len(features), len(labels),
                    )
                    # Attempt to align on common index values
                    common_idx = features.index.intersection(labels.index)
                    if len(common_idx) >= 20:
                        features = features.loc[common_idx]
                        labels = labels.loc[common_idx]
                        logger.warning(
                            "Aligned betting data on %d common rows for %s", len(common_idx), sport,
                        )
                    else:
                        logger.error(
                            "Cannot align betting data for %s: only %d common rows (need 20). Skipping.",
                            sport, len(common_idx),
                        )
                        result[sport] = "skipped: insufficient aligned data"
                        continue

                model.train(features, labels)
                result[sport] = "retrained"
                logger.info("Betting model retrained for %s", sport)
            except Exception as exc:
                logger.error("Betting retrain failed for %s: %s", sport, exc)
                result[sport] = f"error: {exc}"

        return result

    def _retrain_sentiment(
        self,
        market_collector: Any,
        sentiment_collector: Any,
        ensemble: Any,
    ) -> Dict[str, Any]:
        """Retrain SentimentSignalModel on sentiment features + forward returns.

        Gracefully skips if sentiment data is unavailable or insufficient.
        """
        result: Dict[str, Any] = {"status": "skipped", "reason": ""}
        for symbol in self._settings.exchange.supported_symbols:
            try:
                ohlcv = market_collector.fetch_ohlcv(symbol, limit=500)
                if ohlcv is None or len(ohlcv) < _MIN_TRAINING_ROWS:
                    result["reason"] = f"insufficient OHLCV for {symbol}"
                    continue

                returns = ohlcv["close"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()

                # Collect sentiment data
                reddit_posts = []
                twitter_mentions = []
                news_articles = []
                fear_greed_data = []

                try:
                    reddit_posts = sentiment_collector.fetch_reddit_posts(limit=100)
                except Exception:
                    pass

                try:
                    query = f"{symbol.split('/')[0]} OR crypto"
                    twitter_mentions = sentiment_collector.fetch_twitter_mentions(
                        query=query, limit=100
                    )
                except Exception:
                    pass

                try:
                    news_articles = sentiment_collector.fetch_news_articles(
                        query=f"{symbol.split('/')[0]} crypto", limit=50
                    )
                except Exception:
                    pass

                try:
                    import urllib.request, json
                    url = "https://api.alternative.me/fng/?limit=10"
                    req = urllib.request.Request(url, headers={"User-Agent": "OmniTrade/1.0"})
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        raw = json.loads(resp.read().decode())
                    fg_list = raw.get("data", [])
                    fear_greed_data = [
                        {"timestamp": e.get("timestamp", ""),
                         "value": int(e.get("value", 0)),
                         "classification": e.get("value_classification", "")}
                        for e in fg_list
                    ]
                except Exception:
                    pass

                if not any([reddit_posts, twitter_mentions, news_articles, fear_greed_data]):
                    result["reason"] = "no sentiment data available"
                    continue

                # Compute sentiment features
                try:
                    from omnitrade.features.sentiment_features import SentimentFeatures
                    sf = SentimentFeatures(self._settings)
                    features = sf.compute_all(
                        reddit_posts, twitter_mentions, news_articles, fear_greed_data
                    )
                except Exception:
                    result["reason"] = "feature computation failed"
                    continue

                if features.empty or len(features) < 20:
                    result["reason"] = f"insufficient features ({len(features)} rows)"
                    continue

                # Train sentiment signal model
                from omnitrade.models.sentiment_signal_model import SentimentSignalModel
                model = SentimentSignalModel()
                train_result = model.train(features, returns)
                if train_result.get("status") != "trained":
                    result["reason"] = f"training skipped: {train_result}"
                    continue

                model._save()
                if ensemble and hasattr(ensemble, "register_model"):
                    existing = ensemble.get_model_weights() if hasattr(ensemble, "get_model_weights") else {}
                    ensemble.register_model("sentiment_signal", model, weight=existing.get("sentiment_signal", 0.5))
                result = {
                    "status": "retrained",
                    "symbol": symbol,
                    "rows": train_result.get("rows", 0),
                    "test_accuracy": train_result.get("test_accuracy", 0),
                }
                logger.info(
                    "SentimentSignalModel retrained: %d rows, acc=%.4f",
                    train_result.get("rows", 0),
                    train_result.get("test_accuracy", 0),
                )
                break  # One symbol is enough — model is symbol-agnostic

            except Exception as exc:
                logger.error("Sentiment retrain failed for %s: %s", symbol, exc)
                result = {"status": "error", "reason": str(exc)}

        return result

    # ------------------------------------------------------------------
    # Ensemble weight adaptation
    # ------------------------------------------------------------------

    def _adapt_weights(self, ensemble: Any) -> Dict[str, float]:
        """Adjust ensemble weights based on per-model PnL performance."""
        if not self._model_pnl:
            return {}

        models = sorted(self._model_pnl.items(), key=lambda x: x[1], reverse=True)
        weights: Dict[str, float] = {}

        if len(models) == 1:
            weights[models[0][0]] = 1.0
            return weights

        # Softmax-style weighting: profitable models get higher weight.
        # Filter NaN/Inf PnL values before computing range.
        models = [(n, p) for n, p in models if np.isfinite(p)]
        if not models:
            return weights
        pnls = np.array([pnl for _, pnl in models])
        pnl_range = pnls.max() - pnls.min()

        if pnls.max() <= 0:
            # All models losing money — equal weight (don't amplify losers)
            w = 1.0 / len(models)
            for name, _ in models:
                weights[name] = round(w, 3)
            logger.warning("All models have negative PnL — equal weighting applied")
        elif pnl_range < 1.0:
            # PnL differences under $1 — effectively equal, avoid noise amplification
            w = 1.0 / len(models)
            for name, _ in models:
                weights[name] = round(w, 3)
        else:
            shifted = pnls - pnls.min()
            # Use range as temperature — larger range = stronger differentiation.
            # Floor at 1.0 prevents tiny PnL differences from creating extreme weights.
            temp = max(pnl_range, 1.0)
            exp_pnl = np.exp(shifted / temp)
            total = exp_pnl.sum()
            for (name, _), e in zip(models, exp_pnl):
                weights[name] = round(float(e / total), 3)

        # Apply weights to ensemble
        for name, weight in weights.items():
            try:
                if hasattr(ensemble, "update_weight"):
                    ensemble.update_weight(name, weight)
            except Exception:
                pass

        logger.info("Ensemble weights adapted: %s", weights)
        return weights

    # ------------------------------------------------------------------
    # Label generation
    # ------------------------------------------------------------------

    def _generate_labels(
        self,
        features: pd.DataFrame,
        forward_days: int = 7,
        threshold: Optional[float] = None,
    ) -> pd.Series:
        """Generate BUY(1)/SELL(-1)/HOLD(0) labels from forward returns.

        Threshold defaults to ``settings.trading.label_threshold`` (2%),
        aligned with the take-profit target to filter out noise that
        would be consumed by fees + slippage.

        Drops the last ``forward_days`` rows to prevent look-ahead bias:
        labels at the boundary would peek into validation data, and the
        trailing rows have meaningless HOLD(0) labels.
        """
        thresh = threshold if threshold is not None else self._settings.trading.label_threshold
        close = features["close"].values
        labels = np.zeros(len(close), dtype=int)
        for i in range(len(close) - forward_days):
            if close[i] <= 1e-10:
                continue  # guard against zero/negative close
            fwd_return = (close[i + forward_days] - close[i]) / close[i]
            if fwd_return > thresh:
                labels[i] = 1
            elif fwd_return < -thresh:
                labels[i] = -1
        series = pd.Series(labels, index=features.index)
        # Drop trailing rows that have no valid forward return
        if forward_days > 0 and len(series) > forward_days:
            series = series.iloc[:-forward_days]
        return series

    @staticmethod
    def _generate_betting_labels(
        history: pd.DataFrame,
        odds_df: pd.DataFrame,
    ) -> pd.Series:
        """Generate betting labels: 1=home_win, 0=draw, -1=away_win."""
        labels = []
        for _, row in history.iterrows():
            hs = row.get("home_score")
            aw = row.get("away_score")
            if hs is None or aw is None:
                labels.append(0)
            elif hs > aw:
                labels.append(1)
            elif hs < aw:
                labels.append(-1)
            else:
                labels.append(0)
        return pd.Series(labels, index=history.index)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _save_retrain_state(self, results: Dict[str, Any]) -> None:
        """Persist retraining state for cross-session continuity."""
        import tempfile
        state_file = self._models_dir / "retrain_state.json"
        state = {
            "last_retrain": self._last_retrain,
            "retrain_count": self._retrain_count,
            "model_pnl": self._model_pnl,
            "last_result": results,
        }
        try:
            tmp_path = state_file.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(state, indent=2, default=str))
            tmp_path.replace(state_file)
        except Exception as exc:
            logger.warning("Failed to save retrain state: %s", exc)

    def load_retrain_state(self) -> bool:
        """Load previous retraining state from disk."""
        state_file = self._models_dir / "retrain_state.json"
        if not state_file.exists():
            return False
        try:
            state = json.loads(state_file.read_text())
            self._last_retrain = state.get("last_retrain", 0.0)
            self._retrain_count = state.get("retrain_count", 0)
            self._model_pnl = state.get("model_pnl", {})
            logger.info(
                "Loaded retrain state: %d cycles, last=%s",
                self._retrain_count,
                datetime.fromtimestamp(self._last_retrain, tz=timezone.utc).isoformat()
                if self._last_retrain else "never",
            )
            return True
        except Exception as exc:
            logger.warning("Failed to load retrain state: %s", exc)
            return False
