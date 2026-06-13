"""
Stock backtester — wraps BacktestEngine with yfinance data, stock features,
and model-driven signal generation. Handles dividend/split-adjusted prices.

Usage::

    backtester = StockBacktester(settings)
    result = backtester.run("AAPL", days=365)
    backtester.plot(result, save_path="reports/backtest_AAPL.png")
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from omnitrade.config.settings import Settings
from omnitrade.backtesting.engine import BacktestEngine, BacktestResult
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)


class StockBacktester:
    """Backtest stock trading strategies using the existing BacktestEngine.

    Integrates StockDataCollector (yfinance), StockFeaturePipeline, and
    StockModelFactory into a coherent backtesting pipeline.

    Args:
        settings: Bot configuration.
        initial_balance: Starting portfolio value in USD.
    """

    def __init__(
        self,
        settings: Settings,
        initial_balance: float = 10_000.0,
    ) -> None:
        self._settings = settings
        self._initial_balance = initial_balance
        # NOTE: position sizes below use _initial_balance as static reference.
        # Dynamic portfolio-aware sizing (fraction-of-current-equity) requires
        # engine-level support for passing running capital to signal generators.
        self._engine = BacktestEngine(settings, initial_balance)

        from omnitrade.data.collectors.stock_data import StockDataCollector
        from omnitrade.features.stock_features import StockFeaturePipeline
        from omnitrade.models.stock_models import StockModelFactory

        self._collector = StockDataCollector(settings)
        self._feature_pipeline = StockFeaturePipeline(settings)
        self._model_factory = StockModelFactory(settings)
        self._last_result: Optional[BacktestResult] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_max_alphas(self, n: int) -> None:
        """Set max alpha factors for the feature pipeline (0 = disable)."""
        n = max(0, min(n, 500))
        self._feature_pipeline.alpha_zoo._max_alphas = n

    @staticmethod
    def _days_to_period(days: int) -> str:
        """Map approximate days to a valid yfinance period string."""
        mapping = [(1, "1d"), (5, "5d"), (30, "1mo"), (90, "3mo"),
                   (180, "6mo"), (365, "1y"), (730, "2y"),
                   (1825, "5y"), (3650, "10y")]
        for limit, period in mapping:
            if days <= limit:
                return period
        return "max"

    def run(
        self,
        ticker: str,
        days: int = 365,
        interval: str = "1d",
        train_split: float = 0.6,
    ) -> BacktestResult:
        """Run a full backtest for a stock ticker.

        Args:
            ticker: Stock symbol (e.g. ``"AAPL"``).
            days: Lookback period in days.
            interval: OHLCV interval (``"1d"``, ``"1h"``).
            train_split: Fraction of data used for training (0-1).

        Returns:
            BacktestResult with metrics, trade history, and equity curve.
        """
        logger.info("Starting stock backtest for %s (%d days, %s)", ticker, days, interval)

        ohlcv = self._collector.fetch_ohlcv(ticker, interval=interval, period=self._days_to_period(days))
        if ohlcv.empty or len(ohlcv) < 50:
            logger.warning("Insufficient data for %s (%d rows)", ticker, len(ohlcv))
            return self._engine._empty_result()

        fundamentals = self._collector.fetch_fundamentals(ticker)

        features = self._feature_pipeline.compute_all(ohlcv, fundamentals)
        if features.empty:
            features = ohlcv

        features = features.dropna()
        if len(features) < 50:
            logger.warning("Insufficient features for %s after dropna (%d rows)", ticker, len(features))
            return self._engine._empty_result()

        split_idx = int(len(features) * train_split)
        train_data = features.iloc[:split_idx]
        test_data = features.iloc[split_idx:]

        # Generate labels from forward returns — cap at train boundary to prevent look-ahead
        labels = self._generate_labels(features, max_idx=split_idx)
        train_labels = labels.iloc[:split_idx]

        # Create and train models on in-sample portion
        self._model_factory.create_all()
        train_result = self._model_factory.train_all(train_data, train_labels)
        logger.info("Training result for %s: %s", ticker, train_result)

        # Create strategy function wrapping model predictions
        strategy = self._make_strategy(test_data)

        self._last_result = self._engine.run(strategy, test_data)
        return self._last_result

    def run_walk_forward(
        self,
        ticker: str,
        days: int = 365,
        train_window: int = 120,
        test_window: int = 20,
        interval: str = "1d",
    ) -> Dict[str, Any]:
        """Walk-forward backtest with rolling train/test windows.

        Returns:
            Dict with aggregate metrics across all windows.
        """
        ohlcv = self._collector.fetch_ohlcv(ticker, interval=interval, period=self._days_to_period(days))
        if ohlcv.empty or len(ohlcv) < train_window + test_window:
            return {"status": "insufficient_data", "ticker": ticker}

        fundamentals = self._collector.fetch_fundamentals(ticker)
        features = self._feature_pipeline.compute_all(ohlcv, fundamentals)
        if features.empty:
            features = ohlcv
        features = features.dropna()

        window_results: List[Dict] = []
        start = 0

        while start + train_window + test_window <= len(features):
            train = features.iloc[start:start + train_window]
            test = features.iloc[start + train_window:start + train_window + test_window]
            # Per-window labels with max_idx to prevent look-ahead into test
            labels = self._generate_labels(features.iloc[start:start + train_window + test_window],
                                           max_idx=train_window)
            train_labels = labels.iloc[:train_window]

            self._model_factory.create_all()
            self._model_factory.train_all(train, train_labels)
            strategy = self._make_strategy(test)
            result = self._engine.run(strategy, test)

            window_results.append({
                "window_start": start,
                "return": result.total_return,
                "sharpe": result.sharpe_ratio,
                "trades": result.total_trades,
            })
            start += test_window

        if not window_results:
            return {"status": "no_windows", "ticker": ticker}

        returns = [w["return"] for w in window_results]
        sharpe = float(np.mean([w["sharpe"] for w in window_results]))

        return {
            "status": "complete",
            "ticker": ticker,
            "windows": len(window_results),
            "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)),
            "win_rate": sum(1 for r in returns if r > 0) / len(returns),
            "avg_sharpe": round(sharpe, 3),
            "window_details": window_results,
        }

    def plot(self, result: Optional[BacktestResult] = None, save_path: Optional[str] = None) -> None:
        result = result or self._last_result
        if result is None:
            logger.warning("No backtest result to plot")
            return
        self._engine.plot_results(result, save_path=save_path)

    @property
    def last_result(self) -> Optional[BacktestResult]:
        return self._last_result

    # ------------------------------------------------------------------
    # Label generation
    # ------------------------------------------------------------------

    @staticmethod
    def _generate_labels(
        features: pd.DataFrame,
        forward_days: int = 3,
        threshold: float = 0.02,
        max_idx: Optional[int] = None,
    ) -> pd.Series:
        """Generate BUY/SELL/HOLD labels from forward returns.

        -3-day forward return > threshold → BUY (1)
        -3-day forward return < -threshold → SELL (-1)
        -Otherwise → HOLD (0)

        If *max_idx* is provided, labels whose forward window would
        cross *max_idx* are set to HOLD (0) to prevent look-ahead.
        """
        close = features["close"].values
        labels = np.zeros(len(close), dtype=int)
        limit = max_idx if max_idx is not None else len(close)
        for i in range(len(close) - forward_days):
            if i + forward_days >= limit:
                continue  # Would peek beyond training boundary
            if close[i] <= 1e-10:
                continue
            fwd_return = (close[i + forward_days] - close[i]) / close[i]
            if fwd_return > threshold:
                labels[i] = 1
            elif fwd_return < -threshold:
                labels[i] = -1
        return pd.Series(labels, index=features.index)

    # ------------------------------------------------------------------
    # Strategy factory
    # ------------------------------------------------------------------

    def _make_strategy(self, features: pd.DataFrame):
        """Build a strategy function from model predictions.

        The returned callable matches the signature expected by
        BacktestEngine.run(): (DataFrame, int) -> Optional[Dict].
        """
        signals: Dict[int, Optional[Dict]] = {}
        trained = self._model_factory.is_trained

        numeric_cols = [c for c in features.columns if pd.api.types.is_numeric_dtype(features[c])]
        n_expected = len(numeric_cols)

        for i in range(len(features)):
            row = features.iloc[i]
            price = float(row.get("close", 0))
            if pd.isna(price) or price <= 0:
                signals[i] = None
                continue

            # amount_usd = dollar amount to allocate per trade.
            # Convert to base currency (shares) — engine expects base currency.
            amount_usd = self._initial_balance * 0.1

            if not trained:
                rsi = float(row.get("rsi_14", 50))
                if rsi < 30:
                    signals[i] = {"side": "buy", "amount": amount_usd / price}
                elif rsi > 70:
                    signals[i] = {"side": "sell", "amount": amount_usd / price}
                else:
                    signals[i] = None
                continue

            try:
                row_df = features.iloc[[i]]
                row_df = row_df.replace([np.inf, -np.inf], np.nan)
                clean = row_df[numeric_cols].ffill().fillna(0)
                if clean.empty or len(clean.columns) < n_expected:
                    signals[i] = None
                    continue
                pred = self._model_factory.predict(clean)
            except Exception:
                if i == 0:  # log once to avoid noise, but surface the error
                    logger.warning("Model prediction failed at index %d; suppressing further", i)
                signals[i] = None
                continue

            signal_name = pred.get("signal", "HOLD")
            confidence = pred.get("confidence", 0)

            if signal_name in ("BUY", "SELL") and confidence >= 0.5:
                signals[i] = {
                    "side": signal_name.lower(),
                    "amount": amount_usd / price,
                }
            else:
                signals[i] = None

        def strategy(data: pd.DataFrame, idx: int) -> Optional[Dict]:
            return signals.get(idx)

        return strategy

    # ------------------------------------------------------------------
    # Dividend / split info
    # ------------------------------------------------------------------

    def get_corporate_actions(self, ticker: str, days: int = 365) -> pd.DataFrame:
        """Fetch recent dividend and stock split history.

        yfinance auto-adjusts OHLCV prices (adjust=True by default), so
        backtests run on split/dividend-adjusted data. This method
        surfaces the raw corporate action log for transparency.
        """
        try:
            import yfinance as yf
            stock = yf.Ticker(ticker)
            actions = stock.actions
            if actions is not None and not actions.empty:
                cutoff = pd.Timestamp.now(tz=actions.index.tz) - pd.Timedelta(days=days)
                return actions[actions.index >= cutoff]
            return pd.DataFrame()
        except Exception as exc:
            logger.warning("Failed to fetch corporate actions for %s: %s", ticker, exc)
            return pd.DataFrame()
