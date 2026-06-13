"""
Stock-specific feature engineering combining technical indicators with
fundamental metrics for equity trading signals.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from omnitrade.config.settings import Settings
from omnitrade.features.technical import TechnicalFeatures
from omnitrade.features.alpha_zoo.features import AlphaZooFeatures
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)


class StockFundamentalFeatures:
    """Compute fundamental-derived features for stock scoring."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def compute_all(
        self,
        ohlcv: pd.DataFrame,
        fundamentals: Dict[str, Any],
    ) -> pd.DataFrame:
        """Convert fundamental dict into a single-row DataFrame.

        Returns a DataFrame with one row per unique timestamp if ohlcv has a
        datetime index, otherwise a single row. Columns are normalised where
        possible.
        """
        if not fundamentals:
            return pd.DataFrame()

        def _safe(v: Any) -> float:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return np.nan
            try:
                return float(v)
            except (TypeError, ValueError):
                return np.nan

        features: Dict[str, float] = {
            "pe_ratio": _safe(fundamentals.get("pe_ratio")),
            "forward_pe": _safe(fundamentals.get("forward_pe")),
            "pb_ratio": _safe(fundamentals.get("pb_ratio")),
            "log_market_cap": np.log(max(_safe(fundamentals.get("market_cap")), 1.0))
            if not np.isnan(max(_safe(fundamentals.get("market_cap")), 1.0))
            else 0.0,
            "eps": _safe(fundamentals.get("eps")),
            "dividend_yield": _safe(fundamentals.get("dividend_yield")),
            "debt_to_equity": _safe(fundamentals.get("debt_to_equity")),
            "roe": _safe(fundamentals.get("roe")),
            "revenue_growth": _safe(fundamentals.get("revenue_growth")),
            "profit_margins": _safe(fundamentals.get("profit_margins")),
            "beta": _safe(fundamentals.get("beta")),
            "short_ratio": _safe(fundamentals.get("short_ratio")),
            "fifty_day_avg": _safe(fundamentals.get("fifty_day_avg")),
            "two_hundred_day_avg": _safe(fundamentals.get("two_hundred_day_avg")),
        }

        # Derived ratios
        if not np.isnan(features["fifty_day_avg"]) and features["fifty_day_avg"] > 0:
            last_close = ohlcv["close"].iloc[-1] if not ohlcv.empty else np.nan
            features["pct_from_50day"] = (last_close - features["fifty_day_avg"]) / features["fifty_day_avg"]
        else:
            features["pct_from_50day"] = np.nan

        if not np.isnan(features["two_hundred_day_avg"]) and features["two_hundred_day_avg"] > 0:
            last_close = ohlcv["close"].iloc[-1] if not ohlcv.empty else np.nan
            features["pct_from_200day"] = (last_close - features["two_hundred_day_avg"]) / features["two_hundred_day_avg"]
        else:
            features["pct_from_200day"] = np.nan

        # PEG ratio (PE / growth rate)
        if not np.isnan(features["pe_ratio"]) and not np.isnan(features["revenue_growth"]) and features["revenue_growth"] != 0:
            features["peg_ratio"] = features["pe_ratio"] / (features["revenue_growth"] * 100)
        else:
            features["peg_ratio"] = np.nan

        # Earnings yield
        if not np.isnan(features["pe_ratio"]) and features["pe_ratio"] > 0:
            features["earnings_yield"] = 1.0 / features["pe_ratio"]
        else:
            features["earnings_yield"] = np.nan

        if ohlcv.empty:
            return pd.DataFrame([features])

        # If ohlcv has a DatetimeIndex, broadcast single row across it
        if isinstance(ohlcv.index, pd.DatetimeIndex):
            idx = ohlcv.index[-1:]
        else:
            idx = [len(ohlcv)]
        return pd.DataFrame([features], index=idx)

    def compute_market_cap_tier(self, market_cap: float) -> int:
        """Return 0=micro, 1=small, 2=mid, 3=large, 4=mega."""
        if market_cap < 300e6:
            return 0
        if market_cap < 2e9:
            return 1
        if market_cap < 10e9:
            return 2
        if market_cap < 200e9:
            return 3
        return 4


class StockFeaturePipeline:
    """Unified feature pipeline for stocks: technical + fundamental."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.technical = TechnicalFeatures(settings)
        self.fundamental = StockFundamentalFeatures(settings)
        self.alpha_zoo = AlphaZooFeatures(settings=settings, max_alphas=30, universe="equity_us")

    def compute_all(
        self,
        ohlcv: pd.DataFrame,
        fundamentals: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        """Compute full feature matrix for a stock.

        Args:
            ohlcv: OHLCV DataFrame with columns open/high/low/close/volume.
            fundamentals: Dict from StockDataCollector.fetch_fundamentals().

        Returns:
            DataFrame with technical + fundamental columns, no NaN rows.
        """
        if ohlcv.empty:
            logger.warning("Empty OHLCV passed to StockFeaturePipeline")
            return pd.DataFrame()

        tech_features = self.technical.compute_all(ohlcv)

        # Alpha zoo factors (cross-sectional quant alphas from WorldQuant 101,
        # GTJA 191, Qlib 158, and academic research)
        try:
            alpha_features = self.alpha_zoo.compute_all(ohlcv)
            if not alpha_features.empty:
                tech_features = pd.concat([tech_features, alpha_features], axis=1)
        except Exception:
            logger.debug("Alpha zoo computation skipped — non-critical", exc_info=True)

        if fundamentals and fundamentals.get("symbol"):
            fund_df = self.fundamental.compute_all(ohlcv, fundamentals)

            if not fund_df.empty and len(fund_df) == 1:
                # Attach fundamentals ONLY to the last row to avoid look-ahead
                # bias. Broadcasting current PE/market-cap to all historical
                # rows would leak future information into the training data.
                last_idx = tech_features.index[-1]
                for col in fund_df.columns:
                    val = fund_df[col].iloc[0]
                    clean = val if not pd.isna(val) else np.nan
                    tech_features.loc[last_idx, col] = clean

        # Forward-fill warm-up NaNs only on non-OHLCV columns — no bfill (future data leak).
        # OHLCV columns should never be zeroed; only indicator/fundamental columns get fill.
        ohlcv_cols = [c for c in tech_features.columns if c in ("open", "high", "low", "close", "volume")]
        non_ohlcv = [c for c in tech_features.columns if c not in ohlcv_cols]
        tech_features[non_ohlcv] = tech_features[non_ohlcv].ffill(limit=5).fillna(0)

        logger.info(
            "Stock feature pipeline: %d rows x %d columns",
            *tech_features.shape,
        )
        return tech_features
