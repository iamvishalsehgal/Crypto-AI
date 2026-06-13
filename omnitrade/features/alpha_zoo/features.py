"""Feature pipeline that computes alpha zoo factors on OHLCV data.

Converts our standard OHLCV DataFrame to the panel dict format expected by
alpha compute() functions, then delegates to AlphaRegistry.compute_all().
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from omnitrade.config.settings import Settings
from omnitrade.features.base import FeaturePipelineBase
from omnitrade.features.alpha_zoo.registry import AlphaRegistry
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Default alpha selection — themes proven useful for daily trading
# ---------------------------------------------------------------------------

DEFAULT_THEMES = [
    "momentum",
    "reversal",
    "volume",
    "volatility",
    "liquidity",
    "value",
]

# Columns every alpha zoo factor expects to find in the panel
PANEL_COLUMNS = ["open", "high", "low", "close", "volume"]


class AlphaZooFeatures(FeaturePipelineBase):
    """Computes alpha zoo factors and returns them as a feature DataFrame.

    Args:
        settings: Bot configuration.
        max_alphas: Maximum alphas to compute per call (random subset if more).
        themes: Optional list of themes to filter by.
        universe: Universe filter (``"equity_us"`` or ``"crypto"``).
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        max_alphas: int = 50,
        themes: Optional[List[str]] = None,
        universe: Optional[str] = None,
    ) -> None:
        self._settings = settings
        self._max_alphas = max_alphas
        self._themes = themes or DEFAULT_THEMES
        self._universe = universe
        self._registry = AlphaRegistry()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_all(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Compute alpha features from OHLCV data.

        Args:
            ohlcv: DataFrame with columns open, high, low, close, volume
                   and a DatetimeIndex.

        Returns:
            DataFrame of alpha values indexed like *ohlcv*.
        """
        if ohlcv.empty:
            logger.warning("AlphaZooFeatures: empty OHLCV input")
            return pd.DataFrame()

        # Ensure required columns
        missing = [c for c in PANEL_COLUMNS if c not in ohlcv.columns]
        if missing:
            logger.warning("AlphaZooFeatures: missing columns %s", missing)
            return pd.DataFrame()

        # Convert single-asset DataFrame -> panel dict
        # Our OHLCV is (date,) x columns — treat as single asset
        panel = self._ohlcv_to_panel(ohlcv)

        try:
            result = self._registry.compute_all(
                panel,
                themes=self._themes,
                universe=self._universe,
                max_alphas=self._max_alphas,
            )
        except Exception as exc:
            logger.error("AlphaZooFeatures compute_all failed: %s", exc)
            return pd.DataFrame()

        if result.empty:
            return result

        # Forward-fill any NaN gaps (alphas may have different warmup lengths)
        result = result.ffill().fillna(0)
        result = result.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        logger.info(
            "AlphaZooFeatures: computed %d alpha factors, %d rows",
            len(result.columns), len(result),
        )
        return result

    # ------------------------------------------------------------------
    # Conversion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ohlcv_to_panel(ohlcv: pd.DataFrame) -> dict:
        """Convert our (date, features) OHLCV to panel dict of (date x 1) DataFrames.

        Each alpha expects panel[col] to be a 2D DataFrame (date x asset).
        For single-asset backtests, we reshape each column to (N, 1).
        """
        panel = {}
        for col in PANEL_COLUMNS:
            if col in ohlcv.columns:
                series = ohlcv[col].copy()
                # Ensure 2D
                if isinstance(series, pd.Series):
                    panel[col] = series.to_frame(name=ohlcv.index.name or "asset")
                else:
                    panel[col] = pd.DataFrame(series)
        return panel

    # ------------------------------------------------------------------
    # Registry access
    # ------------------------------------------------------------------

    @property
    def registry(self) -> AlphaRegistry:
        return self._registry

    def list_alphas(
        self,
        zoo: Optional[str] = None,
        theme: Optional[str] = None,
    ) -> List[str]:
        """List available alpha IDs matching filters."""
        return self._registry.list(zoo=zoo, theme=theme, universe=self._universe)

    def health(self) -> dict:
        """Registry health status."""
        return self._registry.health()
