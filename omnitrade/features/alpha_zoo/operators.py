"""
Alpha zoo base operators — pure pandas/numpy building blocks for 452 quant factors.

Ported from Vibe-Trading's agent/src/factors/base.py (HKUDS, MIT license).
Each operator accepts and returns (date x asset) DataFrames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _as_float(df: pd.DataFrame) -> pd.DataFrame:
    """Cast to float64 if not already."""
    if df.values.dtype == np.float64:
        return df
    return df.astype(np.float64)


def _argmax_last(arr: np.ndarray) -> float:
    """Argmax over last axis, NaN-safe, returns scalar for rolling.apply.

    Fills -inf so NaN never wins. All-NaN -> NaN.
    """
    if np.all(np.isnan(arr)):
        return np.nan
    filled = np.where(np.isnan(arr), -np.inf, arr)
    return float(np.argmax(filled))


def _argmin_last(arr: np.ndarray) -> float:
    """Argmin over last axis, NaN-safe, returns scalar for rolling.apply.

    Fills +inf so NaN never wins. All-NaN -> NaN.
    """
    if np.all(np.isnan(arr)):
        return np.nan
    filled = np.where(np.isnan(arr), np.inf, arr)
    return float(np.argmin(filled))


# ---------------------------------------------------------------------------
# Cross-sectional operators
# ---------------------------------------------------------------------------

def rank(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank per row (axis=1, ties=average, pct=True).

    NaN inputs stay NaN; all-NaN rows return all-NaN.
    """
    return _as_float(df).rank(axis=1, method="average", pct=True)


def scale(df: pd.DataFrame, a: float = 1.0) -> pd.DataFrame:
    """Per-row L1 normalisation so absolute values sum to *a*.

    Rows whose abs-sum is 0 (or all-NaN) become NaN.
    """
    df = _as_float(df)
    abs_sum = df.abs().sum(axis=1)
    safe_sum = abs_sum.where(abs_sum > 0)
    return df.div(safe_sum, axis=0) * a


# ---------------------------------------------------------------------------
# Time-series rolling operators
# ---------------------------------------------------------------------------

def ts_rank(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling per-column rank over *n*-wide window (pct=True).

    First n-1 rows are NaN.
    """
    df = _as_float(df)

    def _rank_last(x: np.ndarray) -> float:
        if np.all(np.isnan(x)):
            return np.nan
        # Compute percentile rank of the last element within the window
        ranked = (np.searchsorted(np.sort(x[~np.isnan(x)]), x[-1], side='right')
                  / max(len(x[~np.isnan(x)]), 1))
        return float(ranked)

    return df.rolling(window=n, min_periods=n).apply(_rank_last, raw=True)


def ts_corr(a: pd.DataFrame, b: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling Pearson correlation between two DataFrames, min_periods=n.

    Constant series produce NaN (replaces inf with NaN).
    """
    a, b = _as_float(a), _as_float(b)
    all_cols = a.columns.union(b.columns)
    a = a.reindex(columns=all_cols)
    b = b.reindex(columns=all_cols)
    result = a.rolling(window=n, min_periods=n).corr(b)
    result = result.replace([np.inf, -np.inf], np.nan)
    # Rolling.corr returns MultiIndex columns; align back to single level
    if isinstance(result.columns, pd.MultiIndex):
        result = result.xs(key=result.columns.levels[1][0], axis=1, level=1)
    return result


def ts_cov(a: pd.DataFrame, b: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling sample covariance, min_periods=n."""
    a, b = _as_float(a), _as_float(b)
    all_cols = a.columns.union(b.columns)
    a = a.reindex(columns=all_cols)
    b = b.reindex(columns=all_cols)
    result = a.rolling(window=n, min_periods=n).cov(b)
    result = result.replace([np.inf, -np.inf], np.nan)
    if isinstance(result.columns, pd.MultiIndex):
        result = result.xs(key=result.columns.levels[1][0], axis=1, level=1)
    return result


def ts_mean(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling mean, warmup -> NaN. n >= 1."""
    if n < 1:
        raise ValueError(f"ts_mean window must be >= 1, got {n}")
    return _as_float(df).rolling(window=n, min_periods=n).mean()


def ts_std(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling sample std (ddof=1). n >= 2."""
    if n < 2:
        raise ValueError(f"ts_std window must be >= 2, got {n}")
    return _as_float(df).rolling(window=n, min_periods=n).std(ddof=1)


def ts_max(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling max, warmup -> NaN. n >= 1."""
    if n < 1:
        raise ValueError(f"ts_max window must be >= 1, got {n}")
    return _as_float(df).rolling(window=n, min_periods=n).max()


def ts_min(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling min, warmup -> NaN. n >= 1."""
    if n < 1:
        raise ValueError(f"ts_min window must be >= 1, got {n}")
    return _as_float(df).rolling(window=n, min_periods=n).min()


def ts_argmax(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling argmax — 0-based index of max within window. n >= 1."""
    if n < 1:
        raise ValueError(f"ts_argmax window must be >= 1, got {n}")
    df = _as_float(df)
    return df.rolling(window=n, min_periods=n).apply(_argmax_last, raw=True)


def ts_argmin(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling argmin — 0-based index of min within window. n >= 1."""
    if n < 1:
        raise ValueError(f"ts_argmin window must be >= 1, got {n}")
    df = _as_float(df)
    return df.rolling(window=n, min_periods=n).apply(_argmin_last, raw=True)


# ---------------------------------------------------------------------------
# Element-wise / non-rolling operators
# ---------------------------------------------------------------------------

def delta(df: pd.DataFrame, d: int = 1) -> pd.DataFrame:
    """First difference at lag *d*: df - df.shift(d). d >= 1."""
    if d < 1:
        raise ValueError(f"delta lag must be >= 1, got {d}")
    return _as_float(df) - _as_float(df).shift(d)


def decay_linear(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Weighted MA with linearly decaying weights [n, n-1, ..., 1] / sum.

    Validates no NaN within window; warmup rows -> NaN.
    """
    df = _as_float(df)
    weights = np.arange(n, 0, -1, dtype=float)
    weights /= weights.sum()

    def _apply(x: np.ndarray) -> float:
        if np.any(np.isnan(x)):
            return np.nan
        return float(np.dot(x, weights))

    return df.rolling(window=n, min_periods=n).apply(_apply, raw=True)


def signed_power(df: pd.DataFrame, p: float) -> pd.DataFrame:
    """sign(x) * |x|^p — element-wise via NumPy. Never produces complex."""
    a = _as_float(df).values
    return pd.DataFrame(
        np.sign(a) * np.power(np.abs(a), p),
        index=df.index, columns=df.columns,
    )


def safe_div(a: pd.DataFrame, b: pd.DataFrame, eps: float = 1e-8) -> pd.DataFrame:
    """a / (b + sign(b) * eps). Where b==0, denominator=0 -> NaN.

    Replaces inf with NaN.
    """
    a, b = _as_float(a), _as_float(b)
    denom = b + np.sign(b) * eps
    result = a / denom
    return result.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# Market reference price
# ---------------------------------------------------------------------------

def vwap(panel: dict) -> pd.DataFrame:
    """Market-aware reference price.

    Returns panel["vwap"] if present.
    Falls back to typical price (O+H+L+C)/4.
    """
    if "vwap" in panel:
        v = panel["vwap"]
        if isinstance(v, pd.DataFrame) and not v.empty:
            return _as_float(v)
    required = {"open", "high", "low", "close"}
    missing = required - set(panel.keys())
    if missing:
        raise KeyError(f"vwap requires columns {sorted(required)}; missing: {sorted(missing)}")
    return (
        _as_float(panel["open"])
        + _as_float(panel["high"])
        + _as_float(panel["low"])
        + _as_float(panel["close"])
    ) / 4.0
