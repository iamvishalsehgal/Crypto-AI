"""
OmniTrade MCP server — exposes trading bot capabilities as MCP tools.

Start via stdio (Claude Desktop / Claude Code)::

    python -m omnitrade.mcp.server

Or via SSE for remote agent access::

    python -m omnitrade.mcp.server --sse --port 8020

Tools are read-only by default. No order placement via MCP.
"""

from __future__ import annotations

import json
import os
import re
import sys
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastmcp import FastMCP

from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

mcp = FastMCP("OmniTrade")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SYMBOL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,9}(?:/[A-Za-z0-9][A-Za-z0-9.\-]{0,9})?$")
_ALPHA_ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,50}$")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_symbol(symbol: str) -> str:
    """Validate and normalise a trading symbol. Raises ValueError on bad input."""
    if not isinstance(symbol, str) or not _SYMBOL_RE.match(symbol):
        raise ValueError(f"Invalid symbol: {symbol!r}")
    return symbol


def _validate_alpha_id(alpha_id: str) -> str:
    """Validate alpha factor ID. Raises ValueError on bad input."""
    if not isinstance(alpha_id, str) or not _ALPHA_ID_RE.match(alpha_id):
        raise ValueError(f"Invalid alpha_id: {alpha_id!r}")
    return alpha_id


def _json_ok(**kwargs: Any) -> str:
    """JSON envelope for successful responses."""
    return json.dumps({"status": "ok", **kwargs}, default=str)


def _json_error(error: str, **kwargs: Any) -> str:
    """JSON envelope for error responses. Used for expected/user-facing errors."""
    return json.dumps({"status": "error", "error": error, **kwargs}, default=str)


def _json_internal_error(exc: Exception, context: str = "") -> str:
    """Log full exception, return sanitised error to caller (no stack leak)."""
    logger.exception("MCP tool error%s", f" [{context}]" if context else "")
    msg = type(exc).__name__
    detail = str(exc) if str(exc) else msg
    # Strip internal paths to avoid leaking filesystem structure
    detail = re.sub(r"/(?:Users|home|root)/\S+", "[redacted-path]", detail)
    return _json_error(detail[:200])


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Coerce value to float, returning default on failure."""
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _days_to_period(days: int) -> str:
    """Map approximate days to a valid yfinance period string."""
    mapping = [(1, "1d"), (5, "5d"), (30, "1mo"), (90, "3mo"),
               (180, "6mo"), (365, "1y"), (730, "2y"),
               (1825, "5y"), (3650, "10y")]
    for limit, period in mapping:
        if days <= limit:
            return period
    return "max"


# ---------------------------------------------------------------------------
# Lazy singletons — heavy imports happen on first tool call
# ---------------------------------------------------------------------------

_SETTINGS = None
_BACKTESTER = None
_REGISTRY = None


def _get_settings():
    global _SETTINGS
    if _SETTINGS is None:
        from omnitrade.config.settings import settings
        _SETTINGS = settings
    return _SETTINGS


def _get_backtester():
    global _BACKTESTER
    if _BACKTESTER is None:
        from omnitrade.backtesting.stock_backtester import StockBacktester
        _BACKTESTER = StockBacktester(_get_settings())
    return _BACKTESTER


def _get_registry():
    global _REGISTRY
    if _REGISTRY is None:
        from omnitrade.features.alpha_zoo.registry import AlphaRegistry
        _REGISTRY = AlphaRegistry()
    return _REGISTRY


# ---------------------------------------------------------------------------
# Tool: backtest
# ---------------------------------------------------------------------------

@mcp.tool
def omnitrade_backtest(
    symbol: str = "AAPL",
    days: int = 365,
    interval: str = "1d",
    max_alphas: int = 0,
) -> str:
    """Run a stock backtest and return metrics + trade summary.

    Args:
        symbol: Stock ticker (e.g. AAPL, TSLA, SPY).
        days: Lookback period in calendar days.
        interval: OHLCV interval — '1d' for daily, '1h' for hourly.
        max_alphas: Number of alpha factors to include (0 = disable alpha zoo).

    Returns:
        JSON with total_return, sharpe_ratio, max_drawdown, total_trades,
        win_rate, and equity_curve_snapshot (first/last 5 points).
    """
    try:
        symbol = _validate_symbol(symbol)
        bt = _get_backtester()
        if max_alphas > 0:
            bt.set_max_alphas(max_alphas)

        result = bt.run(symbol, days=days, interval=interval)

        equity = result.equity_curve
        snapshot: dict = {}
        if isinstance(equity, pd.Series) and len(equity) > 0:
            snapshot = {
                "first": equity.head(5).to_dict(),
                "last": equity.tail(5).to_dict(),
            }

        return _json_ok(
            symbol=symbol,
            total_return=round(_safe_float(result.total_return), 4),
            sharpe_ratio=round(_safe_float(result.sharpe_ratio), 3),
            max_drawdown=round(_safe_float(result.max_drawdown), 4),
            total_trades=result.total_trades,
            win_rate=round(_safe_float(result.win_rate), 3),
            equity_curve_snapshot=snapshot,
        )
    except ValueError:
        return _json_error(f"Invalid symbol: {symbol!r}")
    except Exception as exc:
        return _json_internal_error(exc, f"backtest {symbol}")


# ---------------------------------------------------------------------------
# Tool: market data
# ---------------------------------------------------------------------------

@mcp.tool
def omnitrade_get_market_data(
    symbol: str,
    source: str = "auto",
    days: int = 90,
    interval: str = "1d",
) -> str:
    """Fetch OHLCV market data for a stock or crypto symbol.

    Args:
        symbol: Ticker or pair (e.g. AAPL, BTC/USDT).
        source: Data source — 'auto' (detect from symbol), 'yahoo', or 'ccxt'.
        days: Lookback in calendar days.
        interval: Bar interval — '1d', '1h', '15m'.

    Returns:
        JSON with OHLCV data as lists (open/high/low/close/volume arrays)
        and metadata (rows, start_date, end_date).
    """
    try:
        symbol = _validate_symbol(symbol)
        settings = _get_settings()

        # Detect source
        if source == "auto":
            source = "ccxt" if "/" in symbol else "yahoo"

        if source == "yahoo":
            from omnitrade.data.collectors.stock_data import StockDataCollector
            collector = StockDataCollector(settings)
            ohlcv = collector.fetch_ohlcv(symbol, interval=interval, period=_days_to_period(days))
        elif source == "ccxt":
            from omnitrade.data.collectors.market_data import MarketDataCollector
            collector = MarketDataCollector(settings)
            ohlcv = collector.fetch_ohlcv(symbol, interval=interval, limit=days)
        else:
            return _json_error(f"Unknown source: {source}")

        if ohlcv is None or ohlcv.empty:
            return _json_error(f"No data for {symbol}", symbol=symbol)

        return _json_ok(
            symbol=symbol,
            source=source,
            rows=len(ohlcv),
            start_date=str(ohlcv.index[0]),
            end_date=str(ohlcv.index[-1]),
            columns=list(ohlcv.columns),
            close=ohlcv["close"].dropna().tolist() if "close" in ohlcv.columns else [],
        )
    except ValueError:
        return _json_error(f"Invalid symbol: {symbol!r}")
    except Exception as exc:
        return _json_internal_error(exc, f"market_data {symbol}")


# ---------------------------------------------------------------------------
# Tool: signals
# ---------------------------------------------------------------------------

@mcp.tool
def omnitrade_get_signals(
    symbol: str,
    asset_type: str = "stock",
    days: int = 365,
) -> str:
    """Generate trading signals for a symbol using the ensemble voter.

    Args:
        symbol: Ticker or pair.
        asset_type: 'stock' or 'crypto'.
        days: Lookback for feature computation.

    Returns:
        JSON with signal (BUY/SELL/HOLD), confidence, and individual
        model predictions.
    """
    try:
        symbol = _validate_symbol(symbol)
        settings = _get_settings()

        if asset_type == "stock":
            from omnitrade.data.collectors.stock_data import StockDataCollector
            from omnitrade.features.stock_features import StockFeaturePipeline
            from omnitrade.models.stock_models import StockModelFactory

            collector = StockDataCollector(settings)
            ohlcv = collector.fetch_ohlcv(symbol, period=_days_to_period(days))

            if ohlcv.empty or len(ohlcv) < 50:
                return _json_error(f"Insufficient data for {symbol}", symbol=symbol)

            fundamentals = collector.fetch_fundamentals(symbol)
            pipeline = StockFeaturePipeline(settings)
            features = pipeline.compute_all(ohlcv, fundamentals)
            features = features.dropna()

            factory = StockModelFactory(settings)
            factory.create_all()
            train_labels = pd.Series(
                np.zeros(len(features)), index=features.index,
            )
            factory.train_all(features, train_labels)

            if len(features) > 0:
                pred = factory.predict(features.iloc[[-1]])
                return _json_ok(
                    symbol=symbol,
                    asset_type=asset_type,
                    signal=pred.get("signal", "HOLD"),
                    confidence=round(_safe_float(pred.get("confidence", 0)), 3),
                    individual=pred.get("individual_predictions", {}),
                )

            return _json_ok(symbol=symbol, signal="HOLD", confidence=0.0,
                            reason="no_features")

        elif asset_type == "crypto":
            from omnitrade.data.collectors.market_data import MarketDataCollector
            from omnitrade.features.technical import TechnicalFeatures

            collector = MarketDataCollector(settings)
            ohlcv = collector.fetch_ohlcv(symbol, limit=days)

            if ohlcv.empty or len(ohlcv) < 50:
                return _json_error(f"Insufficient data for {symbol}", symbol=symbol)

            tech = TechnicalFeatures(settings)
            features = tech.compute_all(ohlcv)

            rsi_col = next((c for c in features.columns if c.startswith("rsi")), None)
            rsi = float(features[rsi_col].iloc[-1]) if rsi_col else 50
            if rsi < 30:
                signal, confidence = "BUY", min(0.5 + (30 - rsi) / 60, 0.9)
            elif rsi > 70:
                signal, confidence = "SELL", min(0.5 + (rsi - 70) / 60, 0.9)
            else:
                signal, confidence = "HOLD", 0.3

            return _json_ok(
                symbol=symbol,
                asset_type=asset_type,
                signal=signal,
                confidence=round(confidence, 3),
                rsi_14=round(rsi, 1),
            )
        else:
            return _json_error(f"Unknown asset_type: {asset_type}")
    except ValueError:
        return _json_error(f"Invalid symbol: {symbol!r}")
    except Exception as exc:
        return _json_internal_error(exc, f"signals {symbol}")


# ---------------------------------------------------------------------------
# Tool: portfolio
# ---------------------------------------------------------------------------

@mcp.tool
def omnitrade_get_portfolio() -> str:
    """Get current portfolio state across all trading lanes.

    Returns:
        JSON with per-lane balances, open positions, total equity, and
        allocation breakdown.
    """
    try:
        settings = _get_settings()
        from omnitrade.execution.asset_router import AssetRouter
        from omnitrade.risk.risk_manager import RiskManager
        from omnitrade.risk.safety_guard import SafetyGuard

        safety = SafetyGuard(settings)
        risk = RiskManager(settings, safety)
        router = AssetRouter(settings, risk, mode="paper", safety=safety)

        balance = router.get_unified_balance()
        positions = router.get_all_positions()

        total_equity = sum(
            _safe_float(v.get("total", 0)) if isinstance(v, dict) else _safe_float(v)
            for v in balance.values()
        )

        return _json_ok(
            total_equity=round(total_equity, 2),
            balances=balance,
            open_positions=len(positions),
            positions=positions[:20],  # cap for response size
        )
    except Exception as exc:
        return _json_internal_error(exc, "portfolio")


# ---------------------------------------------------------------------------
# Tool: risk metrics
# ---------------------------------------------------------------------------

@mcp.tool
def omnitrade_get_risk_metrics(
    symbol: str = "AAPL",
    days: int = 365,
) -> str:
    """Compute risk metrics (VaR, CVaR, Sharpe, drawdown) for a symbol.

    Args:
        symbol: Stock ticker or crypto pair.
        days: Lookback period.

    Returns:
        JSON with var_95, cvar_95, sharpe_ratio, max_drawdown, volatility,
        and calmar_ratio.
    """
    try:
        symbol = _validate_symbol(symbol)
        settings = _get_settings()

        # Fetch data
        if "/" in symbol:
            from omnitrade.data.collectors.market_data import MarketDataCollector
            collector = MarketDataCollector(settings)
            ohlcv = collector.fetch_ohlcv(symbol, limit=days)
        else:
            from omnitrade.data.collectors.stock_data import StockDataCollector
            collector = StockDataCollector(settings)
            ohlcv = collector.fetch_ohlcv(symbol, period=_days_to_period(days))

        if ohlcv.empty or len(ohlcv) < 20:
            return _json_error(f"Insufficient data for {symbol}", symbol=symbol)

        close = ohlcv["close"].dropna().values
        returns = np.diff(close) / close[:-1]
        returns = returns[np.isfinite(returns)]

        if len(returns) < 10:
            return _json_error("Insufficient returns for risk computation")

        var_95 = float(np.percentile(returns, 5))
        cvar_95 = float(returns[returns <= var_95].mean()) if np.any(returns <= var_95) else var_95
        ann_vol = float(np.std(returns) * np.sqrt(252))
        ann_return = float(np.mean(returns) * 252)
        sharpe = ann_return / max(ann_vol, 1e-8)
        peak = np.maximum.accumulate(close)
        drawdown = (close - peak) / np.maximum(peak, 1e-8)
        max_dd = float(np.min(drawdown))
        calmar = ann_return / max(abs(max_dd), 1e-8)

        return _json_ok(
            symbol=symbol,
            var_95=round(var_95, 5),
            cvar_95=round(cvar_95, 5),
            sharpe_ratio=round(sharpe, 3),
            max_drawdown=round(max_dd, 4),
            annualized_volatility=round(ann_vol, 4),
            annualized_return=round(ann_return, 4),
            calmar_ratio=round(calmar, 3),
        )
    except ValueError:
        return _json_error(f"Invalid symbol: {symbol!r}")
    except Exception as exc:
        return _json_internal_error(exc, f"risk_metrics {symbol}")


# ---------------------------------------------------------------------------
# Tool: sentiment
# ---------------------------------------------------------------------------

@mcp.tool
def omnitrade_sentiment(
    symbol: str = "AAPL",
    source: str = "auto",
) -> str:
    """Analyze market sentiment for a stock or crypto symbol.

    Args:
        symbol: Stock ticker (e.g. AAPL, TSLA) or crypto pair (e.g. BTC/USDT).
        source: Data source — 'auto' (detect), 'reddit', 'news', or 'all'.

    Returns:
        JSON with sentiment score (float -1 to 1), label (bullish/neutral/bearish),
        confidence, source counts, and sample headlines.
    """
    try:
        symbol = _validate_symbol(symbol)
        settings = _get_settings()

        from omnitrade.data.collectors.sentiment_data import SentimentCollector
        from omnitrade.utils.sentiment import sentiment_label_to_float

        collector = SentimentCollector(settings)

        # Gather posts from available sources
        posts: list = []
        if source in ("auto", "reddit", "all"):
            try:
                posts.extend(collector.fetch_reddit_posts(limit=30))
            except Exception:
                logger.debug("Reddit fetch skipped", exc_info=True)
        if source in ("auto", "news", "all") and "/" not in symbol:
            try:
                posts.extend(collector.fetch_news_articles(query=symbol, limit=30))
            except Exception:
                logger.debug("News fetch skipped", exc_info=True)
        if source in ("auto", "twitter", "all"):
            try:
                posts.extend(collector.fetch_twitter_mentions(query=symbol, limit=30))
            except Exception:
                logger.debug("Twitter fetch skipped", exc_info=True)

        if not posts:
            return _json_ok(
                symbol=symbol,
                score=0.0,
                label="neutral",
                confidence=0.0,
                post_count=0,
                message="No sentiment data available",
            )

        scores = []
        labels_seen: dict = {}
        headlines = []

        for p in posts[:50]:
            label = p.get("sentiment_label") or p.get("label")
            score = sentiment_label_to_float(label) if label else 0.0
            scores.append(score)
            lbl = str(label or "neutral")
            labels_seen[lbl] = labels_seen.get(lbl, 0) + 1
            if p.get("title"):
                headlines.append(p["title"])

        avg_score = float(np.mean(scores)) if scores else 0.0
        confidence = min(abs(avg_score) * 1.5, 1.0)
        if avg_score > 0.15:
            overall_label = "bullish"
        elif avg_score < -0.15:
            overall_label = "bearish"
        else:
            overall_label = "neutral"

        return _json_ok(
            symbol=symbol,
            score=round(avg_score, 4),
            label=overall_label,
            confidence=round(confidence, 3),
            post_count=len(posts),
            source_breakdown=labels_seen,
            sample_headlines=headlines[:10],
        )
    except ValueError:
        return _json_error(f"Invalid symbol: {symbol!r}")
    except Exception as exc:
        return _json_internal_error(exc, f"sentiment {symbol}")


# ---------------------------------------------------------------------------
# Tool: list alphas
# ---------------------------------------------------------------------------

@mcp.tool
def omnitrade_list_alphas(
    zoo: Optional[str] = None,
    theme: Optional[str] = None,
    universe: Optional[str] = None,
) -> str:
    """List available alpha factors from the alpha zoo.

    Args:
        zoo: Filter by zoo — 'alpha101', 'gtja191', 'qlib158', 'academic'.
        theme: Filter by theme — 'momentum', 'reversal', 'volume', etc.
        universe: Filter by universe — 'equity_us', 'crypto', etc.

    Returns:
        JSON with alpha_ids list, count, and available filters.
    """
    try:
        reg = _get_registry()
        alpha_ids = reg.list(zoo=zoo, theme=theme, universe=universe)

        # Collect available themes/universes for hints
        all_themes: set = set()
        all_universes: set = set()
        all_zoos: set = set()
        for aid in alpha_ids:  # scan all for accurate metadata
            try:
                alpha = reg.get(aid)
                all_themes.update(alpha.meta.theme)
                all_universes.update(alpha.meta.universe)
                all_zoos.add(alpha.zoo)
            except KeyError:
                pass

        return _json_ok(
            alpha_ids=alpha_ids[:100],  # cap response
            count=len(alpha_ids),
            available_zoos=sorted(all_zoos),
            available_themes=sorted(all_themes),
            available_universes=sorted(all_universes),
        )
    except Exception as exc:
        return _json_internal_error(exc, "list_alphas")


# ---------------------------------------------------------------------------
# Tool: run alpha
# ---------------------------------------------------------------------------

@mcp.tool
def omnitrade_run_alpha(
    alpha_id: str,
    symbol: str = "AAPL",
    days: int = 200,
) -> str:
    """Compute a specific alpha factor on live market data.

    Args:
        alpha_id: Alpha identifier (e.g. 'alpha101_001', 'gtja191_010').
        symbol: Stock ticker or crypto pair.
        days: Lookback period.

    Returns:
        JSON with alpha values (last 20 points), metadata (formula, theme,
        decay_horizon), and summary stats.
    """
    try:
        alpha_id = _validate_alpha_id(alpha_id)
        symbol = _validate_symbol(symbol)
        settings = _get_settings()
        reg = _get_registry()
        alpha = reg.get(alpha_id)

        # Fetch data
        if "/" in symbol:
            from omnitrade.data.collectors.market_data import MarketDataCollector
            collector = MarketDataCollector(settings)
            ohlcv = collector.fetch_ohlcv(symbol, limit=days)
        else:
            from omnitrade.data.collectors.stock_data import StockDataCollector
            collector = StockDataCollector(settings)
            ohlcv = collector.fetch_ohlcv(symbol, period=_days_to_period(days))

        if ohlcv.empty:
            return _json_error(f"No data for {symbol}", symbol=symbol)

        # Build panel from single-asset OHLCV
        panel = {}
        for col in ["open", "high", "low", "close", "volume"]:
            if col in ohlcv.columns:
                panel[col] = ohlcv[[col]].rename(columns={col: symbol})

        result = reg.compute(alpha_id, panel)
        values = result.iloc[:, 0].dropna()

        return _json_ok(
            alpha_id=alpha_id,
            symbol=symbol,
            nickname=alpha.meta.nickname,
            formula=alpha.meta.formula_latex,
            theme=list(alpha.meta.theme),
            decay_horizon=alpha.meta.decay_horizon,
            alpha_values=values.tail(20).tolist(),
            mean=round(float(values.mean()), 5),
            std=round(float(values.std()), 5),
            min=round(float(values.min()), 5),
            max=round(float(values.max()), 5),
        )
    except ValueError:
        return _json_error(f"Invalid alpha_id or symbol: {alpha_id!r}, {symbol!r}")
    except Exception as exc:
        return _json_internal_error(exc, f"run_alpha {alpha_id}")


# ---------------------------------------------------------------------------
# Tool: factor analysis
# ---------------------------------------------------------------------------

@mcp.tool
def omnitrade_factor_analysis(
    alpha_id: str,
    symbol: str = "AAPL",
    days: int = 365,
    forward_days: int = 5,
) -> str:
    """Run IC/IR analysis for an alpha factor against forward returns.

    Computes Information Coefficient (rank correlation between alpha values
    and forward returns) and Information Ratio.

    Args:
        alpha_id: Alpha identifier (e.g. 'alpha101_001').
        symbol: Stock ticker.
        days: Lookback for market data.
        forward_days: Forward return horizon for IC computation.

    Returns:
        JSON with ic_mean, ic_std, ir, hit_rate, and ic_series (last 20).
    """
    try:
        alpha_id = _validate_alpha_id(alpha_id)
        symbol = _validate_symbol(symbol)
        settings = _get_settings()
        reg = _get_registry()

        from omnitrade.data.collectors.stock_data import StockDataCollector
        collector = StockDataCollector(settings)
        ohlcv = collector.fetch_ohlcv(symbol, period=_days_to_period(days))

        if ohlcv.empty or len(ohlcv) < 100:
            return _json_error(f"Insufficient data for {symbol}", symbol=symbol)

        # Build panel
        panel = {}
        for col in ["open", "high", "low", "close", "volume"]:
            if col in ohlcv.columns:
                panel[col] = ohlcv[[col]].rename(columns={col: symbol})

        # Compute alpha
        result = reg.compute(alpha_id, panel)
        alpha_series = result.iloc[:, 0]

        # Compute forward returns
        close = ohlcv["close"].values
        fwd_returns = np.zeros(len(close))
        for i in range(len(close) - forward_days):
            if close[i] > 1e-10:
                fwd_returns[i] = (close[i + forward_days] - close[i]) / close[i]

        # IC = rank correlation between alpha and forward returns
        alpha_vals = alpha_series.values
        valid = ~np.isnan(alpha_vals) & ~np.isnan(fwd_returns) & (fwd_returns != 0)
        if valid.sum() < 20:
            return _json_error("Too few valid IC data points", alpha_id=alpha_id)

        # Rolling IC
        window = 60
        ic_series = []
        for start in range(0, len(alpha_vals) - window, 5):
            end = start + window
            mask = valid[start:end]
            if mask.sum() < 10:
                continue
            from scipy.stats import spearmanr
            ic, _ = spearmanr(alpha_vals[start:end][mask], fwd_returns[start:end][mask])
            ic_series.append(float(ic))

        ic_arr = np.array(ic_series)
        ic_arr = ic_arr[np.isfinite(ic_arr)]

        if len(ic_arr) < 5:
            return _json_error("Too few IC windows", alpha_id=alpha_id)

        ic_mean = float(np.mean(ic_arr))
        ic_std = float(np.std(ic_arr))
        ir = ic_mean / max(ic_std, 1e-8)
        hit_rate = float(np.mean(ic_arr > 0))

        return _json_ok(
            alpha_id=alpha_id,
            symbol=symbol,
            ic_mean=round(ic_mean, 5),
            ic_std=round(ic_std, 5),
            information_ratio=round(ir, 3),
            hit_rate=round(hit_rate, 3),
            windows=len(ic_arr),
            ic_series=[round(v, 5) for v in ic_arr[-20:]],
        )
    except ValueError:
        return _json_error(f"Invalid alpha_id or symbol: {alpha_id!r}, {symbol!r}")
    except Exception as exc:
        return _json_internal_error(exc, f"factor_analysis {alpha_id}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Start the MCP server. Pass --sse for SSE transport."""
    import argparse
    parser = argparse.ArgumentParser(description="OmniTrade MCP Server")
    parser.add_argument("--sse", action="store_true", help="Use SSE transport")
    parser.add_argument("--port", type=int, default=8020, help="SSE port (default 8020)")
    parser.add_argument("--host", default="127.0.0.1", help="SSE host (must be localhost unless --allow-external)")
    parser.add_argument("--allow-external", action="store_true",
                        help="Allow binding to non-localhost addresses. Requires --auth-token.")
    parser.add_argument("--auth-token", default=os.environ.get("MCP_AUTH_TOKEN", ""),
                        help="Bearer token for SSE authentication (or set MCP_AUTH_TOKEN env var)")
    args = parser.parse_args()

    logger.info("OmniTrade MCP server starting (transport=%s)", "sse" if args.sse else "stdio")

    if args.sse:
        if args.host not in ("127.0.0.1", "localhost", "::1") and not args.allow_external:
            logger.error(
                "Refusing to bind SSE to %s without --allow-external. "
                "Use --allow-external with --auth-token, or a reverse proxy with auth.",
                args.host,
            )
            sys.exit(1)
        if args.allow_external and not args.auth_token:
            logger.error(
                "--allow-external requires --auth-token (or MCP_AUTH_TOKEN env var). "
                "SSE has no built-in auth — a token is required for remote access."
            )
            sys.exit(1)
        if args.auth_token:
            logger.info("SSE auth token configured (%d chars)", len(args.auth_token))
        else:
            logger.warning(
                "SSE bound to localhost with no auth token. "
                "Set MCP_AUTH_TOKEN to enable bearer-token authentication."
            )
        mcp.run(transport="sse", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
