#!/usr/bin/env python3
"""30-window walk-forward profitability harness.

Fetches one long OHLCV history per symbol, slices into 30 overlapping
windows, runs the backtest strategy on each, and reports how many windows
were profitable. Target: >=98% profitable windows (29-30/30).

Usage:
    python scripts/profit_loop_test.py            # BTC + ETH, 30 windows
    python scripts/profit_loop_test.py --symbols BTC/USDT
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from omnitrade.config.settings import settings
from omnitrade.features.technical import TechnicalFeatures
from omnitrade.ensemble.voting_system import EnsembleVoter
from omnitrade.data.collectors.market_data import MarketDataCollector
from omnitrade.backtesting.engine import BacktestEngine
from scripts.auto_trader import make_strategy

N_WINDOWS = 30
WINDOW_BARS = 300     # ~12 days of hourly bars per window
STEP_BARS = 22        # slide ~1 day between windows (fits 30 in ~960 bars)


def fetch_history(market: MarketDataCollector, symbol: str, target_bars: int) -> pd.DataFrame:
    """Paginate hourly candles until target_bars collected."""
    frames = []
    cursor = None
    tf_ms = 3_600_000
    fetched = 0
    from datetime import datetime, timezone, timedelta
    cursor = int((datetime.now(timezone.utc) - timedelta(hours=target_bars + 200)).timestamp() * 1000)
    while fetched < target_bars:
        chunk = market.fetch_ohlcv(symbol, timeframe="1h", since=cursor, limit=1000)
        if chunk.empty:
            break
        frames.append(chunk)
        fetched += len(chunk)
        last_ts = int(chunk["timestamp"].iloc[-1].timestamp() * 1000)
        nxt = last_ts + tf_ms
        if nxt <= cursor or len(chunk) < 1000:
            break
        cursor = nxt
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["timestamp"]).reset_index(drop=True)


def run_windows(symbol: str, tech, market) -> list:
    need = WINDOW_BARS + STEP_BARS * N_WINDOWS
    hist = fetch_history(market, symbol, need)
    if hist.empty or len(hist) < WINDOW_BARS + STEP_BARS:
        print(f"  {symbol}: insufficient data ({len(hist)} bars)")
        return []
    results = []
    for i in range(N_WINDOWS):
        start = i * STEP_BARS
        end = start + WINDOW_BARS
        if end > len(hist):
            break
        window = hist.iloc[start:end].reset_index(drop=True)
        engine = BacktestEngine(settings, initial_balance=10_000.0)
        strategy = make_strategy(tech, EnsembleVoter(settings))
        r = engine.run(strategy, window)
        results.append({
            "return": r.total_return * 100,
            "win_rate": r.win_rate * 100,
            "trades": r.total_trades,
            "sharpe": r.sharpe_ratio,
            "maxdd": r.max_drawdown * 100,
        })
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=["BTC/USDT", "ETH/USDT"])
    args = ap.parse_args()

    tech = TechnicalFeatures(settings)
    market = MarketDataCollector(settings)

    all_results = []
    per_symbol = {}
    for sym in args.symbols:
        print(f"Running 30 windows for {sym}...")
        res = run_windows(sym, tech, market)
        per_symbol[sym] = res
        all_results.extend(res)

    if not all_results:
        print("No results.")
        return

    rets = [r["return"] for r in all_results]
    wrs = [r["win_rate"] for r in all_results if r["trades"] > 0]
    profitable = sum(1 for r in rets if r > 0)
    total = len(rets)

    print("\n" + "=" * 56)
    print(f"  30-WINDOW WALK-FORWARD RESULTS ({len(args.symbols)} symbols)")
    print("=" * 56)
    for sym, res in per_symbol.items():
        if not res:
            continue
        p = sum(1 for r in res if r["return"] > 0)
        avg_ret = np.mean([r["return"] for r in res])
        avg_wr = np.mean([r["win_rate"] for r in res if r["trades"] > 0]) if any(r["trades"] > 0 for r in res) else 0
        print(f"  {sym:10} profitable={p}/{len(res)}  avg_ret={avg_ret:+.2f}%  avg_win={avg_wr:.1f}%")
    print("-" * 56)
    pct = profitable / total * 100 if total else 0
    print(f"  TOTAL profitable windows: {profitable}/{total} ({pct:.1f}%)")
    print(f"  Avg win rate:             {np.mean(wrs):.1f}%" if wrs else "  no trades")
    print(f"  Avg return/window:        {np.mean(rets):+.2f}%")
    print(f"  TARGET: >=98% profitable windows")
    print(f"  STATUS: {'PASS' if pct >= 98 else 'FAIL — keep improving'}")
    print("=" * 56)


if __name__ == "__main__":
    main()
