#!/usr/bin/env python3
"""
Execute TSLA LONG trade — Monday 2026-05-18 market open.

Signal: momentum breakout, SMA20 >> SMA50 (21% gap), RSI 54.6
Backtest: Sharpe 0.96, +114% return, 67% win rate, Monte Carlo 100% prob(profit)

Usage:
    python scripts/execute_tsla_monday.py          # dry-run (validate only)
    python scripts/execute_tsla_monday.py --live   # execute paper order
    python scripts/execute_tsla_monday.py --force  # skip price check

Setup (before running):
    export STOCK_ALPACA_API_KEY="your-paper-key"
    export STOCK_ALPACA_API_SECRET="your-paper-secret"
    # or add them to .env
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Ensure project root is on PYTHONPATH
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from omnitrade.config.settings import settings
from omnitrade.config.asset_types import AssetType, UnifiedSignal
from omnitrade.execution.stock_executor import StockExecutor
from omnitrade.risk.risk_manager import RiskManager
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

# ── Trade parameters (risk-compliant) ──────────────────────────────────
SYMBOL = "TSLA"
SIDE = "buy"
SIGNAL_PRICE = 417.41
CONFIDENCE = 0.90

# Risk limits from settings (2% stop, 4% target, 10% max position)
STOP_PCT = settings.trading.stop_loss          # 0.02
TARGET_PCT = settings.trading.take_profit      # 0.04
MAX_POSITION_PCT = settings.trading.max_position_size  # 0.10

STOP_PRICE = round(SIGNAL_PRICE * (1 - STOP_PCT), 2)     # $409.06
TARGET_PRICE = round(SIGNAL_PRICE * (1 + TARGET_PCT), 2)  # $434.11

# Price validity window: allow entry between stop and signal_price + 2%
MIN_VALID_PRICE = STOP_PRICE
MAX_VALID_PRICE = round(SIGNAL_PRICE * 1.02, 2)  # $425.76


def get_current_price(symbol: str) -> float:
    """Fetch current price from yfinance."""
    import yfinance as yf
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period="1d", interval="1m")
    if hist.empty:
        raise RuntimeError(f"No price data for {symbol}")
    return float(hist["Close"].iloc[-1])


def check_price_valid(current: float) -> bool:
    """Return True if current price is within the valid entry window."""
    if current < MIN_VALID_PRICE:
        logger.warning(
            "TSLA at $%.2f — BELOW stop ($%.2f). Trade INVALID.",
            current, STOP_PRICE,
        )
        return False
    if current > MAX_VALID_PRICE:
        logger.warning(
            "TSLA at $%.2f — ABOVE max entry ($%.2f). Gap risk. Trade INVALID.",
            current, MAX_VALID_PRICE,
        )
        return False
    return True


def calculate_position(equity: float) -> float:
    """Calculate position size in USD respecting max position limit."""
    raw_position = equity * MAX_POSITION_PCT
    reserve = equity * settings.safety.reserve_balance_pct
    available = equity - reserve
    position = min(raw_position, available)
    logger.info(
        "Equity $%.0f, max position %.0f%% → $%.0f",
        equity, MAX_POSITION_PCT * 100, position,
    )
    return position


def execute(dry_run: bool = True, force: bool = False) -> dict:
    """Execute the TSLA LONG trade. Returns order result dict."""

    # ── Validate API keys ──────────────────────────────────────────────
    if not settings.stock.alpaca_api_key:
        return {
            "status": "blocked",
            "reason": (
                "STOCK_ALPACA_API_KEY is empty. Set it in .env or export it:\n"
                "  export STOCK_ALPACA_API_KEY='PK...'\n"
                "  export STOCK_ALPACA_API_SECRET='...'"
            ),
        }

    # ── Get current price ──────────────────────────────────────────────
    try:
        current_price = get_current_price(SYMBOL)
    except Exception as exc:
        return {"status": "error", "reason": f"Price fetch failed: {exc}"}

    logger.info("TSLA current price: $%.2f (signal entry: $%.2f)", current_price, SIGNAL_PRICE)

    if not force and not check_price_valid(current_price):
        return {
            "status": "rejected",
            "reason": f"Price ${current_price:.2f} outside valid range "
                      f"[${MIN_VALID_PRICE:.2f}, ${MAX_VALID_PRICE:.2f}]",
            "current_price": current_price,
        }

    # ── Initialize risk + execution ────────────────────────────────────
    risk_manager = RiskManager(settings=settings)
    executor = StockExecutor(risk_manager=risk_manager, settings=settings)

    balance = executor.get_balance()
    equity = balance.get("USD", {}).get("total", 0)
    logger.info("Account equity: $%.0f, mode: %s", equity, "PAPER" if executor.paper_mode else "LIVE")

    if equity < settings.safety.min_balance_to_trade:
        return {"status": "rejected", "reason": f"Equity ${equity:.0f} below min ${settings.safety.min_balance_to_trade}"}

    amount_usd = calculate_position(equity)

    # ── Build signal ───────────────────────────────────────────────────
    signal = UnifiedSignal(
        asset_type=AssetType.STOCK,
        symbol=SYMBOL,
        side=SIDE,
        confidence=CONFIDENCE,
        amount=amount_usd,
        price=current_price,
        metadata={
            "strategy": "momentum",
            "anomaly": "spike_breakout",
            "sma20": 401.32,
            "sma50": 386.78,
            "rsi14": 57.96,
            "backtest_sharpe": 0.958,
            "backtest_return_pct": 113.9,
            "stop_loss": STOP_PRICE,
            "take_profit": TARGET_PRICE,
            "kelly_fraction": 0.558,
            "monte_carlo_prob_profit": 1.0,
        },
    )

    if not signal.is_actionable():
        return {"status": "rejected", "reason": f"Signal not actionable (confidence {CONFIDENCE})"}

    # ── Dry-run or execute ─────────────────────────────────────────────
    if dry_run:
        logger.info("DRY RUN — would place: %s %s $%.0f @ ~$%.2f", SIDE, SYMBOL, amount_usd, current_price)
        logger.info("  Stop: $%.2f | Target: $%.2f", STOP_PRICE, TARGET_PRICE)
        return {
            "status": "dry_run",
            "symbol": SYMBOL,
            "side": SIDE,
            "amount_usd": amount_usd,
            "current_price": current_price,
            "stop_loss": STOP_PRICE,
            "take_profit": TARGET_PRICE,
            "confidence": CONFIDENCE,
            "mode": "PAPER" if executor.paper_mode else "LIVE",
        }

    result = executor.place_order(signal)
    logger.info("Order result: %s", result)

    if result.get("status") == "filled":
        logger.info(
            "TSLA LONG filled: %.4f shares @ $%.2f | Stop: $%.2f | Target: $%.2f",
            result.get("filled_amount", 0),
            result.get("price", current_price),
            STOP_PRICE,
            TARGET_PRICE,
        )

    return result


def main():
    parser = argparse.ArgumentParser(description="Execute TSLA LONG trade")
    parser.add_argument("--live", action="store_true", help="Actually place the order (default: dry-run)")
    parser.add_argument("--force", action="store_true", help="Skip price validity check")
    parser.add_argument("--watch", action="store_true", help="Monitor until market open, then execute")
    args = parser.parse_args()

    if args.watch:
        _watch_and_execute(force=args.force)
        return

    result = execute(dry_run=not args.live, force=args.force)
    _print_result(result)


def _print_result(result: dict) -> None:
    """Pretty-print the trade result."""
    status = result.get("status", "unknown")
    print(f"\n{'='*60}")
    print(f"  TSLA LONG — {status.upper()}")
    print(f"{'='*60}")
    for key, val in result.items():
        if key == "reason" and status in ("rejected", "error", "blocked"):
            print(f"  {key}: {val}")
        elif key != "status":
            print(f"  {key}: {val}")
    print(f"{'='*60}\n")


def _watch_and_execute(force: bool = False, poll_seconds: int = 30) -> None:
    """Poll until market open, then execute."""
    logger.info("Watching for market open... (polls every %ds)", poll_seconds)

    while True:
        now = datetime.now(timezone.utc)
        # US market: 9:30 AM ET = 13:30 UTC (14:30 during EDT/EST varies)
        market_open_utc = 13 + (30 / 60)  # 13:30 UTC
        hour_utc = now.hour + now.minute / 60

        if now.weekday() >= 5:  # Saturday or Sunday
            days_to_monday = 7 - now.weekday()
            logger.info(
                "Weekend — market closed. ~%d hours to Monday open.",
                days_to_monday * 24 - (now.hour - 9),
            )
            time.sleep(3600)  # sleep 1h on weekends
            continue

        if hour_utc < market_open_utc:
            wait_min = (market_open_utc - hour_utc) * 60
            logger.info("Pre-market. %d min to open.", wait_min)
            time.sleep(poll_seconds)
            continue

        # Market is open
        logger.info("Market open. Executing TSLA trade...")
        result = execute(dry_run=False, force=force)
        _print_result(result)
        break


if __name__ == "__main__":
    main()
