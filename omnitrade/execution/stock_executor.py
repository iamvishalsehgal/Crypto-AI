"""
Stock trade execution via Alpaca Markets with paper-trading simulation.

Provides the same interface as :class:`TradeExecutor` so the AssetRouter
can dispatch stock signals transparently.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from omnitrade.config.settings import Settings, settings as _default_settings
from omnitrade.config.asset_types import UnifiedSignal
from omnitrade.execution.mode_guard import validate_trading_mode
from omnitrade.execution.paper_wallet import PaperWallet
from omnitrade.risk.risk_manager import PortfolioState, RiskManager
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)


class StockExecutor:
    """Execute stock trades via Alpaca (paper or live).

    In paper mode (default), orders are simulated locally against real-time
    prices from yfinance. Live mode requires valid Alpaca API keys.

    Args:
        settings: Bot configuration.
        risk_manager: Shared :class:`RiskManager` for position sizing/validation.
    """

    def __init__(
        self,
        risk_manager: RiskManager,
        settings: Optional[Settings] = None,
    ) -> None:
        self._settings = settings or _default_settings
        self.risk_manager = risk_manager
        self._stock = self._settings.stock
        # ── Safety lock: enforce trading_mode guard ──────────────────────
        self.paper_mode = validate_trading_mode(self._settings)

        self._wallet = PaperWallet(
            initial_balance=self._settings.trading.initial_paper_balance,
            base_currency="USD",
            fee_rate=0.001,   # 10 bps estimated stock fee
            slippage=0.0,     # stocks don't have meaningful slippage in paper
        )
        self._order_history: List[Dict] = []  # live-mode only
        self._day_trades: Dict[str, List[tuple]] = {}  # symbol -> [(timestamp, side)] for PDT tracking
        self._alpaca = None
        self._price_cache: Dict[str, tuple] = {}  # instance-level cache: symbol -> (timestamp, price)

        if not self.paper_mode and self._stock.alpaca_api_key:
            self._init_alpaca()

        logger.info(
            "StockExecutor initialised in %s mode for %d tickers",
            "PAPER" if self.paper_mode else "LIVE",
            len(self._stock.supported_tickers),
        )

    def _init_alpaca(self) -> None:
        try:
            from alpaca.trading.client import TradingClient
            self._alpaca = TradingClient(
                api_key=self._stock.alpaca_api_key,
                secret_key=self._stock.alpaca_api_secret,
                paper=self.paper_mode,
            )
            logger.info("Alpaca trading client connected (%s)", "paper" if self.paper_mode else "live")
        except ImportError:
            if not self.paper_mode:
                logger.critical(
                    "LIVE mode configured but alpaca-py not installed — "
                    "refusing to silently degrade. Install alpaca-py or set trading_mode=paper."
                )
                raise RuntimeError(
                    "alpaca-py required for live stock trading. "
                    "Install with: pip install alpaca-py"
                )
            logger.warning("alpaca-py not installed — stock execution in paper-only mode")
            self.paper_mode = True

    # ------------------------------------------------------------------
    # Order execution
    # ------------------------------------------------------------------

    def place_order(self, signal: UnifiedSignal) -> Dict:
        """Execute a stock trade signal after risk validation.

        Args:
            signal: UnifiedSignal with symbol, side, amount, confidence.

        Returns:
            Order result dict with standard keys.
        """
        if self._check_pdt_rule():
            return {
                "order_id": None, "status": "rejected",
                "reason": "PDT rule triggered: >3 day trades in 5 days with equity < $25K",
            }

        portfolio = self._get_portfolio_state()
        trade_signal = {
            "symbol": signal.symbol,
            "side": signal.side.lower(),
            "amount": signal.amount,
        }
        validation = self.risk_manager.validate_trade(trade_signal, portfolio)

        if not validation.approved:
            logger.warning("Stock trade REJECTED: %s", validation.reason)
            return {
                "order_id": None,
                "status": "rejected",
                "reason": validation.reason,
                "risk_score": validation.risk_score,
            }

        adjusted_amount = validation.adjusted_size
        if adjusted_amount <= 0:
            return {
                "order_id": None,
                "status": "rejected",
                "symbol": signal.symbol,
                "reason": f"Adjusted size is {adjusted_amount} (zero or negative)",
            }

        if self.paper_mode:
            return self._simulate_market_order(signal.symbol, signal.side.lower(), adjusted_amount)

        result = self._place_alpaca_market_order(signal.symbol, signal.side.lower(), adjusted_amount, signal.price)
        if result["status"] != "rejected":
            self._order_history.append(result)
        return result

    def _stock_price(self, symbol: str) -> float:
        """Fetch live stock price via yfinance with 60s instance-level cache."""
        import time as _time
        import yfinance as yf

        now = _time.time()
        if symbol in self._price_cache:
            cached_time, cached_price = self._price_cache[symbol]
            if now - cached_time < 60:
                return cached_price

        ticker = yf.Ticker(symbol)
        # Use intraday data (1m candles over 1 day) to get current price,
        # not yesterday's daily close. Falls back to daily close after-hours.
        hist = ticker.history(period="1d", interval="1m")
        if hist.empty:
            hist = ticker.history(period="5d", interval="1d")
        if hist.empty:
            raise RuntimeError(f"No price data available for {symbol}")
        price = float(hist["Close"].iloc[-1])
        if not np.isfinite(price):
            raise RuntimeError(f"Non-finite price {price} for {symbol}")
        self._price_cache[symbol] = (_time.time(), price)
        return price

    def _simulate_market_order(self, symbol: str, side: str, amount_usd: float) -> Dict:
        try:
            price = self._stock_price(symbol)
        except Exception as exc:
            logger.error("Cannot fetch price for %s: %s", symbol, exc)
            return {
                "order_id": None, "status": "error",
                "symbol": symbol, "side": side,
                "reason": f"Price fetch failed: {exc}",
            }

        result = self._wallet.simulate_order(symbol, side, amount_usd, price, order_type="market")
        self._record_day_trade(symbol, side)
        if result.get("status") == "rejected":
            logger.warning("Paper stock trade REJECTED: %s %s — %s", side, symbol, result.get("reason", "unknown"))
        else:
            logger.info("Paper stock trade: %s %s %.6f shares @ $%.2f", side, symbol, result.get("filled_amount", 0), price)
        return result

    def _place_alpaca_market_order(self, symbol: str, side: str, amount_usd: float, price: float) -> Dict:
        if self._alpaca is None:
            return {"order_id": None, "status": "error", "reason": "Alpaca client not initialised"}

        try:
            from alpaca.trading.requests import MarketOrderRequest
            from alpaca.trading.enums import OrderSide, TimeInForce

            notional = round(amount_usd, 2)
            order_req = MarketOrderRequest(
                symbol=symbol,
                notional=notional,
                side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
            )
            order = self._alpaca.submit_order(order_req)

            result = {
                "order_id": str(order.id),
                "symbol": symbol,
                "side": side,
                "order_type": "market",
                "requested_amount": amount_usd,
                "filled_amount": float(order.filled_qty or 0),
                "price": float(order.filled_avg_price or price),
                "fee": float(getattr(order, "filled_fees", 0) or 0),
                "timestamp": order.submitted_at.isoformat() if order.submitted_at else "",
                "status": order.status,
                "paper": self.paper_mode,
            }
            self._record_day_trade(symbol, side)
            return result
        except Exception as exc:
            logger.error("Alpaca order failed: %s", exc)
            return {"order_id": None, "symbol": symbol, "side": side, "status": "error", "reason": str(exc)}

    # ------------------------------------------------------------------
    # Balance & positions
    # ------------------------------------------------------------------

    def get_balance(self) -> Dict[str, Dict[str, float]]:
        if self.paper_mode:
            return self._wallet.get_balance()

        if self._alpaca is None:
            return {"USD": {"free": 0, "used": 0, "total": 0}}

        try:
            account = self._alpaca.get_account()
            return {
                "USD": {
                    "free": float(account.cash) if account.cash else 0,
                    "used": float(account.long_market_value or 0),
                    "total": float(account.equity or account.cash or 0),
                }
            }
        except Exception as exc:
            logger.error("Failed to fetch Alpaca balance: %s", exc)
            return {}

    def get_positions(self) -> List[Dict]:
        if self.paper_mode:
            return self._wallet.get_positions(price_provider=self._stock_price)

        if self._alpaca is None:
            return []

        try:
            alpaca_positions = self._alpaca.get_all_positions()
            return [
                {
                    "id": p.asset_id or "",
                    "symbol": p.symbol,
                    "side": p.side.value if hasattr(p.side, "value") else str(p.side),
                    "entry_price": float(p.avg_entry_price or 0),
                    "shares": float(p.qty or 0),
                    "current_price": float(p.current_price or 0),
                    "unrealized_pnl": float(p.unrealized_pl or 0),
                }
                for p in alpaca_positions
            ]
        except Exception as exc:
            logger.error("Failed to fetch Alpaca positions: %s", exc)
            return []

    def close_position(self, symbol: str) -> Dict:
        if self.paper_mode:
            try:
                price = self._stock_price(symbol)
            except Exception:
                logger.error("Cannot close %s: price fetch failed", symbol)
                return {"status": "error", "symbol": symbol, "reason": "price_fetch_failed"}
            result = self._wallet.close_position(symbol, price)
            if result and result.get("status") == "filled":
                self._record_day_trade(symbol, "close")
            return result or {"status": "no_position", "symbol": symbol}

        if self._alpaca is None:
            return {"status": "error", "reason": "Alpaca not connected", "symbol": symbol}

        try:
            order = self._alpaca.close_position(symbol)
            price = float(order.filled_avg_price) if hasattr(order, 'filled_avg_price') and order.filled_avg_price is not None else 0.0
            qty = float(order.filled_qty) if hasattr(order, 'filled_qty') and order.filled_qty is not None else 0.0
            self._record_day_trade(symbol, "close")
            return {"status": "filled", "symbol": symbol, "price": price, "filled_amount": qty}
        except Exception as exc:
            logger.error("Close position failed for %s: %s", symbol, exc)
            return {"status": "error", "symbol": symbol, "reason": str(exc)}

    def close_all_positions(self) -> List[Dict]:
        if self.paper_mode:
            results = self._wallet.close_all_positions(price_provider=self._stock_price)
            for r in results:
                if r.get("status") == "filled":
                    self._record_day_trade(r.get("symbol", "?"), "close")
            return results

        if self._alpaca is None:
            return []

        try:
            self._alpaca.close_all_positions()
            # Alpaca close_all returns no per-symbol detail; record placeholder
            for pos in self.get_positions():
                self._record_day_trade(pos.get("symbol", "?"), "close")
            return [{"status": "liquidated", "reason": "close_all"}]
        except Exception as exc:
            logger.error("Close all positions failed: %s", exc)
            return [{"status": "error", "reason": str(exc)}]

    # ------------------------------------------------------------------
    # PDT check
    # ------------------------------------------------------------------

    def _record_day_trade(self, symbol: str, side: str = "buy") -> None:
        """Record a trade for PDT round-trip tracking.

        A day trade = opening AND closing the same symbol on the same day.
        Stores (timestamp, side) tuples; a round-trip requires both a buy
        and a sell for the same symbol within the same calendar day.
        """
        now = time.time()
        self._day_trades.setdefault(symbol, []).append((now, side))
        # Prune entries older than 5 days
        cutoff = now - 5 * 24 * 3600
        self._day_trades[symbol] = [(t, s) for t, s in self._day_trades[symbol] if t > cutoff]
        if not self._day_trades[symbol]:
            del self._day_trades[symbol]

    def _check_pdt_rule(self) -> bool:
        """Check if Pattern Day Trader rule would block new trades.

        PDT triggers when account < $25K and >3 day trades in 5 rolling days.
        A day trade is a same-day round-trip: at least one buy AND one sell
        in the same symbol within the same calendar day.
        """
        now = time.time()
        today_start = int((now // 86400) * 86400)
        round_trip_count = 0
        for symbol, trades in self._day_trades.items():
            # Group trades by calendar day
            day_buckets: Dict[int, Dict[str, int]] = {}
            for t, side in trades:
                day = int((t // 86400) * 86400)
                if day not in day_buckets:
                    day_buckets[day] = {"buy": 0, "sell": 0}
                day_buckets[day][side] = day_buckets[day].get(side, 0) + 1
            # Each day with both a buy AND a sell on same symbol = 1 round trip
            for day, counts in day_buckets.items():
                if counts.get("buy", 0) >= 1 and counts.get("sell", 0) >= 1:
                    round_trip_count += 1

        if round_trip_count > 3:
            balance = self.get_balance()
            equity = balance.get("USD", {}).get("total", 0)
            if equity < 25_000:
                logger.warning("PDT rule would block: equity=$%.0f, round_trips=%d", equity, round_trip_count)
                return True
        return False

    def get_trade_history(self) -> pd.DataFrame:
        if self.paper_mode:
            return self._wallet.get_order_history()
        if not self._order_history:
            return pd.DataFrame()
        return pd.DataFrame(self._order_history)

    def _get_portfolio_state(self) -> PortfolioState:
        balance = self.get_balance()
        usd = balance.get("USD", {}).get("total", 0)
        positions = self.get_positions()

        if self.paper_mode:
            equity = usd + sum(
                p.get("base_amount", 0) * p.get("current_price", p.get("entry_price", 0))
                for p in positions
            )
        else:
            # Alpaca account.equity already includes position market value
            equity = usd

        return PortfolioState(
            balance=usd,
            equity=equity,
            open_positions=positions,
            daily_pnl=getattr(self.risk_manager, "daily_pnl",
                              getattr(self.risk_manager, "_daily_pnl", 0.0)),
        )
