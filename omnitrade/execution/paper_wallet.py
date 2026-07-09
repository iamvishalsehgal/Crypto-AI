"""
Paper-trading wallet — shared state for simulated orders.

Extracted from TradeExecutor and StockExecutor to eliminate duplicated
balance tracking, position management, and trade history recording.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)


class PaperWallet:
    """Simulated account: multi-asset balances, positions, trade history.

    Pure state + math. Price fetching is the caller's responsibility.
    Provides :meth:`simulate_order` for market / limit fills and
    :meth:`close_position` for liquidating an existing holding.

    Args:
        initial_balance: Starting quote-currency balance.
        base_currency: Quote currency symbol (``"USDT"`` for crypto,
            ``"USD"`` for stocks).
        fee_rate: Default transaction fee as a fraction (0.001 = 10 bps).
        slippage: Default slippage fraction applied to fills.
    """

    def __init__(
        self,
        initial_balance: float = 10_000.0,
        base_currency: str = "USD",
        fee_rate: float = 0.001,
        slippage: float = 0.0005,
    ) -> None:
        self.base_currency = base_currency
        self.fee_rate = fee_rate
        self.slippage = slippage

        self._balances: Dict[str, float] = {base_currency: initial_balance}
        self._positions: List[Dict] = []
        self._order_history: List[Dict] = []

    # ------------------------------------------------------------------
    # Core order simulation
    # ------------------------------------------------------------------

    def simulate_order(
        self,
        symbol: str,
        side: str,
        amount_quote: float,
        price: float,
        *,
        order_type: str = "market",
        fee_rate: Optional[float] = None,
        slippage: Optional[float] = None,
        base_amount: Optional[float] = None,
    ) -> Dict:
        """Simulate a filled order, updating balances and positions.

        Args:
            symbol: Trading pair or ticker.
            side: ``"buy"`` or ``"sell"``.
            amount_quote: Order size in quote currency.
            price: Fill price (before slippage).
            order_type: ``"market"`` or ``"limit"``.
            fee_rate: Override default fee rate.
            slippage: Override default slippage.
            base_amount: Exact base units to fill (sell closes use this to
                avoid dust from slippage recalculation).

        Returns:
            Standardized order result dict.
        """
        fee = fee_rate if fee_rate is not None else self.fee_rate
        slip = slippage if slippage is not None else self.slippage

        # Apply slippage for market orders only; limit orders fill at limit or better
        if order_type == "market":
            if side == "buy":
                exec_price = price * (1.0 + slip)
            else:
                exec_price = price * (1.0 - slip)
        else:
            exec_price = price

        if base_amount is not None and side == "sell":
            filled_base = base_amount
            # Recalculate amount_quote to match actual base for fee calc
            amount_quote = filled_base * exec_price
        else:
            filled_base = amount_quote / exec_price if exec_price > 0 else 0.0
        if filled_base <= 0:
            return {
                "order_id": None, "symbol": symbol, "side": side,
                "status": "rejected",
                "reason": f"exec_price={exec_price} yields zero base amount",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        base_asset = symbol.split("/")[0]

        if side == "buy":
            # Check for existing short positions to close first
            short_positions = [
                p for p in self._positions
                if p.get("symbol") == symbol and p.get("side") == "short"
            ]
            if short_positions:
                # Close shortest positions FIFO — buy back to cover
                base_to_cover = filled_base
                for sp in list(short_positions):
                    if base_to_cover <= 0:
                        break
                    short_base = sp.get("base_amount", 0)
                    covered = min(short_base, base_to_cover)
                    pnl = covered * (sp["entry_price"] - exec_price)
                    logger.info(
                        "Short closed: %s %.6f @ $%.2f → $%.2f (PnL: $%.2f)",
                        symbol, covered, sp["entry_price"], exec_price, pnl,
                    )
                    base_to_cover -= covered
                    if covered >= short_base:
                        self._positions.remove(sp)
                    else:
                        sp["base_amount"] -= covered
                self._balances[self.base_currency] = (
                    self._balances.get(self.base_currency, 0.0) - amount_quote
                )
                # Return bought asset + pnl to balance
                self._balances[base_asset] = (
                    self._balances.get(base_asset, 0.0) + (filled_base - base_to_cover)
                )
                fee_cost = amount_quote * fee
            else:
                current_balance = self._balances.get(self.base_currency, 0.0)
                if current_balance < amount_quote:
                    logger.warning(
                        "Insufficient balance: %s buy requires %.2f %s but only %.2f available",
                        symbol, amount_quote, self.base_currency, current_balance,
                    )
                    return {
                        "order_id": None, "symbol": symbol, "side": side,
                        "status": "rejected",
                        "reason": f"Insufficient balance: need {amount_quote:.2f} {self.base_currency}, have {current_balance:.2f}",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                base_fee = (filled_base * fee) if filled_base > 0 else 0.0
                net_base = filled_base - base_fee
                self._balances[self.base_currency] = current_balance - amount_quote
                self._balances[base_asset] = (
                    self._balances.get(base_asset, 0.0) + net_base
                )
                fee_cost = base_fee * exec_price  # quote-currency equivalent
                self._positions.append({
                    "id": str(uuid.uuid4())[:8],
                    "symbol": symbol,
                    "side": "long",
                    "entry_price": exec_price,
                "base_amount": net_base,
                "quote_amount": amount_quote,
                "entry_fee": fee_cost,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
        else:
            held = self._balances.get(base_asset, 0.0)
            if held < filled_base:
                # No (or insufficient) holdings → open short position
                short_amount = filled_base - held
                if held > 0:
                    # Partial: sell existing long first, remainder opens short
                    fee_cost = (held * exec_price * fee) + (short_amount * exec_price * fee)
                else:
                    fee_cost = amount_quote * fee
                self._balances[self.base_currency] = (
                    self._balances.get(self.base_currency, 0.0) + amount_quote - fee_cost
                )
                self._balances[base_asset] = (
                    self._balances.get(base_asset, 0.0) - filled_base
                )
                if held > 0:
                    self._remove_sold_from_positions(symbol, held)
                self._positions.append({
                    "id": str(uuid.uuid4())[:8],
                    "symbol": symbol,
                    "side": "short",
                    "entry_price": exec_price,
                    "base_amount": short_amount,
                    "quote_amount": amount_quote * (short_amount / filled_base),
                    "entry_fee": fee_cost * (short_amount / filled_base),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            else:
                fee_cost = amount_quote * fee
                self._balances[self.base_currency] = (
                    self._balances.get(self.base_currency, 0.0) + amount_quote - fee_cost
                )
                self._balances[base_asset] = held - filled_base
                self._remove_sold_from_positions(symbol, filled_base)

        result = {
            "order_id": str(uuid.uuid4())[:12],
            "symbol": symbol,
            "side": side,
            "order_type": order_type,
            "requested_amount": amount_quote,
            "filled_amount": filled_base,
            "price": exec_price,
            "fee": fee_cost,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "filled",
            "paper": True,
        }
        self._order_history.append(result)
        return result

    def _remove_sold_from_positions(self, symbol: str, base_sold: float) -> None:
        """Remove lots FIFO until *base_sold* is exhausted."""
        remaining = base_sold
        kept: List[Dict] = []
        for pos in self._positions:
            if pos["symbol"] != symbol:
                kept.append(pos)
                continue
            if pos["base_amount"] <= remaining:
                remaining -= pos["base_amount"]
            else:
                pos["base_amount"] -= remaining
                remaining = 0.0
                kept.append(pos)
        self._positions = kept

    # ------------------------------------------------------------------
    # Closing
    # ------------------------------------------------------------------

    def close_position(self, symbol: str, price: float) -> Optional[Dict]:
        """Close an open position at *price*.

        Returns the order result with ``pnl`` and ``realized_pnl`` keys,
        or ``None`` if no position exists.
        """
        positions = [p for p in self._positions if p["symbol"] == symbol]
        if not positions:
            return None

        # Determine close side from position direction
        pos_side = positions[0].get("side", "long")
        close_side = "buy" if pos_side in ("sell", "short") else "sell"
        total_base = sum(p.get("base_amount", 0) for p in positions)
        quote_amount = total_base * price

        # Calculate realized PnL before position is removed (gross, sans fees)
        realized_pnl = 0.0
        for p in positions:
            entry = p.get("entry_price", 0)
            base = p.get("base_amount", 0)
            if pos_side in ("sell", "short"):
                realized_pnl += (entry - price) * base
            else:
                realized_pnl += (price - entry) * base

        result = self.simulate_order(
            symbol, close_side, quote_amount, price, base_amount=total_base,
        )
        if result and result.get("status") == "filled":
            # Subtract close-side fee. Entry-side fees were already embedded in
            # net_base at purchase, so gross PnL minus close fee = realized.
            close_fee = float(result.get("fee", 0) or 0)
            net_pnl = realized_pnl - close_fee
            # Also account for entry fees stored in position metadata
            for p in positions:
                net_pnl -= float(p.get("entry_fee", 0) or 0)
            result["pnl"] = round(net_pnl, 8)
            result["realized_pnl"] = result["pnl"]
        return result

    def close_all_positions(self, price_provider) -> List[Dict]:
        """Close every open position.

        Args:
            price_provider: Callable ``(symbol) -> float`` returning the
                current price used for the closing fill.
        """
        results = []
        for pos in list(self._positions):
            try:
                price = price_provider(pos["symbol"])
            except Exception:
                price = pos["entry_price"]
            result = self.close_position(pos["symbol"], price)
            if result:
                results.append(result)
        return results

    # ------------------------------------------------------------------
    # Balance & positions
    # ------------------------------------------------------------------

    def get_balance(self) -> Dict[str, Dict[str, float]]:
        """Return balances keyed by asset with free/used/total breakdown."""
        return {
            asset: {"free": bal, "used": 0.0, "total": bal}
            for asset, bal in self._balances.items()
        }

    def get_positions(self, price_provider=None) -> List[Dict]:
        """Return open positions, optionally with unrealized PnL.

        Args:
            price_provider: Optional callable ``(symbol) -> float``. When
                provided, each position is annotated with ``current_price``
                and ``unrealized_pnl``.
        """
        positions = []
        for pos in self._positions:
            entry = {**pos}
            if price_provider is not None:
                try:
                    current = price_provider(pos["symbol"])
                except Exception:
                    current = pos["entry_price"]
                entry["current_price"] = current
                pnl = (current - pos["entry_price"]) * pos.get("base_amount", 0)
                if pos.get("side") in ("sell", "short"):
                    pnl = -pnl
                entry["unrealized_pnl"] = pnl
            positions.append(entry)
        return positions

    def get_order_history(self) -> pd.DataFrame:
        """Return executed trade history as a DataFrame."""
        if not self._order_history:
            return pd.DataFrame()
        return pd.DataFrame(self._order_history)

    def replace_order_history(self, history: pd.DataFrame) -> None:
        """Replace in-memory history (e.g., after loading from storage)."""
        self._order_history = history.to_dict("records") if not history.empty else []

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def total_equity(self, price_provider=None) -> float:
        """Total portfolio value: free balance + position mark-to-market.

        Long positions add ``base * price``. Short positions are a
        liability: the sale proceeds are already in the cash balance, so
        equity must SUBTRACT the cost to buy back (``base * price``).
        Net short P&L = proceeds_received - current_buyback_cost.
        """
        equity = self._balances.get(self.base_currency, 0.0)
        for pos in self._positions:
            base = pos.get("base_amount", 0)
            if price_provider is not None:
                try:
                    price = price_provider(pos["symbol"])
                except Exception:
                    price = pos.get("entry_price", 0)
            else:
                price = pos.get("entry_price", 0)
            if pos.get("side") in ("short", "sell"):
                equity -= base * price   # liability to buy back
            else:
                equity += base * price   # long holding value
        return equity

    def add_balance(self, asset: str, amount: float) -> None:
        """Credit *amount* of *asset* to the paper wallet."""
        self._balances[asset] = self._balances.get(asset, 0.0) + amount
