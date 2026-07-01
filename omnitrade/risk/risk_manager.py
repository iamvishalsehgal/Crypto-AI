"""
Risk management engine.

Enforces position sizing, stop-loss / take-profit rules, drawdown limits,
and trade count caps to prevent the bot from making unchecked, risky trades.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from omnitrade.config.settings import Settings, settings as _default_settings
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

# Named constant per Constitutional AI framework — non-negotiable
MAX_CORRELATION: float = 0.85  # Pearson r threshold for position correlation


@dataclass
class TradeValidation:
    """Result of a trade validation check."""

    approved: bool
    adjusted_size: float
    reason: str
    risk_score: float  # 0 = no risk concern, 1 = maximum risk


@dataclass
class PortfolioState:
    """Snapshot of the current portfolio for risk checks."""

    balance: float
    equity: float
    open_positions: List[Dict] = field(default_factory=list)
    daily_starting_equity: float = 0.0
    daily_pnl: float = 0.0


class RiskManager:
    """Centralized risk management for the trading bot.

    All trade signals pass through this manager before execution.  It can
    shrink position sizes, reject trades entirely, and trigger an emergency
    shutdown when the daily drawdown limit is breached.

    When *safety* is provided (a :class:`~omnitrade.risk.safety.SafetyGuard`),
    halt state is delegated to it — eliminating the dual-halt problem where
    ``RiskManager`` and ``SafetyGuard`` could independently block trades.

    Args:
        settings: Bot settings (uses ``trading.*`` parameters).
        safety: Optional :class:`SafetyGuard` for shared halt authority.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        safety: Optional[Any] = None,
    ) -> None:
        self._settings = settings or _default_settings
        t = self._settings.trading

        self.max_position_size: float = t.max_position_size
        self.stop_loss: float = t.stop_loss
        self.take_profit: float = t.take_profit
        self.max_daily_drawdown: float = t.max_daily_drawdown
        self.max_open_trades: int = t.max_open_trades

        if self.stop_loss <= 0:
            raise ValueError(f"stop_loss must be > 0, got {self.stop_loss}")
        if self.take_profit <= 0:
            raise ValueError(f"take_profit must be > 0, got {self.take_profit}")
        if not 0.0 <= self.max_daily_drawdown <= 1.0:
            raise ValueError(
                f"max_daily_drawdown must be in [0, 1], got {self.max_daily_drawdown}"
            )

        # Shared halt authority (optional, eliminates dual-halt)
        self._safety = safety

        # Internal state
        self._daily_start_equity: float = 0.0
        self._daily_pnl: float = 0.0
        self._own_trading_halted: bool = False  # only used when _safety is None
        self._own_halt_reason: str = ""
        self._trailing_stops: Dict[str, float] = {}
        # Peak-to-trough drawdown tracking (None = unseeded, skip until reset_daily)
        self._intraday_peak_equity: Optional[float] = None
        self._intraday_trough_equity: Optional[float] = None

        # Adaptive sizing: rolling 30-period return tracker
        self._return_history: deque[float] = deque(maxlen=30)
        self._adaptive_multiplier: float = 1.0
        self._adaptive_min: float = 0.5
        self._adaptive_max: float = 1.2

    # ------------------------------------------------------------------
    # Halt delegation
    # ------------------------------------------------------------------

    @property
    def _trading_halted(self) -> bool:
        """Halt flag — delegates to SafetyGuard when wired."""
        if self._safety is not None:
            return self._safety.is_halted
        return self._own_trading_halted

    @_trading_halted.setter
    def _trading_halted(self, value: bool) -> None:
        if self._safety is not None:
            # Don't directly set — halt goes through SafetyGuard._halt()
            return
        self._own_trading_halted = value

    @property
    def _halt_reason(self) -> str:
        """Halt reason — delegates to SafetyGuard when wired."""
        if self._safety is not None:
            return self._safety.halt_reason
        return self._own_halt_reason

    @_halt_reason.setter
    def _halt_reason(self, value: str) -> None:
        if self._safety is not None:
            return
        self._own_halt_reason = value

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    def check_position_size(
        self,
        proposed_size: float,
        portfolio_value: float,
        existing_exposure: float = 0.0,
    ) -> Tuple[bool, float]:
        """Cap a proposed position size at the maximum allowed fraction.

        Args:
            proposed_size: Requested position value in quote currency.
            portfolio_value: Current total portfolio value.
            existing_exposure: Sum of existing position values (quote).

        Returns:
            Tuple of ``(is_within_limit, adjusted_size)``.
        """
        total_after = existing_exposure + proposed_size
        max_single = portfolio_value * self.max_position_size
        max_total = portfolio_value * 0.99  # hard cap: never exceed 99% deployed
        if total_after > max_total:
            effective_cap = max(0.0, max_total - existing_exposure)
            if effective_cap <= 0:
                logger.warning(
                    "Cumulative exposure %.0f%% already at cap — rejecting new position",
                    (existing_exposure / portfolio_value) * 100 if portfolio_value > 0 else 0,
                )
                return False, 0.0
            logger.warning(
                "Cumulative exposure cap: %.0f%% → adjusted to $%.2f",
                self.max_position_size * 100, effective_cap,
            )
            return False, min(proposed_size, effective_cap)
        if proposed_size <= max_single:
            return True, proposed_size
        logger.warning(
            "Position size %.2f exceeds limit %.2f (%.0f%% of %.2f), capping",
            proposed_size,
            max_single,
            self.max_position_size * 100,
            portfolio_value,
        )
        return False, max_single

    def calculate_position_size(
        self,
        portfolio_value: float,
        risk_per_trade: Optional[float] = None,
        entry_price: Optional[float] = None,
        stop_price: Optional[float] = None,
        side: str = "long",
    ) -> float:
        """Calculate optimal position size.

        If *entry_price* and *stop_price* are provided the size is computed
        via a fixed-fractional (risk-per-trade) method.  Otherwise, the
        maximum allowed fraction is used directly.

        Args:
            portfolio_value: Current total portfolio value.
            risk_per_trade: Fraction of portfolio to risk (defaults to
                ``stop_loss``).
            entry_price: Planned entry price.
            stop_price: Planned stop-loss price.
            side: ``"long"`` or ``"short"`` — determines stop validation.

        Returns:
            Position size in quote currency.
        """
        risk_frac = risk_per_trade if risk_per_trade is not None else self.stop_loss

        if entry_price and stop_price and entry_price != stop_price:
            # Validate stop is on the correct side
            if side == "long" and stop_price >= entry_price:
                logger.warning(
                    "Stop price %.2f >= entry %.2f — ignoring for long sizing",
                    stop_price, entry_price,
                )
                size = portfolio_value * self.max_position_size
            elif side == "short" and stop_price <= entry_price:
                logger.warning(
                    "Stop price %.2f <= entry %.2f — ignoring for short sizing",
                    stop_price, entry_price,
                )
                size = portfolio_value * self.max_position_size
            else:
                risk_amount = portfolio_value * risk_frac
                price_risk = abs(entry_price - stop_price) / entry_price
                size = risk_amount / price_risk if price_risk > 0 else 0.0
        else:
            size = portfolio_value * self.max_position_size

        # Apply adaptive multiplier (rolling Sharpe-based)
        size *= self._adaptive_multiplier

        # Never exceed the hard cap
        _, capped = self.check_position_size(size, portfolio_value)
        return capped

    # ------------------------------------------------------------------
    # Adaptive position sizing
    # ------------------------------------------------------------------

    def record_return(self, period_return: float) -> None:
        """Record a period return for rolling Sharpe calculation.

        Args:
            period_return: Return for the period (e.g. daily or per-cycle).
        """
        self._return_history.append(period_return)
        # Daily PnL for drawdown tracked separately via update_daily_pnl()
        self._update_adaptive_multiplier()

    def update_daily_pnl(self, trade_pnl: float) -> None:
        """Accumulate daily P&L from a closed or mark-to-market trade.

        Called by executors when a position is closed or revalued.
        """
        self._daily_pnl += trade_pnl
        logger.debug("Daily PnL updated: %+.2f (total: %+.2f)", trade_pnl, self._daily_pnl)

    def _update_adaptive_multiplier(self) -> float:
        """Compute rolling Sharpe and map to a position size multiplier.

        Sharpe < 0    → 0.5x  (reduce exposure)
        Sharpe 0-0.5  → 0.5x-0.8x
        Sharpe 0.5-1  → 0.8x-1.0x
        Sharpe 1-2    → 1.0x-1.2x
        Sharpe > 2    → 1.2x  (max confidence)

        Uses at least 5 data points before adjusting.
        """
        if len(self._return_history) < 5:
            self._adaptive_multiplier = 1.0
            return self._adaptive_multiplier

        returns = np.array(self._return_history)
        if np.isnan(returns).any():
            logger.warning("NaN in return history — resetting adaptive multiplier")
            self._return_history.clear()
            self._adaptive_multiplier = 1.0
            return self._adaptive_multiplier
        mean_r = float(np.mean(returns))
        std_r = float(np.std(returns))

        if std_r == 0:
            sharpe = 0.0
        else:
            # Annualise: daily Sharpe → annualised Sharpe
            sharpe = (mean_r / std_r) * np.sqrt(252)

        if sharpe <= 0:
            self._adaptive_multiplier = self._adaptive_min
        elif sharpe <= 0.5:
            self._adaptive_multiplier = self._adaptive_min + (sharpe / 0.5) * 0.3
        elif sharpe <= 1.0:
            self._adaptive_multiplier = 0.8 + ((sharpe - 0.5) / 0.5) * 0.2
        elif sharpe <= 2.0:
            self._adaptive_multiplier = 1.0 + ((sharpe - 1.0) / 1.0) * 0.2
        else:
            self._adaptive_multiplier = self._adaptive_max

        self._adaptive_multiplier = max(self._adaptive_min, min(self._adaptive_max, self._adaptive_multiplier))
        logger.debug(
            "Adaptive multiplier: %.2fx (Sharpe=%.2f, n=%d)",
            self._adaptive_multiplier, sharpe, len(self._return_history),
        )
        return self._adaptive_multiplier

    @property
    def daily_pnl(self) -> float:
        """Public accessor for the daily P&L accumulator."""
        return self._daily_pnl

    @property
    def adaptive_multiplier(self) -> float:
        return self._adaptive_multiplier

    def get_adaptive_sizing(self) -> Dict[str, Any]:
        """Return current adaptive sizing state."""
        if len(self._return_history) < 2:
            sharpe = 0.0
        else:
            arr = np.array(self._return_history)
            mean_r = float(np.mean(arr))
            std_r = float(np.std(arr))
            sharpe = mean_r / std_r if std_r > 0 else 0.0

        return {
            "adaptive_multiplier": round(self._adaptive_multiplier, 3),
            "rolling_sharpe": round(sharpe, 3),
            "return_samples": len(self._return_history),
            "min_multiplier": self._adaptive_min,
            "max_multiplier": self._adaptive_max,
        }

    # ------------------------------------------------------------------
    # Stop-loss / take-profit
    # ------------------------------------------------------------------

    def check_stop_loss(
        self, entry_price: float, current_price: float, side: str = "long"
    ) -> bool:
        """Return ``True`` if the stop-loss has been triggered."""
        if entry_price <= 0 or not np.isfinite(entry_price):
            return False
        if side == "long":
            pct_change = (current_price - entry_price) / entry_price
            return pct_change <= -self.stop_loss
        else:
            pct_change = (entry_price - current_price) / entry_price
            return pct_change <= -self.stop_loss

    def check_take_profit(
        self, entry_price: float, current_price: float, side: str = "long"
    ) -> bool:
        """Return ``True`` if the take-profit target has been reached."""
        if entry_price <= 0 or not np.isfinite(entry_price):
            return False
        if side == "long":
            pct_change = (current_price - entry_price) / entry_price
            return pct_change >= self.take_profit
        else:
            pct_change = (entry_price - current_price) / entry_price
            return pct_change >= self.take_profit

    def update_trailing_stop_side_aware(
        self,
        position_id: str,
        entry_price: float,
        current_price: float,
        side: str = "long",
        trailing_pct: Optional[float] = None,
    ) -> float:
        """Update trailing stop — direction-aware (long ratchets up, short down)."""
        if trailing_pct is None:
            trailing_pct = self.stop_loss
        if side in ("sell", "short"):
            new_stop = current_price * (1.0 + trailing_pct)
            prev_stop = self._trailing_stops.get(position_id, entry_price * (1.0 + trailing_pct))
            self._trailing_stops[position_id] = min(prev_stop, new_stop)
        else:
            new_stop = current_price * (1.0 - trailing_pct)
            prev_stop = self._trailing_stops.get(position_id, entry_price * (1.0 - trailing_pct))
            self._trailing_stops[position_id] = max(prev_stop, new_stop)
        return self._trailing_stops[position_id]

    # ------------------------------------------------------------------
    # Drawdown & trade caps
    # ------------------------------------------------------------------

    def track_equity(self, equity: float) -> None:
        """Update intraday peak/trough for true peak-to-trough drawdown."""
        if not np.isfinite(equity):
            logger.warning("track_equity called with non-finite equity=%.2f — ignoring", equity)
            return
        # Reject zero/negative equity for seeding — would permanently disable
        # peak-to-trough drawdown (peak stays at 0, >0 gate never passes).
        if equity <= 0:
            return
        if self._intraday_peak_equity is None or equity > self._intraday_peak_equity:
            self._intraday_peak_equity = equity
            self._intraday_trough_equity = equity
        if self._intraday_trough_equity is None or equity < self._intraday_trough_equity:
            self._intraday_trough_equity = equity

    def check_daily_drawdown(
        self, daily_pnl: float, portfolio_value: float
    ) -> bool:
        """Return ``True`` if the daily drawdown limit has been breached.

        Uses peak-to-trough intraday rather than net daily PnL so
        intraday crashes are caught even if the day ends green.

        When breached the manager enters *halt* mode and blocks all new
        trades until :meth:`reset_daily` is called.
        """
        if not np.isfinite(portfolio_value):
            logger.warning(
                "check_daily_drawdown called with non-finite portfolio_value=%.2f",
                portfolio_value,
            )
            return False
        self.track_equity(portfolio_value)
        if not np.isfinite(daily_pnl):
            logger.warning("daily_pnl is NaN/Inf — skipping drawdown check")
            return False
        if self._intraday_peak_equity is not None and self._intraday_peak_equity > 0:
            peak_to_trough = (
                (self._intraday_peak_equity - portfolio_value)
                / self._intraday_peak_equity
            )
            drawdown = peak_to_trough
        else:
            drawdown = -daily_pnl / portfolio_value if portfolio_value > 0 else 0.0
        if drawdown >= self.max_daily_drawdown:
            reason = (
                f"Daily drawdown {drawdown:.2%} exceeds limit "
                f"{self.max_daily_drawdown:.0%}"
            )
            if self._safety is not None:
                self._safety.halt("Daily drawdown", drawdown)
            else:
                self._trading_halted = True
                self._halt_reason = reason
            logger.critical("EMERGENCY HALT: %s", reason)
            return True
        return False

    def check_correlation(
        self,
        proposed_symbol: str,
        existing_positions: List[Dict],
        recent_prices: Dict[str, List[float]],
        min_samples: int = 20,
    ) -> Tuple[bool, float]:
        """Check Pearson correlation between proposed symbol and open positions.

        Args:
            proposed_symbol: Symbol being considered for trade (e.g. ``"ETH/USDT"``).
            existing_positions: Currently open positions from ``PortfolioState``.
            recent_prices: Mapping of ``symbol → list[close_price]`` with at least
                *min_samples* entries for each symbol.
            min_samples: Minimum price points required to compute a reliable
                correlation (default 20).

        Returns:
            ``(blocked, max_correlation)`` — *blocked* is ``True`` if any
            existing position has ``|r| > MAX_CORRELATION`` with the proposed
            symbol. *max_correlation* is the highest absolute Pearson r found.
        """
        proposed_series = recent_prices.get(proposed_symbol)
        if proposed_series is None or len(proposed_series) < min_samples:
            logger.debug(
                "Correlation check skipped for %s — insufficient price data (%d/%d)",
                proposed_symbol,
                len(proposed_series) if proposed_series else 0,
                min_samples,
            )
            return False, 0.0

        proposed_arr = np.array(proposed_series[-min_samples:], dtype=float)
        # Compute percentage returns for stationarity
        proposed_returns = np.diff(proposed_arr) / np.maximum(proposed_arr[:-1], 1e-10)

        max_abs_r = 0.0
        blocking_symbol = ""

        for pos in existing_positions:
            pos_symbol = pos.get("symbol", "")
            if pos_symbol == proposed_symbol:
                continue  # same-symbol check handled by concentration gate

            pos_series = recent_prices.get(pos_symbol)
            if pos_series is None or len(pos_series) < min_samples:
                continue

            pos_arr = np.array(pos_series[-min_samples:], dtype=float)
            pos_returns = np.diff(pos_arr) / np.maximum(pos_arr[:-1], 1e-10)

            # Align lengths (defensive). Returns are one shorter than
            # prices due to np.diff — require at least min_samples-1 points.
            n = min(len(proposed_returns), len(pos_returns))
            if n < min_samples - 1:
                continue

            r = np.corrcoef(proposed_returns[:n], pos_returns[:n])[0, 1]
            abs_r = abs(r)

            if abs_r > max_abs_r:
                max_abs_r = abs_r
                blocking_symbol = pos_symbol

        blocked = max_abs_r > MAX_CORRELATION
        if blocked:
            logger.warning(
                "CORRELATION BLOCK: %s r=%.3f with existing %s (threshold %.2f). "
                "Rejecting trade to avoid concentration risk.",
                proposed_symbol, max_abs_r, blocking_symbol, MAX_CORRELATION,
            )
        elif max_abs_r > 0.5:
            logger.debug(
                "Correlation elevated but acceptable: %s r=%.3f with %s",
                proposed_symbol, max_abs_r, blocking_symbol,
            )

        return blocked, max_abs_r

    def check_max_trades(self, current_open_trades: int) -> bool:
        """Return ``True`` if a new trade can be opened."""
        return current_open_trades < self.max_open_trades

    # ------------------------------------------------------------------
    # Trade validation (main entry point)
    # ------------------------------------------------------------------

    def validate_trade(
        self,
        signal: Dict,
        portfolio_state: PortfolioState,
        recent_prices: Optional[Dict[str, List[float]]] = None,
    ) -> TradeValidation:
        """Validate a proposed trade signal against all risk rules.

        Args:
            signal: Dict with at least ``side`` (``"buy"``/``"sell"``),
                ``symbol``, and ``amount`` keys.
            portfolio_state: Current portfolio snapshot.
            recent_prices: Optional ``{symbol: [close_price, ...]}`` for
                correlation checking. Skips correlation gate if ``None``.

        Returns:
            :class:`TradeValidation` with the decision and reasoning.
        """
        # 1. Check halt
        if self._trading_halted:
            return TradeValidation(
                approved=False,
                adjusted_size=0.0,
                reason=f"Trading halted: {self._halt_reason}",
                risk_score=1.0,
            )

        # 2. Daily drawdown
        if self.check_daily_drawdown(portfolio_state.daily_pnl, portfolio_state.equity):
            return TradeValidation(
                approved=False,
                adjusted_size=0.0,
                reason=self._halt_reason,
                risk_score=1.0,
            )

        # 3. Max open trades
        open_count = len(portfolio_state.open_positions)
        if not self.check_max_trades(open_count):
            return TradeValidation(
                approved=False,
                adjusted_size=0.0,
                reason=f"Max open trades reached ({open_count}/{self.max_open_trades})",
                risk_score=0.7,
            )

        # 4. Position sizing (with cumulative exposure check)
        proposed = signal.get("amount", 0.0)
        # Stock positions use "shares", crypto uses "amount" — both represent
        # base quantity. Multiply by entry_price for USD exposure.
        existing_exposure = sum(
            p.get("amount", p.get("shares", p.get("base_amount", 0))) * p.get("entry_price", 0)
            for p in portfolio_state.open_positions
        )
        within_limit, adjusted = self.check_position_size(
            proposed, portfolio_state.equity, existing_exposure,
        )
        if adjusted <= 0:
            return TradeValidation(
                approved=False,
                adjusted_size=0.0,
                reason="Position size capped to zero — cumulative exposure at limit",
                risk_score=0.85,
            )
        risk_score = 0.0 if within_limit else 0.4

        # 5. Concentration check — don't double-up on same symbol
        symbol = signal.get("symbol", "")
        existing = [
            p for p in portfolio_state.open_positions
            if p.get("symbol") == symbol
        ]
        if existing:
            risk_score = min(risk_score + 0.3, 1.0)
            logger.warning("Already have open position in %s, increasing risk score", symbol)

        # 5b. Correlation filter — reject if |r| > MAX_CORRELATION with any
        #     existing position (Constitutional AI framework: non-negotiable)
        if recent_prices and portfolio_state.open_positions and symbol:
            blocked, max_r = self.check_correlation(
                proposed_symbol=symbol,
                existing_positions=portfolio_state.open_positions,
                recent_prices=recent_prices,
            )
            if blocked:
                return TradeValidation(
                    approved=False,
                    adjusted_size=0.0,
                    reason=(
                        f"Correlation block: {symbol} r={max_r:.3f} with "
                        f"existing position (threshold {MAX_CORRELATION})"
                    ),
                    risk_score=1.0,
                )

        # 6. Sector concentration — >2 positions in same asset class = correlated risk
        asset_type = signal.get("asset_type", "")
        sector_positions = (
            [p for p in portfolio_state.open_positions
             if p.get("asset_type", "").lower() == asset_type.lower()]
            if asset_type
            else []
        )
        sector_count = len(sector_positions)
        max_sector = getattr(self._settings.trading, "max_sector_positions", 0)
        if max_sector <= 0:
            max_sector = max(1, self._settings.trading.max_open_trades // 3)
        if sector_count >= max_sector:
            risk_score = min(risk_score + 0.35, 1.0)
            logger.warning(
                "Sector concentration: %d open %s positions (max %d recommended)",
                sector_count, asset_type, max_sector,
            )

        return TradeValidation(
            approved=True,
            adjusted_size=adjusted,
            reason="Trade approved" + ("" if within_limit else " (size capped)"),
            risk_score=risk_score,
        )

    # ------------------------------------------------------------------
    # Portfolio-level checks for monitoring existing positions
    # ------------------------------------------------------------------

    def check_positions(
        self,
        positions: List[Dict],
        current_prices: Dict[str, float],
    ) -> List[Dict]:
        """Scan open positions for stop-loss / take-profit triggers.

        Args:
            positions: List of position dicts with ``symbol``, ``entry_price``,
                ``side``, and ``amount`` keys.
            current_prices: Mapping of symbol to latest price.

        Returns:
            List of action dicts for positions that need closing, each with
            ``symbol``, ``action`` (``"stop_loss"`` or ``"take_profit"``),
            ``current_price``, and ``asset_type``.
        """
        actions: List[Dict] = []
        for pos in positions:
            symbol = pos.get("symbol", "")
            if not symbol:
                continue
            price = current_prices.get(symbol)
            if price is None:
                continue

            entry = pos.get("entry_price", 0.0)
            side = pos.get("side", "long")
            pos_id = pos.get("id", symbol)
            asset_type = pos.get("asset_type", "crypto")

            # Betting positions settle on match outcome, not price — skip SL/TP/TS
            if asset_type == "bet" or side in ("BACK", "LAY", "PASS"):
                continue

            def _make_action(action: str) -> Dict:
                return {
                    "symbol": symbol,
                    "action": action,
                    "current_price": price,
                    "asset_type": asset_type,
                }

            # Trailing stop update — direction-aware
            trailing_stop = self.update_trailing_stop_side_aware(pos_id, entry, price, side)
            if side in ("sell", "short"):
                if price >= trailing_stop:
                    actions.append(_make_action("trailing_stop"))
                    continue
            elif price <= trailing_stop:
                actions.append(_make_action("trailing_stop"))
                continue

            if self.check_stop_loss(entry, price, side):
                actions.append(_make_action("stop_loss"))
            elif self.check_take_profit(entry, price, side):
                actions.append(_make_action("take_profit"))

        return actions

    # ------------------------------------------------------------------
    # Reporting & state management
    # ------------------------------------------------------------------

    def get_risk_report(self, portfolio_state: PortfolioState) -> Dict:
        """Generate a summary of current risk metrics."""
        equity = portfolio_state.equity or 1.0
        drawdown = -portfolio_state.daily_pnl / equity if portfolio_state.daily_pnl < 0 else 0.0
        total_exposure = sum(
            p.get("amount", p.get("shares", p.get("base_amount", 0))) * p.get("entry_price", 0)
            for p in portfolio_state.open_positions
        )

        return {
            "trading_halted": self._trading_halted,
            "halt_reason": self._halt_reason,
            "open_positions": len(portfolio_state.open_positions),
            "max_open_trades": self.max_open_trades,
            "daily_pnl": portfolio_state.daily_pnl,
            "daily_drawdown_pct": drawdown,
            "max_daily_drawdown": self.max_daily_drawdown,
            "drawdown_remaining": max(0, self.max_daily_drawdown - drawdown),
            "total_exposure": total_exposure,
            "exposure_pct": total_exposure / equity if equity > 0 else 0.0,
            "trailing_stops": dict(self._trailing_stops),
        }

    def reset_daily(self, starting_equity: float) -> None:
        """Reset daily counters (call at the start of each trading day).

        If *starting_equity* is <= 0 the intraday peak is left **unseeded**
        (``None``) so :meth:`track_equity` can seed it from the first real
        portfolio value.  This prevents the dead-zone where a zero-seeded
        peak permanently disables peak-to-trough drawdown calculation.
        """
        self._daily_start_equity = starting_equity
        self._daily_pnl = 0.0
        if starting_equity > 0:
            self._intraday_peak_equity = starting_equity
            self._intraday_trough_equity = starting_equity
        else:
            self._intraday_peak_equity = None
            self._intraday_trough_equity = None
        if self._safety is not None:
            self._safety.reset_daily()
        else:
            self._trading_halted = False
            self._halt_reason = ""
        logger.info("Daily risk counters reset.  Starting equity: %.2f", starting_equity)

    def clear_trailing_stop(self, position_id: str) -> None:
        """Remove the trailing stop for a closed position."""
        self._trailing_stops.pop(position_id, None)
