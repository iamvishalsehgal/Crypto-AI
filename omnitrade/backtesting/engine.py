"""
Core backtesting engine for the AI Crypto Trading Bot.

Simulates strategy execution on historical data with realistic transaction
fees, slippage, and support for long-only or long/short strategies.  Produces
comprehensive performance metrics and visualisations.
"""

from __future__ import annotations

import math
from collections import namedtuple
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from omnitrade.config.settings import Settings
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

Trade = namedtuple("Trade", [
    "timestamp",
    "side",       # "buy" or "sell"
    "price",      # execution price after fees/slippage
    "raw_price",  # market price before adjustments
    "amount",     # position size in base currency
    "fee",        # total fee paid
    "pnl",        # realised PnL (0.0 for opening trades)
    "balance",    # portfolio balance after trade
])


@dataclass
class BacktestResult:
    """Container for all backtesting outputs."""

    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    total_trades: int
    avg_trade_return: float
    profit_factor: float
    calmar_ratio: float
    trade_history: List[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    monte_carlo: Optional[Dict] = None


# ---------------------------------------------------------------------------
# Backtesting engine
# ---------------------------------------------------------------------------

class BacktestEngine:
    """Simulate a trading strategy on historical OHLCV data.

    Parameters
    ----------
    settings:
        Application settings.  ``settings.backtesting.transaction_fee`` and
        ``settings.backtesting.slippage`` drive realistic execution costs.
    initial_balance:
        Starting portfolio value in quote currency (e.g. USDT).
    """

    # Equity floor: prevents Monte Carlo paths from producing absurd VaR
    # values (e.g. VaR95 < -100%). When mark-to-market equity drops below
    # this fraction of initial balance, the position is force-liquidated.
    EQUITY_FLOOR_RATIO: float = 0.05  # 5% of initial balance

    def __init__(self, settings: Settings, initial_balance: float = 10_000.0,
                 equity_floor_ratio: Optional[float] = None) -> None:
        self._settings = settings
        self._initial_balance = initial_balance
        _floor_ratio = equity_floor_ratio if equity_floor_ratio is not None else self.EQUITY_FLOOR_RATIO
        self._equity_floor = initial_balance * _floor_ratio

        self._transaction_fee: float = settings.backtesting.transaction_fee
        self._slippage: float = settings.backtesting.slippage

        # Mutable state -- reset on every run
        self._balance: float = initial_balance
        self._position: float = 0.0          # signed: +long, -short
        self._entry_price: float = 0.0
        self._trades: List[Trade] = []
        self._liquidated: bool = False       # set when equity floor hit

        logger.info(
            "BacktestEngine initialised (balance=%.2f, fee=%.4f, slippage=%.4f)",
            initial_balance,
            self._transaction_fee,
            self._slippage,
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def run(
        self,
        strategy_func: Callable[[pd.DataFrame, int], Optional[Dict]],
        data: pd.DataFrame,
    ) -> BacktestResult:
        """Execute a backtest over *data*.

        Parameters
        ----------
        strategy_func:
            ``strategy_func(data, current_index)`` must return a signal dict
            with at least ``{"side": "buy"|"sell"|"close", "amount": float}``
            (amount in base currency) or ``None`` for no action.
        data:
            DataFrame with at minimum ``close`` and a datetime index or a
            ``timestamp`` column.

        Returns
        -------
        BacktestResult
            Aggregated performance metrics and full trade history.
        """
        self._reset()

        if data.empty:
            logger.warning("Empty data provided to backtest; returning zero result")
            return self._empty_result()

        # Normalise index to datetime
        if "timestamp" in data.columns and not isinstance(data.index, pd.DatetimeIndex):
            data = data.set_index("timestamp")

        equity_values: List[float] = []
        equity_index: List = []

        # Pre-extract arrays to avoid pandas .iloc[] overhead in hot loop
        close_arr = data["close"].values
        index_arr = data.index.values
        n_rows = len(close_arr)

        for i in range(n_rows):
            price = float(close_arr[i])
            if not np.isfinite(price) or price <= 0:
                continue
            timestamp = index_arr[i]

            # Ask strategy for a signal
            try:
                signal = strategy_func(data, i)
            except Exception:
                logger.exception("Strategy raised at index %d; skipping", i)
                signal = None

            if signal is not None and not self._liquidated:
                self._execute_trade(signal, price, timestamp)

            # Mark-to-market portfolio value
            mtm = self._balance + self._position * price

            # Equity floor: force-liquidate if equity drops below 5% of
            # initial balance. Real exchanges auto-liquidate — this mirrors
            # that constraint.
            if self._position != 0.0 and mtm < self._equity_floor:
                self._liquidated = True
                pnl = mtm - self._initial_balance
                self._trades.append(Trade(
                    timestamp=timestamp, side="sell", price=price,
                    raw_price=price, amount=abs(self._position),
                    fee=0.0, pnl=pnl,
                    balance=self._equity_floor,
                ))
                self._position = 0.0
                self._balance = self._equity_floor
                mtm = self._equity_floor
            equity_values.append(mtm)
            equity_index.append(timestamp)

        equity_curve = pd.Series(equity_values, index=equity_index, name="equity")

        metrics = self._calculate_metrics(self._trades, equity_curve)

        result = BacktestResult(
            total_return=metrics["total_return"],
            sharpe_ratio=metrics["sharpe_ratio"],
            max_drawdown=metrics["max_drawdown"],
            win_rate=metrics["win_rate"],
            total_trades=metrics["total_trades"],
            avg_trade_return=metrics["avg_trade_return"],
            profit_factor=metrics["profit_factor"],
            calmar_ratio=metrics["calmar_ratio"],
            trade_history=list(self._trades),
            equity_curve=equity_curve,
        )

        logger.info(
            "Backtest complete: %d trades, return=%.2f%%, sharpe=%.2f, maxDD=%.2f%%",
            result.total_trades,
            result.total_return * 100,
            result.sharpe_ratio,
            result.max_drawdown * 100,
        )
        return result

    def run_monte_carlo(
        self,
        strategy_func: Callable[[pd.DataFrame, int], Optional[Dict]],
        data: pd.DataFrame,
        n_simulations: int = 1000,
        noise_std: float = 0.02,
        seed: Optional[int] = None,
    ) -> BacktestResult:
        """Run Monte Carlo simulations to estimate PnL distributions.

        Creates synthetic price paths by adding Student-t noise (fat-tailed)
        to historical close prices, re-runs the strategy on each path, and
        aggregates the distribution of outcomes.

        Parameters
        ----------
        strategy_func:
            Same callable as :meth:`run`.
        data:
            Same DataFrame as :meth:`run`.
        n_simulations:
            Number of synthetic price paths to simulate (default 1000).
        noise_std:
            Scale of multiplicative Student-t noise (df=4) applied to
            close prices on each bar (default 0.01 = 1 %).

        Returns
        -------
        BacktestResult
            Result whose ``monte_carlo`` field contains the simulation
            aggregate dict.  Primary metric fields hold the mean values
            across simulations.

        .. note::
            Only the ``close`` column is perturbed; all other feature
            columns (e.g. RSI, MACD) retain their original values.
            This makes the Monte Carlo a sensitivity test on price
            rather than a full-path feature-consistent simulation.
        """
        if data.empty:
            logger.warning("Empty data provided to Monte Carlo; returning zero result")
            return self._empty_result()

        # Shallow copy — feature columns are read-only in Monte Carlo,
        # only the close column is mutated per simulation
        data_copy = data.copy(deep=False)
        if "timestamp" in data_copy.columns and not isinstance(data_copy.index, pd.DatetimeIndex):
            data_copy = data_copy.set_index("timestamp")

        close_raw = data_copy["close"].values.astype(float)
        if len(close_raw) < 2 or np.any(~np.isfinite(close_raw)):
            logger.warning("Monte Carlo requires >=2 finite close prices; returning empty result")
            return self._empty_result()
        sim_returns: List[float] = []
        sim_sharpes: List[float] = []
        sim_max_dds: List[float] = []
        sim_win_rates: List[float] = []
        sim_profit_factors: List[float] = []
        sim_trade_counts: List[float] = []
        sim_avg_trade_returns: List[float] = []
        sim_calmars: List[float] = []

        rng = np.random.default_rng(seed)

        for _ in range(n_simulations):
            # Student-t noise (df=4) on log-returns, compounded forward
            log_close = np.log(close_raw)
            log_returns = np.diff(log_close)
            # Student-t noise with df=4, normalized to unit variance
            noise = rng.standard_t(4, size=len(log_returns)) / np.sqrt(2) * noise_std
            sim_log_close = np.zeros_like(close_raw)
            sim_log_close[0] = log_close[0]
            for j in range(1, len(close_raw)):
                sim_log_close[j] = sim_log_close[j - 1] + log_returns[j - 1] + noise[j - 1]
            sim_data = data_copy.copy()
            sim_data["close"] = np.exp(sim_log_close)

            self._reset()

            equity_values: List[float] = []

            sim_close_arr = sim_data["close"].values
            sim_index_arr = sim_data.index.values
            sim_n = len(sim_close_arr)

            for i in range(sim_n):
                price = float(sim_close_arr[i])
                timestamp = sim_index_arr[i]

                try:
                    signal = strategy_func(sim_data, i)
                except Exception:
                    if i == 0:  # log once per Monte Carlo sim to avoid noise
                        logger.warning("Strategy raised at index %d in Monte Carlo; suppressing further", i)
                    signal = None

                if signal is not None and not self._liquidated:
                    self._execute_trade(signal, price, timestamp)

                # Mark-to-market
                mtm = self._balance + self._position * price

                # Equity floor: force-liquidate if mark-to-market falls below
                # 5% of initial balance. This prevents Monte Carlo paths from
                # producing absurd VaR values (e.g. -150% return) when
                # synthetic prices plummet.
                if self._position != 0.0 and mtm < self._equity_floor:
                    self._liquidated = True
                    pnl = mtm - self._initial_balance
                    self._trades.append(Trade(
                        timestamp=timestamp, side="sell", price=price,
                        raw_price=price, amount=abs(self._position),
                        fee=0.0, pnl=pnl,
                        balance=self._equity_floor,
                    ))
                    self._position = 0.0
                    self._balance = self._equity_floor
                    mtm = self._equity_floor

                equity_values.append(mtm)

            equity_curve = pd.Series(equity_values, index=sim_data.index, name="equity")
            metrics = self._calculate_metrics(self._trades, equity_curve)

            sim_returns.append(metrics["total_return"])
            sim_sharpes.append(metrics["sharpe_ratio"])
            sim_max_dds.append(metrics["max_drawdown"])
            sim_win_rates.append(metrics["win_rate"])
            sim_profit_factors.append(metrics["profit_factor"])
            sim_trade_counts.append(float(len(self._trades)))
            sim_avg_trade_returns.append(
                float(np.mean([t.pnl for t in self._trades])) if self._trades else 0.0
            )
            sim_calmars.append(metrics["calmar_ratio"])

        # Compute Monte Carlo aggregates
        returns_arr = np.array(sim_returns)
        prob_profit = float(np.mean(returns_arr > 0.0))
        expected_return = float(np.mean(returns_arr))
        return_std = float(np.std(returns_arr, ddof=1))

        var_95 = float(np.percentile(returns_arr, 5))
        tail = returns_arr[returns_arr <= var_95]
        cvar_95 = float(tail.mean()) if len(tail) > 0 else var_95

        monte_carlo: Dict = {
            "prob_profit": prob_profit,
            "var_95": var_95,
            "cvar_95": cvar_95,
            "expected_return": expected_return,
            "return_std": return_std,
            "sim_returns": sim_returns,
            "sim_sharpes": sim_sharpes,
        }

        result = BacktestResult(
            total_return=expected_return,
            sharpe_ratio=float(np.nanmean(sim_sharpes)) if sim_sharpes and not np.all(np.isnan(sim_sharpes)) else 0.0,
            max_drawdown=float(np.nanmedian(sim_max_dds)) if sim_max_dds and not np.all(np.isnan(sim_max_dds)) else 0.0,
            win_rate=float(np.nanmean(sim_win_rates)) if sim_win_rates and not np.all(np.isnan(sim_win_rates)) else 0.0,
            total_trades=int(round(np.nanmean(sim_trade_counts))) if sim_trade_counts and not np.all(np.isnan(sim_trade_counts)) else 0,
            avg_trade_return=float(np.nanmean(sim_avg_trade_returns)) if sim_avg_trade_returns and not np.all(np.isnan(sim_avg_trade_returns)) else 0.0,
            profit_factor=float(np.nanmedian(sim_profit_factors)) if sim_profit_factors and not np.all(np.isnan(sim_profit_factors)) else 0.0,
            calmar_ratio=float(np.nanmedian(sim_calmars)) if sim_calmars and not np.all(np.isnan(sim_calmars)) else 0.0,
            monte_carlo=monte_carlo,
        )

        logger.info(
            "Monte Carlo complete: %d sims, P(profit)=%.2f%%, VaR(95)=%.2f%%, "
            "CVaR(95)=%.2f%%, E[return]=%.2f%%",
            n_simulations,
            prob_profit * 100,
            var_95 * 100,
            cvar_95 * 100,
            expected_return * 100,
        )
        return result

    def plot_results(
        self,
        result: BacktestResult,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Plot equity curve, drawdown, and trade markers.

        Parameters
        ----------
        result:
            Output from :meth:`run`.
        save_path:
            If given, save the figure to this file path.

        Returns
        -------
        matplotlib.figure.Figure
        """
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

        # --- Equity curve ---
        ax_eq = axes[0]
        result.equity_curve.plot(ax=ax_eq, linewidth=1.2, color="steelblue")
        ax_eq.set_title("Equity Curve")
        ax_eq.set_ylabel("Portfolio Value")
        ax_eq.grid(True, alpha=0.3)

        # Trade markers
        for trade in result.trade_history:
            colour = "green" if trade.side == "buy" else "red"
            marker = "^" if trade.side == "buy" else "v"
            ax_eq.scatter(
                trade.timestamp,
                trade.balance,
                color=colour,
                marker=marker,
                s=40,
                zorder=5,
                alpha=0.7,
            )

        # --- Drawdown ---
        ax_dd = axes[1]
        running_max = result.equity_curve.cummax()
        drawdown = (result.equity_curve - running_max) / running_max
        drawdown.plot(ax=ax_dd, linewidth=1.0, color="tomato")
        ax_dd.fill_between(drawdown.index, drawdown.values, 0, alpha=0.2, color="tomato")
        ax_dd.set_title("Drawdown")
        ax_dd.set_ylabel("Drawdown %")
        ax_dd.grid(True, alpha=0.3)

        # --- Trade PnL ---
        ax_pnl = axes[2]
        pnl_values = [t.pnl for t in result.trade_history if t.pnl != 0.0]
        if pnl_values:
            colours = ["green" if p > 0 else "red" for p in pnl_values]
            ax_pnl.bar(range(len(pnl_values)), pnl_values, color=colours, alpha=0.7)
        ax_pnl.set_title("Trade PnL")
        ax_pnl.set_ylabel("PnL")
        ax_pnl.set_xlabel("Trade #")
        ax_pnl.grid(True, alpha=0.3)

        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("Backtest plot saved to %s", save_path)

        return fig

    # ------------------------------------------------------------------ #
    # Trade execution
    # ------------------------------------------------------------------ #

    def _execute_trade(
        self,
        signal: Dict,
        price: float,
        timestamp,
    ) -> Optional[Trade]:
        """Execute a single trade based on *signal*.

        Parameters
        ----------
        signal:
            Must contain ``side`` (``"buy"``, ``"sell"``, or ``"close"``)
            and ``amount`` (float, in base currency for both buys and sells).
        price:
            Current market price.
        timestamp:
            Bar timestamp.

        Returns
        -------
        Trade or None
        """
        side: str = signal.get("side", "").lower()
        amount: float = float(signal.get("amount", 0.0))

        if side == "close":
            return self._close_position(price, timestamp)

        if side not in ("buy", "sell"):
            return None

        if amount <= 0:
            return None

        adjusted_price = self._apply_fees_and_slippage(price, side)
        fee = abs(amount * self._transaction_fee * price)

        trade: Optional[Trade] = None

        if side == "buy":
            cost = amount * adjusted_price + fee
            if cost > self._balance:
                # Exact constrained amount: balance / (price_with_slippage + fee)
                amount = self._balance / (adjusted_price + self._transaction_fee * price)
                if amount <= 0:
                    return None
                fee = abs(amount * self._transaction_fee * price)
                cost = amount * adjusted_price + fee

            self._balance -= cost
            # If we were short, this partially/fully closes the short first.
            # PnL already captured by short-open proceeds minus buyback cost;
            # no separate balance adjustment needed.
            if self._position < 0:
                pnl = abs(min(amount, abs(self._position))) * (self._entry_price - adjusted_price)
            else:
                pnl = 0.0

            position_prev = self._position
            self._position += amount
            if self._position > 0:
                if position_prev > 0:
                    # Weighted average cost basis for pyramiding
                    self._entry_price = (
                        (position_prev * self._entry_price) + (amount * adjusted_price)
                    ) / (position_prev + amount)
                else:
                    self._entry_price = adjusted_price

            trade = Trade(
                timestamp=timestamp,
                side=side,
                price=adjusted_price,
                raw_price=price,
                amount=amount,
                fee=fee,
                pnl=pnl,
                balance=self._balance + self._position * adjusted_price,
            )

        elif side == "sell":
            if self._position <= 0 and amount > 0:
                # Opening or adding to a short position — credit sale proceeds
                if self._position < 0:
                    # Weighted average cost basis for short pyramiding
                    prev_short = abs(self._position)
                    self._entry_price = (
                        (prev_short * self._entry_price) + (amount * adjusted_price)
                    ) / (prev_short + amount)
                else:
                    self._entry_price = adjusted_price
                self._position -= amount
                self._balance += amount * adjusted_price - fee
                pnl = 0.0
            elif self._position > 0:
                # Closing/reducing a long position
                sell_amount = min(amount, self._position)
                pnl = sell_amount * (adjusted_price - self._entry_price)
                adjusted_fee = abs(sell_amount * self._transaction_fee * price)
                self._balance += sell_amount * adjusted_price - adjusted_fee
                self._position -= sell_amount
                if self._position == 0:
                    self._entry_price = 0.0
                # Excess: flip to short (same treatment as buy covering short + opening long)
                excess = amount - sell_amount
                if excess > 0 and self._position == 0:
                    self._entry_price = adjusted_price
                    self._position -= excess
                    self._balance += excess * adjusted_price - abs(excess * self._transaction_fee * price)
                    fee = adjusted_fee + abs(excess * self._transaction_fee * price)
                else:
                    amount = sell_amount
                    fee = adjusted_fee
            else:
                return None

            trade = Trade(
                timestamp=timestamp,
                side=side,
                price=adjusted_price,
                raw_price=price,
                amount=amount,
                fee=fee,
                pnl=pnl,
                balance=self._balance + self._position * adjusted_price,
            )

        if trade is not None:
            self._trades.append(trade)

        return trade

    def _close_position(self, price: float, timestamp) -> Optional[Trade]:
        """Flatten the current position completely."""
        if self._position == 0:
            return None

        if self._position > 0:
            side = "sell"
            adjusted_price = self._apply_fees_and_slippage(price, "sell")
            pnl = self._position * (adjusted_price - self._entry_price)
            fee = abs(self._position * self._transaction_fee * price)
            self._balance += self._position * adjusted_price - fee
        else:
            side = "buy"
            adjusted_price = self._apply_fees_and_slippage(price, "buy")
            pnl = abs(self._position) * (self._entry_price - adjusted_price)
            fee = abs(self._position * self._transaction_fee * price)
            self._balance -= abs(self._position) * adjusted_price + fee

        trade = Trade(
            timestamp=timestamp,
            side=side,
            price=adjusted_price,
            raw_price=price,
            amount=abs(self._position),
            fee=fee,
            pnl=pnl,
            balance=self._balance,
        )
        self._trades.append(trade)

        self._position = 0.0
        self._entry_price = 0.0

        return trade

    def _apply_fees_and_slippage(self, price: float, side: str) -> float:
        """Return the execution price after applying slippage.

        For buys the price is *worse* (higher); for sells the price is
        *worse* (lower).  The fee is applied separately in the calling
        method so only slippage shifts the price here.

        Parameters
        ----------
        price:
            Raw market price.
        side:
            ``"buy"`` or ``"sell"``.

        Returns
        -------
        float
            Adjusted execution price.
        """
        if side == "buy":
            return price * (1.0 + self._slippage)
        return price * (1.0 - self._slippage)

    # ------------------------------------------------------------------ #
    # Metrics
    # ------------------------------------------------------------------ #

    def _calculate_metrics(
        self,
        trades: List[Trade],
        equity_curve: pd.Series,
    ) -> Dict[str, float]:
        """Compute all performance metrics from the trade list and equity curve."""
        if self._initial_balance <= 0:
            total_return = 0.0
        else:
            total_return = (equity_curve.iloc[-1] / self._initial_balance) - 1.0 if len(equity_curve) > 0 else 0.0

        returns = equity_curve.pct_change().dropna()

        sharpe = self._calculate_sharpe(returns)
        max_dd = self._calculate_max_drawdown(equity_curve)
        profit_factor = self._calculate_profit_factor(trades)

        # Win rate
        closed_trades = [t for t in trades if t.pnl != 0.0]
        winning = [t for t in closed_trades if t.pnl > 0]
        win_rate = len(winning) / len(closed_trades) if closed_trades else 0.0

        # Average trade return
        trade_returns = [t.pnl for t in closed_trades]
        avg_trade_return = float(np.mean(trade_returns)) if trade_returns else 0.0

        # Calmar ratio: annualised return / max drawdown
        if len(equity_curve) >= 2:
            n_periods = len(equity_curve)
            try:
                freq = pd.infer_freq(equity_curve.index)
                freq_upper = str(freq).upper() if freq else ""
                if "H" in freq_upper:
                    periods_per_year = 365 * 24
                elif "T" in freq_upper or "MIN" in freq_upper:
                    periods_per_year = 365 * 24 * 60
                elif "D" in freq_upper:
                    periods_per_year = 365  # crypto trades daily
                else:
                    periods_per_year = 365  # crypto default — trades 365d
            except (TypeError, ValueError):
                periods_per_year = 365
            annualisation_factor = periods_per_year / max(n_periods, 1)
            # Clamp: periods < 6 months produce absurd Calmar from compounding noise.
            # Use raw (non-annualized) return/drawdown for short backtests.
            min_periods_for_annual = periods_per_year / 2  # 6 months
            if n_periods < min_periods_for_annual:
                annualised_return = total_return  # Don't annualize short runs
            elif total_return <= -1.0:
                annualised_return = -1.0
            else:
                annualised_return = (1.0 + total_return) ** annualisation_factor - 1.0
        else:
            annualised_return = 0.0

        calmar = annualised_return / max_dd if max_dd != 0 else 0.0

        return {
            "total_return": total_return,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_dd,
            "win_rate": win_rate,
            "total_trades": len(trades),
            "avg_trade_return": avg_trade_return,
            "profit_factor": profit_factor,
            "calmar_ratio": calmar,
        }

    @staticmethod
    def _calculate_sharpe(
        returns: pd.Series,
        risk_free_rate: float = 0.02,
        periods_per_year: int = 365,
    ) -> float:
        """Compute the annualised Sharpe ratio.

        Parameters
        ----------
        returns:
            Series of period returns.
        risk_free_rate:
            Annual risk-free rate.
        periods_per_year:
            Annualisation factor: 365 for crypto (trades 365d), 252 for
            US equities, N for event-driven (betting).

        Returns
        -------
        float
            Annualised Sharpe ratio; 0.0 if insufficient data.
        """
        if returns.empty or len(returns) < 2:
            return 0.0
        std_val = returns.std()
        if std_val == 0 or pd.isna(std_val):
            return 0.0

        excess = returns.mean() - risk_free_rate / periods_per_year
        return float((excess / returns.std()) * math.sqrt(periods_per_year))

    @staticmethod
    def _calculate_max_drawdown(equity_curve: pd.Series) -> float:
        """Return the maximum drawdown as a positive fraction.

        Parameters
        ----------
        equity_curve:
            Portfolio value over time.

        Returns
        -------
        float
            Maximum peak-to-trough decline (e.g. 0.15 means 15%).
        """
        if equity_curve.empty:
            return 0.0

        running_max = equity_curve.cummax()
        # Avoid 0/0 when equity hits zero — replace zero running max with NaN
        safe_max = running_max.replace(0, float("nan"))
        drawdowns = (equity_curve - running_max) / safe_max
        return float(abs(drawdowns.min()))

    @staticmethod
    def _calculate_profit_factor(trades: List[Trade]) -> float:
        """Gross profit / gross loss.

        Parameters
        ----------
        trades:
            List of executed trades.

        Returns
        -------
        float
            Profit factor; ``float('inf')`` if there are no losing trades
            but there are winners, ``0.0`` if there are no trades.
        """
        gross_profit = sum(t.pnl for t in trades if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in trades if t.pnl < 0))

        if gross_loss == 0:
            return float("inf") if gross_profit > 0 else 0.0
        return gross_profit / gross_loss

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _reset(self) -> None:
        """Reset all mutable state for a fresh backtest run."""
        self._balance = self._initial_balance
        self._position = 0.0
        self._entry_price = 0.0
        self._trades = []
        self._liquidated = False

    def _empty_result(self) -> BacktestResult:
        """Return a zeroed-out result when no data is available."""
        return BacktestResult(
            total_return=0.0,
            sharpe_ratio=0.0,
            max_drawdown=0.0,
            win_rate=0.0,
            total_trades=0,
            avg_trade_return=0.0,
            profit_factor=0.0,
            calmar_ratio=0.0,
            trade_history=[],
            equity_curve=pd.Series(dtype=float),
        )
