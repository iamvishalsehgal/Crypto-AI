"""
Paper trading performance tracker — records daily stats, equity curve,
and drift metrics required for the Constitutional AI framework 30-day run.

Writes to ``reports/paper_run/``:
    - ``equity_curve.json`` — daily equity snapshots
    - ``daily_stats.jsonl`` — one JSON line per trading day
    - ``drift_report.json`` — backtest vs paper comparison

Constitutional AI framework requirements (Tier 5):
    - 30-day paper trading run with all trades logged
    - Paper vs backtest drift ≤ 15% on win rate and return
    - Calmar ratio ≥ 0.5
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

# ── Named constants per Constitutional AI framework ──────────────────────
MAX_DRIFT_WIN_RATE: float = 0.15       # max acceptable |paper - backtest| win rate
MAX_DRIFT_RETURN: float = 0.15         # max acceptable |paper - backtest| return
MIN_PAPER_CALMAR: float = 0.50         # minimum Calmar ratio for paper run
REQUIRED_PAPER_DAYS: int = 30          # days needed for Tier 5 certification
DEFAULT_REPORTS_DIR: str = "reports/paper_run"


@dataclass
class DailyStats:
    """One day of paper trading results."""
    date: str                              # ISO date YYYY-MM-DD
    starting_equity: float
    ending_equity: float
    daily_pnl: float
    daily_return_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float                         # average PnL of winning trades
    avg_loss: float                        # average PnL of losing trades (positive = loss size)
    profit_factor: float
    max_drawdown_daily_pct: float          # intraday max drawdown %
    sharpe_rolling: float                  # rolling 30-day Sharpe
    calmar_rolling: float                  # rolling 30-day Calmar
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "date": self.date,
            "starting_equity": round(self.starting_equity, 2),
            "ending_equity": round(self.ending_equity, 2),
            "daily_pnl": round(self.daily_pnl, 2),
            "daily_return_pct": round(self.daily_return_pct, 4),
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "win_rate": round(self.win_rate, 4),
            "avg_win": round(self.avg_win, 2),
            "avg_loss": round(self.avg_loss, 2),
            "profit_factor": round(self.profit_factor, 4),
            "max_drawdown_daily_pct": round(self.max_drawdown_daily_pct, 4),
            "sharpe_rolling": round(self.sharpe_rolling, 4),
            "calmar_rolling": round(self.calmar_rolling, 4),
            "notes": self.notes,
        }


@dataclass
class DriftReport:
    """Comparison of paper trading results vs backtest expectations."""
    paper_days_completed: int
    required_days: int = REQUIRED_PAPER_DAYS

    # Paper metrics
    paper_win_rate: float = 0.0
    paper_total_return_pct: float = 0.0
    paper_sharpe: float = 0.0
    paper_calmar: float = 0.0
    paper_max_drawdown_pct: float = 0.0
    paper_total_trades: int = 0

    # Backtest reference metrics
    backtest_win_rate: float = 0.0
    backtest_total_return_pct: float = 0.0
    backtest_sharpe: float = 0.0
    backtest_calmar: float = 0.0

    # Drift
    win_rate_drift: float = 0.0
    return_drift: float = 0.0

    @property
    def days_remaining(self) -> int:
        return max(0, self.required_days - self.paper_days_completed)

    @property
    def win_rate_within_tolerance(self) -> bool:
        return abs(self.win_rate_drift) <= MAX_DRIFT_WIN_RATE

    @property
    def return_within_tolerance(self) -> bool:
        return abs(self.return_drift) <= MAX_DRIFT_RETURN

    @property
    def calmar_passes(self) -> bool:
        return self.paper_calmar >= MIN_PAPER_CALMAR

    @property
    def certified(self) -> bool:
        """Tier 5 gate: all drift + Calmar + days requirements met."""
        return (
            self.paper_days_completed >= self.required_days
            and self.win_rate_within_tolerance
            and self.return_within_tolerance
            and self.calmar_passes
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paper_days_completed": self.paper_days_completed,
            "days_remaining": self.days_remaining,
            "required_days": self.required_days,
            "paper_metrics": {
                "win_rate": round(self.paper_win_rate, 4),
                "total_return_pct": round(self.paper_total_return_pct, 4),
                "sharpe": round(self.paper_sharpe, 4),
                "calmar": round(self.paper_calmar, 4),
                "max_drawdown_pct": round(self.paper_max_drawdown_pct, 4),
                "total_trades": self.paper_total_trades,
            },
            "backtest_metrics": {
                "win_rate": round(self.backtest_win_rate, 4),
                "total_return_pct": round(self.backtest_total_return_pct, 4),
                "sharpe": round(self.backtest_sharpe, 4),
                "calmar": round(self.backtest_calmar, 4),
            },
            "drift": {
                "win_rate_drift": round(self.win_rate_drift, 4),
                "return_drift": round(self.return_drift, 4),
                "win_rate_within_tolerance": self.win_rate_within_tolerance,
                "return_within_tolerance": self.return_within_tolerance,
                "calmar_passes": self.calmar_passes,
            },
            "certified": self.certified,
        }


class PaperTracker:
    """Tracks paper trading performance over time.

    Records daily stats, computes drift vs backtest expectations, and
    provides the data needed for Tier 5 certification (30-day paper run).
    """

    def __init__(
        self,
        reports_dir: Optional[str] = None,
        initial_equity: float = 10_000.0,
    ) -> None:
        self._reports_dir = Path(reports_dir or DEFAULT_REPORTS_DIR)
        self._reports_dir.mkdir(parents=True, exist_ok=True)

        self._initial_equity = initial_equity
        self._equity_curve: Dict[str, float] = {}  # date → equity
        self._daily_trades: Dict[str, List[Dict]] = {}  # date → [trade, ...]
        self._backtest_reference: Optional[Dict[str, float]] = None

        # Restore state if exists
        self._load_state()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record_trade(self, trade: Dict[str, Any]) -> None:
        """Record a completed trade for the current date.

        Args:
            trade: Dict with keys ``timestamp``, ``symbol``, ``side``,
                ``entry_price``, ``exit_price``, ``amount``, ``pnl``, ``fees``.
        """
        ts = trade.get("timestamp", datetime.now(timezone.utc).isoformat())
        date = ts[:10]  # YYYY-MM-DD
        self._daily_trades.setdefault(date, []).append(trade)

    def record_daily_close(
        self,
        equity: float,
        date: Optional[str] = None,
        notes: str = "",
    ) -> DailyStats:
        """Compute and persist daily stats at close.

        Args:
            equity: End-of-day portfolio equity.
            date: ISO date string (defaults to today UTC).
            notes: Optional notes for this day.

        Returns:
            :class:`DailyStats` for the completed day.
        """
        if date is None:
            date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        self._equity_curve[date] = equity

        # Yesterday's equity
        dates = sorted(self._equity_curve.keys())
        prev_equity = self._initial_equity
        if len(dates) >= 2 and dates[-2] == date:
            # If today was already in the list, find the one before
            idx = dates.index(date)
            if idx > 0:
                prev_equity = self._equity_curve[dates[idx - 1]]
        elif len(dates) >= 1 and dates[-1] == date:
            # Normal case: today is the newest entry
            if len(dates) >= 2:
                prev_equity = self._equity_curve[dates[-2]]

        trades_today = self._daily_trades.get(date, [])
        return self._compute_daily_stats(date, prev_equity, equity, trades_today, notes)

    def set_backtest_reference(self, metrics: Dict[str, float]) -> None:
        """Set backtest metrics for drift comparison.

        Args:
            metrics: Dict with keys ``win_rate``, ``total_return``,
                ``sharpe_ratio``, ``calmar_ratio``.
        """
        self._backtest_reference = {
            "win_rate": metrics.get("win_rate", 0.0),
            "total_return": metrics.get("total_return", 0.0),
            "sharpe": metrics.get("sharpe_ratio", 0.0),
            "calmar": metrics.get("calmar_ratio", 0.0),
        }
        self._save_state()

    def compute_drift(self) -> DriftReport:
        """Compute drift between paper results and backtest expectations.

        Returns:
            :class:`DriftReport` with all drift metrics.
        """
        report = DriftReport(
            paper_days_completed=len(self._equity_curve),
        )

        # Compute paper aggregate metrics from daily stats
        daily_stats = self._load_daily_stats()
        if not daily_stats:
            return report

        report.paper_total_trades = sum(d.total_trades for d in daily_stats)
        if report.paper_total_trades == 0:
            return report

        report.paper_win_rate = (
            sum(d.winning_trades for d in daily_stats)
            / max(report.paper_total_trades, 1)
        )
        report.paper_total_return_pct = (
            (self._get_current_equity() - self._initial_equity)
            / self._initial_equity
        )

        # Compute paper Sharpe from daily returns
        returns = [d.daily_return_pct for d in daily_stats if d.daily_return_pct != 0]
        if len(returns) >= 5:
            mean_ret = np.mean(returns)
            std_ret = np.std(returns, ddof=1)
            report.paper_sharpe = (mean_ret / max(std_ret, 1e-10)) * np.sqrt(252)

        # Compute paper Calmar from equity curve
        equity_values = list(self._equity_curve.values())
        if len(equity_values) >= 2:
            peak = self._initial_equity
            max_dd = 0.0
            for eq in equity_values:
                peak = max(peak, eq)
                dd = (peak - eq) / max(peak, 1e-10)
                max_dd = max(max_dd, dd)
            report.paper_max_drawdown_pct = max_dd
            if max_dd > 0.001:
                annual_return = (
                    (1 + report.paper_total_return_pct) ** (252 / max(report.paper_days_completed, 1)) - 1
                )
                report.paper_calmar = annual_return / max_dd

        # Set backtest reference
        if self._backtest_reference:
            report.backtest_win_rate = self._backtest_reference.get("win_rate", 0.0)
            report.backtest_total_return_pct = self._backtest_reference.get("total_return", 0.0)
            report.backtest_sharpe = self._backtest_reference.get("sharpe", 0.0)
            report.backtest_calmar = self._backtest_reference.get("calmar", 0.0)

        # Compute drift
        if report.backtest_win_rate > 0:
            report.win_rate_drift = (
                report.paper_win_rate - report.backtest_win_rate
            ) / report.backtest_win_rate
        if report.backtest_total_return_pct != 0:
            report.return_drift = abs(
                report.paper_total_return_pct - report.backtest_total_return_pct
            ) / max(abs(report.backtest_total_return_pct), 0.001)

        return report

    def get_equity_curve(self) -> Dict[str, float]:
        """Return the full equity curve as ``{date: equity}``."""
        return dict(self._equity_curve)

    def get_days_completed(self) -> int:
        """Number of days with recorded equity."""
        return len(self._equity_curve)

    def get_trades_for_date(self, date: str) -> List[Dict[str, Any]]:
        """Return all trades recorded for a specific date."""
        return self._daily_trades.get(date, [])

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _compute_daily_stats(
        self,
        date: str,
        starting_equity: float,
        ending_equity: float,
        trades: List[Dict],
        notes: str,
    ) -> DailyStats:
        daily_pnl = ending_equity - starting_equity
        daily_return = daily_pnl / max(starting_equity, 1e-10)

        winning = [t for t in trades if t.get("pnl", 0) > 0]
        losing = [t for t in trades if t.get("pnl", 0) < 0]
        total = len(trades)
        win_rate = len(winning) / max(total, 1)

        avg_win = sum(t.get("pnl", 0) for t in winning) / max(len(winning), 1)
        avg_loss = abs(sum(t.get("pnl", 0) for t in losing)) / max(len(losing), 1)
        gross_profit = sum(t.get("pnl", 0) for t in winning)
        gross_loss = abs(sum(t.get("pnl", 0) for t in losing))
        profit_factor = gross_profit / max(gross_loss, 1e-10)

        # Intraday max drawdown from equity curve
        intraday_dd = 0.0
        if len(self._equity_curve) >= 2:
            peak_local = starting_equity
            eqs = list(self._equity_curve.values())
            for eq in eqs[-min(len(eqs), 288):]:  # ~5-min candles in a day
                peak_local = max(peak_local, eq)
                dd = (peak_local - eq) / max(peak_local, 1e-10)
                intraday_dd = max(intraday_dd, dd)

        # Rolling Sharpe (last 30 days)
        all_stats = self._load_daily_stats()
        recent_returns = [s.daily_return_pct for s in all_stats[-30:]]
        sharpe = 0.0
        if len(recent_returns) >= 5:
            mean_r = np.mean(recent_returns)
            std_r = np.std(recent_returns, ddof=1)
            sharpe = (mean_r / max(std_r, 1e-10)) * np.sqrt(252)

        # Rolling Calmar
        calmar = 0.0
        eq_values = list(self._equity_curve.values())
        if len(eq_values) >= 5:
            peak = self._initial_equity
            max_dd = 0.0
            for eq in eq_values:
                peak = max(peak, eq)
                dd = (peak - eq) / max(peak, 1e-10)
                max_dd = max(max_dd, dd)
            total_return = (ending_equity - self._initial_equity) / self._initial_equity
            if max_dd > 0.001 and len(all_stats) >= 1:
                ann_return = (1 + total_return) ** (252 / max(len(all_stats), 1)) - 1
                calmar = ann_return / max_dd

        stats = DailyStats(
            date=date,
            starting_equity=starting_equity,
            ending_equity=ending_equity,
            daily_pnl=daily_pnl,
            daily_return_pct=daily_return,
            total_trades=total,
            winning_trades=len(winning),
            losing_trades=len(losing),
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            max_drawdown_daily_pct=intraday_dd,
            sharpe_rolling=sharpe,
            calmar_rolling=calmar,
            notes=notes,
        )

        # Persist
        self._append_daily_stats(stats)
        self._save_equity_curve()
        logger.info(
            "Paper day %s: PnL=$%.2f (%.2f%%), %d trades, WR=%.1f%%, "
            "Sharpe=%.2f, Calmar=%.2f",
            date, daily_pnl, daily_return * 100, total,
            win_rate * 100, sharpe, calmar,
        )

        return stats

    def _get_current_equity(self) -> float:
        dates = sorted(self._equity_curve.keys())
        if not dates:
            return self._initial_equity
        return self._equity_curve[dates[-1]]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _equity_path(self) -> Path:
        return self._reports_dir / "equity_curve.json"

    def _stats_path(self) -> Path:
        return self._reports_dir / "daily_stats.jsonl"

    def _state_path(self) -> Path:
        return self._reports_dir / "tracker_state.json"

    def _drift_path(self) -> Path:
        return self._reports_dir / "drift_report.json"

    def _save_equity_curve(self) -> None:
        with open(self._equity_path(), "w") as f:
            json.dump(self._equity_curve, f, indent=2)

    def _append_daily_stats(self, stats: DailyStats) -> None:
        with open(self._stats_path(), "a") as f:
            f.write(json.dumps(stats.to_dict()) + "\n")

    def _load_daily_stats(self) -> List[DailyStats]:
        path = self._stats_path()
        if not path.exists():
            return []
        stats = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    stats.append(DailyStats(
                        date=d["date"],
                        starting_equity=d["starting_equity"],
                        ending_equity=d["ending_equity"],
                        daily_pnl=d["daily_pnl"],
                        daily_return_pct=d["daily_return_pct"],
                        total_trades=d["total_trades"],
                        winning_trades=d["winning_trades"],
                        losing_trades=d["losing_trades"],
                        win_rate=d["win_rate"],
                        avg_win=d["avg_win"],
                        avg_loss=d["avg_loss"],
                        profit_factor=d["profit_factor"],
                        max_drawdown_daily_pct=d["max_drawdown_daily_pct"],
                        sharpe_rolling=d["sharpe_rolling"],
                        calmar_rolling=d["calmar_rolling"],
                        notes=d.get("notes", ""),
                    ))
                except Exception as exc:
                    logger.warning("Skipping corrupt daily stats line: %s", exc)
        return stats

    def _save_state(self) -> None:
        state = {
            "initial_equity": self._initial_equity,
            "backtest_reference": self._backtest_reference,
            "last_updated": datetime.now(timezone.utc).isoformat(),
        }
        with open(self._state_path(), "w") as f:
            json.dump(state, f, indent=2)

    def _load_state(self) -> None:
        # Load equity curve
        eq_path = self._equity_path()
        if eq_path.exists():
            try:
                with open(eq_path) as f:
                    self._equity_curve = json.load(f)
                logger.info("Restored equity curve: %d days", len(self._equity_curve))
            except (json.JSONDecodeError, OSError):
                self._equity_curve = {}

        # Load tracker state
        state_path = self._state_path()
        if state_path.exists():
            try:
                with open(state_path) as f:
                    state = json.load(f)
                self._backtest_reference = state.get("backtest_reference")
                logger.info("Restored tracker state")
            except (json.JSONDecodeError, OSError):
                pass

    def save_drift_report(self) -> DriftReport:
        """Compute drift report and persist to disk."""
        report = self.compute_drift()
        with open(self._drift_path(), "w") as f:
            json.dump(report.to_dict(), f, indent=2)
        logger.info(
            "Drift report: days=%d/%d, WR drift=%.1f%%, return drift=%.1f%%, "
            "Calmar=%.2f, certified=%s",
            report.paper_days_completed, report.required_days,
            report.win_rate_drift * 100, report.return_drift * 100,
            report.paper_calmar, report.certified,
        )
        return report
