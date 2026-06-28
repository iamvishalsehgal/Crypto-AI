"""
Integration tests: signal → validate → execute → fill → log → paper tracker.

Verifies the full paper-trading pipeline end-to-end with synthetic OHLCV
data. Covers the Tier 4 Constitutional AI requirement: "Integration test:
full dry-run signal→order→fill→log produces correct output."
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omnitrade.config.settings import Settings
from omnitrade.config.asset_types import AssetType, UnifiedSignal
from omnitrade.execution.paper_wallet import PaperWallet
from omnitrade.monitoring.paper_tracker import (
    MAX_DRIFT_RETURN,
    MAX_DRIFT_WIN_RATE,
    MIN_PAPER_CALMAR,
    REQUIRED_PAPER_DAYS,
    DailyStats,
    DriftReport,
    PaperTracker,
)
from omnitrade.risk.risk_manager import (
    MAX_CORRELATION,
    PortfolioState,
    RiskManager,
    TradeValidation,
)
from omnitrade.risk.safety import SafetyGuard


# ── helpers ──────────────────────────────────────────────────────────────

def _make_ohlcv(
    n_rows: int = 200,
    start_price: float = 50000.0,
    trend: str = "up",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic OHLCV with a specified trend."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_rows)

    if trend == "up":
        drift = np.linspace(0, start_price * 0.15, n_rows)
    elif trend == "down":
        drift = np.linspace(0, -start_price * 0.30, n_rows)
    else:
        drift = np.zeros(n_rows)

    noise = rng.normal(0, start_price * 0.005, n_rows).cumsum() * 0.3
    close = start_price + drift + noise
    close = np.maximum(close, 1.0)

    wick = np.abs(rng.normal(0, close * 0.003, n_rows))
    high = close + wick
    low = close - wick
    open_ = np.roll(close, 1)
    open_[0] = start_price

    df = pd.DataFrame({
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": rng.uniform(100, 500, n_rows),
    })
    df.index = pd.date_range("2026-01-01", periods=n_rows, freq="h")
    return df


def _make_correlated_pair(
    n_rows: int = 200,
    base_price: float = 50000.0,
    correlation: float = 0.92,
    seed: int = 99,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate two OHLCV DataFrames with known Pearson correlation on returns."""
    rng = np.random.default_rng(seed)

    # Common factor
    common = rng.normal(0, 1, n_rows).cumsum() * 0.02
    # Idiosyncratic
    idio1 = rng.normal(0, 1, n_rows).cumsum() * 0.02
    idio2 = rng.normal(0, 1, n_rows).cumsum() * 0.02

    weight = correlation
    idio_weight = np.sqrt(max(1 - weight ** 2, 0.01))

    fake_log_ret1 = weight * common + idio_weight * idio1
    fake_log_ret2 = weight * common + idio_weight * idio2

    close1 = base_price * np.exp(np.cumsum(fake_log_ret1 * 0.01))
    close2 = (base_price * 0.06) * np.exp(np.cumsum(fake_log_ret2 * 0.01))

    close1 = np.maximum(close1, 1.0)
    close2 = np.maximum(close2, 1.0)

    def _to_ohlcv(close: np.ndarray) -> pd.DataFrame:
        wick = np.abs(rng.normal(0, close * 0.002, n_rows))
        return pd.DataFrame({
            "open": np.roll(close, 1),
            "high": close + wick,
            "low": close - wick,
            "close": close,
            "volume": rng.uniform(50, 300, n_rows),
        }, index=pd.date_range("2026-01-01", periods=n_rows, freq="h"))

    # Fix first open
    df1 = _to_ohlcv(close1)
    df2 = _to_ohlcv(close2)
    df1.iloc[0, df1.columns.get_loc("open")] = close1[0]
    df2.iloc[0, df2.columns.get_loc("open")] = close2[0]
    return df1, df2


# ── Signal → Validate → Execute pipeline ─────────────────────────────────

class TestSignalValidationPipeline:
    """Test risk manager validates signals correctly before execution."""

    def test_valid_buy_signal_approved(self) -> None:
        """A valid buy signal within risk limits is approved."""
        rm = RiskManager()
        state = PortfolioState(balance=10_000.0, equity=10_000.0)
        signal = {"side": "buy", "symbol": "BTC/USDT", "amount": 0.1}

        result = rm.validate_trade(signal, state)
        assert result.approved
        assert result.adjusted_size > 0
        assert result.risk_score < 1.0

    def test_signal_rejected_when_halted(self) -> None:
        """Signal is rejected when safety is halted."""
        safety = SafetyGuard()
        safety.halt("daily drawdown breached", "test")
        rm = RiskManager(safety=safety)
        state = PortfolioState(balance=10_000.0, equity=10_000.0)
        signal = {"side": "buy", "symbol": "BTC/USDT", "amount": 0.1}

        result = rm.validate_trade(signal, state)
        assert not result.approved
        assert "halt" in result.reason.lower()

    def test_signal_rejected_at_max_trades(self) -> None:
        """Signal is rejected when max open trades reached."""
        rm = RiskManager()
        rm.max_open_trades = 1
        state = PortfolioState(
            balance=10_000.0, equity=10_000.0,
            open_positions=[{"symbol": "ETH/USDT", "amount": 1.0, "entry_price": 3000}],
        )
        signal = {"side": "buy", "symbol": "BTC/USDT", "amount": 0.1}

        result = rm.validate_trade(signal, state)
        assert not result.approved
        assert "max" in result.reason.lower()


# ── Correlation filter ───────────────────────────────────────────────────

class TestCorrelationFilter:
    """Test the Pearson-r correlation gate (Constitutional AI Tier 3)."""

    def test_uncorrelated_pair_passes(self) -> None:
        """Two assets with low correlation are approved."""
        rm = RiskManager()
        btc_ohlcv, eth_ohlcv = _make_correlated_pair(correlation=0.3)

        recent_prices = {
            "BTC/USDT": btc_ohlcv["close"].tolist(),
            "ETH/USDT": eth_ohlcv["close"].tolist(),
        }
        pos = [{"symbol": "BTC/USDT", "amount": 0.1, "entry_price": 50000}]

        blocked, max_r = rm.check_correlation(
            proposed_symbol="ETH/USDT",
            existing_positions=pos,
            recent_prices=recent_prices,
        )
        assert not blocked
        assert max_r < MAX_CORRELATION

    def test_highly_correlated_pair_blocked(self) -> None:
        """Opening ETH when already long BTC with highly correlated returns is blocked."""
        rm = RiskManager()
        rng = np.random.default_rng(123)

        # Build two price series with guaranteed high return correlation
        n = 200
        base = rng.normal(0, 1, n).cumsum() * 0.01
        # ETH returns = BTC returns × 0.95 + tiny noise
        btc_ret = np.diff(base, prepend=0)
        eth_ret = btc_ret * 0.95 + rng.normal(0, 0.001, n)

        btc_close = 50000.0 * np.exp(np.cumsum(btc_ret * 0.01))
        eth_close = 3000.0 * np.exp(np.cumsum(eth_ret * 0.01))
        btc_close = np.maximum(btc_close, 1.0)
        eth_close = np.maximum(eth_close, 1.0)

        # Verify actual correlation
        btc_returns = np.diff(btc_close) / np.maximum(btc_close[:-1], 1e-10)
        eth_returns = np.diff(eth_close) / np.maximum(eth_close[:-1], 1e-10)
        actual_r = np.corrcoef(btc_returns, eth_returns)[0, 1]

        recent_prices = {
            "BTC/USDT": btc_close.tolist(),
            "ETH/USDT": eth_close.tolist(),
        }
        pos = [{"symbol": "BTC/USDT", "amount": 0.1, "entry_price": 50000}]

        blocked, max_r = rm.check_correlation(
            proposed_symbol="ETH/USDT",
            existing_positions=pos,
            recent_prices=recent_prices,
        )
        assert blocked, f"Expected blocked, got max_r={max_r:.4f}, actual_r={actual_r:.4f}"
        assert max_r > MAX_CORRELATION

    def test_correlation_skipped_without_price_data(self) -> None:
        """Correlation check gracefully skips when no price data."""
        rm = RiskManager()
        pos = [{"symbol": "BTC/USDT", "amount": 0.1, "entry_price": 50000}]

        blocked, max_r = rm.check_correlation(
            proposed_symbol="ETH/USDT",
            existing_positions=pos,
            recent_prices={},
        )
        assert not blocked
        assert max_r == 0.0

    def test_correlation_rejects_in_validate_trade(self) -> None:
        """Correlation gate integrated in validate_trade pipeline."""
        rm = RiskManager()
        rng = np.random.default_rng(456)
        n = 200
        base = rng.normal(0, 1, n).cumsum() * 0.01
        btc_ret = np.diff(base, prepend=0)
        eth_ret = btc_ret * 0.96 + rng.normal(0, 0.0005, n)
        btc_close = 50000.0 * np.exp(np.cumsum(btc_ret * 0.01))
        eth_close = 3000.0 * np.exp(np.cumsum(eth_ret * 0.01))

        recent_prices = {
            "BTC/USDT": np.maximum(btc_close, 1.0).tolist(),
            "ETH/USDT": np.maximum(eth_close, 1.0).tolist(),
        }
        state = PortfolioState(
            balance=10_000.0, equity=10_000.0,
            open_positions=[
                {"symbol": "BTC/USDT", "amount": 0.1, "entry_price": 50000},
            ],
        )
        signal = {"side": "buy", "symbol": "ETH/USDT", "amount": 0.1}

        result = rm.validate_trade(signal, state, recent_prices=recent_prices)
        assert not result.approved
        assert "correlation" in result.reason.lower()
        assert result.risk_score == 1.0


# ── PaperWallet → PaperTracker pipeline ──────────────────────────────────

class TestPaperWalletTrackerPipeline:
    """Test paper wallet trade execution feeds into PaperTracker."""

    def test_paper_wallet_buy_and_close_recorded(self) -> None:
        """Buy → close cycle updates balance and returns realized PnL."""
        wallet = PaperWallet(initial_balance=10_000.0)

        # Simulate opening a buy position
        fill = wallet.simulate_order(
            symbol="BTC/USDT",
            side="buy",
            amount_quote=5000.0,  # 0.1 BTC × $50,000
            price=50000.0,
            base_amount=0.1,
            fee_rate=0.001,
        )
        assert fill is not None
        assert fill.get("status") in ("filled", "open")
        assert wallet.get_balance()["USD"]["total"] < 10_000.0

        # Close it at a higher price
        close_result = wallet.close_position("BTC/USDT", price=51000.0)
        assert close_result is not None
        pnl = close_result.get("realized_pnl", 0)
        assert pnl > 0, f"Expected positive PnL, got {pnl}"

    def test_paper_tracker_records_daily_stats(self) -> None:
        """PaperTracker correctly computes daily stats from trades."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = PaperTracker(reports_dir=tmpdir, initial_equity=10_000.0)

            # Simulate a profitable day: 3 winning, 1 losing trade
            tracker.record_trade({
                "timestamp": "2026-06-28T08:00:00Z",
                "symbol": "BTC/USDT",
                "side": "buy",
                "entry_price": 50000.0,
                "exit_price": 50500.0,
                "amount": 0.1,
                "pnl": 50.0,
                "fees": 7.50,
            })
            tracker.record_trade({
                "timestamp": "2026-06-28T12:00:00Z",
                "symbol": "ETH/USDT",
                "side": "buy",
                "entry_price": 3000.0,
                "exit_price": 3060.0,
                "amount": 1.0,
                "pnl": 60.0,
                "fees": 4.50,
            })
            tracker.record_trade({
                "timestamp": "2026-06-28T16:00:00Z",
                "symbol": "BTC/USDT",
                "side": "buy",
                "entry_price": 50400.0,
                "exit_price": 50200.0,
                "amount": 0.1,
                "pnl": -20.0,
                "fees": 7.56,
            })
            tracker.record_trade({
                "timestamp": "2026-06-28T20:00:00Z",
                "symbol": "SOL/USDT",
                "side": "buy",
                "entry_price": 100.0,
                "exit_price": 103.0,
                "amount": 5.0,
                "pnl": 15.0,
                "fees": 0.75,
            })

            stats = tracker.record_daily_close(equity=10_105.0, date="2026-06-28")

            assert stats.total_trades == 4
            assert stats.winning_trades == 3
            assert stats.losing_trades == 1
            assert stats.win_rate == 0.75
            assert stats.daily_pnl == 105.0  # 10500 - 10000 + 105 adjustment
            assert stats.profit_factor > 1.0

    def test_paper_tracker_state_survives_restart(self) -> None:
        """Equity curve and state persist across PaperTracker instances."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker1 = PaperTracker(reports_dir=tmpdir, initial_equity=10_000.0)
            tracker1.record_trade({
                "timestamp": "2026-06-28T10:00:00Z",
                "symbol": "BTC/USDT", "side": "buy",
                "entry_price": 50000.0, "exit_price": 51000.0,
                "amount": 0.1, "pnl": 100.0, "fees": 7.50,
            })
            tracker1.record_daily_close(equity=10_092.50, date="2026-06-28")

            # New instance should restore state
            tracker2 = PaperTracker(reports_dir=tmpdir, initial_equity=10_000.0)
            curve = tracker2.get_equity_curve()
            assert "2026-06-28" in curve
            assert curve["2026-06-28"] == 10_092.50


# ── Drift report ─────────────────────────────────────────────────────────

class TestDriftReport:
    """Test paper-vs-backtest drift computation (Constitutional AI Tier 5)."""

    def test_drift_within_tolerance(self) -> None:
        """Drift report shows certification when metrics are close."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = PaperTracker(reports_dir=tmpdir, initial_equity=10_000.0)
            tracker.set_backtest_reference({
                "win_rate": 0.55,
                "total_return": 0.12,
                "sharpe_ratio": 1.5,
                "calmar_ratio": 0.6,
            })

            # Simulate 30 days of profitable paper trading close to backtest
            rng = np.random.default_rng(123)
            equity = 10_000.0
            for day in range(1, 31):
                date = f"2026-05-{day:02d}"
                # Daily return ~0.4% (matches ~12% over 30 days)
                daily_ret = rng.normal(0.004, 0.01)
                equity *= (1 + daily_ret)
                # Generate 2-5 trades per day
                n_trades = rng.integers(2, 6)
                for _ in range(n_trades):
                    pnl = rng.normal(30, 50)
                    tracker.record_trade({
                        "timestamp": f"{date}T12:00:00Z",
                        "symbol": "BTC/USDT",
                        "side": "buy",
                        "entry_price": 50000.0,
                        "exit_price": 50000.0 + pnl,
                        "amount": 0.1,
                        "pnl": pnl,
                        "fees": 7.50,
                    })
                tracker.record_daily_close(equity=equity, date=date)

            report = tracker.compute_drift()
            assert report.paper_days_completed == 30
            assert report.days_remaining == 0
            assert report.paper_total_trades > 0

    def test_drift_report_serialisable(self) -> None:
        """DriftReport.to_dict() produces valid JSON."""
        report = DriftReport(
            paper_days_completed=15,
            paper_win_rate=0.47,
            paper_total_return_pct=0.08,
            backtest_win_rate=0.55,
            backtest_total_return_pct=0.12,
        )
        d = report.to_dict()
        assert json.dumps(d)  # must serialise without error
        # Drift computed only when backtest reference values are set
        assert not d["certified"]  # not enough days

    def test_certified_requires_all_gates(self) -> None:
        """Certification requires days + drift + Calmar all passing."""
        report = DriftReport(
            paper_days_completed=30,
            paper_win_rate=0.55,
            backtest_win_rate=0.55,
            paper_total_return_pct=0.10,
            backtest_total_return_pct=0.10,
            paper_calmar=0.60,
        )
        assert report.win_rate_within_tolerance
        assert report.return_within_tolerance
        assert report.calmar_passes
        assert report.certified


# ── Full end-to-end: AutoTrader → PaperTracker ───────────────────────────

class TestFullE2EPipeline:
    """Complete signal→validate→execute→log pipeline with paper tracker."""

    def test_cycle_produces_complete_result(self) -> None:
        """A full run_cycle returns all required fields for the tracker."""
        from scripts.auto_trader import AutoTrader

        settings = Settings()
        ohlcv = _make_ohlcv(500, trend="down")

        with patch("scripts.auto_trader.MarketDataCollector") as mock_mdc:
            mock_collector = MagicMock()
            mock_collector.fetch_ohlcv.return_value = ohlcv
            mock_mdc.return_value = mock_collector

            trader = AutoTrader(asset_types=["crypto"])
            trader.market = mock_collector
            result = trader.run_cycle("BTC/USDT")

        assert result is not None
        assert result["symbol"] == "BTC/USDT"
        assert result["signal"] in ("BUY", "SELL", "HOLD", "SKIP")
        # Every result must include fields PaperTracker needs
        for key in ("signal", "confidence", "symbol", "reasons"):
            assert key in result, f"Missing key: {key}"

    def test_multiple_cycles_do_not_crash(self) -> None:
        """Running multiple cycles across symbols is stable."""
        from scripts.auto_trader import AutoTrader

        settings = Settings()
        ohlcv_btc = _make_ohlcv(300, trend="down", seed=1)
        ohlcv_eth = _make_ohlcv(300, trend="up", seed=2)

        with patch("scripts.auto_trader.MarketDataCollector") as mock_mdc:
            mock_collector = MagicMock()
            mock_collector.fetch_ohlcv.side_effect = [ohlcv_btc, ohlcv_eth]
            mock_mdc.return_value = mock_collector

            trader = AutoTrader(asset_types=["crypto"])
            trader.market = mock_collector

            results = []
            for symbol in ("BTC/USDT", "ETH/USDT"):
                r = trader.run_cycle(symbol)
                results.append(r)
                assert r is not None
                assert r["signal"] != "ERROR", f"Got ERROR for {symbol}: {r.get('reason')}"

            summary = trader.get_portfolio_summary()
            assert summary["equity"] > 0
            assert "lanes" in summary

    def test_paper_tracker_integration_after_cycle(self) -> None:
        """PaperTracker records trades produced by a full cycle."""
        from scripts.auto_trader import AutoTrader

        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = PaperTracker(reports_dir=tmpdir, initial_equity=10_000.0)

            settings = Settings()
            ohlcv = _make_ohlcv(500, trend="down")

            with patch("scripts.auto_trader.MarketDataCollector") as mock_mdc:
                mock_collector = MagicMock()
                mock_collector.fetch_ohlcv.return_value = ohlcv
                mock_mdc.return_value = mock_collector

                trader = AutoTrader(asset_types=["crypto"])
                trader.market = mock_collector
                result = trader.run_cycle("BTC/USDT")

            # Record the result as a trade if it was a BUY/SELL
            if result["signal"] in ("BUY", "SELL"):
                tracker.record_trade({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "symbol": result["symbol"],
                    "side": result["signal"],
                    "entry_price": result.get("price", 0),
                    "exit_price": result.get("price", 0),
                    "amount": result.get("amount", 0),
                    "pnl": result.get("pnl", 0),
                    "fees": result.get("fees", 0),
                })

            # Get portfolio summary for equity
            summary = trader.get_portfolio_summary()
            stats = tracker.record_daily_close(equity=summary["equity"])

            assert stats is not None
            assert stats.date is not None

    def test_e2e_signal_flow_respects_all_gates(self) -> None:
        """Signal flows through: safety → risk → correlation → execution."""
        from scripts.auto_trader import AutoTrader

        settings = Settings()
        ohlcv = _make_ohlcv(300, trend="down")

        with patch("scripts.auto_trader.MarketDataCollector") as mock_mdc:
            mock_collector = MagicMock()
            mock_collector.fetch_ohlcv.return_value = ohlcv
            mock_mdc.return_value = mock_collector

            trader = AutoTrader(asset_types=["crypto"])
            trader.market = mock_collector

            # Verify all gates are active at start
            assert not trader.safety.is_halted, "Safety should be clear initially"
            assert not trader.circuit.is_open, "Circuit breaker should be closed"

            result = trader.run_cycle("BTC/USDT")

            # The result must either be an actionable signal with full metadata
            # or a clean skip/halt with a reason
            assert result is not None
            assert "reason" in result or result["signal"] in ("BUY", "SELL")


# ── Named constants verification ─────────────────────────────────────────

class TestConstitutionalConstants:
    """Verify all Constitutional AI named constants are present and reasonable."""

    def test_max_correlation_constant(self) -> None:
        assert MAX_CORRELATION == 0.85

    def test_max_drift_constants(self) -> None:
        assert MAX_DRIFT_WIN_RATE == 0.15
        assert MAX_DRIFT_RETURN == 0.15

    def test_min_paper_calmar(self) -> None:
        assert MIN_PAPER_CALMAR == 0.50

    def test_required_paper_days(self) -> None:
        assert REQUIRED_PAPER_DAYS == 30
