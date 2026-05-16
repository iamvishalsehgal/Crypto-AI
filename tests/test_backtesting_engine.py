"""Tests for BacktestEngine including Monte Carlo simulation."""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

import numpy as np
import pandas as pd

from omnitrade.config.settings import Settings
from omnitrade.backtesting.engine import BacktestEngine, BacktestResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ohlcv(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    trend = np.linspace(100, 150, n)
    noise = rng.normal(0, 2, n)
    close = trend + noise
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "open": close - 1,
        "high": close + 2,
        "low": close - 2,
        "close": close,
        "volume": np.ones(n) * 1000,
    }, index=dates)


def _trend_strategy(data: pd.DataFrame, idx: int) -> dict | None:
    """Buy if price above 10-day SMA, sell otherwise."""
    if idx < 20:
        return None
    price = float(data["close"].iloc[idx])
    sma = float(data["close"].iloc[max(0, idx - 10): idx + 1].mean())
    if price > sma:
        return {"side": "buy", "amount": 1000.0}
    elif price < sma * 0.95:
        return {"side": "close"}
    return None


# ---------------------------------------------------------------------------
# BacktestEngine tests
# ---------------------------------------------------------------------------

def test_empty_data_returns_zero_result():
    engine = BacktestEngine(Settings())
    result = engine.run(_trend_strategy, pd.DataFrame())
    assert result.total_trades == 0
    assert result.total_return == 0.0
    assert result.sharpe_ratio == 0.0


def test_run_produces_trades():
    engine = BacktestEngine(Settings(), initial_balance=10_000.0)
    data = _make_ohlcv(200)
    result = engine.run(_trend_strategy, data)
    assert result.total_trades > 0, f"Expected trades, got {result.total_trades}"
    assert len(result.equity_curve) == len(data)
    assert result.equity_curve.iloc[0] == 10_000.0  # starts at initial balance


def test_run_produces_sensible_metrics():
    engine = BacktestEngine(Settings(), initial_balance=10_000.0)
    data = _make_ohlcv(200)
    result = engine.run(_trend_strategy, data)
    assert -1.0 <= result.total_return <= 10.0  # sensible range
    assert 0.0 <= result.win_rate <= 1.0
    assert result.max_drawdown >= 0.0
    assert result.calmar_ratio >= 0.0


def test_backtest_result_fields():
    result = BacktestResult(
        total_return=0.15,
        sharpe_ratio=1.2,
        max_drawdown=0.10,
        win_rate=0.65,
        total_trades=42,
        avg_trade_return=3.57,
        profit_factor=2.1,
        calmar_ratio=1.5,
    )
    assert result.monte_carlo is None  # default


def test_reset_clears_state():
    engine = BacktestEngine(Settings(), initial_balance=10_000.0)
    data = _make_ohlcv(100)
    engine.run(_trend_strategy, data)
    # internal state should be reset after run (via _reset at start)
    engine._reset()
    assert engine._balance == 10_000.0
    assert engine._position == 0.0
    assert len(engine._trades) == 0


def test_sharpe_calculation():
    returns = pd.Series([0.01, -0.005, 0.02, -0.01, 0.015, 0.005, -0.002, 0.008])
    sharpe = BacktestEngine._calculate_sharpe(returns, periods_per_year=365)
    assert isinstance(sharpe, float)
    assert sharpe > 0  # positive mean


def test_max_drawdown():
    equity = pd.Series([100, 105, 95, 90, 100, 110, 108, 120])
    dd = BacktestEngine._calculate_max_drawdown(equity)
    assert 0.0 < dd < 1.0
    # trough at index 3 (90), peak before was 105 → dd = (90-105)/105 ≈ 0.143
    assert abs(dd - 0.142857) < 0.01


def test_profit_factor():
    from omnitrade.backtesting.engine import Trade
    trades = [
        Trade(pd.Timestamp("2024-01-02"), "buy", 100, 100, 1, 1, 0, 10000),
        Trade(pd.Timestamp("2024-01-03"), "sell", 110, 110, 1, 1, 10, 10100),
        Trade(pd.Timestamp("2024-01-04"), "buy", 100, 100, 1, 1, 0, 10000),
        Trade(pd.Timestamp("2024-01-05"), "sell", 90, 90, 1, 1, -10, 9900),
    ]
    pf = BacktestEngine._calculate_profit_factor(trades)
    assert pf == 1.0  # 10 / 10


def test_empty_profit_factor():
    pf = BacktestEngine._calculate_profit_factor([])
    assert pf == 0.0


def test_apply_fees_buy_slippage():
    engine = BacktestEngine(Settings(), initial_balance=10_000.0)
    adjusted = engine._apply_fees_and_slippage(100.0, "buy")
    assert adjusted > 100.0  # buy slippage raises price


def test_apply_fees_sell_slippage():
    engine = BacktestEngine(Settings(), initial_balance=10_000.0)
    adjusted = engine._apply_fees_and_slippage(100.0, "sell")
    assert adjusted < 100.0  # sell slippage lowers price


# ---------------------------------------------------------------------------
# Monte Carlo tests
# ---------------------------------------------------------------------------

def test_monte_carlo_has_required_fields():
    engine = BacktestEngine(Settings(), initial_balance=10_000.0)
    data = _make_ohlcv(100)
    result = engine.run_monte_carlo(_trend_strategy, data, n_simulations=50, noise_std=0.01)
    mc = result.monte_carlo
    assert mc is not None
    for key in ("prob_profit", "var_95", "cvar_95", "expected_return", "return_std", "sim_returns", "sim_sharpes"):
        assert key in mc, f"Missing key: {key}"


def test_monte_carlo_prob_profit_in_range():
    engine = BacktestEngine(Settings(), initial_balance=10_000.0)
    data = _make_ohlcv(100)
    result = engine.run_monte_carlo(_trend_strategy, data, n_simulations=50, noise_std=0.01)
    pp = result.monte_carlo["prob_profit"]
    assert 0.0 <= pp <= 1.0


def test_monte_carlo_sim_count_matches():
    n_sims = 51
    engine = BacktestEngine(Settings(), initial_balance=10_000.0)
    data = _make_ohlcv(100)
    result = engine.run_monte_carlo(_trend_strategy, data, n_simulations=n_sims, noise_std=0.01)
    assert len(result.monte_carlo["sim_returns"]) == n_sims
    assert len(result.monte_carlo["sim_sharpes"]) == n_sims


def test_monte_carlo_var_cvar_relationship():
    engine = BacktestEngine(Settings(), initial_balance=10_000.0)
    data = _make_ohlcv(100)
    result = engine.run_monte_carlo(_trend_strategy, data, n_simulations=100, noise_std=0.01)
    mc = result.monte_carlo
    assert mc["cvar_95"] <= mc["var_95"]


if __name__ == "__main__":
    tests = [
        ("empty_data", test_empty_data_returns_zero_result),
        ("produces_trades", test_run_produces_trades),
        ("sensible_metrics", test_run_produces_sensible_metrics),
        ("backtest_result_fields", test_backtest_result_fields),
        ("reset", test_reset_clears_state),
        ("sharpe", test_sharpe_calculation),
        ("max_drawdown", test_max_drawdown),
        ("profit_factor", test_profit_factor),
        ("empty_profit_factor", test_empty_profit_factor),
        ("buy_slippage", test_apply_fees_buy_slippage),
        ("sell_slippage", test_apply_fees_sell_slippage),
        ("mc_fields", test_monte_carlo_has_required_fields),
        ("mc_prob_range", test_monte_carlo_prob_profit_in_range),
        ("mc_sim_count", test_monte_carlo_sim_count_matches),
        ("mc_var_cvar", test_monte_carlo_var_cvar_relationship),
    ]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS {name}")
            passed += 1
        except Exception as exc:
            print(f"  FAIL {name}: {exc}")
    print(f"\n{passed}/{len(tests)} passed")
    sys.exit(0 if passed == len(tests) else 1)
