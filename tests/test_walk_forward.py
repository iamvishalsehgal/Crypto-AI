"""Tests for WalkForwardValidator with embargo support."""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

import numpy as np
import pandas as pd

from omnitrade.config.settings import Settings
from omnitrade.backtesting.walk_forward import WalkForwardValidator, WindowResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_data(n: int = 200, seed: int = 42) -> pd.DataFrame:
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


def _noop_trainer(train_data: pd.DataFrame, test_data: pd.DataFrame) -> dict:
    return {
        "return": 0.05,
        "sharpe": 1.2,
        "in_sample_return": 0.10,
        "in_sample_sharpe": 2.0,
    }


# ---------------------------------------------------------------------------
# WalkForwardValidator tests
# ---------------------------------------------------------------------------

def test_create_windows_produces_correct_count():
    data = _make_data(200)
    windows = WalkForwardValidator._create_windows(data, n_windows=5, train_ratio=0.8)
    assert len(windows) == 5


def test_create_windows_returns_tuples():
    data = _make_data(100)
    windows = WalkForwardValidator._create_windows(data, n_windows=2, train_ratio=0.8)
    for w in windows:
        assert len(w) == 6, f"Expected 6-tuple (train_start, end, test_start, end, embargo_start, end), got {len(w)}"
        train_start, train_end, test_start, test_end, embargo_start, embargo_end = w
        assert train_start <= train_end
        assert test_start <= test_end


def test_create_windows_with_embargo_adds_gap():
    data = _make_data(200)
    # without embargo: test_start immediately follows train_end
    windows_no_embargo = WalkForwardValidator._create_windows(data, n_windows=2, train_ratio=0.8, embargo_periods=0)
    windows_with_embargo = WalkForwardValidator._create_windows(data, n_windows=2, train_ratio=0.8, embargo_periods=5)

    _, _, test_start_no_embargo, _, _, _ = windows_no_embargo[0]
    _, _, test_start_with_embargo, _, _, _ = windows_with_embargo[0]
    # With embargo, test_start should be later (skipping the gap)
    assert test_start_with_embargo > test_start_no_embargo


def test_empty_data_returns_empty_results():
    validator = WalkForwardValidator(Settings(), n_windows=3)
    results = validator.validate(_noop_trainer, pd.DataFrame())
    assert results == []


def test_validate_returns_window_results():
    validator = WalkForwardValidator(Settings(), n_windows=3)
    data = _make_data(150)
    results = validator.validate(_noop_trainer, data, embargo_periods=3)
    assert len(results) > 0
    for wr in results:
        assert isinstance(wr, WindowResult)
        assert wr.window_id >= 0
        assert wr.train_size > 0
        assert wr.test_size > 0


def test_aggregate_results_has_embargo_field():
    agg = WalkForwardValidator(Settings()).aggregate_results([], embargo_periods=5)
    assert "embargo_periods" in agg
    assert agg["embargo_periods"] == 5


def test_aggregate_results_computes_stats():
    results = [
        WindowResult(window_id=0, train_start=pd.Timestamp("2024-01-01"), train_end=pd.Timestamp("2024-03-01"),
                     test_start=pd.Timestamp("2024-03-08"), test_end=pd.Timestamp("2024-04-01"),
                     train_size=60, test_size=24,
                     embargo_start=pd.Timestamp("2024-03-02"), embargo_end=pd.Timestamp("2024-03-07"),
                     out_sample_return=0.10, out_sample_sharpe=1.5, in_sample_return=0.15, in_sample_sharpe=2.0),
        WindowResult(window_id=1, train_start=pd.Timestamp("2024-04-02"), train_end=pd.Timestamp("2024-06-01"),
                     test_start=pd.Timestamp("2024-06-08"), test_end=pd.Timestamp("2024-07-01"),
                     train_size=61, test_size=23,
                     embargo_start=pd.Timestamp("2024-06-02"), embargo_end=pd.Timestamp("2024-06-07"),
                     out_sample_return=-0.05, out_sample_sharpe=-0.8, in_sample_return=0.08, in_sample_sharpe=1.2),
    ]
    agg = WalkForwardValidator(Settings()).aggregate_results(results)
    assert agg["n_windows"] == 2
    assert agg["consistency_score"] == 0.5  # 1 profitable out of 2
    assert agg["n_profitable_windows"] == 1


def test_is_consistent_majority():
    results = [
        WindowResult(window_id=0, train_start=None, train_end=None,
                     test_start=None, test_end=None, train_size=10, test_size=10,
                     out_sample_return=0.10, out_sample_sharpe=1.0, in_sample_return=0.12),
        WindowResult(window_id=1, train_start=None, train_end=None,
                     test_start=None, test_end=None, train_size=10, test_size=10,
                     out_sample_return=0.05, out_sample_sharpe=0.5, in_sample_return=0.08),
        WindowResult(window_id=2, train_start=None, train_end=None,
                     test_start=None, test_end=None, train_size=10, test_size=10,
                     out_sample_return=-0.01, out_sample_sharpe=-0.2, in_sample_return=0.02),
    ]
    assert WalkForwardValidator(Settings()).is_consistent(results)  # 2/3 profitable


def test_is_consistent_empty():
    assert not WalkForwardValidator(Settings()).is_consistent([])


def test_window_result_embargo_defaults_none():
    wr = WindowResult(window_id=0, train_start=None, train_end=None,
                      test_start=None, test_end=None,
                      train_size=0, test_size=0)
    assert wr.embargo_start is None
    assert wr.embargo_end is None


def test_n_windows_validation():
    try:
        WalkForwardValidator(Settings(), n_windows=0)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


if __name__ == "__main__":
    tests = [
        ("create_windows_count", test_create_windows_produces_correct_count),
        ("create_windows_tuples", test_create_windows_returns_tuples),
        ("embargo_adds_gap", test_create_windows_with_embargo_adds_gap),
        ("empty_data", test_empty_data_returns_empty_results),
        ("validate_returns_results", test_validate_returns_window_results),
        ("aggregate_embargo_field", test_aggregate_results_has_embargo_field),
        ("aggregate_stats", test_aggregate_results_computes_stats),
        ("consistent_majority", test_is_consistent_majority),
        ("consistent_empty", test_is_consistent_empty),
        ("embargo_defaults_none", test_window_result_embargo_defaults_none),
        ("n_windows_validation", test_n_windows_validation),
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
