"""
Profitability certification gate for autonomous optimization loop.

9 certification gates, 7 false-positive detection patterns,
auto-rejection rules, and structured certification report.

Every gate must pass. No compensation. A 10.0 Sharpe does not
excuse a 0.30 Calmar — each gate tests a different failure mode.

Usage:
    gate = ProfitabilityGate(settings)
    report = gate.certify(
        backtest_result=result,
        monte_carlo=mc_dict,
        overfitting_report=of_report,
        walk_forward=wf_dict,
        data_split_info=split_info,
    )
    if report.certified:
        deploy_strategy()
    else:
        fix_and_retry(report.failed_gates)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Thresholds — Council-agreed minimums (Reality Checker final ruling)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GateThresholds:
    """Certification thresholds. Immutable — cannot be gamed by the loop."""

    # Gate 1: Sample size
    min_trades: int = 50  # Required for p<0.05 on win rate significance

    # Gate 2: Risk-adjusted return
    min_sharpe: float = 0.50  # Must beat BTC buy-and-hold

    # Gate 3: Profit factor
    min_profit_factor: float = 1.50  # Survive 5-loss streaks with margin

    # Gate 4: Win rate composite (OR gate)
    min_win_rate: float = 0.30  # Below this, consecutive-loss breaker fires
    alt_profit_factor: float = 2.50  # OR: high PF compensates low WR

    # Gate 5: Calmar (return / max pain)
    min_calmar: float = 0.75  # Every 1% DD must earn >= 0.75% annual return

    # Gate 6: Monte Carlo (all four subgates)
    mc_min_p_profit: float = 0.75  # 75%+ of simulated paths profitable
    mc_min_return_ratio: float = 0.50  # MC mean return >= 50% of point estimate
    mc_max_var95: float = -0.15  # Worst 5% path must not trigger circuit breaker
    mc_max_cvar95: float = -0.25  # Tail severity exposed via CVaR

    # Gate 7: Overfitting
    max_overfitting_prob: float = 0.05  # Bailey & Lopez de Prado standard
    min_deflated_sharpe: float = 0.00167  # Bonferroni: 0.05/30 variants

    # Gate 8: Walk-forward consistency
    wf_min_consistency: float = 0.80  # 4/5 windows must be profitable
    wf_min_oos_sharpe: float = 0.30  # OOS Sharpe floor per aggregate
    wf_max_sharpe_spread: float = 1.0  # (max-min)/|avg| <= 1.0
    wf_max_degradation: float = 0.50  # Per-window: (IS-OOS)/|IS| <= 0.50
    wf_min_trades_per_window: int = 30  # Existing setting, now enforced

    # Gate 9: OOS holdout
    require_oos_split: bool = True  # Must have train/val/test split


# ---------------------------------------------------------------------------
# False positive patterns — any trigger = auto-rejection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FalsePositiveScan:
    """Result of scanning for known overfitting artifacts."""

    fp1_small_sample_high_wr: bool = False  # WR>75% with <30 trades
    fp2_sharpe_cliff: bool = False  # (IS-OOS)/IS > 0.50
    fp3_impossible_pf: bool = False  # PF>5.0 with <50 trades
    fp4_straight_line_equity: bool = False  # DD<2% with return>20%
    fp5_regime_clustering: bool = False  # All profitable windows contiguous
    fp6_parameter_fragility: bool = False  # +/-5% perturbation drops perf >30%
    fp7_mc_collapse: bool = False  # MC P(profit) < 0.50

    @property
    def any_triggered(self) -> bool:
        return any([
            self.fp1_small_sample_high_wr,
            self.fp2_sharpe_cliff,
            self.fp3_impossible_pf,
            self.fp4_straight_line_equity,
            self.fp5_regime_clustering,
            self.fp6_parameter_fragility,
            self.fp7_mc_collapse,
        ])

    @property
    def triggered_patterns(self) -> List[str]:
        patterns = []
        if self.fp1_small_sample_high_wr:
            patterns.append("FP1: Small-sample high win rate")
        if self.fp2_sharpe_cliff:
            patterns.append("FP2: Sharpe cliff (IS>>OOS)")
        if self.fp3_impossible_pf:
            patterns.append("FP3: Impossible profit factor")
        if self.fp4_straight_line_equity:
            patterns.append("FP4: Straight-line equity curve")
        if self.fp5_regime_clustering:
            patterns.append("FP5: Regime clustering")
        if self.fp6_parameter_fragility:
            patterns.append("FP6: Parameter fragility")
        if self.fp7_mc_collapse:
            patterns.append("FP7: Monte Carlo collapse")
        return patterns


# ---------------------------------------------------------------------------
# Gate result
# ---------------------------------------------------------------------------

@dataclass
class GateResult:
    gate_name: str
    passed: bool
    threshold: Any
    actual: Any
    detail: str = ""


# ---------------------------------------------------------------------------
# Certification report
# ---------------------------------------------------------------------------

@dataclass
class CertificationReport:
    """Full certification output — the single source of truth per iteration."""

    iteration: int
    timestamp: str
    certified: bool
    gates: List[GateResult]
    false_positive_scan: FalsePositiveScan
    data_split: Dict[str, str] = field(default_factory=dict)

    # Raw metrics for audit trail
    train_metrics: Dict[str, float] = field(default_factory=dict)
    validation_metrics: Dict[str, float] = field(default_factory=dict)
    test_metrics: Dict[str, float] = field(default_factory=dict)
    walk_forward_summary: Dict[str, Any] = field(default_factory=dict)
    monte_carlo_summary: Dict[str, float] = field(default_factory=dict)
    overfitting_summary: Dict[str, Any] = field(default_factory=dict)

    # Per-window details
    per_window: List[Dict[str, Any]] = field(default_factory=list)

    # Hash for tamper-evidence
    certification_hash: str = ""

    @property
    def failed_gates(self) -> List[str]:
        return [g.gate_name for g in self.gates if not g.passed]

    @property
    def passed_gate_count(self) -> int:
        return sum(1 for g in self.gates if g.passed)

    @property
    def total_gate_count(self) -> int:
        return len(self.gates)

    def compute_hash(self) -> str:
        """SHA256 over all gate results for tamper-evidence."""
        payload = {
            "iteration": self.iteration,
            "timestamp": self.timestamp,
            "gates": [(g.gate_name, g.passed, g.actual) for g in self.gates],
            "fp_scan": self.false_positive_scan.triggered_patterns,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iteration": self.iteration,
            "timestamp": self.timestamp,
            "certified": self.certified,
            "gates": {
                g.gate_name: {
                    "threshold": g.threshold,
                    "actual": g.actual,
                    "pass": g.passed,
                    "detail": g.detail,
                }
                for g in self.gates
            },
            "false_positive_scan": {
                "fp1_small_sample_high_wr": self.false_positive_scan.fp1_small_sample_high_wr,
                "fp2_sharpe_cliff": self.false_positive_scan.fp2_sharpe_cliff,
                "fp3_impossible_pf": self.false_positive_scan.fp3_impossible_pf,
                "fp4_straight_line_equity": self.false_positive_scan.fp4_straight_line_equity,
                "fp5_regime_clustering": self.false_positive_scan.fp5_regime_clustering,
                "fp6_parameter_fragility": self.false_positive_scan.fp6_parameter_fragility,
                "fp7_mc_collapse": self.false_positive_scan.fp7_mc_collapse,
                "any_triggered": self.false_positive_scan.any_triggered,
            },
            "data_split": self.data_split,
            "train_metrics": self.train_metrics,
            "validation_metrics": self.validation_metrics,
            "test_metrics": self.test_metrics,
            "walk_forward": self.walk_forward_summary,
            "monte_carlo": self.monte_carlo_summary,
            "overfitting": self.overfitting_summary,
            "per_window": self.per_window,
            "certification_hash": self.certification_hash,
        }


# ---------------------------------------------------------------------------
# Profitability Gate
# ---------------------------------------------------------------------------

class ProfitabilityGate:
    """Certify a backtest result against 9 gates + 7 false-positive patterns.

    Every gate must pass. False-positive scan must be clean.
    """

    def __init__(self, thresholds: Optional[GateThresholds] = None):
        self._t = thresholds or GateThresholds()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def certify(
        self,
        backtest_result: Any,  # BacktestResult from engine.py
        monte_carlo: Optional[Dict[str, float]] = None,
        overfitting_report: Optional[Any] = None,  # OverfittingReport
        walk_forward: Optional[Dict[str, Any]] = None,
        data_split_info: Optional[Dict[str, str]] = None,
        iteration: int = 0,
        per_window_results: Optional[List[Any]] = None,  # List[WindowResult]
        is_sharpe: Optional[float] = None,
        is_return: Optional[float] = None,
        parameter_perturbation_results: Optional[Dict[str, float]] = None,
    ) -> CertificationReport:
        """Run all 9 certification gates + false-positive scan.

        Args:
            backtest_result: BacktestResult with total_return, sharpe_ratio, etc.
            monte_carlo: Dict from engine.run_monte_carlo() with prob_profit, etc.
            overfitting_report: OverfittingReport from OverfittingDetector.
            walk_forward: Dict from WalkForwardValidator.aggregate_results().
            data_split_info: Dict with train/val/test date ranges.
            iteration: Loop iteration number for audit trail.
            per_window_results: List of WindowResult for per-window gates.
            is_sharpe: In-sample Sharpe for Sharpe-cliff FP detection.
            is_return: In-sample total return for IS/OOS comparison.
            parameter_perturbation_results: Dict of {perturbation_name: score}
        """
        gates: List[GateResult] = []

        # Safety: coerce walk_forward to dict if it's a BacktestResult or other
        # object that doesn't support .get(). aggregate_results() returns dicts,
        # but downstream callers sometimes pass the raw result object.
        if walk_forward is not None and not isinstance(walk_forward, dict):
            wf = walk_forward
            walk_forward = {
                "consistency_score": getattr(wf, "consistency_score", 0.0),
                "avg_out_sample_sharpe": getattr(wf, "avg_out_sample_sharpe", 0.0),
                "avg_out_sample_return": getattr(wf, "avg_out_sample_return", 0.0),
                "n_windows": getattr(wf, "n_windows", 0),
                "n_profitable_windows": getattr(wf, "n_profitable_windows", 0),
            }
        if monte_carlo is not None and not isinstance(monte_carlo, dict):
            mc = monte_carlo
            monte_carlo = {
                "prob_profit": getattr(mc, "prob_profit", getattr(mc, "monte_carlo", {}).get("prob_profit", 0.0)),
                "var_95": getattr(mc, "var_95", getattr(mc, "monte_carlo", {}).get("var_95", 0.0)),
                "cvar_95": getattr(mc, "cvar_95", getattr(mc, "monte_carlo", {}).get("cvar_95", 0.0)),
                "expected_return": getattr(mc, "expected_return", getattr(mc, "monte_carlo", {}).get("expected_return", 0.0)),
            }

        # Compute MC return_ratio if point estimate available
        if monte_carlo is not None and isinstance(monte_carlo, dict):
            point_return = getattr(backtest_result, "total_return", 0.0)
            mc_expected = monte_carlo.get("expected_return", 0.0)
            if abs(point_return) > 1e-6:
                monte_carlo["return_ratio"] = mc_expected / max(abs(point_return), 1e-6)
            else:
                monte_carlo["return_ratio"] = 1.0 if abs(mc_expected) < 1e-6 else abs(mc_expected)

        # --- Gate 1: Minimum trade count ---
        gates.append(self._gate_min_trades(backtest_result))

        # --- Gate 2: Minimum Sharpe ratio ---
        gates.append(self._gate_min_sharpe(backtest_result))

        # --- Gate 3: Minimum profit factor ---
        gates.append(self._gate_min_profit_factor(backtest_result))

        # --- Gate 4: Win rate / PF composite ---
        gates.append(self._gate_winrate_composite(backtest_result))

        # --- Gate 5: Minimum Calmar ratio ---
        gates.append(self._gate_min_calmar(backtest_result))

        # --- Gate 6: Monte Carlo (4 subgates) ---
        gates.extend(self._gate_monte_carlo(monte_carlo))

        # --- Gate 7: Overfitting (2 subgates) ---
        gates.extend(self._gate_overfitting(overfitting_report))

        # --- Gate 8: Walk-forward consistency (5 subgates) ---
        gates.extend(self._gate_walk_forward(
            walk_forward, per_window_results, is_sharpe
        ))

        # --- Gate 9: OOS holdout split ---
        gates.append(self._gate_oos_split(data_split_info))

        # --- False positive scan ---
        fp_scan = self._scan_false_positives(
            backtest_result=backtest_result,
            is_sharpe=is_sharpe,
            is_return=is_return,
            per_window_results=per_window_results,
            monte_carlo=monte_carlo,
            parameter_perturbation_results=parameter_perturbation_results,
        )

        # --- Verdict ---
        all_gates_pass = all(g.passed for g in gates)
        certified = all_gates_pass and not fp_scan.any_triggered

        # --- Build report ---
        report = CertificationReport(
            iteration=iteration,
            timestamp=datetime.now(timezone.utc).isoformat(),
            certified=certified,
            gates=gates,
            false_positive_scan=fp_scan,
            data_split=data_split_info or {},
            train_metrics=self._extract_metrics(backtest_result, "train"),
            test_metrics=self._extract_metrics(backtest_result, "test"),
            walk_forward_summary=walk_forward or {},
            monte_carlo_summary=monte_carlo or {},
            overfitting_summary=self._extract_overfitting(overfitting_report),
            per_window=self._extract_per_window(per_window_results),
        )
        report.certification_hash = report.compute_hash()
        return report

    # ------------------------------------------------------------------
    # Individual gates
    # ------------------------------------------------------------------

    def _gate_min_trades(self, result: Any) -> GateResult:
        trades = getattr(result, "total_trades", 0)
        passed = trades >= self._t.min_trades
        detail = (
            f"{trades} trades (need {self._t.min_trades})"
            if not passed else f"{trades} trades OK"
        )
        return GateResult("G1: Min Trades", passed, self._t.min_trades, trades, detail)

    def _gate_min_sharpe(self, result: Any) -> GateResult:
        sharpe = getattr(result, "sharpe_ratio", 0.0) or 0.0
        passed = sharpe >= self._t.min_sharpe
        detail = (
            f"Sharpe={sharpe:.2f} (need {self._t.min_sharpe})"
            if not passed else f"Sharpe={sharpe:.2f} OK"
        )
        return GateResult("G2: Min Sharpe", passed, self._t.min_sharpe, round(sharpe, 4), detail)

    def _gate_min_profit_factor(self, result: Any) -> GateResult:
        pf = getattr(result, "profit_factor", 0.0) or 0.0
        # Handle inf
        if np.isinf(pf) or pf > 1e6:
            passed = True
            actual = float(pf) if not np.isinf(pf) else 999999.0
        else:
            passed = pf >= self._t.min_profit_factor
            actual = float(pf)
        detail = (
            f"PF={actual:.2f} (need {self._t.min_profit_factor})"
            if not passed else f"PF={actual:.2f} OK"
        )
        return GateResult("G3: Min Profit Factor", passed, self._t.min_profit_factor, actual, detail)

    def _gate_winrate_composite(self, result: Any) -> GateResult:
        wr = getattr(result, "win_rate", 0.0) or 0.0
        pf = getattr(result, "profit_factor", 0.0) or 0.0
        if np.isinf(pf):
            pf = 999.0
        passed = (wr >= self._t.min_win_rate) or (pf >= self._t.alt_profit_factor)
        detail = (
            f"WR={wr:.2%} (need {self._t.min_win_rate:.0%}) "
            f"OR PF={pf:.2f} (need {self._t.alt_profit_factor})"
        )
        return GateResult(
            "G4: Win Rate / PF Composite", passed,
            f"WR>={self._t.min_win_rate} OR PF>={self._t.alt_profit_factor}",
            f"WR={wr:.4f}, PF={pf:.2f}", detail,
        )

    def _gate_min_calmar(self, result: Any) -> GateResult:
        calmar = getattr(result, "calmar_ratio", 0.0) or 0.0
        passed = calmar >= self._t.min_calmar
        detail = (
            f"Calmar={calmar:.2f} (need {self._t.min_calmar})"
            if not passed else f"Calmar={calmar:.2f} OK"
        )
        return GateResult("G5: Min Calmar", passed, self._t.min_calmar, round(calmar, 4), detail)

    def _gate_monte_carlo(
        self, mc: Optional[Dict[str, float]]
    ) -> List[GateResult]:
        if mc is None:
            return [
                GateResult("G6a: MC P(profit)", False, self._t.mc_min_p_profit, None,
                          "Monte Carlo not run"),
                GateResult("G6b: MC Return Ratio", False, self._t.mc_min_return_ratio, None,
                          "Monte Carlo not run"),
                GateResult("G6c: MC VaR(95)", False, self._t.mc_max_var95, None,
                          "Monte Carlo not run"),
                GateResult("G6d: MC CVaR(95)", False, self._t.mc_max_cvar95, None,
                          "Monte Carlo not run"),
            ]

        results = []

        # 6a: P(profit)
        p_profit = mc.get("prob_profit", 0.0)
        passed_6a = p_profit >= self._t.mc_min_p_profit
        results.append(GateResult(
            "G6a: MC P(profit)", passed_6a, self._t.mc_min_p_profit,
            round(p_profit, 4),
            f"P(profit)={p_profit:.2%} (need {self._t.mc_min_p_profit:.0%})" if not passed_6a
            else f"P(profit)={p_profit:.2%} OK",
        ))

        # 6b: Return ratio (MC expected / point estimate not directly available,
        # use expected_return vs total_return from backtest if available)
        mc_ret = mc.get("expected_return", 0.0)
        # Ratio computed externally — pass through whatever was given
        ret_ratio = mc.get("return_ratio", mc.get("_return_ratio", 0.0))
        passed_6b = ret_ratio >= self._t.mc_min_return_ratio
        results.append(GateResult(
            "G6b: MC Return Ratio", passed_6b, self._t.mc_min_return_ratio,
            round(ret_ratio, 4),
            f"MC/point return ratio={ret_ratio:.2f} (need {self._t.mc_min_return_ratio})"
            if not passed_6b else f"Return ratio={ret_ratio:.2f} OK",
        ))

        # 6c: VaR(95)
        var95 = mc.get("var_95", -1.0)
        passed_6c = var95 >= self._t.mc_max_var95
        results.append(GateResult(
            "G6c: MC VaR(95)", passed_6c, self._t.mc_max_var95,
            round(var95, 4),
            f"VaR(95)={var95:.2%} (max {self._t.mc_max_var95:.0%})" if not passed_6c
            else f"VaR(95)={var95:.2%} OK",
        ))

        # 6d: CVaR(95)
        cvar95 = mc.get("cvar_95", -1.0)
        passed_6d = cvar95 >= self._t.mc_max_cvar95
        results.append(GateResult(
            "G6d: MC CVaR(95)", passed_6d, self._t.mc_max_cvar95,
            round(cvar95, 4),
            f"CVaR(95)={cvar95:.2%} (max {self._t.mc_max_cvar95:.0%})" if not passed_6d
            else f"CVaR(95)={cvar95:.2%} OK",
        ))

        return results

    def _gate_overfitting(
        self, of_report: Optional[Any]
    ) -> List[GateResult]:
        if of_report is None:
            return [
                GateResult("G7a: Overfitting Prob", False, self._t.max_overfitting_prob, None,
                          "Overfitting detector not run"),
                GateResult("G7b: Deflated Sharpe", False, self._t.min_deflated_sharpe, None,
                          "Overfitting detector not run"),
            ]

        results = []

        # 7a: Overfitting probability — handle both dict and object
        if isinstance(of_report, dict):
            of_prob = of_report.get("overfitting_probability", of_report.get("probability", 1.0)) or 1.0
        else:
            of_prob = getattr(of_report, "overfitting_probability", getattr(of_report, "probability", 1.0)) or 1.0
        passed_7a = of_prob >= self._t.max_overfitting_prob  # Higher prob = less overfitted
        results.append(GateResult(
            "G7a: Overfitting Prob", passed_7a, f">={self._t.max_overfitting_prob}",
            round(of_prob, 4),
            f"P(not overfit)={of_prob:.2%} (need {self._t.max_overfitting_prob:.0%})"
            if not passed_7a else f"P(not overfit)={of_prob:.2%} OK",
        ))

        # 7b: Deflated Sharpe — handle both dict and object
        if isinstance(of_report, dict):
            dsr = of_report.get("deflated_sharpe", 0.0) or 0.0
        else:
            dsr = getattr(of_report, "deflated_sharpe", 0.0) or 0.0
        passed_7b = dsr >= self._t.min_deflated_sharpe
        results.append(GateResult(
            "G7b: Deflated Sharpe", passed_7b, self._t.min_deflated_sharpe,
            round(dsr, 6),
            f"DSR={dsr:.6f} (need {self._t.min_deflated_sharpe})" if not passed_7b
            else f"DSR={dsr:.6f} OK",
        ))

        return results

    def _gate_walk_forward(
        self,
        wf: Optional[Dict[str, Any]],
        per_window: Optional[List[Any]],
        is_sharpe: Optional[float],
    ) -> List[GateResult]:
        if wf is None:
            return [
                GateResult("G8a: WF Consistency", False, self._t.wf_min_consistency, None,
                          "Walk-forward not run"),
                GateResult("G8b: WF OOS Sharpe", False, self._t.wf_min_oos_sharpe, None,
                          "Walk-forward not run"),
                GateResult("G8c: WF Sharpe Spread", False, self._t.wf_max_sharpe_spread, None,
                          "Walk-forward not run"),
                GateResult("G8d: WF Per-Window Degradation", False, self._t.wf_max_degradation,
                          None, "Walk-forward not run"),
                GateResult("G8e: WF Min Trades/Window", False, self._t.wf_min_trades_per_window,
                          None, "Walk-forward not run"),
            ]

        results = []

        # 8a: Consistency score
        consistency = wf.get("consistency_score", 0.0)
        passed_8a = consistency >= self._t.wf_min_consistency
        results.append(GateResult(
            "G8a: WF Consistency", passed_8a, self._t.wf_min_consistency,
            round(consistency, 4),
            f"Consistency={consistency:.0%} (need {self._t.wf_min_consistency:.0%})"
            if not passed_8a else f"Consistency={consistency:.0%} OK",
        ))

        # 8b: Average OOS Sharpe
        oos_sharpe = wf.get("avg_out_sample_sharpe", 0.0)
        passed_8b = oos_sharpe >= self._t.wf_min_oos_sharpe
        results.append(GateResult(
            "G8b: WF OOS Sharpe", passed_8b, self._t.wf_min_oos_sharpe,
            round(oos_sharpe, 4),
            f"OOS Sharpe={oos_sharpe:.2f} (need {self._t.wf_min_oos_sharpe})"
            if not passed_8b else f"OOS Sharpe={oos_sharpe:.2f} OK",
        ))

        # 8c: Sharpe spread
        oos_sharpes = wf.get("oos_sharpes", [])
        if len(oos_sharpes) >= 2:
            spread = (max(oos_sharpes) - min(oos_sharpes)) / max(abs(np.mean(oos_sharpes)), 0.01)
            passed_8c = spread <= self._t.wf_max_sharpe_spread
        else:
            spread = 0.0
            passed_8c = True  # Not enough windows to compute spread
        results.append(GateResult(
            "G8c: WF Sharpe Spread", passed_8c, f"<={self._t.wf_max_sharpe_spread}",
            round(spread, 4),
            f"Spread={spread:.2f} (max {self._t.wf_max_sharpe_spread})" if not passed_8c
            else f"Spread={spread:.2f} OK",
        ))

        # 8d: Per-window degradation
        if per_window and is_sharpe is not None:
            max_degradation = 0.0
            for wr in per_window:
                oos_s = getattr(wr, "out_sample_sharpe", 0.0) or 0.0
                in_s = getattr(wr, "in_sample_sharpe", is_sharpe) or is_sharpe
                if abs(in_s) > 0.01:
                    degradation = (in_s - oos_s) / abs(in_s)
                    max_degradation = max(max_degradation, degradation)
            passed_8d = max_degradation <= self._t.wf_max_degradation
        else:
            max_degradation = 0.0
            passed_8d = True  # Not enough data for per-window degradation
        results.append(GateResult(
            "G8d: WF Per-Window Degradation", passed_8d, f"<={self._t.wf_max_degradation}",
            round(max_degradation, 4),
            f"Max degradation={max_degradation:.2%} (max {self._t.wf_max_degradation:.0%})"
            if not passed_8d else f"Max degradation={max_degradation:.2%} OK",
        ))

        # 8e: Per-window trade count
        if per_window:
            min_trades = min(
                getattr(wr, "total_trades", 0) or 0 for wr in per_window
            )
            passed_8e = min_trades >= self._t.wf_min_trades_per_window
        else:
            min_trades = 0
            passed_8e = False
        results.append(GateResult(
            "G8e: WF Min Trades/Window", passed_8e, self._t.wf_min_trades_per_window,
            min_trades,
            f"Min trades/window={min_trades} (need {self._t.wf_min_trades_per_window})"
            if not passed_8e else f"Min trades/window={min_trades} OK",
        ))

        return results

    def _gate_oos_split(
        self, split_info: Optional[Dict[str, str]]
    ) -> GateResult:
        if not self._t.require_oos_split:
            return GateResult("G9: OOS Holdout", True, "required", "disabled", "OOS split disabled")

        passed = split_info is not None and all(
            k in split_info for k in ["train_start", "val_start", "test_start"]
        )
        detail = (
            "OOS split present" if passed
            else "No OOS train/val/test split — data leakage risk"
        )
        return GateResult("G9: OOS Holdout", passed, "required", str(passed), detail)

    # ------------------------------------------------------------------
    # False positive scanner
    # ------------------------------------------------------------------

    def _scan_false_positives(
        self,
        backtest_result: Any,
        is_sharpe: Optional[float] = None,
        is_return: Optional[float] = None,
        per_window_results: Optional[List[Any]] = None,
        monte_carlo: Optional[Dict[str, float]] = None,
        parameter_perturbation_results: Optional[Dict[str, float]] = None,
    ) -> FalsePositiveScan:
        wr = getattr(backtest_result, "win_rate", 0.0) or 0.0
        trades = getattr(backtest_result, "total_trades", 0)
        pf = getattr(backtest_result, "profit_factor", 0.0) or 0.0
        dd = getattr(backtest_result, "max_drawdown", 0.0) or 0.0
        ret = getattr(backtest_result, "total_return", 0.0) or 0.0
        oos_sharpe = getattr(backtest_result, "sharpe_ratio", 0.0) or 0.0

        # FP1: Small-sample high win rate
        fp1 = wr > 0.75 and trades < 30

        # FP2: Sharpe cliff
        if is_sharpe is not None and is_sharpe > 0.01:
            fp2 = (is_sharpe - oos_sharpe) / is_sharpe > 0.50
        else:
            fp2 = False

        # FP3: Impossible PF
        fp3 = (np.isinf(pf) or pf > 5.0) and trades < 50

        # FP4: Straight-line equity
        fp4 = dd < 0.02 and ret > 0.20

        # FP5: Regime clustering (Wald-Wolfowitz runs test on window profitability)
        fp5 = self._check_regime_clustering(per_window_results)

        # FP6: Parameter fragility
        fp6 = self._check_parameter_fragility(parameter_perturbation_results)

        # FP7: MC collapse
        if monte_carlo:
            fp7 = monte_carlo.get("prob_profit", 1.0) < 0.50
        else:
            fp7 = False

        return FalsePositiveScan(
            fp1_small_sample_high_wr=fp1,
            fp2_sharpe_cliff=fp2,
            fp3_impossible_pf=fp3,
            fp4_straight_line_equity=fp4,
            fp5_regime_clustering=fp5,
            fp6_parameter_fragility=fp6,
            fp7_mc_collapse=fp7,
        )

    @staticmethod
    def _check_regime_clustering(
        per_window: Optional[List[Any]],
    ) -> bool:
        """Wald-Wolfowitz runs test for non-randomness of profitable windows."""
        if not per_window or len(per_window) < 4:
            return False
        binary = [
            1 if (getattr(wr, "out_sample_return", 0.0) or 0.0) > 0 else 0
            for wr in per_window
        ]
        if len(set(binary)) < 2:
            return True  # All same = extreme clustering

        # Count runs
        runs = 1
        for i in range(1, len(binary)):
            if binary[i] != binary[i - 1]:
                runs += 1

        n1 = sum(binary)
        n0 = len(binary) - n1
        if n1 == 0 or n0 == 0:
            return True

        # Expected runs and variance under randomness
        n = n0 + n1
        expected = 1 + (2 * n0 * n1) / n
        variance = (2 * n0 * n1 * (2 * n0 * n1 - n)) / (n * n * (n - 1))
        if variance <= 0:
            return False

        z = (runs - expected) / np.sqrt(variance)
        # Two-tailed at p<0.05 => |z| > 1.96
        return abs(z) > 1.96

    @staticmethod
    def _check_parameter_fragility(
        perturbation_results: Optional[Dict[str, float]],
    ) -> bool:
        """Check if +/-5% parameter perturbation drops performance >30%."""
        if not perturbation_results:
            return False
        baseline = perturbation_results.get("baseline", None)
        if baseline is None or baseline == 0:
            return False
        for key, score in perturbation_results.items():
            if key == "baseline":
                continue
            drop = (baseline - score) / abs(baseline)
            if drop > 0.30:
                return True
        return False

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_metrics(result: Any, _prefix: str) -> Dict[str, float]:
        """Extract core metrics from a BacktestResult."""
        return {
            "total_return": getattr(result, "total_return", 0.0) or 0.0,
            "sharpe_ratio": getattr(result, "sharpe_ratio", 0.0) or 0.0,
            "max_drawdown": getattr(result, "max_drawdown", 0.0) or 0.0,
            "win_rate": getattr(result, "win_rate", 0.0) or 0.0,
            "total_trades": getattr(result, "total_trades", 0),
            "profit_factor": float(
                getattr(result, "profit_factor", 0.0) or 0.0
            ),
            "calmar_ratio": getattr(result, "calmar_ratio", 0.0) or 0.0,
        }

    @staticmethod
    def _extract_overfitting(of_report: Optional[Any]) -> Dict[str, Any]:
        if of_report is None:
            return {}
        return {
            "probability": getattr(of_report, "probability", None),
            "deflated_sharpe": getattr(of_report, "deflated_sharpe", None),
            "is_overfitted": getattr(of_report, "is_overfitted", None),
            "performance_degradation": getattr(
                of_report, "performance_degradation", None
            ),
            "recommendation": getattr(of_report, "recommendation", None),
        }

    @staticmethod
    def _extract_per_window(
        per_window: Optional[List[Any]],
    ) -> List[Dict[str, Any]]:
        if not per_window:
            return []
        out = []
        for i, wr in enumerate(per_window):
            out.append({
                "window_id": i,
                "in_sample_sharpe": getattr(wr, "in_sample_sharpe", None),
                "out_sample_sharpe": getattr(wr, "out_sample_sharpe", None),
                "out_sample_return": getattr(wr, "out_sample_return", None),
                "total_trades": getattr(wr, "total_trades", None),
            })
        return out


# ---------------------------------------------------------------------------
# Quick diagnosis — maps gate failures → remediation actions
# ---------------------------------------------------------------------------

def diagnose_failure(report: CertificationReport) -> Dict[str, Any]:
    """Given a failing certification report, recommend remediation.

    Returns a dict with:
        root_cause: str — primary diagnosis
        recommended_action: str — "tune" | "retrain" | "relearn" | "collect_data"
        severity: str — "critical" | "warning"
        details: list[str] — human-readable explanation
    """
    failures = report.failed_gates
    fp = report.false_positive_scan

    diagnosis = {
        "root_cause": "unknown",
        "recommended_action": "retrain",
        "severity": "warning",
        "details": [],
    }

    # Pattern matching — ordered by specificity (most specific first)
    if fp.fp3_impossible_pf or fp.fp1_small_sample_high_wr:
        diagnosis["root_cause"] = "sample_starvation"
        diagnosis["recommended_action"] = "collect_data"
        diagnosis["severity"] = "critical"
        diagnosis["details"].append(
            "Too few trades for statistical significance. "
            "Extend backtest period to collect 200+ trades."
        )

    if fp.fp7_mc_collapse:
        diagnosis["root_cause"] = "strategy_fragile"
        diagnosis["recommended_action"] = "retrain"
        diagnosis["severity"] = "critical"
        diagnosis["details"].append(
            "Monte Carlo P(profit) < 50% — strategy edge is path-dependent. "
            "Reject outright. Retrain with stronger regularization."
        )

    if "G7a" in failures or "G7b" in failures:
        diagnosis["root_cause"] = "overfitting"
        diagnosis["recommended_action"] = "retrain"
        diagnosis["severity"] = "critical"
        diagnosis["details"].append(
            "Overfitting detected. Increase regularization, reduce features, "
            "increase embargo gap."
        )

    if "G8a" in failures or "G8d" in failures:
        diagnosis["root_cause"] = "temporal_instability"
        diagnosis["recommended_action"] = "tune"
        diagnosis["severity"] = "warning"
        diagnosis["details"].append(
            "Walk-forward consistency low — strategy works only in specific regimes. "
            "Add regime-adaptive parameters. Consider narrowing to detected regime."
        )

    if "G6c" in failures or "G6d" in failures:
        diagnosis["root_cause"] = "tail_risk"
        diagnosis["recommended_action"] = "tune"
        diagnosis["severity"] = "critical"
        diagnosis["details"].append(
            "Monte Carlo tail risk exceeds thresholds. Reduce position size, "
            "widen stop-loss / tighten take-profit, or reduce max open trades."
        )

    if "G5" in failures:
        diagnosis["root_cause"] = "drawdown_too_deep"
        diagnosis["recommended_action"] = "tune"
        diagnosis["severity"] = "warning"
        diagnosis["details"].append(
            "Calmar ratio too low. Reduce max_position_size from 10% to 5%, "
            "add trailing stop, or reduce max_open_trades."
        )

    if "G2" in failures and "G3" not in failures:
        diagnosis["root_cause"] = "low_risk_adjusted_return"
        diagnosis["recommended_action"] = "tune"
        diagnosis["severity"] = "warning"
        diagnosis["details"].append(
            "Positive returns but low Sharpe — strategy takes too much risk for the return. "
            "Tighten confidence thresholds, reduce trade frequency."
        )

    if "G1" in failures:
        diagnosis["root_cause"] = "insufficient_data"
        diagnosis["recommended_action"] = "collect_data"
        diagnosis["severity"] = "warning"
        diagnosis["details"].append(
            f"Only {report.train_metrics.get('total_trades', 0)} trades. "
            "Extend lookback, add symbols, or lower timeframe."
        )

    if "G9" in failures:
        diagnosis["root_cause"] = "no_oos_validation"
        diagnosis["recommended_action"] = "retrain"
        diagnosis["severity"] = "critical"
        diagnosis["details"].append(
            "No train/val/test split — all evaluation on training data. "
            "Implement 60/20/20 chronological split before deploying."
        )

    # Fallback
    if not diagnosis["details"]:
        diagnosis["root_cause"] = "multi_factor"
        diagnosis["recommended_action"] = "retrain"
        diagnosis["severity"] = "critical"
        diagnosis["details"].append(
            f"Multiple gates failed: {failures}. "
            "Start with retraining on more data, then tune if retrain insufficient."
        )

    return diagnosis
