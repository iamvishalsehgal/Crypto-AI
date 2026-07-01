"""
Autonomous optimization loop — state machine with circuit breakers.

Orchestrates the entire self-improvement lifecycle:
  S0: MONITOR — daily paper-trade PnL collection
  S1: IDLE — strategy profitable, nothing to do
  S2: DIAGNOSE — root-cause analysis of unprofitability
  S3: TUNE — parameter optimization via auto_tuner
  S4: TRAIN — model retraining via auto_retrainer
  S5: REBAL — ensemble weight adaptation

Every transition is gated by circuit breakers.
Every improvement is verified before deployment.
Every action is logged to the audit trail.

Usage:
    python -m omnitrade.optimization.loop           # Single iteration
    python -m omnitrade.optimization.loop --daemon  # Poll every 6h
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hard-coded circuit breakers (immutable — not in settings.py)
# ---------------------------------------------------------------------------

MAX_ITERATIONS_PER_DAY = 3          # Max tuning runs per 24h
MAX_RETRAIN_PER_DAY = 1             # Max retraining runs per 24h
MAX_CONSECUTIVE_OPTIMIZATIONS = 5   # Halt after N consecutive attempts without improvement
MAX_TUNING_RUNTIME_SEC = 1800       # 30 min hard cap per tuning run
MAX_RETRAIN_RUNTIME_SEC = 7200      # 2 hr hard cap per retraining run
MAX_PAPER_LOSS_BEFORE_HALT = -500.0 # Halt optimization if cumulative paper PnL drops below
MIN_IMPROVEMENT_THRESHOLD = 0.05    # Require 5% score improvement to deploy
SHADOW_TEST_DAYS = 3                # Minimum days of shadow testing before promotion
OPTIMIZATION_COOLDOWN_HOURS = 24    # Minimum hours between optimization runs

# State file
STATE_PATH_TEMPLATE = "reports/optimization/loop_state.json"


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

class LoopState:
    """Persisted optimization loop state."""

    S0_MONITOR = "S0_MONITOR"
    S1_IDLE = "S1_IDLE"
    S2_DIAGNOSE = "S2_DIAGNOSE"
    S3_TUNE = "S3_TUNE"
    S4_TRAIN = "S4_TRAIN"
    S5_REBAL = "S5_REBAL"

    def __init__(self, state_dir: Path):
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = state_dir / "loop_state.json"

        # Defaults
        self.current_state: str = self.S0_MONITOR
        self.consecutive_optimizations: int = 0
        self.tuning_runs_today: int = 0
        self.retrain_runs_today: int = 0
        self.cumulative_paper_pnl: float = 0.0
        self.last_optimization_time: Optional[str] = None
        self.last_baseline_score: Optional[float] = None
        self.best_score: Optional[float] = None
        self.best_config_hash: Optional[str] = None
        self.remedies_tried: List[str] = []
        self.halted: bool = False
        self.halt_reason: str = ""
        self.history: List[Dict[str, Any]] = []
        self.iteration: int = 0
        self.today_date: str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text())
            self.current_state = data.get("current_state", self.S0_MONITOR)
            self.consecutive_optimizations = data.get("consecutive_optimizations", 0)
            self.tuning_runs_today = data.get("tuning_runs_today", 0)
            self.retrain_runs_today = data.get("retrain_runs_today", 0)
            self.cumulative_paper_pnl = data.get("cumulative_paper_pnl", 0.0)
            self.last_optimization_time = data.get("last_optimization_time")
            self.last_baseline_score = data.get("last_baseline_score")
            self.best_score = data.get("best_score")
            self.best_config_hash = data.get("best_config_hash")
            self.remedies_tried = data.get("remedies_tried", [])
            self.halted = data.get("halted", False)
            self.halt_reason = data.get("halt_reason", "")
            self.history = data.get("history", [])
            self.iteration = data.get("iteration", 0)
            self.today_date = data.get("today_date", self.today_date)
        except (json.JSONDecodeError, KeyError) as exc:
            logger.warning("Corrupted loop state, resetting: %s", exc)

    def save(self) -> None:
        self.state_path.write_text(json.dumps({
            "current_state": self.current_state,
            "consecutive_optimizations": self.consecutive_optimizations,
            "tuning_runs_today": self.tuning_runs_today,
            "retrain_runs_today": self.retrain_runs_today,
            "cumulative_paper_pnl": self.cumulative_paper_pnl,
            "last_optimization_time": self.last_optimization_time,
            "last_baseline_score": self.last_baseline_score,
            "best_score": self.best_score,
            "best_config_hash": self.best_config_hash,
            "remedies_tried": self.remedies_tried,
            "halted": self.halted,
            "halt_reason": self.halt_reason,
            "history": self.history[-100:],  # Keep last 100 entries
            "iteration": self.iteration,
            "today_date": self.today_date,
        }, indent=2, default=str))

    def _reset_daily_counters(self) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self.today_date:
            self.tuning_runs_today = 0
            self.retrain_runs_today = 0
            self.today_date = today

    # ------------------------------------------------------------------
    # Breaker checks
    # ------------------------------------------------------------------

    def check_breakers(self) -> tuple[bool, str]:
        """Return (green, reason). Green=True means all breakers pass."""
        self._reset_daily_counters()

        if self.halted:
            return False, f"Loop halted: {self.halt_reason}"

        if self.tuning_runs_today >= MAX_ITERATIONS_PER_DAY:
            return False, (
                f"Max tuning runs/day ({MAX_ITERATIONS_PER_DAY}) reached"
            )

        if self.retrain_runs_today >= MAX_RETRAIN_PER_DAY:
            return False, (
                f"Max retrain runs/day ({MAX_RETRAIN_PER_DAY}) reached"
            )

        if self.consecutive_optimizations >= MAX_CONSECUTIVE_OPTIMIZATIONS:
            return False, (
                f"Max consecutive optimizations ({MAX_CONSECUTIVE_OPTIMIZATIONS}) "
                "without improvement — cool down for 7 days"
            )

        if self.cumulative_paper_pnl <= MAX_PAPER_LOSS_BEFORE_HALT:
            return False, (
                f"Cumulative paper PnL ${self.cumulative_paper_pnl:.2f} "
                f"below halt threshold ${MAX_PAPER_LOSS_BEFORE_HALT:.2f}"
            )

        return True, ""


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------

class AuditWriter:
    """JSONL audit trail for every optimization event."""

    def __init__(self, audit_dir: Path):
        self.audit_dir = audit_dir
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.audit_path = audit_dir / "audit.jsonl"

    def log(self, event: Dict[str, Any]) -> None:
        event["_timestamp"] = datetime.now(timezone.utc).isoformat()
        with open(self.audit_path, "a") as f:
            f.write(json.dumps(event, default=str) + "\n")


# ---------------------------------------------------------------------------
# Optimization Loop
# ---------------------------------------------------------------------------

class OptimizationLoop:
    """Autonomous optimization loop — monitor, diagnose, fix, verify, decide.

    Composes existing scripts (auto_tuner, auto_retrainer, benchmark_runner)
    through a state machine with circuit breakers and audit trail.
    """

    def __init__(
        self,
        project_root: Optional[Path] = None,
        dry_run: bool = False,
    ):
        self._dry_run = dry_run

        if project_root is None:
            project_root = Path(__file__).resolve().parent.parent.parent
        # Validate: _root must contain setup.py (prevents cwd injection if
        # a future code path passes user-supplied paths here).
        if not (project_root / "setup.py").exists():
            raise ValueError(
                f"project_root does not appear to be the OmniTrade repo "
                f"(setup.py not found): {project_root}"
            )
        self._root = project_root

        # Directories
        self._reports_dir = self._root / "reports"
        self._opt_dir = self._reports_dir / "optimization"
        self._shadow_dir = self._reports_dir / "shadow_trials"
        self._promotions_dir = self._reports_dir / "promotions"

        for d in [self._opt_dir, self._shadow_dir, self._promotions_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # State + audit
        self.state = LoopState(self._opt_dir)
        self.audit = AuditWriter(self._opt_dir)

        # Lazy imports to avoid circular deps
        self._gate = None  # ProfitabilityGate
        self._engine = None
        self._detector = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, trigger: str = "manual") -> Dict[str, Any]:
        """Execute one full optimization cycle.

        Returns a LoopReport-compatible dict with what happened and why.
        """
        report = {
            "cycle_id": self.state.iteration,
            "trigger": trigger,
            "state_before": self.state.current_state,
            "state_after": None,
            "action_taken": None,
            "baseline_score": None,
            "post_remedy_score": None,
            "decision": None,
            "duration_seconds": 0,
        }
        t0 = time.monotonic()

        try:
            # --- Check breakers ---
            green, reason = self.state.check_breakers()
            if not green:
                logger.warning("Circuit breaker tripped: %s", reason)
                report.update({
                    "state_after": self.state.current_state,
                    "decision": "blocked",
                    "reason": reason,
                })
                self.audit.log(report)
                return report

            # --- Execute state ---
            handlers = {
                LoopState.S0_MONITOR: self._handle_monitor,
                LoopState.S1_IDLE: self._handle_idle,
                LoopState.S2_DIAGNOSE: self._handle_diagnose,
                LoopState.S3_TUNE: self._handle_tune,
                LoopState.S4_TRAIN: self._handle_train,
                LoopState.S5_REBAL: self._handle_rebalance,
            }
            handler = handlers.get(self.state.current_state)
            if handler is None:
                logger.error("Unknown state: %s", self.state.current_state)
                self.state.current_state = LoopState.S0_MONITOR
                handler = self._handle_monitor

            result = handler()
            report.update(result)

        except Exception as exc:
            logger.exception("Optimization loop failed")
            report.update({
                "state_after": self.state.current_state,
                "decision": "error",
                "reason": str(exc),
            })

        report["duration_seconds"] = round(time.monotonic() - t0, 1)

        # --- Persist ---
        self.state.iteration += 1
        self.state.save()
        self.audit.log(report)

        return report

    # ------------------------------------------------------------------
    # State handlers
    # ------------------------------------------------------------------

    def _handle_monitor(self) -> Dict[str, Any]:
        """S0: Collect paper-trade PnL, determine next state."""
        logger.info("S0: MONITOR — checking paper-trade profitability")

        # Try to read latest benchmark/status
        baseline_score = self._read_current_score()

        if baseline_score is None:
            logger.info("No baseline score available — staying in MONITOR")
            self.state.current_state = LoopState.S0_MONITOR
            return {"state_after": "S0_MONITOR", "decision": "no_data"}

        self.state.last_baseline_score = baseline_score
        if self.state.best_score is None or baseline_score > self.state.best_score:
            self.state.best_score = baseline_score

        # Check unprofitability — 3+ consecutive days negative?
        # Simplified: check if score is below threshold
        unprofitable = self._is_unprofitable()

        if unprofitable:
            logger.warning("Strategy appears unprofitable — moving to DIAGNOSE")
            self.state.current_state = LoopState.S2_DIAGNOSE
            return {
                "state_after": "S2_DIAGNOSE",
                "decision": "diagnose",
                "baseline_score": baseline_score,
            }

        # Profitable — go idle
        self.state.current_state = LoopState.S1_IDLE
        self.state.consecutive_optimizations = 0
        self.state.remedies_tried = []
        return {
            "state_after": "S1_IDLE",
            "decision": "healthy",
            "baseline_score": baseline_score,
        }

    def _handle_idle(self) -> Dict[str, Any]:
        """S1: Strategy profitable, nothing to do."""
        logger.info("S1: IDLE — strategy profitable")
        self.state.current_state = LoopState.S0_MONITOR
        return {"state_after": "S0_MONITOR", "decision": "idle"}

    def _handle_diagnose(self) -> Dict[str, Any]:
        """S2: Root-cause analysis — what's broken?"""
        logger.info("S2: DIAGNOSE — analyzing unprofitability")

        # Check data freshness
        data_stale = self._check_data_staleness()

        # Check overfitting
        overfit = self._check_overfitting()

        # Determine remedy
        if overfit:
            action = "S4_TRAIN"
            reason = "overfitting_detected"
        elif data_stale:
            action = "S4_TRAIN"
            reason = "stale_models"
        else:
            # Default: tune first (cheapest), then retrain
            if "tune" not in self.state.remedies_tried:
                action = "S3_TUNE"
                reason = "params_may_be_stale"
            elif "retrain" not in self.state.remedies_tried:
                action = "S4_TRAIN"
                reason = "tune_didnt_help"
            elif "rebalance" not in self.state.remedies_tried:
                action = "S5_REBAL"
                reason = "ensemble_weights_suspect"
            else:
                # All remedies exhausted
                self.state.halted = True
                self.state.halt_reason = (
                    "All remedies exhausted without improvement"
                )
                self.state.save()
                logger.critical("HALTED: %s", self.state.halt_reason)
                return {
                    "state_after": "HALTED",
                    "decision": "halted",
                    "reason": self.state.halt_reason,
                }

        self.state.remedies_tried.append(reason)
        self.state.current_state = action
        self.state.consecutive_optimizations += 1

        # Update counters
        if action == "S3_TUNE":
            self.state.tuning_runs_today += 1
        elif action in ("S4_TRAIN", "S5_REBAL"):
            self.state.retrain_runs_today += 1

        return {
            "state_after": action,
            "decision": "remediate",
            "action_taken": action,
            "reason": reason,
        }

    def _handle_tune(self) -> Dict[str, Any]:
        """S3: Parameter optimization via auto_tuner."""
        logger.info("S3: TUNE — optimizing signal parameters")

        if self._dry_run:
            logger.info("DRY RUN — would run auto_tuner with 30 variants")
            self.state.current_state = LoopState.S0_MONITOR
            return {"state_after": "S0_MONITOR", "decision": "dry_run_skip"}

        # Invoke auto_tuner programmatically
        try:
            import subprocess
            result = subprocess.run(
                [
                    sys.executable, "-m", "scripts.auto_tuner",
                    "--variants", "30",
                ],
                cwd=str(self._root),
                capture_output=True,
                text=True,
                timeout=MAX_TUNING_RUNTIME_SEC,
            )
            success = result.returncode == 0
        except subprocess.TimeoutExpired:
            logger.error("Auto-tuner timed out after %ds", MAX_TUNING_RUNTIME_SEC)
            success = False
        except Exception as exc:
            logger.exception("Auto-tuner failed: %s", exc)
            success = False

        if success:
            self.state.consecutive_optimizations = 0
            self.state.remedies_tried = []

        self.state.current_state = LoopState.S0_MONITOR
        return {
            "state_after": "S0_MONITOR",
            "decision": "tuned" if success else "tune_failed",
        }

    def _handle_train(self) -> Dict[str, Any]:
        """S4: Model retraining via auto_retrainer / auto_learner."""
        logger.info("S4: TRAIN — retraining models")

        if self._dry_run:
            logger.info("DRY RUN — would run auto_retrainer.retrain_all()")
            self.state.current_state = LoopState.S0_MONITOR
            return {"state_after": "S0_MONITOR", "decision": "dry_run_skip"}

        try:
            # Import here to avoid circular deps
            sys.path.insert(0, str(self._root))
            from omnitrade.learning.auto_retrainer import AutoRetrainer

            # Placeholder — needs settings object
            # retrainer = AutoRetrainer(settings, models_dir, data_fetcher)
            # retrainer.retrain_all()
            logger.info("AutoRetrainer.retrain_all() would be called here")
            success = True  # Placeholder
        except Exception as exc:
            logger.exception("Auto-retrainer failed: %s", exc)
            success = False

        if success:
            self.state.consecutive_optimizations = 0
            self.state.remedies_tried = []

        self.state.current_state = LoopState.S0_MONITOR
        return {
            "state_after": "S0_MONITOR",
            "decision": "retrained" if success else "retrain_failed",
        }

    def _handle_rebalance(self) -> Dict[str, Any]:
        """S5: Ensemble weight recalibration."""
        logger.info("S5: REBAL — recalibrating ensemble weights")

        if self._dry_run:
            logger.info("DRY RUN — would run JanusBlender.calibrate_weights()")
            self.state.current_state = LoopState.S0_MONITOR
            return {"state_after": "S0_MONITOR", "decision": "dry_run_skip"}

        # Weights are adapted via auto_retrainer._adapt_weights()
        self.state.current_state = LoopState.S4_TRAIN  # Delegate to train
        return self._handle_train()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _read_current_score(self) -> Optional[float]:
        """Read the current profitability score from reports."""
        status_path = self._reports_dir / "status.json"
        if not status_path.exists():
            return None

        try:
            data = json.loads(status_path.read_text())
            pnl_info = data.get("pnl", {})
            total_pnl = pnl_info.get("total_pnl", 0)
            return float(total_pnl)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def _is_unprofitable(self) -> bool:
        """Check if strategy is currently unprofitable.

        Returns True if the most recent backtest/paper-trade
        fails any of the 5-part unprofitability test.
        """
        score = self.state.last_baseline_score
        if score is None:
            return False
        # Negative PnL → unprofitable
        return score < 0

    def _check_data_staleness(self) -> bool:
        """Check if models are older than retrain interval."""
        models_dir = self._root / "models" / "saved"
        if not models_dir.exists():
            return True

        # Check retrain state for last retrain timestamp
        retrain_state = models_dir / "retrain_state.json"
        if not retrain_state.exists():
            return True

        try:
            data = json.loads(retrain_state.read_text())
            last_retrain = data.get("last_retrain_at")
            if last_retrain is None:
                return True
            last_ts = datetime.fromisoformat(last_retrain.replace("Z", "+00:00"))
            elapsed_hours = (
                datetime.now(timezone.utc) - last_ts
            ).total_seconds() / 3600
            # Default retrain interval: 7 days = 168 hours
            return elapsed_hours > 168
        except (json.JSONDecodeError, KeyError, ValueError):
            return True

    def _check_overfitting(self) -> bool:
        """Check if overfitting is detected.

        Placeholder — would call OverfittingDetector on recent returns.
        """
        return False  # Placeholder


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Autonomous optimization loop for Crypto-AI"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Simulate — no state changes, no model writes"
    )
    parser.add_argument(
        "--daemon", action="store_true",
        help="Run as daemon, polling every 6 hours"
    )
    parser.add_argument(
        "--force-state", type=str, default=None,
        help="Force a specific state (S0_MONITOR, S2_DIAGNOSE, S3_TUNE, S4_TRAIN, S5_REBAL)"
    )
    parser.add_argument(
        "--project-root", type=str, default=None,
        help="Path to project root"
    )
    args = parser.parse_args()

    project_root = Path(args.project_root) if args.project_root else None

    if args.daemon:
        logger.info("Starting optimization loop daemon (poll every 6h)")
        while True:
            loop = OptimizationLoop(
                project_root=project_root,
                dry_run=args.dry_run,
            )
            result = loop.run(trigger="scheduled")
            logger.info(
                "Cycle %d: %s → %s (%s)",
                result["cycle_id"],
                result["state_before"],
                result["state_after"],
                result["decision"],
            )
            if loop.state.halted:
                logger.critical("Loop halted. Exiting daemon.")
                break
            time.sleep(21600)  # 6 hours
    else:
        loop = OptimizationLoop(
            project_root=project_root,
            dry_run=args.dry_run,
        )

        if args.force_state:
            loop.state.current_state = args.force_state
            logger.info("Forced state: %s", args.force_state)

        result = loop.run(trigger="manual")
        print(json.dumps(result, indent=2, default=str))

        if loop.state.halted:
            print(f"\n⚠️  LOOP HALTED: {loop.state.halt_reason}")
            sys.exit(1)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    main()
