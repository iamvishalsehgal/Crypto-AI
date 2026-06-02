"""
RiskManagerAgent — validates signals against risk rules.

Consumes SignalEvent, runs should_execute gate + SafetyGuard pre-trade
checks + position sizing. Publishes ApprovedSignalEvent for signals that
pass all checks.
"""

from __future__ import annotations

import asyncio
import time
from typing import Dict, Optional, Tuple

import numpy as np

from omnitrade.agents.bus import ApprovedSignalEvent, EventBus, SignalEvent
from omnitrade.config.asset_types import AssetType
from omnitrade.config.settings import Settings, settings as _default_settings
from omnitrade.risk.risk_manager import RiskManager, PortfolioState
from omnitrade.risk.safety import SafetyGuard
from omnitrade.utils.circuit_breaker import CircuitBreaker
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

_MIN_CONFIDENCE = 0.35  # lowered for paper mode — allows single-model conviction
_SIGNAL_COOLDOWN = 300  # seconds between same (symbol, direction) signals


class RiskManagerAgent:
    """Validates signals and sizes positions before execution.

    Args:
        bus: Shared event bus.
        risk_manager: Centralized RiskManager instance.
        safety: Optional SafetyGuard for comprehensive pre-trade checks.
        settings: Bot configuration.
        ensemble: EnsembleVoter for should_execute gating (optional).
    """

    def __init__(
        self,
        bus: EventBus,
        risk_manager: RiskManager,
        safety: Optional[SafetyGuard] = None,
        settings: Optional[Settings] = None,
        ensemble: Optional[object] = None,
        circuit_breaker: Optional[CircuitBreaker] = None,
    ) -> None:
        self._bus = bus
        self._risk = risk_manager
        self._safety = safety
        self._settings = settings or _default_settings
        self._ensemble = ensemble
        self._breaker = circuit_breaker or CircuitBreaker()
        self._signal_cooldowns: Dict[Tuple[str, str], float] = {}

    async def run(self) -> None:
        """Consume SignalEvents, validate, publish ApprovedSignalEvents."""
        logger.info("RiskManagerAgent starting")
        try:
            while True:
                event: SignalEvent = await self._bus.consume_signal()

                try:
                    approved = self._validate(event)
                    if approved is not None:
                        await self._bus.publish_approved_signal(approved)
                        logger.info(
                            "Approved %s %s @ %.2f size=%.4f",
                            event.symbol,
                            event.signal,
                            event.price,
                            approved.amount,
                        )
                except Exception:
                    logger.exception("Risk validation failed for %s", event.symbol)

        except asyncio.CancelledError:
            logger.info("RiskManagerAgent shutting down")

    def _validate(self, event: SignalEvent) -> Optional[ApprovedSignalEvent]:
        signal = event.signal
        if signal == "HOLD" or signal == "PASS":
            return None

        # Circuit breaker gate — if too many failures, stop approving
        if self._breaker.is_open:
            logger.warning(
                "%s rejected — circuit breaker open (%d consecutive failures)",
                event.symbol, self._breaker._failures,
            )
            return None

        # Confidence gate — skip low-confidence signals without penalising
        if event.confidence < _MIN_CONFIDENCE:
            return None

        # Ensemble agreement gate (if available)
        if self._ensemble is not None:
            vote_result = {
                "signal": signal,
                "confidence": event.confidence,
                "individual_predictions": event.individual_predictions,
            }
            if not self._ensemble.should_execute(vote_result, min_confidence=_MIN_CONFIDENCE, min_agree=1):
                logger.info("%s rejected — ensemble gate", event.symbol)
                # Low conviction during quiet regimes is normal, not a system fault.
                # Do NOT call self._breaker.record_failure() here.
                return None

        # Determine asset type for position sizing
        at = event.asset_type.lower()
        asset_type = AssetType(at) if at in ("crypto", "stock", "bet") else AssetType.CRYPTO

        # Position sizing — use actual tracked equity, not static config
        if not np.isfinite(self._risk._daily_start_equity) or not np.isfinite(self._risk._daily_pnl):
            current_equity = self._settings.trading.initial_paper_balance
        else:
            current_equity = self._risk._daily_start_equity + self._risk._daily_pnl
            if not np.isfinite(current_equity) or current_equity <= 0:
                current_equity = self._settings.trading.initial_paper_balance
        balance = current_equity
        if asset_type == AssetType.BET:
            balance = self._settings.betting.bankroll

        amount = self._risk.calculate_position_size(balance)
        if not (amount > 0):
            logger.warning(
                "%s rejected — position size %.4f <= 0 (equity=%.2f)",
                event.symbol, amount, current_equity,
            )
            return None

        # Safety guard pre-trade check — 12-point safety screening
        if self._safety is not None:
            # Collect actual open positions for concentration/correlation checks
            open_positions = []
            if hasattr(self._risk, '_open_positions'):
                open_positions = list(self._risk._open_positions)
            verdict = self._safety.pre_trade_check(
                symbol=event.symbol,
                side=signal,
                trade_size_usd=amount,
                current_balance=balance,
                current_equity=current_equity,
                current_price=event.price,
                open_positions=open_positions,
                data_timestamp=event.timestamp.timestamp(),
            )
            if not verdict.safe:
                logger.warning("%s rejected — safety: %s", event.symbol, verdict.reason)
                self._breaker.record_failure()
                return None
            if verdict.adjusted_size is not None:
                amount = verdict.adjusted_size
            for warning in verdict.warnings:
                logger.warning("%s safety warning: %s", event.symbol, warning)

        # Signal cooldown — prevent pyramiding from rapid repeated signals
        key = (event.symbol, signal)
        now = time.monotonic()
        last = self._signal_cooldowns.get(key)
        if last is not None and (now - last) < _SIGNAL_COOLDOWN:
            logger.info(
                "%s %s rejected — cooldown (%.0fs remaining)",
                event.symbol, signal, _SIGNAL_COOLDOWN - (now - last),
            )
            return None
        self._signal_cooldowns[key] = now

        self._breaker.record_success()
        return ApprovedSignalEvent(
            symbol=event.symbol,
            asset_type=event.asset_type,
            signal=signal,
            confidence=event.confidence,
            price=event.price,
            amount=amount,
            metadata={
                "individual_predictions": event.individual_predictions,
                "weighted_scores": event.weighted_scores,
            },
        )
