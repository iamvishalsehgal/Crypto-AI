"""
Betting-specific risk management: Kelly criterion, stake capping,
consecutive loss kill switches, and responsible gaming controls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from omnitrade.config.settings import BettingSettings, Settings
from omnitrade.utils.logger import get_logger
from omnitrade.utils.odds import american_to_decimal

logger = get_logger(__name__)


@dataclass
class BetValidation:
    """Result of a bet validation check."""

    approved: bool
    adjusted_stake: float
    reason: str
    risk_score: float  # 0 = safe, 1 = blocked


class BettingRiskManager:
    """Risk management for sports betting with Kelly criterion.

    Enforces:
    - Bankroll sufficiency checks
    - Sport concentration limits
    - Max single stake percentage
    - Consecutive loss kill switch
    - Daily stake count limits
    - Fractional Kelly application
    """

    def __init__(self, settings: Settings, safety: Optional[Any] = None) -> None:
        self._settings = settings
        self._betting: BettingSettings = settings.betting
        self._consecutive_losses = 0
        self._daily_stakes_count = 0
        self._daily_stake_total = 0.0

        # Shared halt authority (optional, eliminates dual-halt)
        self._safety = safety

        # Local halt state (only used when _safety is None)
        self._own_halted = False
        self._own_halt_reason = ""

        self._sport_exposure: Dict[str, float] = {}
        self._bankroll_history: List[float] = []
        self._bankroll_history.append(self._betting.bankroll)

    # ------------------------------------------------------------------
    # Halt delegation (ADR 0003 — unified halt authority)
    # ------------------------------------------------------------------

    @property
    def _halted(self) -> bool:
        """Halt flag — delegates to SafetyGuard when wired."""
        if self._safety is not None:
            return self._safety.is_halted
        return self._own_halted

    @_halted.setter
    def _halted(self, value: bool) -> None:
        if self._safety is not None:
            return  # halt goes through SafetyGuard.halt()
        self._own_halted = value

    @property
    def _halt_reason(self) -> str:
        """Halt reason — delegates to SafetyGuard when wired."""
        if self._safety is not None:
            return self._safety.halt_reason
        return self._own_halt_reason

    @_halt_reason.setter
    def _halt_reason(self, value: str) -> None:
        if self._safety is not None:
            return  # halt reason set through SafetyGuard.halt()
        self._own_halt_reason = value

    # ------------------------------------------------------------------
    # Kelly stake computation
    # ------------------------------------------------------------------

    def kelly_stake(
        self,
        bankroll: float,
        model_prob: float,
        odds_decimal: float,
        side: str = "BACK",
    ) -> float:
        """Full Kelly criterion stake.

        f* = (bp - q) / b

        For LAY bets: model_prob is P(home win), so p = 1 - model_prob
        (the probability the LAY bet wins). Effective odds for the layer
        are 1/(odds_decimal - 1) + 1, i.e. the layer's "b" is 1/(odds_decimal - 1).

        Args:
            bankroll: Current bankroll.
            model_prob: Model-estimated probability (0-1) of home win.
            odds_decimal: Decimal odds.
            side: ``"BACK"`` or ``"LAY"``.

        Returns:
            Full Kelly stake in USD.
        """
        if not np.isfinite(model_prob):
            return 0.0

        if side == "LAY":
            # LAY: p = P(lay wins) = 1 - P(home wins)
            p = np.clip(1.0 - model_prob, 0.0, 1.0)
            # Layer profits 1 unit for every (odds_decimal - 1) risked.
            # Effective b = 1 / (odds_decimal - 1)
            lay_liability_ratio = odds_decimal - 1.0
            if lay_liability_ratio <= 0:
                return 0.0
            b = 1.0 / lay_liability_ratio
        else:
            b = odds_decimal - 1.0
            if b <= 0:
                return 0.0
            p = np.clip(model_prob, 0.0, 1.0)

        q = 1.0 - p
        f_star = (b * p - q) / b

        if not np.isfinite(f_star):
            return 0.0

        return max(0.0, bankroll * f_star)

    def adjusted_stake(self, full_kelly: float, bankroll: float) -> float:
        """Apply fractional Kelly and max stake cap."""
        adjusted = full_kelly * self._betting.kelly_fraction
        max_stake = bankroll * self._betting.max_stake_pct
        return min(adjusted, max_stake)

    # ------------------------------------------------------------------
    # Bet validation
    # ------------------------------------------------------------------

    def validate_bet(
        self,
        symbol: str,
        model_prob: float,
        implied_prob: float,
        odds_american: float,
        bankroll: float,
        sport_key: str = "",
        side: str = "BACK",
    ) -> BetValidation:
        """Validate a proposed bet against all risk rules.

        Args:
            symbol: Match identifier.
            model_prob: Model probability (0-1) of home win.
            implied_prob: Market-implied probability (0-1).
            odds_american: American odds.
            bankroll: Current bankroll.
            sport_key: Sport identifier for concentration checks.
            side: ``"BACK"`` or ``"LAY"``.

        Returns:
            BetValidation with decision and reasoning.
        """
        if self._halted:
            return BetValidation(
                approved=False, adjusted_stake=0.0,
                reason=f"Halted: {self._halt_reason}", risk_score=1.0,
            )

        # Validate probability ranges
        if not (0.0 <= model_prob <= 1.0) or np.isnan(model_prob):
            return BetValidation(
                approved=False, adjusted_stake=0.0,
                reason=f"Invalid model_prob: {model_prob}", risk_score=1.0,
            )
        if not (0.0 <= implied_prob <= 1.0) or np.isnan(implied_prob):
            return BetValidation(
                approved=False, adjusted_stake=0.0,
                reason=f"Invalid implied_prob: {implied_prob}", risk_score=1.0,
            )

        if bankroll <= 0 or not np.isfinite(bankroll):
            self._halt("Bankroll exhausted", bankroll)
            return BetValidation(
                approved=False, adjusted_stake=0.0,
                reason="Bankroll exhausted", risk_score=1.0,
            )

        if bankroll < self._betting.bankroll * 0.10:
            warning = f"Bankroll critically low (${bankroll:.2f})"
            logger.warning(warning)

        if self._daily_stakes_count >= self._betting.max_daily_stakes:
            return BetValidation(
                approved=False, adjusted_stake=0.0,
                reason=f"Max daily stakes ({self._betting.max_daily_stakes}) reached",
                risk_score=0.9,
            )

        if self._consecutive_losses >= self._betting.max_consecutive_losses:
            self._halt(
                f"{self._consecutive_losses} consecutive losses",
                bankroll,
            )
            return BetValidation(
                approved=False, adjusted_stake=0.0,
                reason=f"Kill switch: {self._consecutive_losses} consecutive losses",
                risk_score=1.0,
            )

        # Edge: side-aware.
        # BACK: edge = model_prob - implied_prob (positive when model thinks it's more likely)
        # LAY:  edge = implied_prob - model_prob (positive when market overestimates home win)
        if side == "LAY":
            edge = implied_prob - model_prob
        else:
            edge = model_prob - implied_prob

        if edge < self._betting.min_edge_pct:
            return BetValidation(
                approved=False, adjusted_stake=0.0,
                reason=f"Edge {edge:.3f} < min {self._betting.min_edge_pct}",
                risk_score=0.5,
            )

        odds_decimal = american_to_decimal(odds_american)
        # Use ACTUAL offered odds in Kelly, not de-vigged fair odds.
        # Fair odds inflate the b parameter and cause systematic overbetting.
        # The Kelly criterion maximizes expected log-wealth given the actual payoff.
        full_kelly = self.kelly_stake(bankroll, model_prob, odds_decimal, side=side)
        stake = self.adjusted_stake(full_kelly, bankroll)

        if stake <= 0:
            return BetValidation(
                approved=False, adjusted_stake=0.0,
                reason="Kelly fraction <= 0 (no edge)", risk_score=0.3,
            )

        # Always track exposure — empty sport_key → "unknown" bucket so it
        # can't bypass the 40% concentration cap.
        # For LAY bets, exposure is the liability (stake * (odds - 1)), not stake.
        exposure = stake * (odds_decimal - 1.0) if side == "LAY" else stake
        effective_key = sport_key.strip() if sport_key else "unknown"
        current_exposure = self._sport_exposure.get(effective_key, 0)
        if current_exposure + exposure > bankroll * 0.40:
            return BetValidation(
                approved=False, adjusted_stake=0.0,
                reason=f"Sport exposure cap reached for {effective_key}",
                risk_score=0.8,
            )

        # Daily total limit (count check already done above)
        max_daily_total = bankroll * 0.20
        if self._daily_stake_total + exposure > max_daily_total:
            return BetValidation(
                approved=False, adjusted_stake=0.0,
                reason=f"Daily stake total ${self._daily_stake_total + exposure:.2f} > ${max_daily_total:.2f}",
                risk_score=0.7,
            )

        return BetValidation(
            approved=True,
            adjusted_stake=stake,
            reason=f"Approved: edge={edge:.3f}, stake=${stake:.2f}",
            risk_score=0.0,
        )

    # ------------------------------------------------------------------
    # Post-trade logging
    # ------------------------------------------------------------------

    def record_bet(self, symbol: str, stake: float, sport_key: str = "", exposure: Optional[float] = None) -> None:
        self._daily_stakes_count += 1
        tracked = exposure if exposure is not None else stake
        self._daily_stake_total += tracked
        effective_key = sport_key.strip() if sport_key else "unknown"
        self._sport_exposure[effective_key] = self._sport_exposure.get(effective_key, 0) + tracked
        # Store per-bet exposure so release_exposure can look it up
        # without relying on the caller to remember LAY liability.
        if not hasattr(self, "_bet_exposure"):
            self._bet_exposure: Dict[str, float] = {}
        self._bet_exposure[symbol] = tracked

    def release_exposure(self, symbol: str, stake: float, sport_key: str = "", exposure: Optional[float] = None) -> None:
        """Decrement sport exposure when a bet is settled or voided."""
        effective_key = sport_key.strip() if sport_key else "unknown"
        current = self._sport_exposure.get(effective_key, 0)
        # Use stored exposure if caller didn't provide one (guards against
        # LAY bets where liability > stake and caller forgets to pass it).
        tracked = exposure
        if tracked is None:
            tracked = getattr(self, "_bet_exposure", {}).get(symbol, stake)
        self._sport_exposure[effective_key] = max(0.0, current - tracked)
        # Clean up stored exposure
        if hasattr(self, "_bet_exposure") and symbol in self._bet_exposure:
            del self._bet_exposure[symbol]

    def record_win(self) -> None:
        self._consecutive_losses = 0

    def record_loss(self) -> int:
        self._consecutive_losses += 1
        loss_count = self._consecutive_losses
        if loss_count >= self._betting.max_consecutive_losses:
            self._halt(f"{loss_count} consecutive losses", 0.0)
        return loss_count

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset_daily(self, bankroll: float) -> None:
        self._daily_stakes_count = 0
        self._daily_stake_total = 0.0
        self._consecutive_losses = 0
        self._sport_exposure.clear()
        if self._safety is not None:
            self._safety.reset_daily()
        else:
            self._own_halted = False
            self._own_halt_reason = ""
        self._bankroll_history.append(bankroll)
        logger.info("Betting risk counters reset — bankroll: $%.2f", bankroll)

    def _halt(self, reason: str, bankroll: float) -> None:
        # Always set local state first (also covers the no-safety path)
        self._own_halted = True
        self._own_halt_reason = reason
        # Propagate to shared halt authority when wired
        if self._safety is not None:
            self._safety.halt(reason, bankroll)
        logger.critical("BETTING HALT: %s (bankroll: $%.2f)", reason, bankroll)

    def get_status(self) -> Dict[str, Any]:
        return {
            "halted": self._halted,  # delegates to SafetyGuard when wired
            "halt_reason": self._halt_reason,  # delegates to SafetyGuard when wired
            "consecutive_losses": self._consecutive_losses,
            "daily_stakes": self._daily_stakes_count,
            "daily_stake_total": round(self._daily_stake_total, 2),
            "max_consecutive_losses": self._betting.max_consecutive_losses,
            "sport_exposure": {k: round(v, 2) for k, v in self._sport_exposure.items()},
            "bankroll_history_len": len(self._bankroll_history),
        }

    @property
    def is_halted(self) -> bool:
        """Delegates to SafetyGuard when wired."""
        if self._safety is not None:
            return self._safety.is_halted
        return self._own_halted

