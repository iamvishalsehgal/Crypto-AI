"""
Central asset router — dispatches UnifiedSignals to the correct lane executor.

Reads ``AssetSettings.enabled_assets`` and initialises only the active lanes.
CRYPTO reuses the existing TradeExecutor, STOCK and BET use their respective
executors. Missing API keys → graceful degradation to paper-only for that lane.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from omnitrade.config.settings import Settings, settings as _default_settings
from omnitrade.config.asset_types import AssetType, UnifiedSignal
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Cross-lane portfolio capital allocation
# ---------------------------------------------------------------------------


class PortfolioAllocator:
    """Manages capital allocation across trading lanes.

    Args:
        total_capital: Total portfolio USD value.
        fractions: Per-lane allocation fractions (default 40/40/10/10).
            Keys are :class:`AssetType` members; ``"reserve"`` is a special
            string key for unallocated cash.
    """

    DEFAULT_FRACTIONS: Dict[str, float] = {
        AssetType.CRYPTO.value: 0.40,
        AssetType.STOCK.value: 0.40,
        AssetType.BET.value: 0.10,
        "reserve": 0.10,
    }

    DRIFT_THRESHOLD: float = 0.05

    def __init__(
        self,
        total_capital: float,
        fractions: Optional[Dict[str, float]] = None,
    ) -> None:
        if total_capital <= 0:
            raise ValueError(f"total_capital must be positive, got {total_capital}")
        self._total_capital = total_capital
        self._fractions = dict(self.DEFAULT_FRACTIONS)
        if fractions is not None:
            self._validate_fractions(fractions)
            self._fractions.update(fractions)
        if abs(sum(self._fractions.values()) - 1.0) > 0.001:
            raise ValueError(
                f"Allocation fractions must sum to ~1.0, got {sum(self._fractions.values())}"
            )

    @staticmethod
    def _validate_fractions(fractions: Dict[str, float]) -> None:
        bad = [k for k, v in fractions.items() if v < 0.0 or v > 1.0]
        if bad:
            raise ValueError(
                f"Fraction values must be in [0, 1]; out-of-range keys: {bad}"
            )

    def allocate(self) -> Dict[str, float]:
        """Return per-lane USD allocations (reserve included)."""
        return {
            key: round(self._total_capital * frac, 2)
            for key, frac in self._fractions.items()
        }

    def allocate_by_type(self, capital: Optional[float] = None) -> Dict[AssetType, float]:
        """Return per-:class:`AssetType` USD allocations (excludes reserve)."""
        base = capital if capital is not None else self._total_capital
        return {
            at: round(base * self._fractions[at.value], 2)
            for at in (AssetType.CRYPTO, AssetType.STOCK, AssetType.BET)
            if self._fractions.get(at.value, 0) > 0
        }

    def rebalance(
        self,
        current_equity: Dict[AssetType, float],
    ) -> Dict[AssetType, str]:
        """Compare current lane equity to target; return actions.

        *   ``"buy"``  — lane is more than drift threshold below target
        *   ``"sell"`` — lane is more than drift threshold above target
        *   ``"hold"`` — within threshold

        Args:
            current_equity: Current USD value per :class:`AssetType`.

        Returns:
            Action label per enabled lane.
        """
        total_current = sum(current_equity.values())
        # Use max of initial or current capital so target allocations
        # scale with portfolio growth instead of triggering false "sell" signals.
        effective_capital = max(self._total_capital, total_current)
        target = self.allocate_by_type(effective_capital)

        actions: Dict[AssetType, str] = {}
        for at, target_amount in target.items():
            actual = current_equity.get(at, 0.0)
            if effective_capital > 0:
                actual_frac = actual / effective_capital
                target_frac = target_amount / effective_capital
                drift = actual_frac - target_frac
            else:
                drift = 0.0

            if drift > self.DRIFT_THRESHOLD:
                actions[at] = "sell"
            elif drift < -self.DRIFT_THRESHOLD:
                actions[at] = "buy"
            else:
                actions[at] = "hold"

        return actions

    @staticmethod
    def risk_parity(
        volatilities: Dict[AssetType, float],
        total_capital: float,
        reserve_frac: float = 0.10,
    ) -> Dict[AssetType, float]:
        """Compute allocations inversely proportional to volatility.

        The reserve fraction is set aside first; the remainder is split
        across lanes with allocation_i prop 1/vol_i.

        Args:
            volatilities: Annualised volatility per :class:`AssetType`.
            total_capital: Total portfolio USD value.
            reserve_frac: Fraction to hold as reserve (default 0.10).

        Returns:
            USD amount per :class:`AssetType`.
        """
        if not volatilities:
            return {}
        investable = total_capital * (1.0 - reserve_frac)
        inv_vol = {}
        for at, v in volatilities.items():
            if not np.isfinite(v) or v <= 0:
                inv_vol[at] = 0.0
            else:
                inv_vol[at] = 1.0 / v
        total_inv = sum(inv_vol.values())
        if total_inv == 0:
            return {}
        return {
            at: round(investable * (iv / total_inv), 2)
            for at, iv in inv_vol.items()
        }

    def get_drift_report(self) -> Dict[str, Any]:
        """Return target allocation and reserve details."""
        alloc = self.allocate()
        lane_targets = self.allocate_by_type()
        return {
            "total_capital": self._total_capital,
            "fractions": dict(self._fractions),
            "allocations": alloc,
            "lane_targets": {at.value: amt for at, amt in lane_targets.items()},
            "reserve": alloc.get("reserve", 0.0),
        }


class AssetRouter:
    """Top-level dispatcher for multi-asset trading.

    Routes every :class:`UnifiedSignal` to the correct lane executor based on
    ``signal.asset_type``. Aggregates balance and positions across all active
    lanes into a unified report.

    Args:
        settings: Bot configuration.
        risk_manager: Shared :class:`RiskManager` instance.
        mode: ``"paper"`` or ``"live"``.
        total_capital: Optional total portfolio USD. When provided a
            :class:`PortfolioAllocator` is created for cross-lane
            capital management. ``None`` (default) is backward-compatible
            and skips allocation.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        risk_manager: Optional[Any] = None,
        mode: str = "paper",
        safety: Optional[Any] = None,
        total_capital: Optional[float] = None,
    ) -> None:
        self._settings = settings or _default_settings
        self._risk_manager = risk_manager
        self._safety = safety

        # Validate mode consistency with settings
        try:
            from omnitrade.execution.mode_guard import validate_trading_mode
            settings_mode = "paper" if validate_trading_mode(self._settings) else "live"
        except Exception as exc:
            logger.exception("validate_trading_mode failed, defaulting to paper: %s", exc)
            settings_mode = "paper"
        if mode != settings_mode:
            logger.warning(
                "AssetRouter mode=%s but settings imply mode=%s — using settings mode",
                mode, settings_mode,
            )
        self._mode = settings_mode
        self._enabled: List[AssetType] = []
        self._executors: Dict[AssetType, Any] = {}
        self._lane_status: Dict[AssetType, str] = {}
        self._portfolio: Optional[PortfolioAllocator] = None

        if total_capital is not None:
            self._portfolio = PortfolioAllocator(total_capital)
            logger.info(
                "Portfolio allocator enabled — total_capital=%.2f",
                total_capital,
            )

        self._init_lanes()

    # ------------------------------------------------------------------
    # Lane initialisation
    # ------------------------------------------------------------------

    def _init_lanes(self) -> None:
        enabled_names = self._settings.asset.enabled_assets

        for name in enabled_names:
            try:
                asset_type = AssetType(name)
            except ValueError:
                logger.warning("Unknown asset type in config: %s — skipping", name)
                continue

            if asset_type == AssetType.CRYPTO:
                self._init_crypto_lane()
            elif asset_type == AssetType.STOCK:
                self._init_stock_lane()
            elif asset_type == AssetType.BET:
                self._init_bet_lane()

        logger.info(
            "AssetRouter initialised — enabled: %s",
            [t.value for t in self._enabled],
        )

    def _init_crypto_lane(self) -> None:
        try:
            from omnitrade.execution.trade_executor import TradeExecutor

            if self._risk_manager is None:
                from omnitrade.risk.risk_manager import RiskManager
                rm = RiskManager(self._settings)
            else:
                rm = self._risk_manager

            executor = TradeExecutor(risk_manager=rm, settings=self._settings)
            self._executors[AssetType.CRYPTO] = executor
            self._enabled.append(AssetType.CRYPTO)
            self._lane_status[AssetType.CRYPTO] = "active"
            logger.info("CRYPTO lane active (%s mode)", self._mode)
        except Exception as exc:
            logger.exception("Failed to init CRYPTO lane: %s", exc)
            self._lane_status[AssetType.CRYPTO] = f"error: {exc}"

    def _init_stock_lane(self) -> None:
        try:
            from omnitrade.execution.stock_executor import StockExecutor

            if self._risk_manager is None:
                from omnitrade.risk.risk_manager import RiskManager
                rm = RiskManager(self._settings)
            else:
                rm = self._risk_manager

            executor = StockExecutor(risk_manager=rm, settings=self._settings)
            self._executors[AssetType.STOCK] = executor
            self._enabled.append(AssetType.STOCK)
            self._lane_status[AssetType.STOCK] = "active"
            logger.info("STOCK lane active (%s mode)", "paper" if executor.paper_mode else "live")
        except Exception as exc:
            logger.exception("Failed to init STOCK lane: %s", exc)
            self._lane_status[AssetType.STOCK] = f"error: {exc}"

    def _init_bet_lane(self) -> None:
        try:
            from omnitrade.execution.betting_executor import BettingExecutor
            from omnitrade.risk.betting_risk import BettingRiskManager

            rm = BettingRiskManager(self._settings, safety=self._safety)
            executor = BettingExecutor(settings=self._settings, risk_manager=rm)
            self._executors[AssetType.BET] = executor
            self._enabled.append(AssetType.BET)
            self._lane_status[AssetType.BET] = "active"
            logger.info("BET lane active (paper mode, bankroll=$%.2f)", executor.get_bankroll())
        except Exception as exc:
            logger.exception("Failed to init BET lane: %s", exc)
            self._lane_status[AssetType.BET] = f"error: {exc}"

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def route_signal(self, signal: UnifiedSignal) -> Dict:
        """Dispatch a unified signal to the correct executor.

        Args:
            signal: :class:`UnifiedSignal` with ``asset_type`` set.

        Returns:
            Execution result dict (same format as TradeExecutor).
        """
        if signal.asset_type not in self._executors:
            logger.warning(
                "No executor for %s — signal dropped (%s %s)",
                signal.asset_type.value,
                signal.symbol,
                signal.side,
            )
            return {
                "order_id": None,
                "status": "dropped",
                "reason": f"No executor for asset type {signal.asset_type.value}",
                "symbol": signal.symbol,
            }

        executor = self._executors[signal.asset_type]

        if signal.asset_type == AssetType.CRYPTO:
            return self._route_crypto(signal, executor)
        elif signal.asset_type == AssetType.STOCK:
            return executor.place_order(signal)
        elif signal.asset_type == AssetType.BET:
            return executor.place_order(signal)

        return {"order_id": None, "status": "unknown_asset_type", "symbol": signal.symbol}

    def _route_crypto(self, signal: UnifiedSignal, executor: Any) -> Dict:
        side = signal.side.lower() if signal.side else "neutral"
        trade_signal = {
            "symbol": signal.symbol,
            "side": side,
            "amount": signal.amount,
            "asset_type": signal.asset_type.value,
            "confidence": getattr(signal, "confidence", None),
            "strategy_name": getattr(signal, "strategy_name", None),
            "signal_id": getattr(signal, "signal_id", None),
        }
        return executor.place_order(trade_signal)

    # ------------------------------------------------------------------
    # Unified reporting
    # ------------------------------------------------------------------

    def get_unified_balance(self) -> Dict[str, Any]:
        """Aggregate balances across all active lanes."""
        total_usd = 0.0
        lanes: Dict[str, Any] = {}

        for asset_type, executor in self._executors.items():
            try:
                bal = executor.get_balance()
                lanes[asset_type.value] = bal
                for currency, amounts in bal.items():
                    if currency in ("USDT", "USD") and "total" in amounts:
                        total_usd += amounts["total"]
                # Add position market value for lanes whose balance excludes it.
                # Alpaca live returns equity=total (includes position value), so
                # only add for paper mode. Paper wallets report cash-only
                # so we must add position value. SHORT positions are a
                # liability (proceeds already in cash) → subtract buyback cost.
                def _pos_value(pos: Dict) -> float:
                    base = pos.get("base_amount", 0) or pos.get("contracts", 0)
                    price = pos.get("current_price", pos.get("entry_price", 0))
                    side = (pos.get("side") or "long").lower()
                    if side in ("short", "sell"):
                        return -base * price
                    return base * price

                if asset_type == AssetType.STOCK:
                    if getattr(executor, "paper_mode", True):
                        for pos in executor.get_positions():
                            total_usd += _pos_value(pos)
                else:
                    for pos in executor.get_positions():
                        total_usd += _pos_value(pos)
            except Exception as exc:
                logger.warning("Balance fetch failed for %s: %s", asset_type.value, exc)
                lanes[asset_type.value] = {"error": str(exc)}

        return {"total_usd_equivalent": round(total_usd, 2), "by_lane": lanes}

    def get_all_positions(self) -> List[Dict]:
        """Aggregate open positions across all lanes."""
        all_positions: List[Dict] = []
        for asset_type, executor in self._executors.items():
            try:
                positions = executor.get_positions()
                for p in positions:
                    p["asset_type"] = asset_type.value
                all_positions.extend(positions)
            except Exception as exc:
                logger.warning("Position fetch failed for %s: %s", asset_type.value, exc)
        return all_positions

    def close_all_positions(self) -> List[Dict]:
        """Emergency liquidation across all lanes."""
        results: List[Dict] = []
        for asset_type, executor in self._executors.items():
            try:
                lane_results = executor.close_all_positions()
                for r in lane_results:
                    r["asset_type"] = asset_type.value
                results.extend(lane_results)
            except Exception as exc:
                logger.error("Close-all failed for %s: %s", asset_type.value, exc)
                results.append({"asset_type": asset_type.value, "status": "error", "reason": str(exc)})
        return results

    def get_status(self) -> Dict[str, Any]:
        """Return status of each lane."""
        enabled_count = len(self._enabled)
        return {
            "enabled_lanes": [t.value for t in self._enabled],
            "active_count": enabled_count,
            "lane_status": self._lane_status,
            "has_crypto": AssetType.CRYPTO in self._executors,
            "has_stock": AssetType.STOCK in self._executors,
            "has_bet": AssetType.BET in self._executors,
        }

    def get_allocation_report(self) -> Dict[str, Any]:
        """Return target-vs-actual allocation across lanes.

        Requires ``total_capital`` to have been passed at construction;
        returns an empty dict with a warning otherwise.

        Returns:
            Dict with ``allocator`` (config / targets), ``actual``
            (current equity per lane), and ``rebalance`` actions.
        """
        if self._portfolio is None:
            logger.warning("get_allocation_report called but no total_capital set")
            return {"status": "no_allocator", "detail": "Pass total_capital to AssetRouter to enable"}

        report: Dict[str, Any] = {}
        report["allocator"] = self._portfolio.get_drift_report()

        # actual equity per lane — compute market value, not raw coin sums.
        # get_unified_balance() returns raw per-currency balances (e.g.,
        # 0.5 BTC + 5000 USDT). Summing these directly mixes units
        # (0.5 + 5000 = 5000.5).  Compute USD-equivalent instead.
        actual: Dict[str, float] = {}
        for asset_type, executor in self._executors.items():
            try:
                bal = executor.get_balance()
                lane_usd = 0.0
                for currency, amounts in bal.items():
                    if currency in ("USDT", "USD") and isinstance(amounts, dict) and "total" in amounts:
                        lane_usd += amounts["total"]
                # Add position market value for lanes where balance is cash-only.
                # Paper wallets report cash-only; live Alpaca returns equity=total.
                # SHORT positions are a liability → subtract buyback cost.
                def _pv(pos: Dict) -> float:
                    base = pos.get("base_amount", 0) or pos.get("contracts", 0)
                    price = pos.get("current_price", pos.get("entry_price", 0))
                    if (pos.get("side") or "long").lower() in ("short", "sell"):
                        return -base * price
                    return base * price

                if asset_type == AssetType.STOCK:
                    if getattr(executor, "paper_mode", True):
                        for pos in executor.get_positions():
                            lane_usd += _pv(pos)
                else:
                    for pos in executor.get_positions():
                        lane_usd += _pv(pos)
                actual[asset_type.value] = round(lane_usd, 2)
            except Exception as exc:
                logger.warning("Balance fetch failed for %s allocation report: %s", asset_type.value, exc)
        report["actual"] = actual

        # build current_equity by AssetType
        equity: Dict[AssetType, float] = {}
        for at in (AssetType.CRYPTO, AssetType.STOCK, AssetType.BET):
            equity[at] = actual.get(at.value, 0.0)
        report["rebalance"] = {
            at.value: action for at, action in self._portfolio.rebalance(equity).items()
        }

        return report

    @property
    def enabled_asset_types(self) -> List[AssetType]:
        return list(self._enabled)

    @property
    def crypto_executor(self) -> Optional[Any]:
        return self._executors.get(AssetType.CRYPTO)

    @property
    def stock_executor(self) -> Optional[Any]:
        return self._executors.get(AssetType.STOCK)

    @property
    def bet_executor(self) -> Optional[Any]:
        return self._executors.get(AssetType.BET)
