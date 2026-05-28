"""
MonitorAgent — watches open positions for stop-loss / take-profit triggers.

Periodically scans all open positions across lanes and publishes
ExitSignalEvents when thresholds are breached.
"""

from __future__ import annotations

import asyncio
from typing import Optional

from omnitrade.agents.bus import EventBus, ExitSignalEvent
from omnitrade.config.settings import Settings, settings as _default_settings
from omnitrade.execution.asset_router import AssetRouter
from omnitrade.risk.risk_manager import RiskManager
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

_CHECK_INTERVAL = 30  # seconds between position checks


class MonitorAgent:
    """Watches positions and publishes exit signals on stop/take-profit hits.

    Args:
        bus: Shared event bus.
        router: AssetRouter for position queries.
        risk_manager: RiskManager for stop-loss/take-profit checks.
        settings: Bot configuration.
    """

    def __init__(
        self,
        bus: EventBus,
        router: AssetRouter,
        risk_manager: RiskManager,
        settings: Optional[Settings] = None,
    ) -> None:
        self._bus = bus
        self._router = router
        self._risk = risk_manager
        self._settings = settings or _default_settings
        self._signaled_symbols: set = set()  # dedup exit signals within check cycle

    async def run(self) -> None:
        """Periodically scan positions and publish exit signals."""
        logger.info("MonitorAgent starting (every %ds)", _CHECK_INTERVAL)
        try:
            while True:
                try:
                    await self._check_positions()
                except Exception:
                    logger.exception("Position check failed")

                await asyncio.sleep(_CHECK_INTERVAL)
        except asyncio.CancelledError:
            logger.info("MonitorAgent shutting down")

    async def _check_positions(self) -> None:
        positions = self._router.get_all_positions()  # sync method — no await
        self._signaled_symbols.clear()
        if not positions:
            logger.debug("No open positions to monitor")
            return
        logger.info("Monitoring %d open position(s)", len(positions))

        # Build a simple price provider from router
        for pos in positions:
            symbol = pos.get("symbol", "")
            if not symbol:
                continue

            entry_price = pos.get("entry_price", 0)
            current_price = pos.get("current_price", entry_price)
            amount = pos.get("base_amount", pos.get("amount", 0))
            side = pos.get("side", "buy")

            if entry_price <= 0 or current_price <= 0 or amount <= 0:
                continue

            # Skip when current_price equals entry_price — likely stale fallback data
            if abs(current_price - entry_price) < 1e-8:
                logger.info("%s current_price == entry_price (%.2f) — skipping stale position", symbol, entry_price)
                continue

            # Skip already-signaled symbols this cycle (dedup)
            if symbol in self._signaled_symbols:
                continue

            # Skip betting positions — SL/TP not applicable (binary outcome)
            if side in ("BACK", "LAY", "PASS"):
                continue

            stop_loss_pct = self._settings.trading.stop_loss
            take_profit_pct = self._settings.trading.take_profit

            # Stop-loss & take-profit — direction-aware
            # Positions store "long"/"buy" for longs, "short"/"sell" for shorts
            if side in ("buy", "long"):
                sl_triggered = current_price <= entry_price * (1 - stop_loss_pct)
                tp_triggered = current_price >= entry_price * (1 + take_profit_pct)
            elif side in ("sell", "short"):
                sl_triggered = current_price >= entry_price * (1 + stop_loss_pct)
                tp_triggered = current_price <= entry_price * (1 - take_profit_pct)
            else:
                logger.warning("Unknown side '%s' for %s — skipping SL/TP check", side, symbol)
                continue

            if sl_triggered:
                self._signaled_symbols.add(symbol)
                await self._bus.publish_exit_signal(
                    ExitSignalEvent(
                        symbol=symbol,
                        asset_type=pos.get("asset_type", "unknown"),
                        reason="stop_loss",
                        price=current_price,
                        amount=amount,
                    )
                )
                logger.warning("%s stop-loss triggered @ %.2f", symbol, current_price)
                continue

            if tp_triggered:
                self._signaled_symbols.add(symbol)
                await self._bus.publish_exit_signal(
                    ExitSignalEvent(
                        symbol=symbol,
                        asset_type=pos.get("asset_type", "unknown"),
                        reason="take_profit",
                        price=current_price,
                        amount=amount,
                    )
                )
                logger.info("%s take-profit triggered @ %.2f", symbol, current_price)
