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
            return

        # Build current_prices dict for RiskManager.check_positions
        current_prices: dict = {}
        for pos in positions:
            symbol = pos.get("symbol", "")
            if not symbol:
                continue
            entry_price = pos.get("entry_price", 0)
            current_price = pos.get("current_price", entry_price)
            if current_price > 0 and abs(current_price - entry_price) > 1e-8:
                current_prices[symbol] = current_price

        if not current_prices:
            return

        # Delegate SL/TP/trailing-stop to RiskManager — unified logic
        actions = self._risk.check_positions(positions, current_prices)

        for action in actions:
            symbol = action["symbol"]
            if symbol in self._signaled_symbols:
                continue
            self._signaled_symbols.add(symbol)

            # Resolve amount from original position
            amount = 0.0
            for pos in positions:
                if pos.get("symbol") == symbol:
                    amount = pos.get("base_amount", pos.get("amount", 0.0))
                    break

            await self._bus.publish_exit_signal(
                ExitSignalEvent(
                    symbol=symbol,
                    asset_type=action.get("asset_type", "unknown"),
                    reason=action["action"],
                    price=action["current_price"],
                    amount=amount,
                )
            )
            logger.info("%s %s triggered @ %.2f", symbol, action["action"], action["current_price"])
