"""
ExecutionAgent — executes approved signals and handles exit signals.

Consumes ApprovedSignalEvent and ExitSignalEvent from the bus. Routes
approved trades through AssetRouter, stores to DB, sends alerts.
Closes positions on exit signals.
"""

from __future__ import annotations

import asyncio
from typing import Optional

from omnitrade.agents.bus import (
    ApprovedSignalEvent,
    EventBus,
    ExitSignalEvent,
    PortfolioEvent,
)
from omnitrade.config.asset_types import AssetType, UnifiedSignal
from omnitrade.data.storage.database import MongoDBStorage
from omnitrade.execution.asset_router import AssetRouter
from omnitrade.monitoring.telegram_bot import TelegramNotifier
from omnitrade.risk.risk_manager import RiskManager
from omnitrade.utils.logger import get_logger
from omnitrade.utils.pnl_tracker import PnLTracker

logger = get_logger(__name__)

_PORTFOLIO_INTERVAL = 60  # seconds between portfolio snapshots


class ExecutionAgent:
    """Executes approved trades and monitors exits.

    Args:
        bus: Shared event bus.
        router: AssetRouter dispatching to correct lane executor.
        db: MongoDB storage for trade recording.
        notifier: Telegram bot for alerts (optional).
        retrainer: AutoRetrainer for trade outcome recording (optional).
        risk_manager: RiskManager for adaptive position sizing (optional).
    """

    def __init__(
        self,
        bus: EventBus,
        router: AssetRouter,
        db: MongoDBStorage,
        notifier: Optional[TelegramNotifier] = None,
        retrainer: Optional[object] = None,
        pnl_tracker: Optional[PnLTracker] = None,
        risk_manager: Optional[RiskManager] = None,
        janus: Optional[object] = None,
        post_trade_auditor: Optional[object] = None,
    ) -> None:
        self._bus = bus
        self._router = router
        self._db = db
        self._notifier = notifier
        self._retrainer = retrainer
        self._pnl = pnl_tracker or PnLTracker()
        self._risk = risk_manager
        self._janus = janus
        self._auditor = post_trade_auditor

    async def run(self) -> None:
        """Consume approved signals and exit signals, execute trades."""
        logger.info("ExecutionAgent starting")

        async def handle_approved():
            while True:
                event: ApprovedSignalEvent = await self._bus.consume_approved_signal()
                try:
                    await self._execute(event)
                except Exception:
                    logger.exception("Execution failed for %s", event.symbol)

        async def handle_exits():
            while True:
                event: ExitSignalEvent = await self._bus.consume_exit_signal()
                try:
                    await self._close_position(event)
                except Exception:
                    logger.exception("Exit failed for %s", event.symbol)

        async def report_portfolio():
            while True:
                try:
                    unified = self._router.get_unified_balance()
                    pnl_summary = self._pnl.summary()
                    total_equity = unified.get("total_usd_equivalent", 0)
                    return_pct = (total_equity - self._pnl.initial_balance) / self._pnl.initial_balance * 100 if self._pnl.initial_balance > 0 else 0.0
                    await self._bus.publish_portfolio(
                        PortfolioEvent(
                            balance_usd=unified.get("total_usd_equivalent", 0),
                            equity=total_equity,
                            return_pct=round(return_pct, 2),
                            open_positions=pnl_summary.get("open_trades", 0),
                            lanes=unified.get("by_lane", {}),
                        )
                    )
                except Exception:
                    logger.exception("Portfolio report failed")
                await asyncio.sleep(_PORTFOLIO_INTERVAL)

        tasks = [
            asyncio.create_task(handle_approved()),
            asyncio.create_task(handle_exits()),
            asyncio.create_task(report_portfolio()),
        ]

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            logger.info("ExecutionAgent shutting down")
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _execute(self, event: ApprovedSignalEvent) -> None:
        logger.info(
            "Executing %s %s: %.4f @ %.2f",
            event.symbol,
            event.signal,
            event.amount,
            event.price,
        )

        asset_type = AssetType(event.asset_type.lower()) if event.asset_type.lower() in ("crypto", "stock", "bet") else AssetType.CRYPTO

        signal = UnifiedSignal(
            asset_type=asset_type,
            symbol=event.symbol,
            side=event.signal,
            confidence=event.confidence,
            amount=event.amount,
            price=event.price,
            metadata=event.metadata,
        )

        result = self._router.route_signal(signal)

        if result.get("status") == "filled":
            logger.info("Trade EXECUTED: %s %s @ %.2f", event.symbol, event.signal, event.price)

            self._pnl.record_entry(result, model_predictions=event.metadata.get("individual_predictions"))

            if self._notifier:
                await self._notifier.send_trade_alert(result)

            try:
                await asyncio.to_thread(self._db.store_trade, result)
                logger.info("Recorded trade: %s %s @ %s", event.signal, event.symbol, result.get("price", 0))
            except Exception:
                logger.warning("Failed to store trade: %s", result)

            if self._retrainer and hasattr(self._retrainer, "record_trade"):
                self._retrainer.record_trade(result)

            # Post-trade audit logging — explainable, monitoring only, zero PnL impact
            if self._auditor:
                try:
                    meta = event.metadata or {}
                    signal_ctx = {
                        "individual_predictions": meta.get("individual_predictions", {}),
                        "weighted_scores": meta.get("weighted_scores", {}),
                        "confidence": event.confidence,
                        "signal": event.signal,
                        "conviction_signal": meta.get("conviction_signal"),
                    }
                    risk_ctx = {
                        "position_size": event.amount,
                        "drawdown_ok": result.get("drawdown_ok"),
                        "circuit_breaker_ok": result.get("circuit_breaker_ok"),
                        "safety_ok": result.get("safety_ok"),
                    }
                    await asyncio.to_thread(self._auditor.generate, result, signal_ctx, risk_ctx)
                except Exception:
                    logger.exception("Post-trade audit failed")
        else:
            logger.info("Trade NOT filled: %s — %s", event.symbol, result.get("reason", "unknown"))

    async def _close_position(self, event: ExitSignalEvent) -> None:
        import numpy as np
        if not np.isfinite(event.price) or event.price <= 0:
            logger.warning(
                "Invalid exit price %.4f for %s — skipping close", event.price, event.symbol
            )
            return
        logger.info(
            "Closing %s: %s @ %.2f (%.4f units)",
            event.symbol,
            event.reason,
            event.price,
            event.amount,
        )

        asset_type = AssetType(event.asset_type.lower()) if event.asset_type.lower() in ("crypto", "stock", "bet") else AssetType.CRYPTO

        result = None
        if asset_type == AssetType.CRYPTO and self._router.crypto_executor:
            result = self._router.crypto_executor.close_position(event.symbol)
        elif asset_type == AssetType.STOCK and self._router.stock_executor:
            result = self._router.stock_executor.close_position(event.symbol)
        elif asset_type == AssetType.BET and self._router.bet_executor:
            result = self._router.bet_executor.close_position(event.symbol)

        if result and result.get("status") in ("filled", "voided"):
            fill_price = result.get("price", event.price)
            closed = self._pnl.record_exit(event.symbol, fill_price, exit_fee=result.get("fee", 0) if result else 0.0)
            if closed:
                logger.info(
                    "PnL recorded: %s %s — $%.2f (%.1f%%)",
                    event.symbol, event.reason, closed.pnl, closed.pnl_pct,
                )
                if self._risk:
                    self._risk.record_return(closed.pnl_pct / 100.0)
                    self._risk.clear_trailing_stop(event.symbol)

                # Record per-model outcome for JANUS weight calibration
                if self._janus and closed.model_predictions:
                    actual_return = closed.pnl_pct / 100.0
                    for model_name, prediction in closed.model_predictions.items():
                        self._janus.record_outcome(
                            model_name=model_name,
                            predicted_signal=prediction,
                            actual_return=actual_return,
                        )

                # Record per-model PnL for auto-retrainer weight adaptation
                if self._retrainer and hasattr(self._retrainer, "record_trade") and closed.model_predictions:
                    for model_name in closed.model_predictions:
                        self._retrainer.record_trade({
                            "model_name": model_name,
                            "pnl": closed.pnl,
                            "side": closed.side,
                            "symbol": closed.symbol,
                            "timestamp": closed.exit_timestamp or "",
                        })

        if self._notifier:
            await self._notifier.send_message(
                f"Position closed: {event.symbol} — {event.reason} @ {event.price:.2f}"
            )
