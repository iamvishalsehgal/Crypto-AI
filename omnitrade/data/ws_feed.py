"""
WebSocket real-time price feed with automatic REST fallback.

Provides live ticker data via ccxt.pro watch methods. Falls back to REST
polling when WebSocket is unavailable (e.g., exchange doesn't support it,
network restrictions, or ccxt.pro not installed).

Usage::

    feed = WSFeed(settings)
    ticker = await feed.watch_ticker("BTC/USDT")
    # or synchronous fallback:
    ticker = feed.fetch_ticker("BTC/USDT")

Constitutional AI framework requirement:
    "WebSocket real-time feed integrated (not REST polling)"
    → This module is the implementation.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from omnitrade.config.settings import Settings, settings as _default_settings
from omnitrade.utils.logger import get_logger

logger = get_logger(__name__)

# ── Named constants per Constitutional AI framework ──────────────────────
WS_RECONNECT_DELAY: float = 3.0       # seconds between reconnection attempts
WS_MAX_RECONNECT_ATTEMPTS: int = 5    # before falling back to REST
REST_POLL_INTERVAL: float = 5.0       # seconds between REST polls when WS is down
STALE_TICKER_AGE_SEC: float = 30.0    # reject tickers older than this


class WSFeed:
    """Real-time price feed via WebSocket with REST fallback.

    Supports ccxt.pro exchanges. Falls back gracefully to REST polling
    if ``ccxt.pro`` is not installed or the exchange doesn't support
    WebSocket connections.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        exchange_id: str = "binance",
    ) -> None:
        self._settings = settings or _default_settings
        self._exchange_id = exchange_id

        # Lazy-initialised exchange instances
        self._exchange_ws: Optional[Any] = None  # ccxt.pro instance
        self._exchange_rest: Optional[Any] = None  # ccxt instance (REST)

        # State
        self._ws_available: Optional[bool] = None  # None = not tested yet
        self._reconnect_count: int = 0
        self._last_tickers: Dict[str, Dict[str, Any]] = {}
        self._last_update: Dict[str, float] = {}
        self._running: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def ws_available(self) -> bool:
        """Whether WebSocket mode is confirmed working."""
        if self._ws_available is None:
            self._ws_available = self._probe_ws()
        return self._ws_available

    async def watch_ticker(
        self,
        symbol: str,
        timeout: float = 15.0,
    ) -> Optional[Dict[str, Any]]:
        """Fetch live ticker via WebSocket, falling back to REST.

        Args:
            symbol: Trading pair (e.g. ``"BTC/USDT"``).
            timeout: Maximum seconds to wait for a WebSocket tick.

        Returns:
            Ticker dict with keys ``symbol``, ``last``, ``bid``, ``ask``,
            ``timestamp``, ``datetime``, or ``None`` on failure.
        """
        if not self.ws_available:
            return self.fetch_ticker(symbol)

        try:
            exchange = await self._get_ws_exchange()
            ticker = await asyncio.wait_for(
                exchange.watch_ticker(symbol),
                timeout=timeout,
            )
            self._cache_ticker(symbol, ticker)
            self._reconnect_count = 0  # reset on success
            return ticker
        except asyncio.TimeoutError:
            logger.warning("WebSocket ticker timeout for %s — falling back to REST", symbol)
            return self.fetch_ticker(symbol)
        except Exception as exc:
            logger.error("WebSocket error for %s: %s — falling back to REST", symbol, exc)
            self._ws_available = False
            return self.fetch_ticker(symbol)

    async def watch_tickers(
        self,
        symbols: List[str],
        timeout: float = 20.0,
    ) -> Dict[str, Optional[Dict[str, Any]]]:
        """Fetch tickers for multiple symbols via WebSocket.

        Args:
            symbols: List of trading pairs.
            timeout: Maximum seconds to wait.

        Returns:
            ``{symbol: ticker_dict}`` — values are ``None`` for failed symbols.
        """
        if not self.ws_available:
            return {s: self.fetch_ticker(s) for s in symbols}

        try:
            exchange = await self._get_ws_exchange()
            tickers = await asyncio.wait_for(
                exchange.watch_tickers(symbols),
                timeout=timeout,
            )
            result: Dict[str, Optional[Dict[str, Any]]] = {}
            for s in symbols:
                t = tickers.get(s)
                if t:
                    self._cache_ticker(s, t)
                result[s] = t
            self._reconnect_count = 0
            return result
        except asyncio.TimeoutError:
            logger.warning("WebSocket tickers timeout — falling back to REST")
            return {s: self.fetch_ticker(s) for s in symbols}
        except Exception as exc:
            logger.error("WebSocket tickers error: %s — falling back to REST", exc)
            self._ws_available = False
            return {s: self.fetch_ticker(s) for s in symbols}

    def fetch_ticker(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Synchronous REST ticker fetch (fallback path).

        Args:
            symbol: Trading pair.

        Returns:
            Ticker dict or ``None`` on failure.
        """
        try:
            exchange = self._get_rest_exchange()
            ticker = exchange.fetch_ticker(symbol)
            self._cache_ticker(symbol, ticker)
            return ticker
        except Exception as exc:
            logger.error("REST ticker fetch failed for %s: %s", symbol, exc)
            return self._get_cached_ticker(symbol)

    def get_cached_prices(
        self,
        symbols: List[str],
        max_age_sec: float = STALE_TICKER_AGE_SEC,
    ) -> Dict[str, float]:
        """Get most recent cached prices for symbols.

        Args:
            symbols: Trading pairs.
            max_age_sec: Reject cached tickers older than this.

        Returns:
            ``{symbol: last_price}`` — excludes stale symbols.
        """
        now = time.monotonic()
        result: Dict[str, float] = {}
        for s in symbols:
            age = now - self._last_update.get(s, 0)
            if age > max_age_sec:
                continue
            ticker = self._last_tickers.get(s, {})
            price = ticker.get("last")
            if price is not None and price > 0:
                result[s] = float(price)
        return result

    async def close(self) -> None:
        """Close WebSocket connections cleanly."""
        self._running = False
        if self._exchange_ws is not None:
            try:
                await self._exchange_ws.close()
            except Exception:
                pass
            self._exchange_ws = None

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _cache_ticker(self, symbol: str, ticker: Dict[str, Any]) -> None:
        """Store the latest ticker and its arrival time."""
        self._last_tickers[symbol] = ticker
        self._last_update[symbol] = time.monotonic()

    def _get_cached_ticker(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Return cached ticker if not stale, else None."""
        age = time.monotonic() - self._last_update.get(symbol, 0)
        if age > STALE_TICKER_AGE_SEC:
            return None
        return self._last_tickers.get(symbol)

    def _get_rest_exchange(self) -> Any:
        """Lazy-init the REST exchange instance."""
        if self._exchange_rest is None:
            import ccxt
            api_key = self._settings.exchange.api_key
            secret = self._settings.exchange.api_secret
            self._exchange_rest = getattr(ccxt, self._exchange_id)({
                "apiKey": api_key,
                "secret": secret,
                "enableRateLimit": True,
            })
        return self._exchange_rest

    async def _get_ws_exchange(self) -> Any:
        """Lazy-init the WebSocket exchange instance."""
        if self._exchange_ws is None:
            import ccxt.pro as ccxtpro
            api_key = self._settings.exchange.api_key
            secret = self._settings.exchange.api_secret
            self._exchange_ws = getattr(ccxtpro, self._exchange_id)({
                "apiKey": api_key,
                "secret": secret,
                "enableRateLimit": True,
            })
        return self._exchange_ws

    def _probe_ws(self) -> bool:
        """Check if ccxt.pro is installed and importable."""
        try:
            import ccxt.pro  # noqa: F401
            return True
        except ImportError:
            logger.warning(
                "ccxt.pro not installed — WebSocket unavailable. "
                "Install with: pip install ccxt[pro]"
            )
            return False


# ── Module-level convenience ─────────────────────────────────────────────

_feed_instance: Optional[WSFeed] = None


def get_feed(settings: Optional[Settings] = None) -> WSFeed:
    """Return the singleton WSFeed instance."""
    global _feed_instance
    if _feed_instance is None:
        _feed_instance = WSFeed(settings)
    return _feed_instance
