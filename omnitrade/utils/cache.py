"""Simple TTL cache with per-key time-to-live and LRU eviction."""

import time
from collections import OrderedDict
from typing import Any, Dict, Optional


class TTLCache:
    """In-memory cache with per-key TTL and optional max capacity.

    Expired entries are evicted lazily on ``get()`` and during ``set()``
    when the cache exceeds *maxsize*.
    """

    def __init__(self, default_ttl: float = 300.0, maxsize: int = 0) -> None:
        self._store: Dict[str, tuple[float, Any]] = {}
        self._default_ttl = default_ttl
        self._maxsize = maxsize
        self._access: OrderedDict = OrderedDict()  # LRU tracking

    def get(self, key: str) -> Optional[Any]:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() > expires_at:
            self._store.pop(key, None)
            self._access.pop(key, None)
            return None
        # Bump to most-recently-used
        self._access.pop(key, None)
        self._access[key] = None
        return value

    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        ttl = ttl if ttl is not None else self._default_ttl
        self._store[key] = (time.monotonic() + ttl, value)
        self._access.pop(key, None)
        self._access[key] = None
        self._evict_if_needed()

    def invalidate(self, key: str) -> None:
        self._store.pop(key, None)
        self._access.pop(key, None)

    def clear(self) -> None:
        self._store.clear()
        self._access.clear()

    def _evict_if_needed(self) -> None:
        if self._maxsize <= 0:
            return
        while len(self._store) > self._maxsize:
            # Evict expired first, then oldest (LRU) if still over
            expired = [
                k for k, (exp, _) in self._store.items()
                if time.monotonic() > exp
            ]
            for k in expired:
                self._store.pop(k, None)
                self._access.pop(k, None)
            if len(self._store) > self._maxsize:
                # Pop oldest (first item in OrderedDict)
                oldest = next(iter(self._access))
                self._store.pop(oldest, None)
                self._access.pop(oldest, None)
