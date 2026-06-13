"""Circuit breaker -- trips after consecutive failures within cooldown window."""

from __future__ import annotations

import time
from typing import Optional

from omnitrade.utils.logger import get_logger

logger = get_logger("omnitrade.circuit_breaker")


class CircuitBreaker:
    """Trips after *threshold* consecutive failures within *window* seconds."""

    def __init__(self, threshold: int = 5, cooldown: int = 300) -> None:
        self.threshold = threshold
        self.cooldown = cooldown  # seconds to wait after tripping
        self._failures: int = 0
        self._tripped_at: Optional[float] = None

    @property
    def is_open(self) -> bool:
        """Pure read — True if tripped and cooldown not elapsed. No side effects."""
        if self._tripped_at is None:
            return False
        return (time.time() - self._tripped_at) <= self.cooldown

    def check_and_reset(self) -> bool:
        """Return True if breaker was open and cooldown elapsed (auto-reset)."""
        if self._tripped_at is None:
            return False
        if time.time() - self._tripped_at > self.cooldown:
            self.reset()
            logger.info("Circuit breaker reset after cooldown")
            return True
        return False

    def record_failure(self) -> None:
        # Auto-reset if cooldown has elapsed (failures were never cleared)
        self.check_and_reset()
        if self.is_open:
            return  # already tripped — cooldown active, don't extend
        self._failures += 1
        if self._failures >= self.threshold:
            self._tripped_at = time.time()
            logger.critical(
                "CIRCUIT BREAKER TRIPPED after %d failures — pausing for %ds",
                self._failures, self.cooldown,
            )

    def record_success(self) -> None:
        self._failures = 0
        self._tripped_at = None

    def reset(self) -> None:
        self._failures = 0
        self._tripped_at = None
