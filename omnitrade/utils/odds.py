"""American odds ↔ decimal odds conversion."""

import logging
import math

logger = logging.getLogger(__name__)


def american_to_decimal(american_odds: float) -> float:
    try:
        if american_odds is None or math.isnan(float(american_odds)):
            logger.warning("american_to_decimal received %s — returning NaN sentinel", american_odds)
            return float("nan")
    except (TypeError, ValueError):
        logger.warning("american_to_decimal received uncoercible value — returning NaN sentinel")
        return float("nan")
    if american_odds > 0:
        return 1.0 + american_odds / 100.0
    elif american_odds < 0:
        return 1.0 + 100.0 / abs(american_odds)
    return 2.0


def decimal_to_american(decimal_odds: float) -> float:
    """Convert decimal odds to American odds.

    Args:
        decimal_odds: Decimal odds (e.g. 1.91, 2.50).

    Returns:
        American odds (positive for > 2.0, negative for < 2.0).
    """
    try:
        if decimal_odds is None or math.isnan(float(decimal_odds)) or decimal_odds <= 1.0:
            return -110
    except (TypeError, ValueError):
        return -110
    if decimal_odds >= 2.0:
        return (decimal_odds - 1.0) * 100.0
    else:
        return -100.0 / (decimal_odds - 1.0)
