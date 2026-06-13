"""Alpha zoo — 452 quant factors from WorldQuant 101, GTJA 191, Qlib 158, and academic research.

Usage::

    from omnitrade.features.alpha_zoo import AlphaRegistry, AlphaZooFeatures

    registry = AlphaRegistry()
    features = registry.compute_all(panel, max_alphas=50)
"""

from omnitrade.features.alpha_zoo.registry import AlphaRegistry, AlphaMeta, Alpha
from omnitrade.features.alpha_zoo.features import AlphaZooFeatures

__all__ = ["AlphaRegistry", "AlphaMeta", "Alpha", "AlphaZooFeatures"]
