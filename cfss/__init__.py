"""
CFSS — Causal Feature Selection System
=======================================

A system for selecting machine learning features based on estimated causal
interventional effects (do-calculus approximation) rather than observational
statistical correlation.

Main API:
    >>> from cfss import CausalFeatureSelector
    >>> selector = CausalFeatureSelector(top_k=10)
    >>> X_causal = selector.fit_transform(X, y)

Modules:
    - graph_inference: Causal DAG discovery (PC algorithm)
    - identifiability: Per-feature identifiability checking
    - do_calculus_engine: Causal effect estimation (backdoor/frontdoor/IPW)
    - ranker: Effect ranking and statistical filtering
    - selector: scikit-learn compatible transformer
    - cache: Graph caching with schema-change detection
    - visualization: Plotting utilities
"""

__version__ = "1.0.0"
__author__ = "CFSS Team"

from cfss.selector import CausalFeatureSelector
from cfss.utils import CausalEffectEstimate, IdentifiabilityResult, RankingResult

__all__ = [
    "CausalFeatureSelector",
    "CausalEffectEstimate",
    "IdentifiabilityResult",
    "RankingResult",
]
