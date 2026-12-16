"""
Step 4 — Causal Effect Ranker & Filter
=======================================

Ranks features by |ATE| (absolute causal effect magnitude) and applies
statistical significance filtering using bootstrap confidence intervals
(Patent Claim 5).
"""

import logging
from typing import List, Optional

from cfss.utils import (
    CausalEffectEstimate, IdentifiabilityResult, RankingResult, logger,
)


class CausalEffectRanker:
    """
    Ranks and filters features by causal effect magnitude.

    Parameters
    ----------
    top_k : int or None
        Select top-k features by |effect_size|. If None, use min_effect threshold.
    min_effect : float, default=0.0
        Minimum absolute causal effect threshold (epsilon).
    significance_level : float, default=0.05
        Features with p_value > this are excluded.
    """

    def __init__(self, top_k: Optional[int] = None, min_effect: float = 0.0,
                 significance_level: float = 0.05):
        self.top_k = top_k
        self.min_effect = min_effect
        self.significance_level = significance_level

    def rank_and_filter(
        self,
        estimates: List[CausalEffectEstimate],
        non_identifiable: Optional[List[IdentifiabilityResult]] = None,
    ) -> RankingResult:
        """
        Rank features by |effect_size| and filter by significance + threshold.

        Parameters
        ----------
        estimates : list of CausalEffectEstimate
            Causal effect estimates from Step 3.
        non_identifiable : list of IdentifiabilityResult, optional
            Non-identifiable features from Step 2 (for flagging).

        Returns
        -------
        RankingResult
        """
        logger.info("Step 4: Ranking and filtering features by causal effect...")

        # Sort by scale-invariant ranking magnitude (descending)
        sorted_estimates = sorted(estimates, key=lambda e: e.rank_score, reverse=True)

        selected = []
        rejected = []

        for est in sorted_estimates:
            # Filter 1: Statistical significance (CI excludes zero)
            if not est.significant:
                rejected.append(est)
                continue

            # Filter 2: Minimum effect threshold
            if est.abs_effect < self.min_effect:
                rejected.append(est)
                continue

            selected.append(est)

        # Filter 3: Top-k selection
        if self.top_k is not None and len(selected) > self.top_k:
            rejected.extend(selected[self.top_k:])
            selected = selected[:self.top_k]

        result = RankingResult(
            selected_features=[e.feature for e in selected],
            rankings=selected,
            rejected_features=rejected,
            non_identifiable_features=non_identifiable or [],
        )

        logger.info(
            f"Step 4 complete: {len(selected)} features selected, "
            f"{len(rejected)} rejected, "
            f"{len(result.non_identifiable_features)} non-identifiable."
        )
        return result
