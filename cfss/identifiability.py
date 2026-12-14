"""
Step 2 — Identifiability Checker
=================================

Checks whether P(Y | do(Xi)) is identifiable for each feature.
Implements backdoor criterion, frontdoor criterion, and IPW fallback.
Non-identifiable features are flagged with explanations (Patent Claim 4).
"""

import logging
from typing import Dict, List, Set, Optional

import networkx as nx

from cfss.utils import (
    IdentifiabilityResult, STRATEGY_BACKDOOR, STRATEGY_FRONTDOOR,
    STRATEGY_IPW, STRATEGY_NONE, logger,
)


class IdentifiabilityChecker:
    """Checks identifiability of P(Y|do(Xi)) for each feature given a DAG."""

    def check_all(self, dag: nx.DiGraph, features: List[str],
                  target: str) -> Dict[str, IdentifiabilityResult]:
        """Check identifiability for all features."""
        logger.info(f"Step 2: Checking identifiability for {len(features)} features...")
        results = {}
        for feature in features:
            results[feature] = self.check(dag, feature, target)
        n_ident = sum(1 for r in results.values() if r.identifiable)
        logger.info(f"Step 2 complete: {n_ident} identifiable, {len(results)-n_ident} non-identifiable.")
        return results

    def check(self, dag: nx.DiGraph, feature: str, target: str) -> IdentifiabilityResult:
        """Check if P(Y|do(feature)) is identifiable. Tries backdoor → frontdoor → IPW → flag."""
        if feature not in dag.nodes:
            return IdentifiabilityResult(feature=feature, identifiable=False,
                strategy=STRATEGY_NONE, explanation=f"'{feature}' not in causal graph.")
        if target not in dag.nodes:
            return IdentifiabilityResult(feature=feature, identifiable=False,
                strategy=STRATEGY_NONE, explanation=f"'{target}' not in causal graph.")

        if not nx.has_path(dag, feature, target):
            return IdentifiabilityResult(feature=feature, identifiable=False,
                strategy=STRATEGY_NONE, explanation=f"No causal path from '{feature}' to '{target}'.")

        # Try Backdoor
        backdoor_set = self._find_backdoor_set(dag, feature, target)
        if backdoor_set is not None:
            return IdentifiabilityResult(feature=feature, identifiable=True,
                strategy=STRATEGY_BACKDOOR, adjustment_set=backdoor_set,
                explanation=f"Identifiable via backdoor. Adjustment set: {backdoor_set or '{empty}'}.")

        # Try Frontdoor
        mediators = self._find_frontdoor_set(dag, feature, target)
        if mediators is not None:
            return IdentifiabilityResult(feature=feature, identifiable=True,
                strategy=STRATEGY_FRONTDOOR, adjustment_set=mediators,
                explanation=f"Identifiable via frontdoor. Mediators: {mediators}.")

        # Try IPW
        if nx.has_path(dag, feature, target) or nx.has_path(dag, target, feature):
            parents = set(dag.predecessors(feature))
            if parents:
                return IdentifiabilityResult(feature=feature, identifiable=True,
                    strategy=STRATEGY_IPW, adjustment_set=parents,
                    explanation=f"Estimated via IPW using parents: {parents}.")

        # Non-identifiable
        return IdentifiabilityResult(feature=feature, identifiable=False,
            strategy=STRATEGY_NONE,
            explanation=self._explain_non_identifiability(dag, feature, target))

    def _find_backdoor_set(self, dag: nx.DiGraph, treatment: str,
                           outcome: str) -> Optional[Set[str]]:
        """Find valid backdoor adjustment set (Pearl's backdoor criterion)."""
        descendants_of_x = nx.descendants(dag, treatment)
        parents_of_x = set(dag.predecessors(treatment))
        if not parents_of_x:
            return set()  # No confounders, empty set is valid
        backdoor_set = parents_of_x - descendants_of_x - {outcome}
        if backdoor_set & descendants_of_x:
            return None
        return backdoor_set

    def _find_frontdoor_set(self, dag: nx.DiGraph, treatment: str,
                            outcome: str) -> Optional[Set[str]]:
        """Find valid frontdoor adjustment set via mediators."""
        try:
            paths = list(nx.all_simple_paths(dag, treatment, outcome))
        except nx.NetworkXError:
            return None
        if not paths:
            return None
        mediators = set()
        for path in paths:
            mediators.update(path[1:-1])
        if not mediators:
            return None
        for path in paths:
            if not set(path[1:-1]) & mediators:
                return None
        return mediators

    def _explain_non_identifiability(self, dag: nx.DiGraph, feature: str,
                                     target: str) -> str:
        """Generate human-readable explanation for non-identifiability (Claim 4)."""
        has_fwd = nx.has_path(dag, feature, target)
        has_rev = nx.has_path(dag, target, feature)
        if not has_fwd and not has_rev:
            return (f"No causal path between '{feature}' and '{target}'. "
                    f"The feature may be causally independent of the target.")
        elif has_rev and not has_fwd:
            return (f"'{target}' causes '{feature}' (reverse causation). "
                    f"Intervening on '{feature}' would not affect '{target}'.")
        return (f"Path exists from '{feature}' to '{target}', but no valid "
                f"adjustment set found. Possible unobserved confounding.")
