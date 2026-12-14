"""
Step 5 — CausalFeatureSelector (sklearn Transformer)
=====================================================

The main user-facing API. A scikit-learn compatible transformer that
orchestrates Steps 1-4 of the CFSS pipeline.

Usage:
    >>> from cfss import CausalFeatureSelector
    >>> selector = CausalFeatureSelector(top_k=10)
    >>> X_causal = selector.fit_transform(X, y)
    >>> print(selector.selected_features_)
    >>> print(selector.causal_effects_)

Patent Claim 2: System with pipeline interface exposing said system as
a stateless transformer compatible with standard ML workflow orchestrators.
"""

import logging
from typing import Optional, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from cfss.graph_inference import CausalGraphInference
from cfss.identifiability import IdentifiabilityChecker
from cfss.do_calculus_engine import DoCalculusEngine
from cfss.ranker import CausalEffectRanker
from cfss.cache import GraphCache
from cfss.utils import (
    RankingResult, compute_data_fingerprint, logger,
)


class CausalFeatureSelector(BaseEstimator, TransformerMixin):
    """
    Causal Feature Selection System — scikit-learn compatible transformer.

    Selects features based on estimated causal interventional effects
    P(Y|do(X)) rather than observational statistical correlation.

    Parameters
    ----------
    method : str, default='pc'
        Causal discovery algorithm ('pc' or 'hillclimb').
    alpha : float, default=0.05
        Significance level for CI tests in graph discovery.
    top_k : int or None, default=None
        Select top-k features. If None, select all significant features.
    min_effect : float, default=0.0
        Minimum |ATE| threshold for feature inclusion.
    n_bootstrap : int, default=500
        Number of bootstrap resamples for confidence intervals.
    cache_graph : bool, default=True
        Whether to cache the inferred DAG (Patent Claim 3).
    cache_dir : str or None, default=None
        Directory for graph cache storage.

    Attributes (set after fit)
    ----------
    causal_graph_ : nx.DiGraph
        The inferred causal DAG.
    identifiability_ : dict
        Per-feature identifiability results.
    causal_effects_ : list
        Causal effect estimates for identifiable features.
    ranking_ : RankingResult
        Full ranking and filtering output.
    selected_features_ : list of str
        Names of causally-validated selected features.
    """

    def __init__(self, method: str = "pc", alpha: float = 0.05,
                 top_k: Optional[int] = None, min_effect: float = 0.0,
                 n_bootstrap: int = 500, cache_graph: bool = True,
                 cache_dir: Optional[str] = None):
        self.method = method
        self.alpha = alpha
        self.top_k = top_k
        self.min_effect = min_effect
        self.n_bootstrap = n_bootstrap
        self.cache_graph = cache_graph
        self.cache_dir = cache_dir

    def fit(self, X, y):
        """
        Run the full causal feature selection pipeline.

        Steps:
        1. Infer causal DAG from data
        2. Check identifiability per feature
        3. Estimate causal effects (do-calculus approximation)
        4. Rank and filter features

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            Feature matrix.
        y : pd.Series or np.ndarray
            Target variable.

        Returns
        -------
        self
        """
        # --- Input validation & conversion ---
        X_df, y_series = self._validate_inputs(X, y)
        target_name = y_series.name
        if target_name in X_df.columns:
            target_name = "__cfss_target__"
            y_series = y_series.copy()
            y_series.name = target_name

        logger.info("=" * 60)
        logger.info("CFSS Pipeline Starting")
        logger.info(f"  Features: {X_df.shape[1]}, Samples: {X_df.shape[0]}")
        logger.info("=" * 60)

        # --- Step 1: Causal Graph Inference ---
        dag = self._infer_graph(X_df, y_series)
        self.causal_graph_ = dag

        # --- Step 2: Identifiability Checking ---
        checker = IdentifiabilityChecker()
        features = X_df.columns.tolist()
        self.identifiability_ = checker.check_all(dag, features, target_name)

        # --- Step 3: Do-Calculus Approximation ---
        engine = DoCalculusEngine(
            n_bootstrap=self.n_bootstrap, random_state=42
        )
        combined_data = X_df.copy()
        combined_data[target_name] = y_series.values
        self.causal_effects_ = engine.estimate_all(
            combined_data, self.identifiability_, target_name
        )

        # --- Step 4: Ranking & Filtering ---
        ranker = CausalEffectRanker(
            top_k=self.top_k, min_effect=self.min_effect,
        )
        non_identifiable = [
            r for r in self.identifiability_.values() if not r.identifiable
        ]
        self.ranking_ = ranker.rank_and_filter(
            self.causal_effects_, non_identifiable
        )
        self.selected_features_ = self.ranking_.selected_features

        logger.info("=" * 60)
        logger.info(f"CFSS Pipeline Complete: {len(self.selected_features_)} features selected")
        logger.info(f"  Selected: {self.selected_features_}")
        logger.info("=" * 60)

        return self

    def transform(self, X):
        """
        Transform X by selecting only causally-validated features.

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            Feature matrix.

        Returns
        -------
        pd.DataFrame or np.ndarray
            Subset of X with only selected features.
        """
        if not hasattr(self, "selected_features_"):
            raise RuntimeError("CausalFeatureSelector has not been fitted. Call fit() first.")

        if isinstance(X, pd.DataFrame):
            return X[self.selected_features_]
        else:
            # numpy array — use column indices
            X_df = pd.DataFrame(X, columns=[f"X{i}" for i in range(X.shape[1])])
            indices = [X_df.columns.get_loc(f) for f in self.selected_features_
                       if f in X_df.columns]
            return X[:, indices]

    def get_report(self) -> str:
        """Generate a human-readable report of the causal feature selection."""
        if not hasattr(self, "ranking_"):
            return "Pipeline has not been fitted yet."

        lines = [
            "=" * 60,
            "CAUSAL FEATURE SELECTION REPORT",
            "=" * 60,
            "",
            f"Total features analyzed: {len(self.identifiability_)}",
            f"Identifiable features: {sum(1 for r in self.identifiability_.values() if r.identifiable)}",
            f"Selected features: {len(self.selected_features_)}",
            "",
            "--- SELECTED FEATURES (ranked by |causal effect|) ---",
        ]

        for i, est in enumerate(self.ranking_.rankings, 1):
            lines.append(
                f"  {i}. {est.feature}: ATE={est.effect_size:+.4f} "
                f"CI=[{est.ci_lower:.4f}, {est.ci_upper:.4f}] "
                f"({est.strategy_used})"
            )

        if self.ranking_.rejected_features:
            lines.append("")
            lines.append("--- REJECTED FEATURES ---")
            for est in self.ranking_.rejected_features:
                reason = "CI includes 0" if not est.significant else f"|ATE|={est.abs_effect:.4f} below threshold"
                lines.append(f"  [-] {est.feature}: ATE={est.effect_size:+.4f} — {reason}")

        if self.ranking_.non_identifiable_features:
            lines.append("")
            lines.append("--- NON-IDENTIFIABLE (flagged for review) ---")
            for res in self.ranking_.non_identifiable_features:
                lines.append(f"  [!] {res.feature}: {res.explanation}")

        lines.append("")
        lines.append("=" * 60)
        return "\n".join(lines)

    def _validate_inputs(self, X, y):
        """Convert inputs to pandas types if needed."""
        if isinstance(X, np.ndarray):
            X_df = pd.DataFrame(X, columns=[f"X{i}" for i in range(X.shape[1])])
        elif isinstance(X, pd.DataFrame):
            X_df = X.copy()
        else:
            raise TypeError(f"X must be DataFrame or ndarray, got {type(X)}")

        if isinstance(y, np.ndarray):
            y_series = pd.Series(y, name="target")
        elif isinstance(y, pd.Series):
            y_series = y.copy()
            if y_series.name is None:
                y_series.name = "target"
        else:
            raise TypeError(f"y must be Series or ndarray, got {type(y)}")

        return X_df, y_series

    def _infer_graph(self, X_df, y_series):
        """Run Step 1 with optional content- and config-aware caching."""
        cache = GraphCache(self.cache_dir) if self.cache_graph else None
        combined = X_df.copy()
        combined[y_series.name] = y_series.values

        fingerprint = compute_data_fingerprint(
            combined,
            params={
                "method": self.method,
                "alpha": self.alpha,
                "target": y_series.name,
            },
        ) if cache else None

        # Try cache
        if cache and fingerprint:
            cached_dag = cache.get(fingerprint)
            if cached_dag is not None:
                return cached_dag

        # Run inference
        inferrer = CausalGraphInference(method=self.method, alpha=self.alpha)
        dag = inferrer.fit(X_df, y_series)

        # Cache result
        if cache and fingerprint:
            cache.put(dag, fingerprint, self.method)

        return dag


def main():
    """CLI entry point for CFSS."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="CFSS — Causal Feature Selection System"
    )
    parser.add_argument("input", help="Path to CSV dataset")
    parser.add_argument("--target", required=True, help="Target column name")
    parser.add_argument("--top-k", type=int, default=None, help="Select top-k features")
    parser.add_argument("--min-effect", type=float, default=0.0, help="Min ATE threshold")
    parser.add_argument("--method", default="pc", choices=["pc", "hillclimb"])
    parser.add_argument("--output", default=None, help="Output CSV path")

    args = parser.parse_args()

    data = pd.read_csv(args.input)
    if args.target not in data.columns:
        print(f"Error: target '{args.target}' not found in columns: {list(data.columns)}")
        sys.exit(1)

    X = data.drop(columns=[args.target])
    y = data[args.target]

    selector = CausalFeatureSelector(
        method=args.method, top_k=args.top_k, min_effect=args.min_effect,
    )
    X_selected = selector.fit_transform(X, y)
    print(selector.get_report())

    if args.output:
        X_selected.to_csv(args.output, index=False)
        print(f"\nSelected features saved to: {args.output}")


if __name__ == "__main__":
    main()
