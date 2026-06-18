"""
Unit and integration tests for the CFSS pipeline.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import networkx as nx
import pytest

from cfss.utils import (
    IdentifiabilityResult, CausalEffectEstimate, RankingResult,
    detect_variable_type, detect_data_types, binarize_treatment,
    compute_schema_fingerprint, STRATEGY_BACKDOOR, STRATEGY_FRONTDOOR,
    STRATEGY_IPW, STRATEGY_NONE,
)
from cfss.graph_inference import CausalGraphInference
from cfss.identifiability import IdentifiabilityChecker
from cfss.do_calculus_engine import DoCalculusEngine
from cfss.ranker import CausalEffectRanker
from cfss.selector import CausalFeatureSelector
from cfss.cache import GraphCache


# ===========================================================================
# Fixtures
# ===========================================================================

def make_simple_data(n=500, seed=42):
    """Create simple synthetic data with known causal structure: X1 → Y, X2 noise."""
    rng = np.random.RandomState(seed)
    X1 = rng.normal(0, 1, n)
    X2 = rng.normal(0, 1, n)  # noise
    Y = 0.8 * X1 + rng.normal(0, 0.3, n)
    X = pd.DataFrame({"X1": X1, "X2": X2})
    y = pd.Series(Y, name="Y")
    return X, y


def make_confounded_data(n=500, seed=42):
    """Create data with a confounder: Z → X, Z → Y."""
    rng = np.random.RandomState(seed)
    Z = rng.normal(0, 1, n)
    X1 = 0.7 * Z + rng.normal(0, 0.3, n)
    Y = 0.5 * X1 + 0.4 * Z + rng.normal(0, 0.3, n)
    X = pd.DataFrame({"X1": X1, "Z": Z})
    y = pd.Series(Y, name="Y")
    return X, y


def make_known_dag():
    """Create a known DAG: Z → X1, Z → Y, X1 → Y, X2 (isolated)."""
    dag = nx.DiGraph()
    dag.add_edges_from([("Z", "X1"), ("Z", "Y"), ("X1", "Y")])
    dag.add_node("X2")  # isolated node
    return dag


# ===========================================================================
# Test: Utils
# ===========================================================================

class TestUtils:
    def test_detect_continuous(self):
        s = pd.Series(np.random.randn(100))
        assert detect_variable_type(s) == "continuous"

    def test_detect_discrete(self):
        s = pd.Series(["a", "b", "c"] * 30)
        assert detect_variable_type(s) == "discrete"

    def test_detect_discrete_few_unique(self):
        s = pd.Series([1, 2, 3, 1, 2, 3] * 20)
        assert detect_variable_type(s) == "discrete"

    def test_detect_data_types_continuous(self):
        df = pd.DataFrame(np.random.randn(50, 3), columns=["A", "B", "C"])
        assert detect_data_types(df) == "continuous"

    def test_binarize_binary(self):
        s = pd.Series([0, 1, 0, 1, 1])
        result = binarize_treatment(s)
        assert set(result.unique()) == {0, 1}

    def test_binarize_continuous(self):
        s = pd.Series(np.random.randn(100))
        result = binarize_treatment(s)
        assert set(result.unique()) == {0, 1}

    def test_schema_fingerprint_changes(self):
        df1 = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
        df2 = pd.DataFrame({"A": [1, 2], "C": [3, 4]})  # different column
        fp1 = compute_schema_fingerprint(df1)
        fp2 = compute_schema_fingerprint(df2)
        assert fp1 != fp2

    def test_schema_fingerprint_stable(self):
        df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
        assert compute_schema_fingerprint(df) == compute_schema_fingerprint(df)


# ===========================================================================
# Test: Graph Inference
# ===========================================================================

class TestGraphInference:
    def test_produces_dag(self):
        X, y = make_simple_data(n=300)
        gi = CausalGraphInference(method="pc", alpha=0.05)
        dag = gi.fit(X, y)
        assert isinstance(dag, nx.DiGraph)
        assert nx.is_directed_acyclic_graph(dag)

    def test_contains_all_nodes(self):
        X, y = make_simple_data(n=300)
        gi = CausalGraphInference(method="pc")
        dag = gi.fit(X, y)
        assert "X1" in dag.nodes
        assert "Y" in dag.nodes

    def test_hillclimb_fallback(self):
        X, y = make_simple_data(n=300)
        gi = CausalGraphInference(method="hillclimb")
        dag = gi.fit(X, y)
        assert isinstance(dag, nx.DiGraph)


# ===========================================================================
# Test: Identifiability Checker
# ===========================================================================

class TestIdentifiability:
    def test_backdoor_identifiable(self):
        dag = make_known_dag()
        checker = IdentifiabilityChecker()
        result = checker.check(dag, "X1", "Y")
        assert result.identifiable
        assert result.strategy == STRATEGY_BACKDOOR

    def test_isolated_node(self):
        dag = make_known_dag()
        checker = IdentifiabilityChecker()
        result = checker.check(dag, "X2", "Y")
        # X2 has no path to Y, should be non-identifiable
        assert not result.identifiable

    def test_check_all(self):
        dag = make_known_dag()
        checker = IdentifiabilityChecker()
        results = checker.check_all(dag, ["X1", "X2", "Z"], "Y")
        assert len(results) == 3
        assert results["X1"].identifiable

    def test_missing_node(self):
        dag = make_known_dag()
        checker = IdentifiabilityChecker()
        result = checker.check(dag, "MISSING", "Y")
        assert not result.identifiable


# ===========================================================================
# Test: Do-Calculus Engine
# ===========================================================================

class TestDoCalculusEngine:
    def test_backdoor_estimate(self):
        X, y = make_simple_data(n=500)
        engine = DoCalculusEngine(n_bootstrap=50)
        id_result = IdentifiabilityResult(
            feature="X1", identifiable=True,
            strategy=STRATEGY_BACKDOOR, adjustment_set=set(),
        )
        data = pd.concat([X, y], axis=1)
        est = engine.estimate(data, "X1", "Y", id_result)
        assert isinstance(est, CausalEffectEstimate)
        # True effect is ~0.8, estimate should be in the right ballpark
        assert abs(est.effect_size) > 0.1

    def test_noise_feature_small_effect(self):
        X, y = make_simple_data(n=500)
        engine = DoCalculusEngine(n_bootstrap=50)
        id_result = IdentifiabilityResult(
            feature="X2", identifiable=True,
            strategy=STRATEGY_BACKDOOR, adjustment_set=set(),
        )
        data = pd.concat([X, y], axis=1)
        est = engine.estimate(data, "X2", "Y", id_result)
        # Noise feature should have small or non-significant effect
        assert abs(est.effect_size) < abs(
            engine.estimate(data, "X1", "Y",
                IdentifiabilityResult(feature="X1", identifiable=True,
                    strategy=STRATEGY_BACKDOOR, adjustment_set=set())
            ).effect_size
        )


# ===========================================================================
# Test: Ranker
# ===========================================================================

class TestRanker:
    def test_ranking_order(self):
        estimates = [
            CausalEffectEstimate("A", 0.1, -0.05, 0.25, significant=False),
            CausalEffectEstimate("B", 0.8, 0.5, 1.1, significant=True),
            CausalEffectEstimate("C", 0.5, 0.2, 0.8, significant=True),
        ]
        ranker = CausalEffectRanker()
        result = ranker.rank_and_filter(estimates)
        assert result.selected_features == ["B", "C"]
        assert "A" not in result.selected_features

    def test_top_k(self):
        estimates = [
            CausalEffectEstimate("A", 0.9, 0.5, 1.3, significant=True),
            CausalEffectEstimate("B", 0.7, 0.3, 1.1, significant=True),
            CausalEffectEstimate("C", 0.5, 0.1, 0.9, significant=True),
        ]
        ranker = CausalEffectRanker(top_k=2)
        result = ranker.rank_and_filter(estimates)
        assert len(result.selected_features) == 2

    def test_min_effect_threshold(self):
        estimates = [
            CausalEffectEstimate("A", 0.9, 0.5, 1.3, significant=True),
            CausalEffectEstimate("B", 0.02, 0.001, 0.04, significant=True),
        ]
        ranker = CausalEffectRanker(min_effect=0.1)
        result = ranker.rank_and_filter(estimates)
        assert "A" in result.selected_features
        assert "B" not in result.selected_features


# ===========================================================================
# Test: CausalFeatureSelector (sklearn integration)
# ===========================================================================

class TestSelector:
    def test_fit_transform(self):
        X, y = make_simple_data(n=300)
        selector = CausalFeatureSelector(
            method="pc", n_bootstrap=50, cache_graph=False,
        )
        X_selected = selector.fit_transform(X, y)
        assert isinstance(X_selected, pd.DataFrame)
        assert hasattr(selector, "selected_features_")
        assert hasattr(selector, "causal_graph_")

    def test_report_generation(self):
        X, y = make_simple_data(n=300)
        selector = CausalFeatureSelector(n_bootstrap=50, cache_graph=False)
        selector.fit(X, y)
        report = selector.get_report()
        assert "CAUSAL FEATURE SELECTION REPORT" in report

    def test_numpy_input(self):
        rng = np.random.RandomState(42)
        X_np = rng.randn(200, 3)
        y_np = 0.5 * X_np[:, 0] + rng.randn(200) * 0.3
        selector = CausalFeatureSelector(n_bootstrap=30, cache_graph=False)
        selector.fit(X_np, y_np)
        assert hasattr(selector, "selected_features_")


# ===========================================================================
# Test: Graph Cache
# ===========================================================================

class TestCache:
    def test_cache_roundtrip(self, tmp_path):
        cache = GraphCache(cache_dir=str(tmp_path / "test_cache"))
        dag = nx.DiGraph()
        dag.add_edges_from([("A", "B"), ("B", "C")])
        fp = "test_fingerprint_123"

        cache.put(dag, fp)
        retrieved = cache.get(fp)
        assert retrieved is not None
        assert set(retrieved.edges()) == set(dag.edges())

    def test_cache_invalidation(self, tmp_path):
        cache = GraphCache(cache_dir=str(tmp_path / "test_cache2"))
        dag = nx.DiGraph()
        dag.add_edge("A", "B")

        cache.put(dag, "fp1")
        assert cache.get("fp1") is not None
        assert cache.get("fp2") is None  # different fingerprint → miss


# ===========================================================================
# Integration Test
# ===========================================================================

class TestIntegration:
    def test_full_pipeline(self):
        """End-to-end: generate data → fit → transform → verify."""
        rng = np.random.RandomState(42)
        n = 400
        X1 = rng.normal(0, 1, n)
        X2 = rng.normal(0, 1, n)  # noise
        Y = 0.8 * X1 + rng.normal(0, 0.3, n)

        X = pd.DataFrame({"cause": X1, "noise": X2})
        y = pd.Series(Y, name="target")

        selector = CausalFeatureSelector(
            method="pc", n_bootstrap=100, cache_graph=False,
        )
        X_out = selector.fit_transform(X, y)

        # Should have at least identified something
        assert hasattr(selector, "selected_features_")
        assert hasattr(selector, "causal_graph_")
        assert isinstance(selector.ranking_, RankingResult)

    def test_sklearn_pipeline_compat(self):
        """Verify CFSS works inside an sklearn Pipeline."""
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LinearRegression

        X, y = make_confounded_data(n=500)

        pipe = Pipeline([
            ("causal", CausalFeatureSelector(n_bootstrap=30, cache_graph=False)),
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ])
        pipe.fit(X, y)
        predictions = pipe.predict(X)
        assert predictions.shape[0] == len(y)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
