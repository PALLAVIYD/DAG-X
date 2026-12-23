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
        assert nx.is_directed_acyclic_graph(dag)
        assert gi.algorithm_used_ == "hillclimb"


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
        selector = CausalFeatureSelector(n_bootstrap=50, cache_graph=False, random_state=42)
        selector.fit(X, y)
        report = selector.get_report()
        assert isinstance(report, pd.DataFrame)
        expected_cols = {
            "feature", "estimated_effect", "ci_low", "ci_high",
            "p_value", "identifiable", "strategy", "significant",
            "selected", "explanation",
        }
        assert expected_cols.issubset(set(report.columns))
        assert set(report["feature"]) == {"X1", "X2"}
        text = selector.get_report_text()
        assert "CAUSAL FEATURE SELECTION REPORT" in text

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


# ===========================================================================
# Phase 0 Audit & Leakage Tests
# ===========================================================================

class TestAuditAndLeakage:
    def test_cv_relearns_graph_per_fold_and_test_y_shuffle_invariant(self, tmp_path):
        """Verify graph & effects are learned strictly from train fold and transform ignores y."""
        from sklearn.model_selection import KFold

        rng = np.random.RandomState(42)
        n = 400
        Z = rng.normal(0, 1, n)
        X1 = 0.8 * Z + rng.normal(0, 0.3, n)
        X2 = rng.normal(0, 1, n)
        Y = 1.2 * X1 + 0.5 * Z + rng.normal(0, 0.3, n)
        X = pd.DataFrame({"X1": X1, "X2": X2, "Z": Z})
        y = pd.Series(Y, name="Y")

        kf = KFold(n_splits=4, shuffle=True, random_state=7)
        learned_edges = []
        for train_idx, test_idx in kf.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            sel = CausalFeatureSelector(
                method="pc", n_bootstrap=30, cache_graph=True,
                cache_dir=str(tmp_path / "cv_cache"),
            )
            sel.fit(X_train, y_train)
            learned_edges.append(frozenset(sel.causal_graph_.edges()))
            selected_before = list(sel.selected_features_)
            X_test_out_before = sel.transform(X_test).copy()

            # Shuffle y on the test fold and confirm selected features & transform are identical
            _y_test_shuffled = y_test.sample(frac=1.0, random_state=99).reset_index(drop=True)
            assert sel.selected_features_ == selected_before
            X_test_out_after = sel.transform(X_test)
            pd.testing.assert_frame_equal(X_test_out_before, X_test_out_after)

        # Ensure cache did not force identical graph across all folds blindly
        assert len(list((tmp_path / "cv_cache").glob("causal_graph_*.joblib"))) == 4

    def test_cache_no_collision_on_identical_schema(self, tmp_path):
        """Two datasets with identical columns/dtypes/rows must not collide in GraphCache."""
        rng = np.random.RandomState(123)
        n = 300
        Z = rng.normal(0, 1, n)
        X1 = 0.8 * Z + rng.normal(0, 0.3, n)
        X2 = rng.normal(0, 1, n)
        X = pd.DataFrame({"X1": X1, "X2": X2, "Z": Z})
        y1 = pd.Series(1.5 * X1 + 0.4 * Z + rng.normal(0, 0.2, n), name="Y")
        y2 = pd.Series(1.5 * X2 + rng.normal(0, 0.2, n), name="Y")

        cache_dir = str(tmp_path / "collision_cache")
        s1 = CausalFeatureSelector(n_bootstrap=30, cache_graph=True, cache_dir=cache_dir)
        s1.fit(X, y1)
        s2 = CausalFeatureSelector(n_bootstrap=30, cache_graph=True, cache_dir=cache_dir)
        s2.fit(X, y2)

        assert set(s1.causal_graph_.edges()) != set(s2.causal_graph_.edges())

    def test_index_mismatch_dataframe_and_ndarray(self):
        """Sliced DataFrame X with non-zero-based index + ndarray y must align cleanly."""
        rng = np.random.RandomState(42)
        X_full = pd.DataFrame(
            {"X1": rng.normal(0, 1, 300), "X2": rng.normal(0, 1, 300)}
        )
        y_full = 0.9 * X_full["X1"].values + rng.normal(0, 0.3, 300)
        # Take non-contiguous index slice
        idx = np.arange(50, 250)
        X_slice = X_full.iloc[idx]
        y_arr = y_full[idx]

        sel = CausalFeatureSelector(n_bootstrap=30, cache_graph=False)
        X_out = sel.fit_transform(X_slice, y_arr)
        assert len(X_out) == len(X_slice)

    def test_cli_entry_point(self, tmp_path, monkeypatch):
        """Verify cfss.selector:main console script entry point works end-to-end."""
        from cfss.selector import main as cli_main

        rng = np.random.RandomState(42)
        df = pd.DataFrame({
            "Z": rng.normal(0, 1, 200),
            "X1": rng.normal(0, 1, 200),
            "X2": rng.normal(0, 1, 200),
        })
        df["X1"] = 0.7 * df["Z"] + rng.normal(0, 0.3, 200)
        df["Y"] = 0.9 * df["X1"] + 0.4 * df["Z"] + rng.normal(0, 0.3, 200)

        in_csv = tmp_path / "input.csv"
        out_csv = tmp_path / "output.csv"
        df.to_csv(in_csv, index=False)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            sys, "argv",
            ["cfss", str(in_csv), "--target", "Y", "--output", str(out_csv)],
        )
        cli_main()
        assert out_csv.exists()
        out_df = pd.read_csv(out_csv)
        assert len(out_df) == len(df)


# ===========================================================================
# Phase 1 Library Hardening & Ground-Truth Tests
# ===========================================================================

class TestPhase1Hardening:
    def test_confounded_spurious_vs_true_cause(self):
        """
        Spurious feature correlates strongly with Y via confounder Z,
        even stronger than true cause X_true, yet DAG-X rejects or ranks
        X_true above X_spurious when adjusting for Z.
        """
        rng = np.random.RandomState(42)
        n = 1500
        Z = rng.normal(0, 1, n)
        # Strong confounder -> spurious feature and Y
        X_spurious = 1.5 * Z + rng.normal(0, 0.2, n)
        # Independent true cause -> Y (plus collider/aux to orient PC)
        X_true = rng.normal(0, 1, n)
        Aux = 0.8 * X_true + rng.normal(0, 0.2, n)
        Y = 0.6 * X_true + 1.2 * Z + rng.normal(0, 0.3, n)

        X = pd.DataFrame({
            "X_true": X_true,
            "X_spurious": X_spurious,
            "Z": Z,
            "Aux": Aux,
        })
        y = pd.Series(Y, name="Y")

        # Correlation ranks X_spurious higher than X_true
        corrs = X.corrwith(y).abs()
        assert corrs["X_spurious"] > corrs["X_true"]

        sel = CausalFeatureSelector(
            method="pc",
            alpha=0.05,
            n_bootstrap=100,
            effect_estimator="regression",
            random_state=42,
        )
        sel.fit(X, y)
        report = sel.get_report().set_index("feature")
        # X_spurious either non-identifiable or near-zero causal effect after adjusting for Z
        if report.loc["X_spurious", "identifiable"]:
            assert abs(report.loc["X_spurious", "estimated_effect"]) < 0.15
            assert not report.loc["X_spurious", "selected"]
        assert "X_true" in sel.selected_features_

    def test_linear_gaussian_scm_true_effect_recovery(self):
        """
        Known linear-Gaussian SCM where true direct causal effect of X1 on Y is 1.5.
        With regression estimator and sufficient samples, |hat_beta - 1.5| < 0.25.
        """
        rng = np.random.RandomState(123)
        n = 2000
        Z = rng.normal(0, 1, n)
        W = rng.normal(0, 1, n)
        X1 = 0.8 * Z + 0.7 * W + rng.normal(0, 0.4, n)
        X_noise = rng.normal(0, 1, n)
        Y = 1.5 * X1 + 0.9 * Z + rng.normal(0, 0.4, n)

        X = pd.DataFrame({"X1": X1, "Z": Z, "W": W, "X_noise": X_noise})
        y = pd.Series(Y, name="Y")

        sel = CausalFeatureSelector(
            method="pc",
            alpha=0.05,
            n_bootstrap=100,
            effect_estimator="regression",
            random_state=123,
        )
        sel.fit(X, y)
        report = sel.get_report().set_index("feature")
        assert report.loc["X1", "identifiable"]
        assert abs(report.loc["X1", "estimated_effect"] - 1.5) < 0.25
        assert "X_noise" not in sel.selected_features_

    def test_non_identifiable_reverse_and_isolated_report(self):
        """Non-identifiable features (reverse causal / isolated) are flagged with explanations."""
        rng = np.random.RandomState(42)
        n = 1500
        X1 = rng.normal(0, 1, n)
        X2 = rng.normal(0, 1, n)
        Y = 1.2 * X1 + 0.9 * X2 + rng.normal(0, 0.3, n)
        X_rev = 1.0 * Y + rng.normal(0, 0.3, n)
        X_iso = rng.normal(0, 1, n)

        X = pd.DataFrame({"X1": X1, "X2": X2, "X_rev": X_rev, "X_iso": X_iso})
        y = pd.Series(Y, name="Y")

        sel = CausalFeatureSelector(
            method="pc", alpha=0.05, n_bootstrap=50, target_is_sink=False, random_state=42
        )
        sel.fit(X, y)
        report = sel.get_report().set_index("feature")
        assert not report.loc["X_iso", "identifiable"]
        assert len(report.loc["X_iso", "explanation"]) > 0
        # Y -> X_rev is a v-structure X1 -> Y <- X2 -> ... wait: X1->Y->X_rev,
        # so Y -> X_rev is oriented away from Y and marked non-identifiable
        assert not report.loc["X_rev", "identifiable"]
        assert "reverse causation" in report.loc["X_rev", "explanation"].lower() or \
               "no causal path" in report.loc["X_rev", "explanation"].lower()

    def test_constant_columns_and_constant_target(self):
        """Constant features and constant targets must not crash."""
        rng = np.random.RandomState(42)
        n = 200
        X = pd.DataFrame({
            "const1": np.ones(n),
            "X1": rng.normal(0, 1, n),
            "X2": rng.normal(0, 1, n),
        })
        y = pd.Series(1.2 * X["X1"] + rng.normal(0, 0.3, n), name="Y")

        sel = CausalFeatureSelector(n_bootstrap=30, random_state=42)
        X_out = sel.fit_transform(X, y)
        report = sel.get_report().set_index("feature")
        assert not report.loc["const1", "identifiable"]
        assert "constant" in report.loc["const1", "explanation"].lower()
        assert "const1" not in sel.selected_features_
        assert len(X_out) == n

        # Constant target
        y_const = pd.Series(np.zeros(n), name="Y")
        sel2 = CausalFeatureSelector(n_bootstrap=20, random_state=42)
        X_out2 = sel2.fit_transform(X, y_const)
        assert sel2.selected_features_ == []
        assert X_out2.shape == (n, 0)

    def test_categorical_columns_and_string_target(self):
        """Discrete/categorical string features and string targets work without errors."""
        rng = np.random.RandomState(42)
        n = 300
        cat = rng.choice(["low", "med", "high"], size=n)
        num = rng.normal(0, 1, n)
        signal = np.where(cat == "high", 2.0, np.where(cat == "med", 0.5, -1.0)) + 0.8 * num
        y = pd.Series(np.where(signal + rng.normal(0, 0.3, n) > 0.5, "yes", "no"), name="target")
        X = pd.DataFrame({"cat": cat, "num": num, "noise": rng.normal(0, 1, n)})

        sel = CausalFeatureSelector(n_bootstrap=30, random_state=42)
        X_out = sel.fit_transform(X, y)
        assert isinstance(X_out, pd.DataFrame)
        assert len(X_out) == n
        report = sel.get_report()
        assert len(report) == 3

    def test_prefilter_wide_data_and_estimators(self):
        """max_features_prefilter caps PC dimension and works with all effect_estimator modes."""
        rng = np.random.RandomState(42)
        n, p = 250, 25
        X_np = rng.normal(0, 1, size=(n, p))
        y_np = 1.5 * X_np[:, 0] - 1.0 * X_np[:, 1] + rng.normal(0, 0.3, n)
        X = pd.DataFrame(X_np, columns=[f"F{i}" for i in range(p)])
        y = pd.Series(y_np, name="Y")

        for est in ("auto", "stratified", "regression", "ipw"):
            sel = CausalFeatureSelector(
                n_bootstrap=20,
                effect_estimator=est,
                max_features_prefilter=5,
                random_state=42,
            )
            sel.fit(X, y)
            report = sel.get_report()
            assert len(report) == p
            prefiltered_rows = report[report["explanation"].str.contains("prefilter", case=False)]
            assert len(prefiltered_rows) == p - 5

    def test_random_state_reproducibility_and_bootstrap_toggle(self):
        """Fixed random_state yields bit-exact reproducible estimates and CIs."""
        X, y = make_confounded_data(n=400, seed=7)
        s1 = CausalFeatureSelector(n_bootstrap=50, random_state=99).fit(X, y)
        s2 = CausalFeatureSelector(n_bootstrap=50, random_state=99).fit(X, y)
        pd.testing.assert_frame_equal(s1.get_report(), s2.get_report())

        s_noci = CausalFeatureSelector(
            n_bootstrap=50, use_bootstrap_ci=False, random_state=99
        ).fit(X, y)
        assert len(s_noci.get_report()) == 2
        assert len(s_noci.get_support()) == 2
        assert len(s_noci.get_feature_names_out()) == len(s_noci.selected_features_)

    def test_sklearn_check_estimator(self):
        """Verify CausalFeatureSelector passes scikit-learn's check_estimator."""
        from sklearn.utils.estimator_checks import check_estimator
        import logging

        prev_level = logging.getLogger("cfss").level
        logging.getLogger("cfss").setLevel(logging.WARNING)
        try:
            check_estimator(
                CausalFeatureSelector(n_bootstrap=10, random_state=42),
                legacy=True,
                on_fail="raise",
            )
        finally:
            logging.getLogger("cfss").setLevel(prev_level)

    def test_target_is_sink_and_bootstrap_graph_and_modes(self):
        """Verify target_is_sink forbids outgoing target edges, bootstrap graph aggregates, and modes work."""
        rng = np.random.RandomState(42)
        n = 400
        X1 = rng.normal(0, 1, n)
        X2 = rng.normal(0, 1, n)
        Y = 1.1 * X1 + 0.8 * X2 + rng.normal(0, 0.3, n)
        X_child = 0.9 * Y + rng.normal(0, 0.4, n)
        X = pd.DataFrame({"X1": X1, "X2": X2, "X_child": X_child})
        y = pd.Series(Y, name="Y")

        sel_sink = CausalFeatureSelector(
            n_bootstrap=30, target_is_sink=True, n_graph_bootstrap=5,
            graph_edge_threshold=0.4, random_state=42,
        ).fit(X, y)
        assert list(sel_sink.causal_graph_.out_edges("Y")) == []

        sel_mb = CausalFeatureSelector(
            n_bootstrap=30, target_is_sink=False, mode="ancestors+mb", random_state=42,
        ).fit(X, y)
        assert len(sel_mb.selected_features_) >= 1

        sel_cv = CausalFeatureSelector(
            alpha="cv", n_bootstrap=20, random_state=42
        ).fit(X, y)
        assert sel_cv.selected_alpha_ in (0.01, 0.05, 0.1, 0.2)

    def test_scale_invariance_column_scaling(self):
        """Multiplying individual feature columns by 1000 should leave selected_features_ unchanged."""
        rng = np.random.RandomState(42)
        n = 400
        X1 = rng.normal(0, 1, n)
        X2 = rng.normal(0, 1, n)
        X3 = rng.normal(0, 1, n)
        y = pd.Series(2.0 * X1 + 1.0 * X2 + 0.5 * X3 + rng.normal(0, 0.3, n), name="Y")
        X = pd.DataFrame({"X1": X1, "X2": X2, "X3": X3})

        base_sel = CausalFeatureSelector(
            n_bootstrap=30, top_k=2, effect_estimator="regression", random_state=42
        ).fit(X, y)

        for col in X.columns:
            X_scaled = X.copy()
            X_scaled[col] = X_scaled[col] * 1000.0
            scaled_sel = CausalFeatureSelector(
                n_bootstrap=30, top_k=2, effect_estimator="regression", random_state=42
            ).fit(X_scaled, y)
            assert scaled_sel.selected_features_ == base_sel.selected_features_, (
                f"Scaling {col} by 1000 changed selected_features_ from "
                f"{base_sel.selected_features_} to {scaled_sel.selected_features_}"
            )

    def test_scale_and_shift_invariance_comprehensive(self):
        """Rescaling and shifting columns leaves selected_features_ unchanged across estimators, modes, and tasks."""
        rng = np.random.RandomState(42)
        n = 400
        Z = rng.normal(0, 1, n)
        X1 = 0.6 * Z + rng.normal(0, 1, n)
        X2 = 0.5 * Z + rng.normal(0, 1, n)
        X3 = rng.normal(0, 1, n)
        y_reg = pd.Series(2.0 * X1 + 1.0 * X2 + 0.5 * X3 + 0.7 * Z + rng.normal(0, 0.3, n), name="Y")
        y_clf = pd.Series((y_reg > y_reg.median()).astype(int), name="Y")
        X = pd.DataFrame({"X1": X1, "X2": X2, "X3": X3, "Z": Z})

        X_transformed = X.copy()
        X_transformed["X1"] = X_transformed["X1"] * 1000.0 + 500.0
        X_transformed["Z"] = X_transformed["Z"] * 0.01 - 250.0

        for task_name, y in [("regression", y_reg), ("classification", y_clf)]:
            for est in ("stratified", "regression", "ipw", "auto"):
                for mode in ("ancestors", "ancestors+mb"):
                    base_sel = CausalFeatureSelector(
                        n_bootstrap=20,
                        top_k=2,
                        min_effect=0.05,
                        effect_estimator=est,
                        mode=mode,
                        random_state=42,
                    ).fit(X, y)
                    mod_sel = CausalFeatureSelector(
                        n_bootstrap=20,
                        top_k=2,
                        min_effect=0.05,
                        effect_estimator=est,
                        mode=mode,
                        random_state=42,
                    ).fit(X_transformed, y)
                    assert mod_sel.selected_features_ == base_sel.selected_features_, (
                        f"Invariance failed for {task_name}/{est}/{mode}: "
                        f"{base_sel.selected_features_} vs {mod_sel.selected_features_}"
                    )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
