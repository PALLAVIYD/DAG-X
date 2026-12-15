"""
Step 1 — Causal Graph Inference Module
=======================================

Automatically infers a Directed Acyclic Graph (DAG) from tabular
observational data using constraint-based causal discovery.

Primary method: PC algorithm (via pgmpy)
Fallback: Hill-Climb score-based search

No human-specified causal graph is required — this is a key innovation
of the CFSS system (Patent Claim 1, element a).
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import networkx as nx

from cfss.utils import detect_data_types, logger


class CausalGraphInference:
    """
    Infers a causal DAG from observational data.

    Uses the PC algorithm (constraint-based causal discovery) with
    automatic conditional independence test selection based on data types.

    Parameters
    ----------
    method : str, default='pc'
        Discovery algorithm. Options: 'pc', 'hillclimb'.
    alpha : float, default=0.05
        Significance level for conditional independence tests.
    max_cond_vars : int, default=4
        Maximum number of conditioning variables in CI tests.
        Limits computational cost for high-dimensional data.

    Attributes
    ----------
    dag_ : nx.DiGraph
        The learned causal DAG (available after fit).
    ci_test_used_ : str
        The CI test that was auto-selected.
    """

    VALID_CI_TESTS = ("auto", "chi_square", "pearsonr", "fisher_z", "pillai")

    def __init__(self, method: str = "pc", alpha: float = 0.05,
                 max_cond_vars: int = 4, n_jobs: int = 1,
                 ci_test: str = "auto", target_is_sink: bool = True,
                 n_graph_bootstrap: int = 1, graph_edge_threshold: float = 0.5,
                 random_state: Optional[int] = None):
        if ci_test not in self.VALID_CI_TESTS:
            raise ValueError(
                f"Unknown ci_test '{ci_test}'. Choose from {self.VALID_CI_TESTS}."
            )
        self.method = method
        self.alpha = alpha
        self.max_cond_vars = max_cond_vars
        self.n_jobs = n_jobs
        self.ci_test = ci_test
        self.target_is_sink = target_is_sink
        self.n_graph_bootstrap = n_graph_bootstrap
        self.graph_edge_threshold = graph_edge_threshold
        self.random_state = random_state
        self.dag_: Optional[nx.DiGraph] = None
        self.ci_test_used_: Optional[str] = None
        self.algorithm_used_: Optional[str] = None
        self.edge_frequencies_: dict = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> nx.DiGraph:
        """
        Infer a causal DAG from the combined (X, y) dataset.

        When n_graph_bootstrap > 1, runs bootstrap-aggregated graph inference
        and retains directed edges whose frequency exceeds graph_edge_threshold.
        """
        target_name = y.name if y.name else "target"
        data = X.copy()
        data[target_name] = y.values

        logger.info(
            f"Step 1: Inferring causal graph from {data.shape[0]} samples, "
            f"{data.shape[1]} variables using '{self.method}' algorithm..."
        )

        if self.n_graph_bootstrap > 1:
            dag = self._run_bootstrap_aggregated(data, target_name)
        else:
            dag = self._fit_single(data, target_name)
            self.edge_frequencies_ = {e: 1.0 for e in dag.edges()}

        self.dag_ = dag
        logger.info(
            f"Step 1 complete: DAG has {dag.number_of_nodes()} nodes, "
            f"{dag.number_of_edges()} edges."
        )
        return dag

    def _fit_single(self, data: pd.DataFrame, target_name: str) -> nx.DiGraph:
        if self.method == "pc":
            return self._run_pc(data, target_name)
        elif self.method == "hillclimb":
            return self._run_hillclimb(data, target_name)
        else:
            raise ValueError(f"Unknown method: {self.method}. Use 'pc' or 'hillclimb'.")

    def _run_bootstrap_aggregated(
        self, data: pd.DataFrame, target_name: str
    ) -> nx.DiGraph:
        """Bootstrap-aggregated DAG inference keeping edges above frequency threshold."""
        from collections import Counter
        from sklearn.utils import check_random_state

        rng = check_random_state(self.random_state)
        n = len(data)
        edge_counts: Counter = Counter()

        for _ in range(self.n_graph_bootstrap):
            idx = rng.choice(n, size=n, replace=True)
            boot_df = data.iloc[idx].reset_index(drop=True)
            dag_b = self._fit_single(boot_df, target_name)
            for edge in dag_b.edges():
                edge_counts[edge] += 1

        edge_freqs = {
            edge: count / float(self.n_graph_bootstrap)
            for edge, count in edge_counts.items()
        }
        self.edge_frequencies_ = edge_freqs

        dag = nx.DiGraph()
        dag.add_nodes_from(data.columns.tolist())
        kept_edges = [
            (edge, freq)
            for edge, freq in edge_freqs.items()
            if freq > self.graph_edge_threshold
        ]
        for edge, freq in kept_edges:
            if self.target_is_sink and edge[0] == target_name:
                continue
            dag.add_edge(edge[0], edge[1], weight=freq)

        if not nx.is_directed_acyclic_graph(dag):
            dag = self._break_cycles_by_weight(dag)

        self.algorithm_used_ = f"{self.method}_bootstrap"
        return dag

    @staticmethod
    def _break_cycles_by_weight(dag: nx.DiGraph) -> nx.DiGraph:
        """Break cycles by removing the lowest-frequency edge in each cycle."""
        while not nx.is_directed_acyclic_graph(dag):
            try:
                cycle = nx.find_cycle(dag, orientation="original")
                edges_in_cycle = [c[:2] for c in cycle]
                weakest = min(
                    edges_in_cycle,
                    key=lambda e: dag.edges[e].get("weight", 0.0),
                )
                dag.remove_edge(*weakest)
            except nx.NetworkXNoCycle:
                break
        return dag

    def _detect_ci_test(self, data: pd.DataFrame) -> str:
        """
        Auto-select the conditional independence test based on column data types.

        Uses 'chi_square' for purely discrete data, 'pearsonr' for continuous or
        numeric-mixed data (and wide mixed data to avoid Pillai trace O(p^k) blowup),
        and 'pillai' for small mixed datasets with categorical/object columns.
        """
        if self.ci_test != "auto":
            self.ci_test_used_ = self.ci_test
            return self.ci_test

        dtype_class = detect_data_types(data)

        if dtype_class == "discrete":
            ci_test = "chi_square"
        elif dtype_class == "continuous":
            ci_test = "pearsonr"
        else:
            has_non_numeric = any(
                data[c].dtype.name in ("category", "object", "string", "bool")
                for c in data.columns
            )
            ci_test = "pillai" if (has_non_numeric and data.shape[1] <= 8) else "pearsonr"

        self.ci_test_used_ = ci_test
        logger.info(
            f"  Auto-detected data type: {dtype_class} → CI test: {ci_test}"
        )
        return ci_test

    def _build_expert_knowledge(self, columns: list, target_name: str):
        if not self.target_is_sink:
            return None
        try:
            from pgmpy.causal_discovery import ExpertKnowledge
            forbidden = [(target_name, c) for c in columns if c != target_name]
            return ExpertKnowledge(forbidden_edges=forbidden)
        except Exception:
            return None

    def _run_pc(self, data: pd.DataFrame, target_name: Optional[str] = None) -> nx.DiGraph:
        """
        Run the PC algorithm for causal discovery.

        Uses pgmpy's PC implementation with auto-selected CI test.
        Falls back to hill-climb if PC fails.
        """
        if target_name is None:
            target_name = data.columns[-1]
        try:
            ci_test = self._detect_ci_test(data)
            proc_data = self._preprocess_for_ci(data, ci_test)
            expert_knowledge = self._build_expert_knowledge(data.columns.tolist(), target_name)

            # Prefer modern pgmpy>=1.0 API, fall back to legacy pgmpy.estimators.PC
            try:
                from pgmpy.causal_discovery import PC as ModernPC

                pc = ModernPC(
                    ci_test=ci_test,
                    return_type="dag",
                    significance_level=self.alpha,
                    max_cond_vars=self.max_cond_vars,
                    expert_knowledge=expert_knowledge,
                    n_jobs=self.n_jobs,
                    show_progress=False,
                )
                pc.fit(proc_data)
                model = pc.causal_graph_
            except ImportError:
                from pgmpy.estimators.PC import PC as LegacyPC

                pc = LegacyPC(data=proc_data)
                model = pc.estimate(
                    ci_test=ci_test,
                    significance_level=self.alpha,
                    max_cond_vars=self.max_cond_vars,
                    return_type="dag",
                    n_jobs=self.n_jobs,
                    show_progress=False,
                )

            # Convert pgmpy model to networkx DiGraph
            dag = nx.DiGraph()
            dag.add_nodes_from(data.columns.tolist())
            for u, v in model.edges():
                if self.target_is_sink and u == target_name:
                    continue
                dag.add_edge(u, v)

            # Ensure it's a DAG (remove cycles if any)
            if not nx.is_directed_acyclic_graph(dag):
                logger.warning("  PC produced a cyclic graph. Removing back-edges...")
                dag = self._break_cycles(dag)

            self.algorithm_used_ = "pc"
            return dag

        except Exception as e:
            logger.warning(f"  PC algorithm failed ({e}). Falling back to HillClimb.")
            return self._run_hillclimb(data, target_name)

    def _run_hillclimb(self, data: pd.DataFrame, target_name: Optional[str] = None) -> nx.DiGraph:
        """
        Run Hill-Climb score-based structure learning as a fallback.
        """
        if target_name is None:
            target_name = data.columns[-1]
        try:
            proc_data = self._discretize_for_scoring(data)
            expert_knowledge = self._build_expert_knowledge(data.columns.tolist(), target_name)

            try:
                from pgmpy.causal_discovery import HillClimbSearch
                from pgmpy.structure_score import K2

                hc = HillClimbSearch(
                    scoring_method=K2(proc_data),
                    max_indegree=self.max_cond_vars,
                    expert_knowledge=expert_knowledge,
                    return_type="dag",
                    show_progress=False,
                )
                hc.fit(proc_data)
                model = hc.causal_graph_
            except ImportError:
                from pgmpy.estimators import HillClimbSearch
                try:
                    from pgmpy.structure_score import K2 as K2Score
                except ImportError:
                    from pgmpy.estimators import K2Score

                hc = HillClimbSearch(proc_data)
                model = hc.estimate(
                    scoring_method=K2Score(proc_data),
                    max_indegree=self.max_cond_vars,
                    show_progress=False,
                )

            dag = nx.DiGraph()
            dag.add_nodes_from(data.columns.tolist())
            for u, v in model.edges():
                if self.target_is_sink and u == target_name:
                    continue
                dag.add_edge(u, v)

            if not nx.is_directed_acyclic_graph(dag):
                logger.warning("  HillClimb produced a cyclic graph. Removing back-edges...")
                dag = self._break_cycles(dag)

            self.algorithm_used_ = "hillclimb"
            return dag

        except Exception as e:
            logger.warning(
                f"  HillClimb also failed ({e}). Building correlation-based graph."
            )
            self.algorithm_used_ = "correlation_fallback"
            return self._correlation_fallback(data)

    @staticmethod
    def _safe_qcut(series: pd.Series, q: int = 5) -> pd.Series:
        """Discretize a numeric series into up to q quantile bins safely."""
        if series.nunique(dropna=True) <= 1:
            return pd.Series(0, index=series.index, dtype=int)
        try:
            binned = pd.qcut(series, q=q, labels=False, duplicates="drop")
            return binned.fillna(0).astype(int)
        except Exception:
            return pd.Series(0, index=series.index, dtype=int)

    def _preprocess_for_ci(self, data: pd.DataFrame, ci_test: str) -> pd.DataFrame:
        """
        Preprocess data for the selected CI test.

        For chi_square: discretize continuous columns into quantile bins.
        For pearsonr: ensure all columns are numeric.
        For pillai: encode object/category columns as numeric codes if needed.
        """
        proc = data.copy()

        if ci_test == "chi_square":
            for col in proc.columns:
                if pd.api.types.is_float_dtype(proc[col]):
                    proc[col] = self._safe_qcut(proc[col], q=5)
                elif proc[col].dtype.name in ("category", "object", "bool"):
                    proc[col] = proc[col].astype("category").cat.codes
        elif ci_test in ("pearsonr", "fisher_z", "pillai"):
            for col in proc.columns:
                if proc[col].dtype.name in ("category", "object", "bool", "string"):
                    proc[col] = proc[col].astype("category").cat.codes
                elif ci_test in ("pearsonr", "fisher_z"):
                    proc[col] = proc[col].astype(float)

        return proc

    def _discretize_for_scoring(self, data: pd.DataFrame) -> pd.DataFrame:
        """Discretize continuous variables for score-based methods."""
        proc = data.copy()
        for col in proc.columns:
            if pd.api.types.is_float_dtype(proc[col]) or proc[col].nunique(dropna=True) > 10:
                proc[col] = self._safe_qcut(proc[col], q=5)
            elif proc[col].dtype.name in ("category", "object", "bool"):
                proc[col] = proc[col].astype("category").cat.codes
        return proc

    def _break_cycles(self, dag: nx.DiGraph) -> nx.DiGraph:
        """
        Remove edges to break cycles in a directed graph.
        Preserves as many edges as possible using a topological approach.
        """
        while not nx.is_directed_acyclic_graph(dag):
            try:
                cycle = nx.find_cycle(dag, orientation="original")
                # Remove the last edge in the cycle
                edge_to_remove = cycle[-1][:2]
                dag.remove_edge(*edge_to_remove)
                logger.info(f"  Removed edge {edge_to_remove} to break cycle.")
            except nx.NetworkXNoCycle:
                break
        return dag

    def _correlation_fallback(self, data: pd.DataFrame) -> nx.DiGraph:
        """
        Last-resort fallback: build a simple graph where features with
        high absolute correlation to the target are connected.
        """
        logger.info("  Using correlation-based fallback graph construction.")
        dag = nx.DiGraph()
        dag.add_nodes_from(data.columns.tolist())

        target_col = data.columns[-1]  # target is the last column
        numeric_data = data.select_dtypes(include=[np.number])

        if target_col in numeric_data.columns:
            correlations = numeric_data.corr()[target_col].drop(target_col, errors='ignore')
            for feature, corr_val in correlations.items():
                if abs(corr_val) > 0.1:  # Minimum threshold
                    dag.add_edge(feature, target_col)

        return dag
