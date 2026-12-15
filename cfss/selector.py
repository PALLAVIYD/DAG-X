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
    >>> print(selector.get_report())
"""

from typing import Optional, List

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from cfss.cache import GraphCache
from cfss.do_calculus_engine import DoCalculusEngine
from cfss.graph_inference import CausalGraphInference
from cfss.identifiability import IdentifiabilityChecker
from cfss.ranker import CausalEffectRanker
from cfss.utils import (
    IdentifiabilityResult,
    RankingResult,
    STRATEGY_NONE,
    compute_data_fingerprint,
    detect_variable_type,
    logger,
)


class CausalFeatureSelector(TransformerMixin, BaseEstimator):
    """
    Causal Feature Selection System — scikit-learn compatible transformer.

    Selects features based on estimated causal interventional effects
    P(Y|do(X)) rather than observational statistical correlation.

    Parameters
    ----------
    method : {'pc', 'hillclimb'}, default='pc'
        Causal discovery algorithm.
    alpha : float or 'cv', default=0.05
        Significance level for CI tests in graph discovery. If 'cv', selects
        alpha from [0.01, 0.05, 0.1, 0.2] via inner cross-validation strictly on
        the training fold passed to fit().
    top_k : int or None, default=None
        Select top-k features. If None, select all significant features.
    min_effect : float, default=0.0
        Minimum |ATE| threshold for feature inclusion.
    n_bootstrap : int, default=500
        Number of bootstrap resamples for confidence intervals.
    cache_graph : bool, default=False
        Whether to cache the inferred DAG to disk (keyed by data+config hash).
    cache_dir : str or None, default=None
        Directory for graph cache storage.
    random_state : int, RandomState instance or None, default=None
        Controls random seed for bootstrap CIs and prefiltering.
    n_jobs : int, default=1
        Number of parallel jobs for graph inference (PC algorithm).
    effect_estimator : {'auto', 'stratified', 'regression', 'ipw'}, default='auto'
        Causal effect estimator for backdoor-identifiable features.
    max_features_prefilter : int or None, default=None
        If set and n_features > max_features_prefilter, prefilter features inside
        fit() using univariate mutual information before causal graph discovery.
    max_cond_vars : int, default=4
        Maximum conditioning set size for PC / max indegree for HillClimb.
    confidence_level : float, default=0.95
        Confidence level for bootstrap confidence intervals.
    use_bootstrap_ci : bool, default=True
        Whether to filter features using bootstrap confidence intervals.
    ci_test : str, default='auto'
        Conditional independence test ('auto', 'pearsonr', 'fisher_z', 'chi_square', 'pillai').
    target_is_sink : bool, default=True
        If True, supplies background knowledge forbidding outgoing edges from target.
    n_graph_bootstrap : int, default=1
        Number of bootstrap resamples for graph discovery aggregation.
        If > 1, retains edges exceeding graph_edge_threshold.
    graph_edge_threshold : float, default=0.5
        Minimum edge frequency in (0, 1) when n_graph_bootstrap > 1.
    mode : {'ancestors', 'ancestors+mb'}, default='ancestors'
        Selection mode: 'ancestors' selects only identifiable causal ancestors;
        'ancestors+mb' supplements causal ancestors with Markov-blanket members
        from the inferred DAG (up to top_k if set).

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
    selected_mask_ : np.ndarray of bool
        Boolean mask of selected features.
    n_features_in_ : int
        Number of features seen during fit.
    """

    def __init__(
        self,
        method: str = "pc",
        alpha: float = 0.05,
        top_k: Optional[int] = None,
        min_effect: float = 0.0,
        n_bootstrap: int = 500,
        cache_graph: bool = False,
        cache_dir: Optional[str] = None,
        random_state: Optional[int] = None,
        n_jobs: int = 1,
        effect_estimator: str = "auto",
        max_features_prefilter: Optional[int] = None,
        max_cond_vars: int = 4,
        confidence_level: float = 0.95,
        use_bootstrap_ci: bool = True,
        ci_test: str = "auto",
        target_is_sink: bool = True,
        n_graph_bootstrap: int = 1,
        graph_edge_threshold: float = 0.5,
        mode: str = "ancestors",
    ):
        self.method = method
        self.alpha = alpha
        self.top_k = top_k
        self.min_effect = min_effect
        self.n_bootstrap = n_bootstrap
        self.cache_graph = cache_graph
        self.cache_dir = cache_dir
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.effect_estimator = effect_estimator
        self.max_features_prefilter = max_features_prefilter
        self.max_cond_vars = max_cond_vars
        self.confidence_level = confidence_level
        self.use_bootstrap_ci = use_bootstrap_ci
        self.ci_test = ci_test
        self.target_is_sink = target_is_sink
        self.n_graph_bootstrap = n_graph_bootstrap
        self.graph_edge_threshold = graph_edge_threshold
        self.mode = mode

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        return tags

    def _validate_hyperparameters(self):
        if self.method not in ("pc", "hillclimb"):
            raise ValueError(f"Unknown method '{self.method}'. Use 'pc' or 'hillclimb'.")
        if self.alpha != "cv" and not (0.0 < float(self.alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1) or 'cv', got {self.alpha}.")
        if self.top_k is not None and int(self.top_k) < 1:
            raise ValueError(f"top_k must be >= 1 or None, got {self.top_k}.")
        if float(self.min_effect) < 0.0:
            raise ValueError(f"min_effect must be >= 0, got {self.min_effect}.")
        if int(self.n_bootstrap) < 0:
            raise ValueError(f"n_bootstrap must be >= 0, got {self.n_bootstrap}.")
        if self.effect_estimator not in DoCalculusEngine.VALID_ESTIMATORS:
            raise ValueError(
                f"Unknown effect_estimator '{self.effect_estimator}'. "
                f"Choose from {DoCalculusEngine.VALID_ESTIMATORS}."
            )
        if self.max_features_prefilter is not None and int(self.max_features_prefilter) < 1:
            raise ValueError("max_features_prefilter must be >= 1 or None.")
        if int(self.max_cond_vars) < 0:
            raise ValueError("max_cond_vars must be >= 0.")
        if not (0.0 < float(self.confidence_level) < 1.0):
            raise ValueError("confidence_level must be in (0, 1).")
        if self.ci_test not in CausalGraphInference.VALID_CI_TESTS:
            raise ValueError(
                f"Unknown ci_test '{self.ci_test}'. Choose from {CausalGraphInference.VALID_CI_TESTS}."
            )
        if int(self.n_graph_bootstrap) < 1:
            raise ValueError("n_graph_bootstrap must be >= 1.")
        if not (0.0 <= float(self.graph_edge_threshold) < 1.0):
            raise ValueError("graph_edge_threshold must be in [0, 1).")
        if self.mode not in ("ancestors", "ancestors+mb"):
            raise ValueError("mode must be 'ancestors' or 'ancestors+mb'.")

    def fit(self, X, y):
        """
        Run the full causal feature selection pipeline on training data (X, y).

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray of shape (n_samples, n_features)
            Training feature matrix.
        y : pd.Series or np.ndarray of shape (n_samples,)
            Training target variable.

        Returns
        -------
        self
        """
        self._validate_hyperparameters()
        X_df, y_series = self._validate_and_prepare_inputs(X, y)

        target_name = y_series.name
        if target_name in X_df.columns:
            target_name = "__cfss_target__"
            y_series = y_series.copy()
            y_series.name = target_name

        self._input_columns_ = X_df.columns.tolist()
        features = list(self._input_columns_)

        logger.info("=" * 60)
        logger.info("CFSS Pipeline Starting")
        logger.info(f"  Features: {X_df.shape[1]}, Samples: {X_df.shape[0]}")
        logger.info("=" * 60)

        # Encode y internally if non-numeric / bool
        y_enc = self._encode_target(y_series)

        # Detect constant features and constant target
        constant_features = [
            col for col in features if X_df[col].nunique(dropna=True) <= 1
        ]
        active_features = [col for col in features if col not in constant_features]

        if y_enc.nunique(dropna=True) <= 1 or not active_features:
            dag = nx.DiGraph()
            dag.add_nodes_from(features + [target_name])
            self.causal_graph_ = dag
            self.identifiability_ = {}
            for col in features:
                reason = (
                    "Constant feature (zero variance)."
                    if col in constant_features
                    else "Target variable is constant (zero variance)."
                )
                self.identifiability_[col] = IdentifiabilityResult(
                    feature=col,
                    identifiable=False,
                    strategy=STRATEGY_NONE,
                    explanation=reason,
                )
            self.causal_effects_ = []
            self.ranking_ = RankingResult(
                selected_features=[],
                rankings=[],
                rejected_features=[],
                non_identifiable_features=list(self.identifiability_.values()),
            )
            self.selected_features_ = []
            self.selected_mask_ = np.zeros(len(features), dtype=bool)
            return self

        # Optional univariate prefilter on active features (inside fit only)
        prefiltered_out: List[str] = []
        if (
            self.max_features_prefilter is not None
            and len(active_features) > self.max_features_prefilter
        ):
            kept_features, prefiltered_out = self._prefilter_features(
                X_df[active_features], y_enc, self.max_features_prefilter
            )
        else:
            kept_features = active_features

        X_active = X_df[kept_features]

        # Resolve alpha via inner CV on training fold only if alpha == 'cv'
        if self.alpha == "cv":
            self.selected_alpha_ = self._select_alpha_inner_cv(X_active, y_enc)
        else:
            self.selected_alpha_ = float(self.alpha)

        # --- Step 1: Causal Graph Inference ---
        dag_sub = self._infer_graph(X_active, y_enc, self.selected_alpha_)
        dag = nx.DiGraph()
        dag.add_nodes_from(features + [target_name])
        dag.add_edges_from(dag_sub.edges())
        self.causal_graph_ = dag

        # --- Step 2: Identifiability Checking ---
        checker = IdentifiabilityChecker()
        self.identifiability_ = checker.check_all(dag, kept_features, target_name)

        for col in constant_features:
            self.identifiability_[col] = IdentifiabilityResult(
                feature=col,
                identifiable=False,
                strategy=STRATEGY_NONE,
                explanation="Constant feature (zero variance).",
            )
        for col in prefiltered_out:
            self.identifiability_[col] = IdentifiabilityResult(
                feature=col,
                identifiable=False,
                strategy=STRATEGY_NONE,
                explanation=(
                    f"Excluded by univariate prefilter "
                    f"(top {self.max_features_prefilter} of {len(active_features)})."
                ),
            )

        # Preserve original column order in identifiability_
        self.identifiability_ = {col: self.identifiability_[col] for col in features}

        # --- Step 3: Do-Calculus Approximation ---
        engine = DoCalculusEngine(
            n_bootstrap=self.n_bootstrap,
            confidence_level=self.confidence_level,
            random_state=self.random_state,
            effect_estimator=self.effect_estimator,
            use_bootstrap_ci=self.use_bootstrap_ci,
        )
        combined_data = X_active.copy()
        combined_data[target_name] = y_enc.values
        active_ident = {col: self.identifiability_[col] for col in kept_features}
        self.causal_effects_ = engine.estimate_all(
            combined_data, active_ident, target_name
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
        self.selected_features_ = list(self.ranking_.selected_features)

        # Hybrid mode: supplement causal ancestors with Markov-blanket predictors
        self.mb_features_ = self._extract_markov_blanket(dag, target_name, kept_features)
        if self.mode == "ancestors+mb":
            remaining_slots = (
                None if self.top_k is None else max(0, self.top_k - len(self.selected_features_))
            )
            if remaining_slots is None or remaining_slots > 0:
                extra_mb = self._rank_mb_supplements(
                    X_active, y_enc, self.mb_features_, set(self.selected_features_)
                )
                if remaining_slots is not None:
                    extra_mb = extra_mb[:remaining_slots]
                self.selected_features_.extend(extra_mb)

        selected_set = set(self.selected_features_)
        self.selected_mask_ = np.array(
            [col in selected_set for col in features], dtype=bool
        )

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
        check_is_fitted(self, ["selected_features_", "selected_mask_", "n_features_in_"])
        is_df = isinstance(X, pd.DataFrame)
        X_arr = self._validate_X_only(X, reset=False)

        if is_df:
            return X[self.selected_features_].copy()
        return X_arr[:, self.selected_mask_]

    def get_support(self, indices: bool = False):
        """Get a mask, or integer index, of the features selected."""
        check_is_fitted(self, ["selected_mask_"])
        mask = self.selected_mask_
        return np.where(mask)[0] if indices else mask.copy()

    def get_feature_names_out(self, input_features=None):
        """Get output feature names for transformation (sklearn API)."""
        check_is_fitted(self, ["selected_mask_", "n_features_in_"])
        if input_features is None:
            if hasattr(self, "feature_names_in_"):
                feature_names = np.asarray(self.feature_names_in_, dtype=object)
            else:
                feature_names = np.asarray(
                    [f"x{i}" for i in range(self.n_features_in_)], dtype=object
                )
        else:
            feature_names = np.asarray(input_features, dtype=object)
            if len(feature_names) != self.n_features_in_:
                raise ValueError(
                    f"input_features has {len(feature_names)} items, expected {self.n_features_in_}."
                )
            if hasattr(self, "feature_names_in_") and not np.array_equal(
                feature_names, self.feature_names_in_
            ):
                raise ValueError("input_features does not match feature_names_in_.")
        return feature_names[self.selected_mask_]

    def get_report(self) -> pd.DataFrame:
        """
        Return a structured DataFrame summarizing feature selection results.

        Columns:
        - feature
        - estimated_effect
        - ci_low
        - ci_high
        - p_value
        - identifiable
        - strategy
        - significant
        - selected
        - explanation
        """
        check_is_fitted(self, ["ranking_", "identifiability_", "selected_features_"])

        rows = []
        selected_set = set(self.selected_features_)
        est_by_feat = {e.feature: e for e in (self.ranking_.rankings + self.ranking_.rejected_features)}

        # Selected (ordered by ranking), then rejected identifiable, then non-identifiable
        ordered_features = (
            [e.feature for e in self.ranking_.rankings]
            + [e.feature for e in self.ranking_.rejected_features]
            + [r.feature for r in self.ranking_.non_identifiable_features]
        )

        seen = set()
        for feat in ordered_features:
            if feat in seen:
                continue
            seen.add(feat)
            id_res = self.identifiability_[feat]
            est = est_by_feat.get(feat)
            if est is not None:
                rows.append({
                    "feature": feat,
                    "estimated_effect": float(est.effect_size),
                    "ci_low": float(est.ci_lower),
                    "ci_high": float(est.ci_upper),
                    "p_value": float(est.p_value),
                    "identifiable": bool(id_res.identifiable),
                    "strategy": est.strategy_used,
                    "significant": bool(est.significant),
                    "selected": feat in selected_set,
                    "explanation": id_res.explanation,
                })
            else:
                is_mb_sel = feat in selected_set
                rows.append({
                    "feature": feat,
                    "estimated_effect": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "p_value": np.nan,
                    "identifiable": bool(id_res.identifiable),
                    "strategy": "markov_blanket" if is_mb_sel else id_res.strategy,
                    "significant": False,
                    "selected": is_mb_sel,
                    "explanation": (
                        f"{id_res.explanation} Selected via Markov blanket supplement (mode='ancestors+mb')."
                        if is_mb_sel else id_res.explanation
                    ),
                })

        return pd.DataFrame(rows)

    def get_report_text(self) -> str:
        """Generate a human-readable text report of the causal feature selection."""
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
                reason = (
                    "CI includes 0"
                    if not est.significant
                    else f"|ATE|={est.abs_effect:.4f} below threshold"
                )
                lines.append(f"  [-] {est.feature}: ATE={est.effect_size:+.4f} — {reason}")

        if self.ranking_.non_identifiable_features:
            lines.append("")
            lines.append("--- NON-IDENTIFIABLE (flagged for review) ---")
            for res in self.ranking_.non_identifiable_features:
                lines.append(f"  [!] {res.feature}: {res.explanation}")

        lines.append("")
        lines.append("=" * 60)
        return "\n".join(lines)

    @staticmethod
    def _has_categorical_or_string_columns(X) -> bool:
        if isinstance(X, pd.DataFrame):
            for col in X.columns:
                dt = X[col].dtype
                if dt.name in ("category", "bool", "string") or pd.api.types.is_string_dtype(dt):
                    return True
                if dt == object and X[col].dropna().map(lambda v: isinstance(v, str)).any():
                    return True
        return False

    def _validate_X_only(self, X, reset: bool = False):
        if isinstance(X, pd.DataFrame):
            for col in X.columns:
                if np.issubdtype(X[col].dtype, np.complexfloating):
                    raise ValueError("Complex data not supported.")

        if isinstance(X, np.ndarray) and np.iscomplexobj(X):
            raise ValueError("Complex data not supported.")

        dtype_arg = None if self._has_categorical_or_string_columns(X) else "numeric"
        X_arr = validate_data(
            self,
            X,
            reset=reset,
            dtype=dtype_arg,
            ensure_all_finite=True,
            ensure_2d=True,
            ensure_min_samples=1,
            ensure_min_features=1,
        )
        if np.iscomplexobj(X_arr):
            raise ValueError("Complex data not supported.")
        return X_arr

    def _validate_and_prepare_inputs(self, X, y):
        """Validate X and y using sklearn conventions and convert to pandas."""
        if y is None:
            raise ValueError("CausalFeatureSelector requires y to be passed, but the target y is None.")

        is_df = isinstance(X, pd.DataFrame)
        is_series = isinstance(y, pd.Series)

        if is_df:
            for col in X.columns:
                if np.issubdtype(X[col].dtype, np.complexfloating):
                    raise ValueError("Complex data not supported.")

        y_check = np.asarray(y) if not is_series else y
        if np.iscomplexobj(y_check):
            raise ValueError("Complex data not supported in y.")

        dtype_arg = None if self._has_categorical_or_string_columns(X) else "numeric"
        X_arr, y_arr = validate_data(
            self,
            X,
            y,
            reset=True,
            dtype=dtype_arg,
            y_numeric=False,
            ensure_all_finite=True,
            ensure_2d=True,
            ensure_min_samples=1,
            ensure_min_features=1,
            multi_output=False,
        )
        if np.iscomplexobj(X_arr) or np.iscomplexobj(y_arr):
            raise ValueError("Complex data not supported.")

        if is_df:
            X_df = X.copy()
            X_df.columns = [str(c) for c in X_df.columns]
        else:
            X_df = pd.DataFrame(X_arr, columns=[f"X{i}" for i in range(X_arr.shape[1])])

        if is_series:
            y_series = y.copy()
            if y_series.name is None:
                y_series.name = "target"
            else:
                y_series.name = str(y_series.name)
        else:
            y_series = pd.Series(y_arr, name="target")

        return X_df, y_series

    @staticmethod
    def _encode_target(y_series: pd.Series) -> pd.Series:
        """Convert boolean/categorical/object target to numeric codes if needed."""
        if pd.api.types.is_numeric_dtype(y_series) and y_series.dtype != bool:
            return y_series.astype(float)
        if y_series.dtype == bool:
            return y_series.astype(int)
        codes = pd.Categorical(y_series).codes
        return pd.Series(codes, index=y_series.index, name=y_series.name)

    def _prefilter_features(
        self, X_df: pd.DataFrame, y_series: pd.Series, k: int
    ) -> tuple:
        """Univariate MI prefilter strictly inside fit() on training data."""
        from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

        X_num = pd.DataFrame(index=X_df.index)
        for col in X_df.columns:
            s = X_df[col]
            if pd.api.types.is_numeric_dtype(s) and s.dtype != bool:
                X_num[col] = s.to_numpy(dtype=float)
            elif s.dtype == bool:
                X_num[col] = s.astype(int).to_numpy(dtype=float)
            else:
                X_num[col] = pd.Categorical(s).codes.astype(float)

        y_vals = y_series.to_numpy()
        is_discrete_y = (
            detect_variable_type(y_series) == "discrete"
            and np.all(np.equal(np.mod(y_vals, 1), 0))
        )
        rs = self.random_state if isinstance(self.random_state, (int, np.integer)) else 0
        if is_discrete_y:
            scores = mutual_info_classif(
                X_num.values, y_vals.astype(int), random_state=rs
            )
        else:
            scores = mutual_info_regression(
                X_num.values, y_vals.astype(float), random_state=rs
            )

        ranked_idx = np.argsort(scores)[::-1]
        cols = list(X_df.columns)
        kept = [cols[i] for i in ranked_idx[:k]]
        dropped = [cols[i] for i in ranked_idx[k:]]
        logger.info(
            f"  Prefiltered {len(cols)} active features to top {len(kept)} via MI."
        )
        return kept, dropped

    @staticmethod
    def _extract_markov_blanket(
        dag: nx.DiGraph, target_name: str, allowed_features: List[str]
    ) -> List[str]:
        if target_name not in dag:
            return []
        parents = set(dag.predecessors(target_name))
        children = set(dag.successors(target_name))
        coparents = set()
        for ch in children:
            coparents.update(dag.predecessors(ch))
        mb = (parents | children | coparents) - {target_name}
        allowed = set(allowed_features)
        return [c for c in allowed_features if c in mb and c in allowed]

    @staticmethod
    def _rank_mb_supplements(
        X_df: pd.DataFrame,
        y_enc: pd.Series,
        mb_features: List[str],
        already_selected: set,
    ) -> List[str]:
        """Rank remaining MB features (and fallback direct children/parents) by |corr| with y."""
        y_vals = y_enc.to_numpy(dtype=float)
        scored = []
        for col in mb_features:
            if col in already_selected:
                continue
            s = X_df[col]
            if pd.api.types.is_numeric_dtype(s) and s.dtype != bool:
                x_vals = s.to_numpy(dtype=float)
            elif s.dtype == bool:
                x_vals = s.astype(int).to_numpy(dtype=float)
            else:
                x_vals = pd.Categorical(s).codes.astype(float)
            if np.std(x_vals) < 1e-12 or np.std(y_vals) < 1e-12:
                r = 0.0
            else:
                r = abs(float(np.corrcoef(x_vals, y_vals)[0, 1]))
                if not np.isfinite(r):
                    r = 0.0
            scored.append((r, col))
        scored.sort(reverse=True)
        return [col for _, col in scored]

    def _select_alpha_inner_cv(self, X_df: pd.DataFrame, y_enc: pd.Series) -> float:
        """
        Choose PC significance level alpha strictly on the training data passed to fit()
        via 3-fold inner cross-validation. Never uses external/test data.
        """
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.model_selection import KFold, StratifiedKFold
        from sklearn.preprocessing import StandardScaler

        candidates = [0.01, 0.05, 0.1, 0.2]
        n = len(X_df)
        if n < 30:
            return 0.05

        y_vals = y_enc.to_numpy()
        is_clf = (
            detect_variable_type(y_enc) == "discrete"
            and len(np.unique(y_vals)) >= 2
            and np.all(np.equal(np.mod(y_vals, 1), 0))
        )
        rs = self.random_state if isinstance(self.random_state, (int, np.integer)) else 42
        if is_clf:
            min_cls = int(pd.Series(y_vals).value_counts().min())
            n_splits = min(3, min_cls)
            if n_splits < 2:
                return 0.05
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rs)
            splits = list(splitter.split(X_df, y_vals.astype(int)))
        else:
            splitter = KFold(n_splits=3, shuffle=True, random_state=rs)
            splits = list(splitter.split(X_df))

        # Encode categoricals once for inner-CV linear evaluation
        X_num = pd.DataFrame(
            {
                col: (
                    X_df[col].to_numpy(dtype=float)
                    if pd.api.types.is_numeric_dtype(X_df[col]) and X_df[col].dtype != bool
                    else (
                        X_df[col].astype(int).to_numpy(dtype=float)
                        if X_df[col].dtype == bool
                        else pd.Categorical(X_df[col]).codes.astype(float)
                    )
                )
                for col in X_df.columns
            },
            index=X_df.index,
        )

        best_alpha = 0.05
        best_score = -np.inf
        for cand_alpha in candidates:
            fold_scores = []
            for tr_i, va_i in splits:
                sub_sel = CausalFeatureSelector(
                    method=self.method,
                    alpha=cand_alpha,
                    top_k=self.top_k,
                    min_effect=self.min_effect,
                    n_bootstrap=min(15, self.n_bootstrap),
                    cache_graph=False,
                    random_state=rs,
                    n_jobs=1,
                    effect_estimator=self.effect_estimator,
                    max_cond_vars=self.max_cond_vars,
                    use_bootstrap_ci=self.use_bootstrap_ci,
                    ci_test=self.ci_test,
                    target_is_sink=self.target_is_sink,
                    n_graph_bootstrap=1,
                    mode=self.mode,
                )
                sub_sel.fit(X_df.iloc[tr_i], y_enc.iloc[tr_i])
                sel_cols = sub_sel.selected_features_
                if not sel_cols:
                    fold_scores.append(-1.0 if not is_clf else 0.5)
                    continue
                sc = StandardScaler()
                Xtr_s = sc.fit_transform(X_num.iloc[tr_i][sel_cols].values)
                Xva_s = sc.transform(X_num.iloc[va_i][sel_cols].values)
                if is_clf:
                    from sklearn.metrics import accuracy_score, roc_auc_score
                    clf = LogisticRegression(max_iter=500, random_state=rs)
                    clf.fit(Xtr_s, y_vals[tr_i].astype(int))
                    if len(np.unique(y_vals[va_i])) == 2:
                        score = float(roc_auc_score(y_vals[va_i].astype(int), clf.predict_proba(Xva_s)[:, 1]))
                    else:
                        score = float(accuracy_score(y_vals[va_i].astype(int), clf.predict(Xva_s)))
                else:
                    from sklearn.metrics import r2_score
                    reg = Ridge(alpha=1.0)
                    reg.fit(Xtr_s, y_vals[tr_i].astype(float))
                    score = float(r2_score(y_vals[va_i].astype(float), reg.predict(Xva_s)))
                fold_scores.append(score)
            mean_sc = float(np.mean(fold_scores))
            if mean_sc > best_score:
                best_score = mean_sc
                best_alpha = cand_alpha

        logger.info(f"  Inner-CV selected alpha={best_alpha} (CV score={best_score:.4f})")
        return best_alpha

    def _infer_graph(self, X_df: pd.DataFrame, y_series: pd.Series, alpha_val: float):
        """Run Step 1 with optional content- and config-aware caching."""
        cache = GraphCache(self.cache_dir) if self.cache_graph else None
        combined = X_df.copy()
        combined[y_series.name] = y_series.values

        fingerprint = compute_data_fingerprint(
            combined,
            params={
                "method": self.method,
                "alpha": alpha_val,
                "max_cond_vars": self.max_cond_vars,
                "ci_test": self.ci_test,
                "target_is_sink": self.target_is_sink,
                "n_graph_bootstrap": self.n_graph_bootstrap,
                "graph_edge_threshold": self.graph_edge_threshold,
                "target": y_series.name,
            },
        ) if cache else None

        if cache and fingerprint:
            cached_dag = cache.get(fingerprint)
            if cached_dag is not None:
                return cached_dag

        inferrer = CausalGraphInference(
            method=self.method,
            alpha=alpha_val,
            max_cond_vars=self.max_cond_vars,
            n_jobs=self.n_jobs,
            ci_test=self.ci_test,
            target_is_sink=self.target_is_sink,
            n_graph_bootstrap=self.n_graph_bootstrap,
            graph_edge_threshold=self.graph_edge_threshold,
            random_state=self.random_state,
        )
        dag = inferrer.fit(X_df, y_series)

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
    parser.add_argument("--alpha", type=float, default=0.05, help="PC significance level")
    parser.add_argument("--method", default="pc", choices=["pc", "hillclimb"])
    parser.add_argument(
        "--estimator",
        default="auto",
        choices=["auto", "stratified", "regression", "ipw"],
    )
    parser.add_argument("--output", default=None, help="Output CSV path")

    args = parser.parse_args()

    data = pd.read_csv(args.input)
    if args.target not in data.columns:
        print(f"Error: target '{args.target}' not found in columns: {list(data.columns)}")
        sys.exit(1)

    X = data.drop(columns=[args.target])
    y = data[args.target]

    selector = CausalFeatureSelector(
        method=args.method,
        alpha=args.alpha,
        top_k=args.top_k,
        min_effect=args.min_effect,
        effect_estimator=args.estimator,
    )
    X_selected = selector.fit_transform(X, y)
    print(selector.get_report_text())

    if args.output:
        X_selected.to_csv(args.output, index=False)
        print(f"\nSelected features saved to: {args.output}")


if __name__ == "__main__":
    main()
