# Phase 0 Audit Report — DAG-X (`cfss`)

This document summarizes the Phase 0 codebase audit of `cfss/`, `demo/`, `dashboard/`, and `tests/`, comparing README claims against actual implementation, checking data leakage, verifying the console entry point, and documenting bugs, risks, and limitations.

---

## 1. Implemented Functionality vs. README Claims

| Component | README Claim | Actual Implementation | Gap / Status |
| :--- | :--- | :--- | :--- |
| **Step 1: Causal Graph Inference** (`cfss/graph_inference.py`) | Infers a DAG using the PC algorithm with auto-selected CI tests (`chi_square`, `pearsonr`, `pillai`) and Hill-Climb fallback. | PC uses `pgmpy` (`chi_square`, `pearsonr`, `pillai`). However, `max_cond_vars` is accepted in `__init__` and **ignored** in `_run_pc`. In `pgmpy>=1.0` (tested on `1.1.2`), `from pgmpy.estimators import K2Score` fails with `ImportError`, causing `method="hillclimb"` and PC fallbacks to silently fall back to `_correlation_fallback` (a correlation threshold graph). Also, `PC(..., return_type="dag")` arbitrarily orients unoriented edges in the CPDAG (Markov equivalence class) without a seed. | **Bug fixed in Phase 0**: updated imports for `pgmpy.causal_discovery` / `pgmpy.structure_score` with legacy fallback, wired `max_cond_vars` to `PC`, disabled noisy progress bars by default. |
| **Step 2: Identifiability Checker** (`cfss/identifiability.py`) | Determines if $P(Y \mid do(X))$ is identifiable via backdoor/frontdoor criteria, with IPW fallback and explanations. | `check()` tests `nx.has_path(dag, feature, target)` first, then calls `_find_backdoor_set`, which returns `Pa(X) - De(X) - {Y}`. Because `dag` is an observed DAG with no latent/bidirected edges, `Pa(X)` is **always** non-None whenever a directed path exists (`Pa(X) \cap De(X) = \emptyset` in any DAG). Consequently, `_find_frontdoor_set` and the `STRATEGY_IPW` branch in `check()` are **unreachable dead code** on any DAG. Furthermore, `_find_frontdoor_set` only checks whether every path contains a mediator rather than full Pearl frontdoor conditions. | **Documented limitation** (preserved core behavior per Rule 4; frontdoor/IPW estimation paths in `DoCalculusEngine` can still be invoked directly or via explicit estimator choice). |
| **Step 3: Do-Calculus Engine** (`cfss/do_calculus_engine.py`) | Estimates interventional effects via stratified adjustment, regression, or IPW, filtered by bootstrap CIs. | `_backdoor_adjustment` **binarizes every treatment at its median** (`binarize_treatment`) and bins continuous adjustment variables into 5 quantiles (`pd.qcut`), computing a stratified weighted mean difference. With 3+ continuous confounders, 5-bin Cartesian strata can become empty/sparse and discard samples. `_frontdoor_adjustment` uses only the first mediator (`med_cols[0]`) + OLS. `_ipw_estimate` uses `LogisticRegression` propensity scores. `y` is cast via `.astype(float)`, which fails on non-numeric string targets. `random_state=42` is hardcoded in `CausalFeatureSelector.fit()`. | **Documented**: `random_state` and `effect_estimator` choice will be exposed in Phase 1; non-numeric `y` / constant-column edge cases handled safely. |
| **Step 4: Rank & Filter** (`cfss/ranker.py`) | Filters out statistically insignificant effects (bootstrap CIs) and ranks by `|ATE|`. | Sorts by `|effect_size|` descending, filters by `est.significant` (CI excludes 0) and `|effect_size| >= min_effect`, then takes `[:top_k]`. Note: `significance_level` in `CausalEffectRanker.__init__` is stored but unused (significance comes from `DoCalculusEngine.confidence_level`). | Minor cleanup / documented. |
| **Step 5: Pipeline Integration** (`cfss/selector.py`) | Drop-in `scikit-learn` compatible transformer (`CausalFeatureSelector`). | Implements `BaseEstimator`, `TransformerMixin`, `fit()`, `transform()`, `get_report()`. However, it lacks `n_features_in_`, `feature_names_in_`, `get_feature_names_out()`, input validation for `sklearn` `check_estimator`, and fails downstream if 0 features are selected in a `Pipeline` with `StandardScaler`. `get_report()` returns a plain `str` (structured object requested in Phase 1). | **Partially fixed in Phase 0** (leakage & index bugs); full `check_estimator` hardening in Phase 1. |
| **Graph Caching** (`cfss/cache.py`) | Schema fingerprinting and cache invalidation on schema change. | **Critical bug**: `compute_schema_fingerprint` only hashed `(sorted(columns), sorted(dtypes), n_rows)`, ignoring data values, target values, `method`, `alpha`, and `max_cond_vars`. Combined with `cache_graph=True` default, equal-sized CV folds or different datasets with identical schema silently reused the first fit's DAG! | **Critical leakage bug fixed in Phase 0.** |
| **Demo & Dashboard** (`demo/`, `dashboard/`) | Demo script comparing CFSS vs LASSO vs Correlation; Flask + D3 web UI. | `demo/demo_cfss.py` runs end-to-end, but falls back to `corr_features` if CFSS selects 0 features (line 169) and runs `correlation_selection`/`lasso_selection` on full `(X, y)` before `cross_val_score` (baseline leakage in demo). `dashboard/app.py` expects `get_report()` to return text for `<pre>`. | Documented; keep `dashboard/` working when updating `get_report()` in Phase 1. |

---

## 2. Entry Point Check (`cfss.selector:main`)

- `setup.py` registers `cfss=cfss.selector:main`.
- `cfss.selector:main` exists at `cfss/selector.py:265-302`.
- Note: in the local environment prior to this audit, `cfss` was editable-installed from an external path (`C:\Users\hp\Desktop\summ`). Installing `pip install -e . --no-deps` from the repository root resolves `cfss` to this repository.
- In `main()`, `cache_graph` previously defaulted to `True` (creating `.cfss_cache/` in the working directory). Verified `main()` works end-to-end on CSV inputs via unit test.

---

## 3. Data Leakage Audit

### Findings
1. **Graph Cache Collision / Cross-Fold Leakage (CRITICAL — Fixed)**:
   - In `CausalFeatureSelector._infer_graph()`, `compute_schema_fingerprint(pd.concat([X_df, y_series], axis=1))` only hashed column names, dtypes, and row count (`df.shape[0]`).
   - In $k$-fold cross-validation where training folds have equal size (e.g., 400 rows per fold on a 500-row dataset), Fold 1 wrote `.cfss_cache/causal_graph.joblib` and Folds 2..$k$ experienced a **false cache hit**, reusing Fold 1's DAG instead of re-learning from their own training fold. Similarly, permuting `y` or changing `alpha`/`method` hit the stale cache.
   - **Fix**: Added `compute_data_fingerprint(df, params)` using `pd.util.hash_pandas_object` (hashing actual training data content + column names + dtypes + shape + `target_name` + `method` + `alpha` + `max_cond_vars` + prefilter params) and updated `GraphCache` to store per-fingerprint cache entries (`graph_<fp>.joblib` and `meta_<fp>.json`) so distinct training folds, datasets, or configurations never collide. Also retained legacy `compute_schema_fingerprint` in `cfss/utils.py` for backward compatibility.
2. **DataFrame / NumPy Index Alignment Bug in `_infer_graph` (CRITICAL — Fixed)**:
   - `_infer_graph` previously called `pd.concat([X_df, y_series], axis=1)`. When `X` is a sliced `pd.DataFrame` from `train_test_split` or `KFold` (non-`0..n-1` index) and `y` is a `np.ndarray` (wrapped as `0..n-1`), `pd.concat` aligned on index and produced extra all-NaN rows!
   - **Fix**: Aligned via `data = X_df.copy(); data[target_name] = y_series.values` (matching `fit()`), plus collision-safe target column naming if `X_df` already contains a column with `target_name`.
3. **`transform()` Independence from `y` (Verified)**:
   - `transform(X)` does not accept or reference `y` and only slices `self.selected_features_` learned during `fit()`.
   - Added leakage tests in `tests/test_cfss.py` proving:
     1. Under `cross_val_score` in an `sklearn.pipeline.Pipeline`, the causal graph is re-learned per training fold (verified even with `cache_graph=True`).
     2. Shuffling `y_test` on the held-out test fold leaves `selector.selected_features_` and `selector.transform(X_test)` completely unchanged.
     3. Two datasets with identical schema/shape and different `y` learn distinct DAGs even with shared `cache_dir` and `cache_graph=True`.

---

## 4. Existing Tests & Bugs / Risks / Limitations Summary

### Existing Test Run (Before Fixes)
- Command: `python -m pytest tests/test_cfss.py -v --tb=short`
- Result: **27 passed, 8 warnings** (`FutureWarning` from `pgmpy 1.1.2` for deprecated `pgmpy.estimators.PC` and `StructureScore`).
- Note: `TestGraphInference.test_hillclimb_fallback` passed only because it asserted `isinstance(dag, nx.DiGraph)` while `HillClimbSearch` was actually raising `ImportError: cannot import name 'K2Score'` and falling back to `_correlation_fallback`.

### Bugs Fixed in Phase 0
1. **Cache collision / cross-fold leakage** in `cfss/utils.py`, `cfss/cache.py`, `cfss/selector.py`.
2. **Index mismatch (`pd.concat` NaN rows)** in `cfss/selector.py:_infer_graph`.
3. **Broken `HillClimbSearch` / `K2Score` import, missing `return_type="dag"` / cycle check in `HillClimbSearch`, & deprecated `PC` import** in `cfss/graph_inference.py`, plus `max_cond_vars` not forwarded to `PC`.
4. **Target column name collision** when `X` already contains a column named `"target"`.

### Remaining Risks & Limitations (Addressed in Phase 1+ or Documented for Paper)
- **Markov equivalence & arbitrary edge orientation**: PC identifies a CPDAG; `return_type="dag"` arbitrarily orients remaining undirected edges (notably in 2-node pairs `X -> Y`), which can cause true causes to be oriented `Y -> X` and marked non-identifiable.
- **Causal sufficiency & faithfulness assumptions**: PC assumes no unmeasured confounders and faithfulness.
- **Discretization / binning loss**: `chi_square` CI tests and stratified backdoor adjustment bin continuous variables into 5 quantiles, losing power and introducing residual confounding when conditioning sets are large; `pd.qcut` fails on constant columns (to be hardened in Phase 1).
- **Binary treatment projection**: `binarize_treatment` reduces continuous/multi-level treatments to above/below median, so estimated ATE does not directly equal a linear slope $\beta$ (regression estimator to be added in Phase 1).
- **Scalability of PC**: $O(p^k)$ CI tests for $p$ features and conditioning size $k$ (prefilter `max_features_prefilter` to be added in Phase 1).
- **Empty selection in sklearn `Pipeline`**: If 0 features pass filtering, `transform()` returns 0 columns, which causes downstream `sklearn` estimators to raise `ValueError` unless handled or prevented by fallback/API documentation.

---

## 5. Phase 2b Root-Cause Analysis: Synthetic Interventional Shift ($R^2 = -0.433$)

During Phase 2, `DAG-X` obtained $R^2 = -0.433$ (worse than `all_features` at $-0.117$) on `synthetic_interventional`. Direct inspection of Seeds 0, 1, and 2 revealed the exact root cause in `experiments/run_all.py` and `experiments/datasets.py:generate_synthetic_scm`:

1. **Bug in the shift generator (`seed` vs `seed + 1000`)**: `run_all.py` generated the training set with `generate_synthetic_scm(..., seed=seed, intervene_spurious_test=False)` and the intervened test set with `generate_synthetic_scm(..., seed=seed + 1000, intervene_spurious_test=True)`. Inside `generate_synthetic_scm`, the structural coefficients `true_coefs[X_true_i] = rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.3)` were drawn from `rng` (seeded by `seed`). Consequently, `seed` and `seed + 1000` drew **different random signs and magnitudes for the ground-truth causal mechanism** between train and test!
2. **Consequence for causal vs. associative selectors**: On Seed 0 and Seed 2, `DAG-X` actually recovered **5/5 true causal parents** (`['X_true2', 'Z0', 'X_true1', 'X_true3', 'X_true0']` and `['X_true3', 'X_true0', 'X_true1', 'Z1', 'X_true2']`), and even an **oracle TrueParents selector** scored $R^2 = -0.974$ (Seed 0, LinReg) and $-0.411$ (Seed 2, LinReg) because the true causal signs had flipped in the test set. Meanwhile, `X_rev` had a fixed positive coefficient (`+0.4 * Y`) that did not flip sign, allowing `all_features` ($R^2 = -0.117$ RF) to partially compensate via reverse-causal proxies.
3. **Secondary factor (latent confounding)**: On Seed 1, `DAG-X` also included `X_spur2` due to the unobserved confounder $U$ (`confounding_strength = 1.5`), which violates causal sufficiency.
4. **Fix**: Updated `generate_synthetic_scm` / `generate_interventional_shift_pair` so the train and intervened test sets share the **identical frozen `true_coefs`** and structural equation for $Y$, intervening **only** on `X_spur` (and optionally testing both with/without `X_rev`).


---

## 6. Scale-Invariance Bug in Regression Ranking (`CausalEffectRanker` / `DoCalculusEngine`)

- **Symptom:** Scaling a single feature column by `1000.0` with `effect_estimator="regression"` and `top_k` set changed `selected_features_` (`['X1', 'X2']` $\to$ `['X2', 'X3']` in `test_scale_invariance_column_scaling`).
- **Root Cause:** `_regression_adjustment` in `cfss/do_calculus_engine.py` returns the raw unstandardized OLS slope $\hat{\beta}_{X_j}$ (`reg.coef_[0]`), which scales inversely with column standard deviation ($\hat{\beta} \propto 1/1000$). `CausalEffectRanker` (`cfss/ranker.py`) sorted directly by `abs(effect_size)`, causing high-magnitude-unit columns to drop in rank under `top_k`.
- **Fix:** Added `standardized_effect` (`abs(effect) * std(X)` for `regression`, `abs(effect)` for scale-invariant quantile-stratified/IPW estimators) and `rank_score` on `CausalEffectEstimate` (`cfss/utils.py`), and updated `CausalEffectRanker` to rank by `rank_score` while preserving raw `effect_size` in `get_report()`. Verified by `test_scale_invariance_column_scaling` in `tests/test_cfss.py`.
