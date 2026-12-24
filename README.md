# DAG-X (`cfss`): Identifiability-Aware Causal Feature Selection System

`DAG-X` (`cfss`) is a `scikit-learn`-compatible feature selection system that infers a causal Directed Acyclic Graph (DAG) from observational data, checks backdoor identifiability of $P(Y \mid do(X))$ on the inferred DAG, estimates interventional effects, and outputs structured per-feature explanations (adjustment sets, effect sizes, bootstrap confidence intervals, and non-identifiability reasons).

## Why Identifiability-Aware Causal Feature Selection?

Standard predictive feature selectors (LASSO, SHAP, Random Forest importance, Mutual Information, correlation) optimize observational association rather than causal structure. In decision-support settings, practitioners often need **auditable explanations** of *why* a feature is selected or rejected—specifically, whether an observational path is blocked by an adjustment set or whether a feature is a downstream effect or unidentifiable under the inferred graph.

`DAG-X` is designed as an **auditable, identifiability-aware causal feature selector** rather than a universal replacement for predictive selectors. Under causal sufficiency and faithfulness, it separates putative causal ancestors from non-identifiable or reverse-causal variables. Where causal sufficiency is violated (e.g., unobserved confounding) or sample sizes are small, constraint-based graph discovery exhibits higher variance and lower predictive accuracy than correlation- or tree-based selectors.

## Architecture (5 Steps)

1. **Causal Graph Inference:** Infers a DAG from observational data using the PC algorithm (with optional `target_is_sink` background knowledge and inner-CV selection of significance level $\alpha$).
2. **Backdoor Identifiability Checker:** Determines whether $P(Y \mid do(X))$ is identifiable via the backdoor criterion on the inferred DAG, and generates human-readable explanations for non-identifiable features (no path, reverse causation, or no valid adjustment set).
3. **Do-Calculus Engine:** Estimates backdoor-adjusted causal effects using linear regression (continuous) or stratified adjustment (discrete), with optional IPW fallback when configured.
4. **Rank & Filter:** Filters effects using bootstrap confidence intervals and ranks identifiable features by $|ATE|$.
5. **Pipeline Integration:** Drop-in `scikit-learn` compatible transformer (`CausalFeatureSelector`).

## Summary of Empirical Results

Full benchmark tables and provenance are documented in [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md) and [AUDIT.md](AUDIT.md). Across 8 non-trivial baselines (`correlation`, `mutual_info`, `lasso`, `rf_importance`, `perm_importance`, `shap_tree`, `mrmr`, `iamb`) using the frozen canonical configuration (`mode="ancestors"`, `alpha="cv"`, `n_graph_bootstrap=1`, `target_is_sink=True`, `max_cond_vars=3`, `max_features_prefilter=15`):

- **Synthetic SCM Ground-Truth Recovery (18 configs):** `dag_x` achieves mean parent $F_1 = 0.6810$, outperforming `correlation` (`0.2778`), `mutual_info` (`0.2870`), `mrmr` (`0.5722`), and `rf_importance` (`0.5796`) ($p_{\text{Holm}} \le 0.038$), while selecting fewer spurious features (`0.77`) than `correlation` (`2.82`), `mutual_info` (`2.42`), and `rf_importance` (`1.41`). However, `dag_x` loses to `iamb` (`0.8315`) and `lasso` (`0.8111`) ($p_{\text{Holm}} \le 0.0021$).
- **Real-World Classification CV (5 datasets, 5-fold $\times$ 10 seeds $\times$ 3 models):** `dag_x` (`0.8147` mean AUC, `3.45` features) **loses** to `shap_tree`, `correlation`, `mutual_info`, `lasso`, `rf_importance`, and `iamb` on 4/5–5/5 datasets under both `matched_k` and `fixed_5` protocols. The hybrid `dag_x_mb` variant (`mode="ancestors+mb"`, `4.47` features) improves mean AUC to `0.8423`.
- **Distribution Shift:** Under synthetic interventional shift with latent confounding ($n=10$ seeds), `dag_x` (`R^2 = 0.0318` with `prefilter=15`, `0.0431` without) loses to `iamb` (`0.4285`) and `lasso` (`0.4119`) because unobserved confounding violates causal sufficiency and allows intervened spurious proxies to be selected on 8/10 seeds. On 4-site Heart Disease shift, `dag_x` (`0.6290` AUC) loses to all 8 baselines under `fixed_5` ($p_{\text{Holm}} \le 0.0210$), whereas `dag_x_mb` reaches `0.7331`.
- **Selection Stability (20 bootstraps $\times$ 6 datasets):** `dag_x` (`0.4269` Jaccard) is less stable than `correlation` (`0.7912`), `mutual_info` (`0.7821`), `shap_tree` (`0.7726`), `rf_importance` (`0.7603`), `lasso` (`0.5919`), and `iamb` (`0.5891`) on 6/6 datasets.

## Installation

Supports **Python 3.11–3.13** (tested and results generated on **Python 3.13.5** with exact dependency versions pinned in `requirements.txt` and `environment.yml`).

### Using Conda (Recommended)
```bash
conda env create -f environment.yml
conda activate cfss-env
```

### Using pip
```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

## Quick Start (scikit-learn API)

```python
import pandas as pd
from cfss import CausalFeatureSelector
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

X = pd.read_csv("features.csv")
y = pd.read_csv("target.csv")["target"]

causal_selector = CausalFeatureSelector(
    method="pc",
    alpha="cv",
    top_k=5,
    n_bootstrap=500,
    random_state=42,
)

pipeline = Pipeline([
    ("feature_selection", causal_selector),
    ("model", LinearRegression()),
])

pipeline.fit(X, y)
print("Selected Features:", causal_selector.selected_features_)
print(causal_selector.get_report())
```

## Reproducing Tests and Checks

Run the unit, leakage, ground-truth, and `scikit-learn` estimator compliance tests with:

```bash
pip install -e ".[dev]"
pytest tests/ -v --tb=short
```

Run the smoke reproduction pipeline with:

```bash
./reproduce.sh smoke
```

## Demo & Dashboard

```bash
# Run the Python demo
python demo/demo_cfss.py

# Run the interactive web dashboard (http://localhost:5000)
python dashboard/app.py
```
