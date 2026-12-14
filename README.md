# DAG-X: Causal Feature Selection System

A machine learning feature selection system that selects input variables based on **estimated causal interventional effects** (do-calculus) rather than observational statistical correlation.

This implements the methods described in the "Causal Feature Selection System Using Do-Calculus Approximation in Machine Learning Pipelines" patent disclosure.

## Why Causal Feature Selection?

Traditional feature selection methods (LASSO, Random Forests, Mutual Information) rely entirely on correlation. This leads to failure modes:
- **Spurious Correlations:** Selecting features that only correlate with the target due to a shared hidden confounder.
- **Interventional Blindness:** In decision support (healthcare, finance), we need to know what happens if we *intervene* on a feature, not just observe it.

DAG-X answers: *"If we forcibly set feature X to a value, does the target Y actually change?"*

## Architecture (5 Steps)

1. **Causal Graph Inference:** Automatically infers a DAG using the PC algorithm.
2. **Identifiability Checker:** Determines if $P(Y | do(X))$ is identifiable via backdoor/frontdoor criteria.
3. **Do-Calculus Engine:** Approximates causal effects using stratified adjustment, regression, or IPW.
4. **Rank & Filter:** Filters out statistically insignificant effects (bootstrap CIs) and ranks by effect size.
5. **Pipeline Integration:** Drop-in `scikit-learn` compatible transformer.

## Installation

### Using Conda (Recommended)
You can create a fully configured Conda environment using the provided `environment.yml` file:

```bash
# Clone the repository
cd cfss

# Create the conda environment
conda env create -f environment.yml

# Activate the environment
conda activate cfss-env
```

### Using pip
```bash
# Clone the repository
cd cfss

# Install the library and dependencies
pip install -e .

# For development and testing
pip install -e .[dev]

# For the web dashboard
pip install -e .[dashboard]
```

## Quick Start (scikit-learn API)

CFSS is designed as a standard `scikit-learn` transformer:

```python
import pandas as pd
from cfss import CausalFeatureSelector
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

# Load data
X = pd.read_csv("features.csv")
y = pd.read_csv("target.csv")["target"]

# Initialize DAG-X (e.g., select top 10 causal features)
causal_selector = CausalFeatureSelector(
    method="pc", 
    top_k=10, 
    n_bootstrap=500
)

# Use inside a standard ML pipeline
pipeline = Pipeline([
    ("feature_selection", causal_selector),
    ("model", LinearRegression())
])

pipeline.fit(X, y)

# Inspect selected features
print("Selected Features:", causal_selector.selected_features_)
print(causal_selector.get_report())
```

## Reproducing Tests and Checks

Run the unit, leakage, ground-truth, and `scikit-learn` estimator compliance tests with:

```bash
pip install -e ".[dev]"
pytest tests/ -v --tb=short
```

## Demo & Dashboard

### Run the Python Demo
Demonstrates DAG-X vs LASSO vs Correlation on synthetic data with known confounders:
```bash
python demo/demo_cfss.py
```

### Run the Web Dashboard
Interactive UI to visualize the inferred causal DAG and effect sizes:
```bash
python dashboard/app.py
```
Then open `http://localhost:5000` in your browser.

## Patent Claims Implemented
- **Claim 1 (Method):** Full 5-step pipeline including DAG inference, identifiability, and do-calculus estimation.
- **Claim 2 (System):** Modular architecture and `sklearn` transformer interface.
- **Claim 3 (Graph Caching):** Schema fingerprinting and cache invalidation implemented in `cfss/cache.py`.
- **Claim 4 (Identifiability Flagging):** Human-readable explanations for non-identifiable features.
- **Claim 5 (Confidence Filtration):** Bootstrap CIs used to filter out noise features.
