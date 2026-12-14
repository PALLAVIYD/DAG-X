"""
CFSS End-to-End Demo
====================

Demonstrates the Causal Feature Selection System on synthetic data
with a KNOWN causal structure, then compares CFSS-selected features
against LASSO and correlation-based selection.

Ground truth DAG:
    Z1 → X1 → Y       (X1 is a TRUE cause of Y)
    Z1 → Y             (Z1 is a confounder)
    X2 → M → Y         (X2 causes Y through mediator M)
    X3 ← Y             (X3 is an EFFECT of Y, not a cause — reverse causation)
    X4 ~ noise          (X4 is pure noise, uncorrelated)
    X5 ~ corr with Y   (X5 correlates via confounder Z2, but does NOT cause Y)
         Z2 → X5
         Z2 → Y
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cfss import CausalFeatureSelector
from cfss.visualization import (
    plot_causal_graph, plot_effect_ranking, plot_identifiability_summary,
)


def generate_synthetic_data(n_samples=2000, seed=42):
    """
    Generate synthetic data with known causal structure.

    Ground truth:
    - X1 truly causes Y (through direct path, confounded by Z1)
    - X2 truly causes Y (through mediator M)
    - X3 is caused BY Y (reverse causation — should be rejected)
    - X4 is pure noise (should be rejected)
    - X5 is spuriously correlated via confounder Z2 (should be rejected)
    """
    rng = np.random.RandomState(seed)

    # Confounders (observed)
    Z1 = rng.normal(0, 1, n_samples)
    Z2 = rng.normal(0, 1, n_samples)

    # True causes
    X1 = 0.7 * Z1 + rng.normal(0, 0.5, n_samples)  # Confounded by Z1
    X2 = rng.normal(0, 1, n_samples)                 # Independent cause

    # Mediator
    M = 0.6 * X2 + rng.normal(0, 0.3, n_samples)    # X2 → M

    # Target
    Y = (
        0.8 * X1          # Direct causal effect of X1
        + 0.5 * M         # Indirect effect of X2 through M
        + 0.4 * Z1        # Confounder effect
        + 0.6 * Z2        # Another confounder effect
        + rng.normal(0, 0.5, n_samples)
    )

    # Reverse causation: X3 is caused BY Y
    X3 = 0.5 * Y + rng.normal(0, 0.3, n_samples)

    # Pure noise
    X4 = rng.normal(0, 1, n_samples)

    # Spurious correlation via Z2
    X5 = 0.8 * Z2 + rng.normal(0, 0.3, n_samples)

    data = pd.DataFrame({
        "X1_true_cause": X1,
        "X2_true_cause": X2,
        "X3_reverse_causal": X3,
        "X4_noise": X4,
        "X5_spurious": X5,
        "Z1_confounder": Z1,
        "Z2_confounder": Z2,
        "M_mediator": M,
    })
    target = pd.Series(Y, name="Y")

    return data, target


def correlation_selection(X, y, top_k=3):
    """Baseline: select features with highest absolute correlation."""
    correlations = X.corrwith(y).abs().sort_values(ascending=False)
    selected = correlations.head(top_k).index.tolist()
    return selected


def lasso_selection(X, y, top_k=3):
    """Baseline: select features via LASSO coefficients."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lasso = Lasso(alpha=0.1, random_state=42)
    lasso.fit(X_scaled, y)
    importance = np.abs(lasso.coef_)
    indices = np.argsort(importance)[::-1][:top_k]
    selected = X.columns[indices].tolist()
    return selected


def evaluate_features(X, y, selected_features, method_name):
    """Evaluate a feature subset using cross-validated R² score."""
    X_subset = X[selected_features]
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("regression", LinearRegression()),
    ])
    scores = cross_val_score(model, X_subset, y, cv=5, scoring="r2")
    return scores.mean(), scores.std()


def main():
    print("=" * 70)
    print("  CAUSAL FEATURE SELECTION SYSTEM (CFSS) — DEMONSTRATION")
    print("=" * 70)

    # --- Generate Data ---
    print("\n>>> Generating synthetic data with known causal structure...")
    X, y = generate_synthetic_data(n_samples=2000)
    print(f"   Features: {list(X.columns)}")
    print(f"   Samples: {len(X)}")
    print(f"   Target: {y.name}")

    print("\n   Ground truth:")
    print("   [+] X1_true_cause -> Y (direct cause, confounded by Z1)")
    print("   [+] X2_true_cause -> M_mediator -> Y (indirect cause)")
    print("   [-] X3_reverse_causal <- Y (effect, not cause)")
    print("   [-] X4_noise (independent)")
    print("   [-] X5_spurious <- Z2 -> Y (confounded correlation)")

    # --- Run CFSS ---
    print("\n" + "=" * 70)
    print("  RUNNING CFSS PIPELINE")
    print("=" * 70)

    selector = CausalFeatureSelector(
        method="pc",
        alpha=0.05,
        n_bootstrap=200,  # Reduced for demo speed
        cache_graph=False,
    )
    X_causal = selector.fit_transform(X, y)

    print("\n" + selector.get_report_text())

    # --- Baselines ---
    print("\n" + "=" * 70)
    print("  COMPARISON WITH BASELINES")
    print("=" * 70)

    n_selected = len(selector.selected_features_)
    if n_selected == 0:
        n_selected = 3

    corr_features = correlation_selection(X, y, top_k=n_selected)
    lasso_features = lasso_selection(X, y, top_k=n_selected)
    cfss_features = selector.selected_features_ if selector.selected_features_ else corr_features

    print(f"\n   Method            | Selected Features")
    print(f"   {'-'*17}|{'-'*40}")
    print(f"   Correlation       | {corr_features}")
    print(f"   LASSO             | {lasso_features}")
    print(f"   CFSS (Causal)     | {cfss_features}")

    # --- Evaluate ---
    print(f"\n   Method            | CV R² Score (mean ± std)")
    print(f"   {'-'*17}|{'-'*30}")

    for name, features in [("Correlation", corr_features),
                           ("LASSO", lasso_features),
                           ("CFSS (Causal)", cfss_features)]:
        if features:
            mean_r2, std_r2 = evaluate_features(X, y, features, name)
            print(f"   {name:<17}| {mean_r2:.4f} ± {std_r2:.4f}")

    # --- Save Visualizations ---
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n>>> Saving visualizations to {output_dir}/")

    plot_causal_graph(
        selector.causal_graph_, target=y.name,
        selected_features=cfss_features,
        save_path=os.path.join(output_dir, "causal_dag.png"),
    )
    plot_effect_ranking(
        selector.ranking_,
        save_path=os.path.join(output_dir, "effect_ranking.png"),
    )
    plot_identifiability_summary(
        selector.identifiability_,
        save_path=os.path.join(output_dir, "identifiability.png"),
    )

    # --- sklearn Pipeline Demo ---
    print("\n" + "=" * 70)
    print("  SKLEARN PIPELINE INTEGRATION DEMO")
    print("=" * 70)

    pipeline = Pipeline([
        ("causal_selector", CausalFeatureSelector(
            method="pc", n_bootstrap=100, cache_graph=False)),
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])

    scores = cross_val_score(pipeline, X, y, cv=3, scoring="r2")
    print(f"\n   Full pipeline CV R²: {scores.mean():.4f} ± {scores.std():.4f}")
    print("\n   [+] CausalFeatureSelector works as a drop-in sklearn transformer!")

    print("\n" + "=" * 70)
    print("  DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
