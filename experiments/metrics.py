"""
Evaluation metrics, stability indices, and statistical significance tests
for Phase 2 experiments.
"""

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from statsmodels.stats.multitest import multipletests


def compute_recovery_metrics(selected: Iterable[str], truth: Set[str]) -> Dict[str, float]:
    """Compute precision, recall, and F1 for feature recovery against ground-truth set."""
    sel = set(selected)
    if not sel and not truth:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not sel or not truth:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    tp = len(sel & truth)
    prec = tp / len(sel)
    rec = tp / len(truth)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def compute_downstream_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    task_type: str,
) -> Dict[str, float]:
    """Compute task-appropriate downstream predictive metrics."""
    if task_type == "classification":
        acc = float(accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        auc = np.nan
        if y_prob is not None and len(np.unique(y_true)) == 2:
            try:
                auc = float(roc_auc_score(y_true, y_prob))
            except Exception:
                auc = np.nan
        return {"auc": auc, "accuracy": acc, "f1": f1, "rmse": np.nan, "r2": np.nan}
    else:
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        r2 = float(r2_score(y_true, y_pred))
        return {"auc": np.nan, "accuracy": np.nan, "f1": np.nan, "rmse": rmse, "r2": r2}


def jaccard_stability(feature_sets: Sequence[Set[str]]) -> float:
    """Average pairwise Jaccard similarity over bootstrap feature sets."""
    m = len(feature_sets)
    if m < 2:
        return 1.0
    sims = []
    for i in range(m):
        for j in range(i + 1, m):
            a, b = feature_sets[i], feature_sets[j]
            if not a and not b:
                sims.append(1.0)
            elif not a or not b:
                sims.append(0.0)
            else:
                sims.append(len(a & b) / len(a | b))
    return float(np.mean(sims))


def kuncheva_stability(feature_sets: Sequence[Set[str]], n_total_features: int) -> float:
    """
    Kuncheva / Lustgarten-adjusted stability index across feature subsets.
    For fixed size k: (|A n B| - k^2/p) / (k - k^2/p).
    For variable sizes k_i, k_j: Lustgarten (2009) generalization
    (|A n B| - k_i*k_j/p) / (min(k_i, k_j) - max(0, k_i+k_j-p)).
    """
    m = len(feature_sets)
    p = n_total_features
    if m < 2 or p <= 1:
        return 0.0
    vals = []
    for i in range(m):
        for j in range(i + 1, m):
            ki, kj = len(feature_sets[i]), len(feature_sets[j])
            if ki == 0 or kj == 0 or ki == p or kj == p:
                vals.append(0.0)
                continue
            r = len(feature_sets[i] & feature_sets[j])
            if ki == kj:
                k = ki
                denom = k - (k ** 2) / p
                vals.append((r - (k ** 2) / p) / denom if denom > 1e-12 else 0.0)
            else:
                denom = min(ki, kj) - max(0, ki + kj - p)
                vals.append((r - (ki * kj) / p) / denom if denom > 1e-12 else 0.0)
    return float(np.mean(vals))


# Critical values q_alpha for Nemenyi two-tailed test at alpha=0.05 (Demsar 2006)
_NEMENYI_Q_005 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
    7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268,
}


def friedman_nemenyi(
    score_matrix: pd.DataFrame, higher_is_better: bool = True
) -> Dict:
    """
    Perform Friedman test across datasets (rows) x methods (columns),
    plus Nemenyi critical difference and pairwise Wilcoxon signed-rank with Holm correction.
    """
    clean = score_matrix.dropna(axis=0, how="any")
    n_datasets, k_methods = clean.shape
    if n_datasets < 2 or k_methods < 2:
        return {
            "n_datasets": n_datasets,
            "k_methods": k_methods,
            "friedman_stat": np.nan,
            "friedman_p": np.nan,
            "nemenyi_cd": np.nan,
            "avg_ranks": pd.Series(dtype=float),
            "wilcoxon_vs_dagx": pd.DataFrame(),
        }

    # Rank each dataset (1 = best)
    ranks = clean.rank(axis=1, ascending=not higher_is_better, method="average")
    avg_ranks = ranks.mean(axis=0).sort_values()

    stat, p_val = stats.friedmanchisquare(*[clean[c].values for c in clean.columns])
    q_alpha = _NEMENYI_Q_005.get(k_methods, 3.164)
    cd = float(q_alpha * np.sqrt(k_methods * (k_methods + 1) / (6.0 * n_datasets)))

    # Pairwise Wilcoxon vs DAG-X with Holm correction
    wilcoxon_rows = []
    ref_col = "dag_x" if "dag_x" in clean.columns else clean.columns[0]
    raw_p = []
    comp_cols = [c for c in clean.columns if c != ref_col]
    for col in comp_cols:
        diff = clean[ref_col].values - clean[col].values
        if np.allclose(diff, 0.0):
            w_stat, p = 0.0, 1.0
        else:
            try:
                w_stat, p = stats.wilcoxon(clean[ref_col].values, clean[col].values)
            except Exception:
                w_stat, p = np.nan, 1.0
        raw_p.append(float(p))
        wilcoxon_rows.append({
            "baseline": col,
            "ref_mean": float(clean[ref_col].mean()),
            "baseline_mean": float(clean[col].mean()),
            "wilcoxon_stat": float(w_stat) if np.isfinite(w_stat) else np.nan,
            "p_raw": float(p),
        })

    if wilcoxon_rows:
        _, p_holm, _, _ = multipletests(raw_p, method="holm")
        for row, ph in zip(wilcoxon_rows, p_holm):
            row["p_holm"] = float(ph)

    return {
        "n_datasets": n_datasets,
        "k_methods": k_methods,
        "friedman_stat": float(stat),
        "friedman_p": float(p_val),
        "nemenyi_cd": cd,
        "avg_ranks": avg_ranks,
        "wilcoxon_vs_dagx": pd.DataFrame(wilcoxon_rows),
    }
