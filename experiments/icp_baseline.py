"""
Invariant Causal Prediction (ICP; Peters, Buehlmann & Meinshausen, JRSS-B 2016)
baseline evaluated across multi-environment Heart Disease sites.
"""

from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler


def _env_invariance_pvalue(residuals: np.ndarray, env_ids: np.ndarray) -> float:
    """
    Test H0: residual distribution E[R|e] and Var(R|e) are invariant across environments,
    via one-way ANOVA (means) + Levene's test (variances), Bonferroni-combined.
    Returns combined p-value in [0, 1].
    """
    unique_envs = np.unique(env_ids)
    groups = [residuals[env_ids == e] for e in unique_envs if np.sum(env_ids == e) >= 3]
    if len(groups) < 2:
        return 1.0

    # Pairwise one-vs-rest t-test + Levene (or multi-group ANOVA + Levene) with Bonferroni
    p_vals = []
    for i in range(len(groups)):
        g_in = groups[i]
        g_out = np.concatenate([groups[j] for j in range(len(groups)) if j != i])
        try:
            _, p_mean = stats.ttest_ind(g_in, g_out, equal_var=False)
        except Exception:
            p_mean = 1.0
        try:
            _, p_var = stats.levene(g_in, g_out)
        except Exception:
            p_var = 1.0
        if not np.isfinite(p_mean):
            p_mean = 1.0
        if not np.isfinite(p_var):
            p_var = 1.0
        p_vals.append(float(p_mean))
        p_vals.append(float(p_var))

    if not p_vals:
        return 1.0
    return float(min(1.0, len(p_vals) * min(p_vals)))


def fit_icp(
    X: pd.DataFrame,
    y: pd.Series,
    env_ids: np.ndarray,
    alpha: float = 0.05,
    max_screen_features: int = 10,
    task_type: str = "classification",
    seed: int = 42,
) -> Dict:
    """
    Exact subset search ICP (over up to `max_screen_features` pre-screened via L1/corr
    when p > max_screen_features so 2^p subsets stay exact and tractable).
    Returns dict with accepted_subsets, selected_features (intersection), and min/max p-values.
    """
    cols = list(X.columns)
    scaler = StandardScaler()
    X_sc = pd.DataFrame(scaler.fit_transform(X.values), columns=cols)
    y_arr = y.to_numpy(dtype=float)

    if len(cols) > max_screen_features:
        if task_type == "classification":
            l1 = LogisticRegression(penalty="l1", solver="liblinear", C=0.5, random_state=seed, max_iter=1000)
            l1.fit(X_sc.values, y_arr.astype(int))
            imp = np.abs(l1.coef_[0])
        else:
            from sklearn.linear_model import LassoCV
            l1 = LassoCV(cv=3, random_state=seed, max_iter=2000).fit(X_sc.values, y_arr)
            imp = np.abs(l1.coef_)
        top_idx = np.argsort(imp)[::-1][:max_screen_features]
        cand_cols = [cols[i] for i in sorted(top_idx)]
    else:
        cand_cols = cols

    accepted: List[set] = []
    max_p = 0.0
    p_records = []

    for r in range(len(cand_cols) + 1):
        for comb in combinations(cand_cols, r):
            if r == 0:
                preds = np.full(len(y_arr), float(np.mean(y_arr)))
            else:
                Xs = X_sc[list(comb)].values
                if task_type == "classification":
                    clf = LogisticRegression(max_iter=500, random_state=seed)
                    clf.fit(Xs, y_arr.astype(int))
                    preds = clf.predict_proba(Xs)[:, 1]
                else:
                    reg = LinearRegression().fit(Xs, y_arr)
                    preds = reg.predict(Xs)
            resid = y_arr - preds
            pval = _env_invariance_pvalue(resid, env_ids)
            max_p = max(max_p, pval)
            p_records.append((comb, pval))
            if pval >= alpha:
                accepted.append(set(comb))

    if not accepted:
        selected: List[str] = []
    else:
        inter = set.intersection(*accepted)
        selected = [c for c in cand_cols if c in inter]

    return {
        "selected_features": selected,
        "n_accepted_subsets": len(accepted),
        "n_total_subsets": len(p_records),
        "max_invariance_p": max_p,
        "candidate_features": cand_cols,
    }
