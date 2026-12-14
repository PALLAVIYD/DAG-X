"""
Feature selection baselines, DAG-X wrapper, and downstream model evaluators
for Phase 2 experiments. All selection happens strictly on training data.
"""

from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

from cfss import CausalFeatureSelector

ALL_METHODS = [
    "dag_x",
    "all_features",
    "correlation",
    "mutual_info",
    "lasso",
    "rf_importance",
    "perm_importance",
    "shap_tree",
    "mrmr",
    "iamb",
]


def _mi_vector(X: pd.DataFrame, y: pd.Series, task_type: str, seed: int) -> np.ndarray:
    if task_type == "classification":
        return mutual_info_classif(X.values, y.values.astype(int), random_state=seed)
    return mutual_info_regression(X.values, y.values.astype(float), random_state=seed)


def _select_mrmr(X: pd.DataFrame, y: pd.Series, top_k: int, task_type: str, seed: int) -> List[str]:
    cols = list(X.columns)
    k = min(top_k, len(cols))
    rel = _mi_vector(X, y, task_type, seed)
    selected_idx: List[int] = [int(np.argmax(rel))]
    remaining = [i for i in range(len(cols)) if i != selected_idx[0]]

    # Precompute absolute pairwise correlation as fast redundancy proxy alongside MI
    with np.errstate(divide="ignore", invalid="ignore"):
        corr_mat = np.abs(np.corrcoef(X.values, rowvar=False))
    corr_mat = np.nan_to_num(corr_mat, nan=0.0)

    while len(selected_idx) < k and remaining:
        best_score = -np.inf
        best_i = remaining[0]
        for i in remaining:
            red = float(np.mean([corr_mat[i, s] for s in selected_idx]))
            score = float(rel[i]) - red
            if score > best_score:
                best_score = score
                best_i = i
        selected_idx.append(best_i)
        remaining.remove(best_i)

    return [cols[i] for i in selected_idx]


def _partial_corr_p(data_mat: np.ndarray, i: int, j: int, cond: List[int]) -> Tuple[float, float]:
    """Fisher-Z partial correlation p-value between col i and col j given cond."""
    n = data_mat.shape[0]
    x = data_mat[:, i]
    y = data_mat[:, j]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 1.0
    if not cond:
        r, p = stats.pearsonr(x, y)
        if not np.isfinite(r):
            return 0.0, 1.0
        return abs(float(r)), float(p)
    Z = data_mat[:, cond]
    Z_aug = np.column_stack([np.ones(n), Z])
    bx, _, _, _ = np.linalg.lstsq(Z_aug, x, rcond=None)
    by, _, _, _ = np.linalg.lstsq(Z_aug, y, rcond=None)
    rx = x - Z_aug @ bx
    ry = y - Z_aug @ by
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0, 1.0
    r = float(np.corrcoef(rx, ry)[0, 1])
    r = float(np.clip(r, -0.999999, 0.999999))
    dof = max(1, n - len(cond) - 3)
    z = 0.5 * np.log((1.0 + r) / (1.0 - r)) * np.sqrt(dof)
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return abs(r), p


def _select_iamb(
    X: pd.DataFrame, y: pd.Series, top_k: Optional[int], alpha: float = 0.05
) -> List[str]:
    """
    Incremental Association Markov Blanket (IAMB) baseline using Fisher-Z CI tests.
    """
    cols = list(X.columns)
    p_dim = len(cols)
    data_mat = np.column_stack([X.values.astype(float), y.values.astype(float)])
    t_idx = p_dim

    mb: List[int] = []
    # Forward growing phase
    candidates = list(range(p_dim))
    while candidates:
        best_r, best_p, best_c = -1.0, 1.0, None
        for c in candidates:
            r, pval = _partial_corr_p(data_mat, c, t_idx, mb)
            if pval < alpha and r > best_r:
                best_r, best_p, best_c = r, pval, c
        if best_c is None:
            break
        mb.append(best_c)
        candidates.remove(best_c)
        if len(mb) >= min(p_dim, 20):
            break

    # Backward shrinking phase
    for c in list(mb):
        cond = [m for m in mb if m != c]
        _, pval = _partial_corr_p(data_mat, c, t_idx, cond)
        if pval >= alpha:
            mb.remove(c)

    # Rank MB members by conditional association strength
    scored = []
    for c in mb:
        cond = [m for m in mb if m != c]
        r, _ = _partial_corr_p(data_mat, c, t_idx, cond)
        scored.append((r, cols[c]))
    scored.sort(reverse=True)
    ordered = [name for _, name in scored]
    if top_k is not None:
        return ordered[:top_k]
    return ordered


def select_features(
    method: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    top_k: Optional[int],
    task_type: str,
    random_state: int = 42,
    dagx_params: Optional[Dict] = None,
) -> Tuple[List[str], Optional[CausalFeatureSelector]]:
    """
    Run a single feature selection method strictly on (X_train, y_train).
    Returns (selected_feature_names, fitted_selector_if_dagx).
    """
    cols = list(X_train.columns)
    k = len(cols) if top_k is None else min(top_k, len(cols))

    if method == "all_features":
        return cols, None

    if method == "dag_x":
        params = dict(
            method="pc",
            alpha=0.05,
            top_k=top_k,
            n_bootstrap=100,
            cache_graph=False,
            random_state=random_state,
            effect_estimator="auto",
            max_cond_vars=3,
        )
        if dagx_params:
            params.update(dagx_params)
        sel = CausalFeatureSelector(**params)
        sel.fit(X_train, y_train)
        return list(sel.selected_features_), sel

    if method == "correlation":
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = np.abs(
                [
                    np.corrcoef(X_train[c].values, y_train.values)[0, 1]
                    if np.std(X_train[c].values) > 1e-12
                    else 0.0
                    for c in cols
                ]
            )
        scores = np.nan_to_num(scores, nan=0.0)
        idx = np.argsort(scores)[::-1][:k]
        return [cols[i] for i in idx], None

    if method == "mutual_info":
        scores = _mi_vector(X_train, y_train, task_type, random_state)
        idx = np.argsort(scores)[::-1][:k]
        return [cols[i] for i in idx], None

    if method == "lasso":
        from sklearn.multiclass import OneVsRestClassifier

        X_sc = StandardScaler().fit_transform(X_train.values)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if task_type == "classification":
                n_cls = len(np.unique(y_train.values.astype(int)))
                if n_cls > 2:
                    base_lr = LogisticRegression(
                        penalty="l1",
                        solver="liblinear",
                        C=0.5,
                        max_iter=1000,
                        random_state=random_state,
                    )
                    model = OneVsRestClassifier(base_lr)
                    model.fit(X_sc, y_train.values.astype(int))
                    imp = np.max(
                        np.vstack([np.abs(est.coef_[0]) for est in model.estimators_]),
                        axis=0,
                    )
                else:
                    model = LogisticRegression(
                        penalty="l1",
                        solver="liblinear",
                        C=0.5,
                        max_iter=1000,
                        random_state=random_state,
                    )
                    model.fit(X_sc, y_train.values.astype(int))
                    imp = np.abs(model.coef_[0])
            else:
                model = LassoCV(cv=3, random_state=random_state, max_iter=2000)
                model.fit(X_sc, y_train.values.astype(float))
                imp = np.abs(model.coef_)
        idx = np.argsort(imp)[::-1][:k]
        return [cols[i] for i in idx], None

    if method == "rf_importance":
        if task_type == "classification":
            rf = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=1)
            rf.fit(X_train.values, y_train.values.astype(int))
        else:
            rf = RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=1)
            rf.fit(X_train.values, y_train.values.astype(float))
        idx = np.argsort(rf.feature_importances_)[::-1][:k]
        return [cols[i] for i in idx], None

    if method == "perm_importance":
        from sklearn.model_selection import train_test_split

        if len(X_train) >= 60:
            strat = y_train.values.astype(int) if (task_type == "classification" and len(np.unique(y_train)) > 1) else None
            try:
                X_tr_p, X_val_p, y_tr_p, y_val_p = train_test_split(
                    X_train.values, y_train.values, test_size=0.25,
                    random_state=random_state, stratify=strat,
                )
            except ValueError:
                X_tr_p, X_val_p, y_tr_p, y_val_p = train_test_split(
                    X_train.values, y_train.values, test_size=0.25, random_state=random_state
                )
        else:
            X_tr_p, X_val_p = X_train.values, X_train.values
            y_tr_p, y_val_p = y_train.values, y_train.values

        if task_type == "classification":
            rf = RandomForestClassifier(n_estimators=80, random_state=random_state, n_jobs=1)
            rf.fit(X_tr_p, y_tr_p.astype(int))
            scoring = "accuracy"
            y_eval = y_val_p.astype(int)
        else:
            rf = RandomForestRegressor(n_estimators=80, random_state=random_state, n_jobs=1)
            rf.fit(X_tr_p, y_tr_p.astype(float))
            scoring = "r2"
            y_eval = y_val_p.astype(float)
        perm = permutation_importance(
            rf, X_val_p, y_eval, n_repeats=5, random_state=random_state, scoring=scoring
        )
        idx = np.argsort(perm.importances_mean)[::-1][:k]
        return [cols[i] for i in idx], None

    if method == "shap_tree":
        import shap

        if task_type == "classification":
            rf = RandomForestClassifier(n_estimators=80, max_depth=8, random_state=random_state, n_jobs=1)
            rf.fit(X_train.values, y_train.values.astype(int))
        else:
            rf = RandomForestRegressor(n_estimators=80, max_depth=8, random_state=random_state, n_jobs=1)
            rf.fit(X_train.values, y_train.values.astype(float))
        X_sub = X_train.values[: min(300, len(X_train))]
        explainer = shap.TreeExplainer(rf)
        sv = explainer.shap_values(X_sub)
        if isinstance(sv, list):
            imp = np.mean([np.mean(np.abs(s), axis=0) for s in sv], axis=0)
        elif np.ndim(sv) == 3:
            imp = np.mean(np.abs(sv), axis=(0, 2))
        else:
            imp = np.mean(np.abs(sv), axis=0)
        idx = np.argsort(imp)[::-1][:k]
        return [cols[i] for i in idx], None

    if method == "mrmr":
        return _select_mrmr(X_train, y_train, k, task_type, random_state), None

    if method == "iamb":
        return _select_iamb(X_train, y_train, top_k=top_k, alpha=0.05), None

    raise ValueError(f"Unknown feature selection method: {method}")


def evaluate_downstream(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    selected_features: List[str],
    task_type: str,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate 3 standard downstream models on selected_features.
    If selected_features is empty, reports constant/majority baseline honestly.
    """
    from experiments.metrics import compute_downstream_metrics

    models = (
        ["logreg", "rf", "gb"] if task_type == "classification" else ["linreg", "rf", "gb"]
    )
    out: Dict[str, Dict[str, float]] = {}

    if not selected_features:
        if task_type == "classification":
            vals, counts = np.unique(y_train.values.astype(int), return_counts=True)
            maj = vals[int(np.argmax(counts))]
            p1 = float(np.mean(y_train.values.astype(int) == 1))
            y_pred = np.full(len(y_test), maj, dtype=int)
            y_prob = np.full(len(y_test), p1, dtype=float)
            m = compute_downstream_metrics(y_test.values.astype(int), y_pred, y_prob, task_type)
        else:
            mean_val = float(np.mean(y_train.values.astype(float)))
            y_pred = np.full(len(y_test), mean_val, dtype=float)
            m = compute_downstream_metrics(y_test.values.astype(float), y_pred, None, task_type)
        for model_name in models:
            out[model_name] = dict(m)
        return out

    X_tr = X_train[selected_features].values
    X_te = X_test[selected_features].values

    if task_type == "classification":
        y_tr = y_train.values.astype(int)
        y_te = y_test.values.astype(int)
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_te_sc = scaler.transform(X_te)

        clf_map = {
            "logreg": (LogisticRegression(max_iter=1000, random_state=seed), True),
            "rf": (RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1), False),
            "gb": (GradientBoostingClassifier(random_state=seed), False),
        }
        for model_name, (clf, scaled) in clf_map.items():
            clf.fit(X_tr_sc if scaled else X_tr, y_tr)
            y_pred = clf.predict(X_te_sc if scaled else X_te)
            y_prob = clf.predict_proba(X_te_sc if scaled else X_te)[:, 1]
            out[model_name] = compute_downstream_metrics(y_te, y_pred, y_prob, task_type)
    else:
        y_tr = y_train.values.astype(float)
        y_te = y_test.values.astype(float)
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_te_sc = scaler.transform(X_te)

        reg_map = {
            "linreg": (LinearRegression(), True),
            "rf": (RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1), False),
            "gb": (GradientBoostingRegressor(random_state=seed), False),
        }
        for model_name, (reg, scaled) in reg_map.items():
            reg.fit(X_tr_sc if scaled else X_tr, y_tr)
            y_pred = reg.predict(X_te_sc if scaled else X_te)
            out[model_name] = compute_downstream_metrics(y_te, y_pred, None, task_type)

    return out
