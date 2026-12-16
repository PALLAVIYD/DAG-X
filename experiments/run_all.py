"""
Master experiment runner for DAG-X (cfss) benchmarks (including Phase 2b protocols).
Usage:
    python -m experiments.run_all --config experiments/configs/smoke.json
    python -m experiments.run_all --config experiments/configs/full.json
    python -m experiments.run_all --config experiments/configs/full.json --steps real_cv shift stability case_study
"""

import argparse
import json
import logging
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold, StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cfss import CausalFeatureSelector
from experiments.baselines import ALL_METHODS, evaluate_downstream, select_features
from experiments.datasets import (
    generate_interventional_shift_pair,
    generate_synthetic_scm,
    load_heart_disease_sites,
    load_pgmpy_benchmark,
    load_real_dataset,
    make_covariate_shift_split,
    preprocess_fold,
)
from experiments.metrics import (
    compute_recovery_metrics,
    jaccard_stability,
    kuncheva_stability,
)

logging.getLogger("cfss").setLevel(logging.ERROR)

RESULTS_DIR = ROOT / "results"
REAL_DATASETS = [
    "heart_cleveland",
    "german_credit",
    "adult",
    "breast_cancer",
    "pima_diabetes",
    "california_housing",
]

SUBSET_BASELINES = [m for m in ALL_METHODS if m not in ("dag_x", "all_features")]


def _run_one_pgmpy(bn_name: str, n_samples: int, seed: int, cfg: Dict) -> List[Dict]:
    bench = load_pgmpy_benchmark(bn_name, n_samples=n_samples, seed=seed)
    X, y = bench["X"], bench["y"]
    true_parents = bench["true_parents"]
    true_mb = bench["true_mb"]
    top_k = cfg["top_k"]
    task_type = "classification" if y.nunique() <= 10 else "regression"

    rows = []
    n_boot = min(100, cfg["n_bootstrap"])
    # Frozen main configuration (target_is_sink=True) + target_is_sink=False + hybrid ancestors+mb
    dagx_configs = [
        ("dag_x", {"alpha": "cv", "target_is_sink": True, "mode": "ancestors"}),
        ("dag_x_nosink", {"alpha": "cv", "target_is_sink": False, "mode": "ancestors"}),
        ("dag_x_mb", {"alpha": "cv", "target_is_sink": False, "mode": "ancestors+mb"}),
    ]
    alpha_nosink = None
    for v_name, v_kw in dagx_configs:
        kw_use = dict(v_kw)
        if v_name == "dag_x_mb" and alpha_nosink is not None:
            kw_use["alpha"] = alpha_nosink
        t0 = time.perf_counter()
        dagx_params = {
            "n_bootstrap": n_boot,
            "max_cond_vars": cfg["max_cond_vars"],
            "max_features_prefilter": cfg["max_features_prefilter"],
            **kw_use,
        }
        selected, sel_obj = select_features(
            "dag_x", X, y, top_k=top_k, task_type=task_type,
            random_state=seed, dagx_params=dagx_params,
        )
        elapsed = time.perf_counter() - t0
        if v_name == "dag_x_nosink":
            alpha_nosink = getattr(sel_obj, "selected_alpha_", 0.05)
        rec_p = compute_recovery_metrics(selected, true_parents)
        rec_mb = compute_recovery_metrics(selected, true_mb)
        rows.append({
            "benchmark": bn_name,
            "n_nodes": X.shape[1] + 1,
            "n_samples": n_samples,
            "seed": seed,
            "method": v_name,
            "n_selected": len(selected),
            "n_true_parents": len(true_parents),
            "n_true_mb": len(true_mb),
            "precision_parents": rec_p["precision"],
            "recall_parents": rec_p["recall"],
            "f1_parents": rec_p["f1"],
            "precision_mb": rec_mb["precision"],
            "recall_mb": rec_mb["recall"],
            "f1_mb": rec_mb["f1"],
            "runtime_sec": elapsed,
        })

    for method in [m for m in ALL_METHODS if m != "dag_x"]:
        t0 = time.perf_counter()
        selected, _ = select_features(
            method, X, y, top_k=top_k, task_type=task_type, random_state=seed,
        )
        elapsed = time.perf_counter() - t0
        rec_p = compute_recovery_metrics(selected, true_parents)
        rec_mb = compute_recovery_metrics(selected, true_mb)
        rows.append({
            "benchmark": bn_name,
            "n_nodes": X.shape[1] + 1,
            "n_samples": n_samples,
            "seed": seed,
            "method": method,
            "n_selected": len(selected),
            "n_true_parents": len(true_parents),
            "n_true_mb": len(true_mb),
            "precision_parents": rec_p["precision"],
            "recall_parents": rec_p["recall"],
            "f1_parents": rec_p["f1"],
            "precision_mb": rec_mb["precision"],
            "recall_mb": rec_mb["recall"],
            "f1_mb": rec_mb["f1"],
            "runtime_sec": elapsed,
        })
    return rows


def run_pgmpy_benchmarks(cfg: Dict) -> pd.DataFrame:
    print("[1/7] Running pgmpy Bayesian network ground-truth benchmarks...")
    tasks = [
        (bn, n, s)
        for bn in cfg["bn_names"]
        for n in cfg["bn_sample_sizes"]
        for s in cfg["bn_seeds"]
    ]
    nested = Parallel(n_jobs=cfg.get("n_jobs_outer", 1))(
        delayed(_run_one_pgmpy)(bn, n, s, cfg) for bn, n, s in tasks
    )
    df = pd.DataFrame([r for sub in nested for r in sub])
    df.to_csv(RESULTS_DIR / "recovery_pgmpy.csv", index=False)
    print(f"      Saved {len(df)} rows to results/recovery_pgmpy.csv")
    return df


def _run_one_synth(
    mech: str, n_nodes: int, n_samples: int, conf: float, seed: int, cfg: Dict
) -> List[Dict]:
    bench = generate_synthetic_scm(
        n_nodes=n_nodes,
        n_samples=n_samples,
        mechanism=mech,
        confounding_strength=conf,
        seed=seed,
    )
    X, y = bench["X"], bench["y"]
    true_parents = bench["true_parents"]
    true_mb = bench["true_mb"]
    spurious = bench["spurious_features"]
    top_k = cfg["top_k"]

    rows = []
    # True-parents oracle reference row
    oracle_sel = sorted(true_parents)
    rec_po = compute_recovery_metrics(oracle_sel, true_parents)
    rec_mbo = compute_recovery_metrics(oracle_sel, true_mb)
    rows.append({
        "mechanism": mech,
        "n_nodes": n_nodes,
        "n_samples": n_samples,
        "confounding": conf,
        "seed": seed,
        "method": "true_parents_oracle",
        "n_selected": len(oracle_sel),
        "precision_parents": rec_po["precision"],
        "recall_parents": rec_po["recall"],
        "f1_parents": rec_po["f1"],
        "precision_mb": rec_mbo["precision"],
        "recall_mb": rec_mbo["recall"],
        "f1_mb": rec_mbo["f1"],
        "spurious_selected": 0,
        "runtime_sec": 0.0,
    })

    n_boot = min(100, cfg["n_bootstrap"])
    dagx_configs = [
        ("dag_x", {"alpha": "cv", "target_is_sink": True, "mode": "ancestors"}),
        ("dag_x_nosink", {"alpha": "cv", "target_is_sink": False, "mode": "ancestors"}),
        ("dag_x_mb", {"alpha": "cv", "target_is_sink": False, "mode": "ancestors+mb"}),
    ]
    alpha_nosink = None
    for v_name, v_kw in dagx_configs:
        kw_use = dict(v_kw)
        if v_name == "dag_x_mb" and alpha_nosink is not None:
            kw_use["alpha"] = alpha_nosink
        t0 = time.perf_counter()
        dagx_params = {
            "n_bootstrap": n_boot,
            "max_cond_vars": cfg["max_cond_vars"],
            "max_features_prefilter": cfg["max_features_prefilter"],
            "effect_estimator": "regression",
            **kw_use,
        }
        selected, sel_obj = select_features(
            "dag_x", X, y, top_k=top_k, task_type="regression",
            random_state=seed, dagx_params=dagx_params,
        )
        elapsed = time.perf_counter() - t0
        if v_name == "dag_x_nosink":
            alpha_nosink = getattr(sel_obj, "selected_alpha_", 0.05)
        rec_p = compute_recovery_metrics(selected, true_parents)
        rec_mb = compute_recovery_metrics(selected, true_mb)
        spurious_picked = len(set(selected) & spurious)
        rows.append({
            "mechanism": mech,
            "n_nodes": n_nodes,
            "n_samples": n_samples,
            "confounding": conf,
            "seed": seed,
            "method": v_name,
            "n_selected": len(selected),
            "precision_parents": rec_p["precision"],
            "recall_parents": rec_p["recall"],
            "f1_parents": rec_p["f1"],
            "precision_mb": rec_mb["precision"],
            "recall_mb": rec_mb["recall"],
            "f1_mb": rec_mb["f1"],
            "spurious_selected": spurious_picked,
            "runtime_sec": elapsed,
        })

    for method in [m for m in ALL_METHODS if m != "dag_x"]:
        t0 = time.perf_counter()
        selected, _ = select_features(
            method, X, y, top_k=top_k, task_type="regression", random_state=seed,
        )
        elapsed = time.perf_counter() - t0
        rec_p = compute_recovery_metrics(selected, true_parents)
        rec_mb = compute_recovery_metrics(selected, true_mb)
        spurious_picked = len(set(selected) & spurious)
        rows.append({
            "mechanism": mech,
            "n_nodes": n_nodes,
            "n_samples": n_samples,
            "confounding": conf,
            "seed": seed,
            "method": method,
            "n_selected": len(selected),
            "precision_parents": rec_p["precision"],
            "recall_parents": rec_p["recall"],
            "f1_parents": rec_p["f1"],
            "precision_mb": rec_mb["precision"],
            "recall_mb": rec_mb["recall"],
            "f1_mb": rec_mb["f1"],
            "spurious_selected": spurious_picked,
            "runtime_sec": elapsed,
        })
    return rows


def run_synthetic_benchmarks(cfg: Dict) -> pd.DataFrame:
    print("[2/7] Running synthetic SCM ground-truth benchmarks...")
    tasks = []
    base_nodes = cfg["synth_nodes"][0]
    for mech in ["linear_gaussian", "nonlinear"]:
        for n in cfg["synth_sample_sizes"]:
            for s in cfg["synth_seeds"]:
                tasks.append((mech, base_nodes, n, 1.0, s))
        n_conf = 1000 if 1000 in cfg["synth_sample_sizes"] else cfg["synth_sample_sizes"][-1]
        for conf in cfg["synth_confounding"]:
            if conf == 1.0:
                continue
            for s in cfg["synth_seeds"]:
                tasks.append((mech, base_nodes, n_conf, conf, s))
        for p in cfg["synth_nodes"][1:]:
            for s in cfg["synth_seeds"]:
                tasks.append((mech, p, n_conf, 1.0, s))

    nested = Parallel(n_jobs=cfg.get("n_jobs_outer", 1))(
        delayed(_run_one_synth)(mech, p, n, c, s, cfg) for mech, p, n, c, s in tasks
    )
    df = pd.DataFrame([r for sub in nested for r in sub])
    df.to_csv(RESULTS_DIR / "recovery_synthetic.csv", index=False)
    print(f"      Saved {len(df)} rows to results/recovery_synthetic.csv")
    return df


def _eval_fold_methods(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_te: pd.DataFrame,
    y_te: pd.Series,
    task_type: str,
    seed: int,
    cfg: Dict,
    meta: Dict,
) -> List[Dict]:
    """
    Evaluate DAG-X variants (inner-CV alpha, target_is_sink=True/False,
    mode='ancestors'|'ancestors+mb') and all baselines under BOTH matched-k
    (same k as dag_x in this fold) and fixed top_k=cfg['top_k'].
    """
    rows = []
    top_k = cfg["top_k"]
    n_boot = min(100, cfg["n_bootstrap"])

    dagx_variants = [
        ("dag_x", {"alpha": "cv", "target_is_sink": True, "mode": "ancestors", "effect_estimator": "regression" if task_type == "regression" else "auto"}),
        ("dag_x_nosink", {"alpha": "cv", "target_is_sink": False, "mode": "ancestors", "effect_estimator": "regression" if task_type == "regression" else "auto"}),
        ("dag_x_mb", {"alpha": "cv", "target_is_sink": False, "mode": "ancestors+mb", "effect_estimator": "regression" if task_type == "regression" else "auto"}),
    ]

    k_matched = top_k
    alpha_nosink = None
    for v_name, v_kw in dagx_variants:
        t0 = time.perf_counter()
        kw_use = dict(v_kw)
        if v_name == "dag_x_mb" and alpha_nosink is not None:
            kw_use["alpha"] = alpha_nosink
        dagx_params = {
            "n_bootstrap": n_boot,
            "max_cond_vars": cfg["max_cond_vars"],
            "max_features_prefilter": cfg["max_features_prefilter"],
            **kw_use,
        }
        selected, sel_obj = select_features(
            "dag_x", X_tr, y_tr, top_k=top_k, task_type=task_type,
            random_state=seed, dagx_params=dagx_params,
        )
        sel_time = time.perf_counter() - t0
        if v_name == "dag_x":
            k_matched = len(selected)
        elif v_name == "dag_x_nosink":
            alpha_nosink = getattr(sel_obj, "selected_alpha_", 0.05)

        model_scores = evaluate_downstream(
            X_tr, y_tr, X_te, y_te, selected, task_type, seed=seed
        )
        for model_name, m_dict in model_scores.items():
            for proto in ("matched_k", "fixed_5"):
                rows.append({
                    **meta,
                    "k_protocol": proto,
                    "method": v_name,
                    "model": model_name,
                    "n_features_total": X_tr.shape[1],
                    "n_selected": len(selected),
                    "k_matched": k_matched,
                    "selected_alpha": getattr(sel_obj, "selected_alpha_", 0.05),
                    "runtime_sec": sel_time,
                    **m_dict,
                })

    # Fixed top_k=5 baselines (all_features + 8 subset baselines)
    for method in [m for m in ALL_METHODS if m != "dag_x"]:
        t0 = time.perf_counter()
        selected_fixed, _ = select_features(
            method, X_tr, y_tr, top_k=top_k, task_type=task_type, random_state=seed
        )
        sel_time_fixed = time.perf_counter() - t0
        scores_fixed = evaluate_downstream(
            X_tr, y_tr, X_te, y_te, selected_fixed, task_type, seed=seed
        )
        for model_name, m_dict in scores_fixed.items():
            rows.append({
                **meta,
                "k_protocol": "fixed_5",
                "method": method,
                "model": model_name,
                "n_features_total": X_tr.shape[1],
                "n_selected": len(selected_fixed),
                "k_matched": top_k,
                "selected_alpha": np.nan,
                "runtime_sec": sel_time_fixed,
                **m_dict,
            })

        # Matched-k protocol: each baseline selects exact k_matched features
        if method == "all_features":
            for model_name, m_dict in scores_fixed.items():
                rows.append({
                    **meta,
                    "k_protocol": "matched_k",
                    "method": method,
                    "model": model_name,
                    "n_features_total": X_tr.shape[1],
                    "n_selected": len(selected_fixed),
                    "k_matched": k_matched,
                    "selected_alpha": np.nan,
                    "runtime_sec": sel_time_fixed,
                    **m_dict,
                })
        else:
            if k_matched == 0:
                selected_matched = []
                sel_time_m = 0.0
                scores_m = evaluate_downstream(
                    X_tr, y_tr, X_te, y_te, [], task_type, seed=seed
                )
            elif k_matched == top_k:
                selected_matched = selected_fixed
                sel_time_m = sel_time_fixed
                scores_m = scores_fixed
            else:
                t0_m = time.perf_counter()
                selected_matched, _ = select_features(
                    method, X_tr, y_tr, top_k=k_matched, task_type=task_type, random_state=seed
                )
                sel_time_m = time.perf_counter() - t0_m
                scores_m = evaluate_downstream(
                    X_tr, y_tr, X_te, y_te, selected_matched, task_type, seed=seed
                )
            for model_name, m_dict in scores_m.items():
                rows.append({
                    **meta,
                    "k_protocol": "matched_k",
                    "method": method,
                    "model": model_name,
                    "n_features_total": X_tr.shape[1],
                    "n_selected": len(selected_matched),
                    "k_matched": k_matched,
                    "selected_alpha": np.nan,
                    "runtime_sec": sel_time_m,
                    **m_dict,
                })
    return rows


def _run_one_real_seed(ds_name: str, seed: int, cfg: Dict) -> List[Dict]:
    ds = load_real_dataset(ds_name, subsample_max=cfg["real_subsample_max"], seed=42)
    X, y, task_type = ds["X"], ds["y"], ds["task_type"]
    n_folds = cfg["n_folds"]

    if task_type == "classification":
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y))
    else:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(X))

    rows = []
    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        X_tr_raw, X_te_raw = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr = y.iloc[tr_idx].reset_index(drop=True)
        y_te = y.iloc[te_idx].reset_index(drop=True)
        X_tr, X_te = preprocess_fold(X_tr_raw, X_te_raw)

        rows.extend(
            _eval_fold_methods(
                X_tr, y_tr, X_te, y_te, task_type, seed * 100 + fold_idx, cfg,
                meta={"dataset": ds_name, "task_type": task_type, "seed": seed, "fold": fold_idx},
            )
        )
    return rows


def run_real_cv(cfg: Dict) -> pd.DataFrame:
    print("[3/7] Running real-dataset CV benchmarks (matched-k + fixed-k=5 + inner-CV alpha + sink + mb)...")
    for ds_name in REAL_DATASETS:
        load_real_dataset(ds_name, subsample_max=cfg["real_subsample_max"], seed=42)

    tasks = [(ds_name, seed) for ds_name in REAL_DATASETS for seed in cfg["seeds"]]
    nested = Parallel(n_jobs=cfg.get("n_jobs_outer", 1))(
        delayed(_run_one_real_seed)(ds_name, seed, cfg) for ds_name, seed in tasks
    )
    df = pd.DataFrame([r for sub in nested for r in sub])
    df.to_csv(RESULTS_DIR / "real_cv.csv", index=False)
    print(f"      Saved {len(df)} rows to results/real_cv.csv")
    return df


def _shift_heart_pair(train_site: str, test_site: str, shift_seeds: List[int], cfg: Dict) -> List[Dict]:
    sites = load_heart_disease_sites()
    X_tr_raw, y_tr = sites[train_site]
    X_te_raw, y_te = sites[test_site]
    X_tr, X_te = preprocess_fold(X_tr_raw, X_te_raw)
    rows = []
    for seed in shift_seeds:
        rows.extend(
            _eval_fold_methods(
                X_tr, y_tr, X_te, y_te, "classification", seed, cfg,
                meta={
                    "shift_type": "heart_site_shift",
                    "scenario": f"{train_site}->{test_site}",
                    "task_type": "classification",
                    "seed": seed,
                },
            )
        )
    return rows


def _shift_covariate_dataset(ds_name: str, shift_seeds: List[int], cfg: Dict) -> List[Dict]:
    ds = load_real_dataset(ds_name, subsample_max=cfg["real_subsample_max"], seed=42)
    X_tr_raw, X_te_raw, y_tr, y_te, desc = make_covariate_shift_split(ds_name, ds["X"], ds["y"])
    X_tr, X_te = preprocess_fold(X_tr_raw, X_te_raw)
    task_type = ds["task_type"]
    rows = []
    for seed in shift_seeds:
        rows.extend(
            _eval_fold_methods(
                X_tr, y_tr, X_te, y_te, task_type, seed, cfg,
                meta={
                    "shift_type": "covariate_subgroup",
                    "scenario": f"{ds_name}:{desc}",
                    "task_type": task_type,
                    "seed": seed,
                },
            )
        )
    return rows


def run_distribution_shift(cfg: Dict) -> pd.DataFrame:
    print("[4/7] Running distribution shift experiments (fixed interventional pair + site + subgroup)...")
    rows = []
    shift_seeds = cfg["seeds"][:5] if cfg["mode"] == "full" else cfg["seeds"]

    # (i) Heart Disease 4-site shift
    sites = load_heart_disease_sites()
    site_names = list(sites.keys())
    heart_pairs = [(tr_s, te_s) for tr_s in site_names for te_s in site_names if tr_s != te_s]
    nested_h = Parallel(n_jobs=cfg.get("n_jobs_outer", 1))(
        delayed(_shift_heart_pair)(tr_s, te_s, shift_seeds, cfg) for tr_s, te_s in heart_pairs
    )
    rows.extend(r for sub in nested_h for r in sub)

    # (ii) Fixed Synthetic Interventional Shift (frozen true_coefs) + Semi-synthetic Diabetes
    interv_seeds = cfg["seeds"] if cfg["mode"] == "full" else cfg["seeds"]
    for seed in interv_seeds:
        tr_bench, te_bench = generate_interventional_shift_pair(
            n_nodes=20,
            n_samples=1000 if cfg["mode"] == "full" else 400,
            mechanism="linear_gaussian",
            confounding_strength=1.5,
            seed=seed,
        )
        # True-parents oracle on synthetic_interventional
        oracle_sel = sorted(tr_bench["true_parents"])
        oracle_scores = evaluate_downstream(
            tr_bench["X"], tr_bench["y"], te_bench["X"], te_bench["y"],
            oracle_sel, "regression", seed=seed,
        )
        for model_name, m_dict in oracle_scores.items():
            for proto in ("matched_k", "fixed_5"):
                rows.append({
                    "shift_type": "synthetic_interventional",
                    "scenario": "spurious_intervened",
                    "task_type": "regression",
                    "seed": seed,
                    "k_protocol": proto,
                    "method": "true_parents_oracle",
                    "model": model_name,
                    "n_features_total": tr_bench["X"].shape[1],
                    "n_selected": len(oracle_sel),
                    "k_matched": len(oracle_sel),
                    "selected_alpha": np.nan,
                    "runtime_sec": 0.0,
                    **m_dict,
                })

        rows.extend(
            _eval_fold_methods(
                tr_bench["X"], tr_bench["y"], te_bench["X"], te_bench["y"],
                "regression", seed, cfg,
                meta={
                    "shift_type": "synthetic_interventional",
                    "scenario": "spurious_intervened",
                    "task_type": "regression",
                    "seed": seed,
                },
            )
        )

        # Semi-synthetic on Pima Diabetes: inject 3 confounded spurious features
        diab = load_real_dataset("pima_diabetes", subsample_max=None, seed=42)
        Xd, yd = diab["X"].copy(), diab["y"].copy()
        rng = np.random.RandomState(seed)
        n_d = len(Xd)
        split_idx = np.arange(n_d)
        rng.shuffle(split_idx)
        half = n_d // 2
        tr_i, te_i = split_idx[:half], split_idx[half:]
        X_tr_d, X_te_d = preprocess_fold(Xd.iloc[tr_i], Xd.iloc[te_i])
        y_tr_d = yd.iloc[tr_i].reset_index(drop=True)
        y_te_d = yd.iloc[te_i].reset_index(drop=True)
        for sp_j in range(3):
            X_tr_d[f"spurious_{sp_j}"] = 2.0 * (y_tr_d.values - 0.5) + rng.normal(0, 0.4, len(y_tr_d))
            X_te_d[f"spurious_{sp_j}"] = rng.normal(0, 1.0, len(y_te_d))
        rows.extend(
            _eval_fold_methods(
                X_tr_d, y_tr_d, X_te_d, y_te_d, "classification", seed, cfg,
                meta={
                    "shift_type": "semi_synthetic",
                    "scenario": "diabetes_spurious_broken",
                    "task_type": "classification",
                    "seed": seed,
                },
            )
        )

    # (iii) Real-data subgroup covariate shift
    cov_datasets = ["german_credit", "adult", "breast_cancer", "pima_diabetes", "california_housing"]
    for ds_name in cov_datasets:
        load_real_dataset(ds_name, subsample_max=cfg["real_subsample_max"], seed=42)
    nested_c = Parallel(n_jobs=cfg.get("n_jobs_outer", 1))(
        delayed(_shift_covariate_dataset)(ds_name, shift_seeds, cfg) for ds_name in cov_datasets
    )
    rows.extend(r for sub in nested_c for r in sub)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "distribution_shift.csv", index=False)
    print(f"      Saved {len(df)} rows to results/distribution_shift.csv")
    return df


def _stability_one_dataset(ds_name: str, cfg: Dict) -> List[Dict]:
    ds = load_real_dataset(ds_name, subsample_max=cfg["real_subsample_max"], seed=42)
    X_full, _ = preprocess_fold(ds["X"], ds["X"])
    y_full = ds["y"].reset_index(drop=True)
    task_type = ds["task_type"]
    n_boot = cfg["stability_bootstraps"]
    top_k = cfg["top_k"]
    n = len(X_full)
    p = X_full.shape[1]

    variants = (
        ["dag_x", "dag_x_bootgraph", "dag_x_mb"]
        + [m for m in ALL_METHODS if m not in ("dag_x", "all_features")]
    )
    sets_by_method: Dict[str, List[set]] = {m: [] for m in variants}

    for b in range(n_boot):
        rng = np.random.RandomState(2026 + b)
        idx = rng.choice(n, size=n, replace=True)
        Xb = X_full.iloc[idx].reset_index(drop=True)
        yb = y_full.iloc[idx].reset_index(drop=True)

        # Single-graph DAG-X (target_is_sink=True)
        sel_dx, _ = select_features(
            "dag_x", Xb, yb, top_k=top_k, task_type=task_type, random_state=b,
            dagx_params={
                "n_bootstrap": min(80, cfg["n_bootstrap"]),
                "max_cond_vars": cfg["max_cond_vars"],
                "max_features_prefilter": cfg["max_features_prefilter"],
                "target_is_sink": True,
                "n_graph_bootstrap": 1,
                "mode": "ancestors",
            },
        )
        sets_by_method["dag_x"].append(set(sel_dx))

        # Bootstrap-aggregated graph DAG-X
        n_gb = 5 if cfg["mode"] == "full" else 4
        sel_bg, _ = select_features(
            "dag_x", Xb, yb, top_k=top_k, task_type=task_type, random_state=b,
            dagx_params={
                "n_bootstrap": min(80, cfg["n_bootstrap"]),
                "max_cond_vars": cfg["max_cond_vars"],
                "max_features_prefilter": cfg["max_features_prefilter"],
                "target_is_sink": True,
                "n_graph_bootstrap": n_gb,
                "graph_edge_threshold": 0.5,
                "mode": "ancestors",
            },
        )
        sets_by_method["dag_x_bootgraph"].append(set(sel_bg))

        # Hybrid ancestors+mb
        sel_mb, _ = select_features(
            "dag_x", Xb, yb, top_k=top_k, task_type=task_type, random_state=b,
            dagx_params={
                "n_bootstrap": min(80, cfg["n_bootstrap"]),
                "max_cond_vars": cfg["max_cond_vars"],
                "max_features_prefilter": cfg["max_features_prefilter"],
                "target_is_sink": False,
                "n_graph_bootstrap": 1,
                "mode": "ancestors+mb",
            },
        )
        sets_by_method["dag_x_mb"].append(set(sel_mb))

        for m in [m for m in ALL_METHODS if m not in ("dag_x", "all_features")]:
            sel, _ = select_features(
                m, Xb, yb, top_k=top_k, task_type=task_type, random_state=b
            )
            sets_by_method[m].append(set(sel))

    rows = []
    for m, fsets in sets_by_method.items():
        rows.append({
            "dataset": ds_name,
            "method": m,
            "n_bootstraps": n_boot,
            "n_features_total": p,
            "mean_n_selected": float(np.mean([len(s) for s in fsets])),
            "jaccard": jaccard_stability(fsets),
            "kuncheva": kuncheva_stability(fsets, p),
        })
    return rows


def run_stability(cfg: Dict) -> pd.DataFrame:
    print("[5/7] Running bootstrap stability experiments (including bootstrap-aggregated PC)...")
    nested = Parallel(n_jobs=cfg.get("n_jobs_outer", 1))(
        delayed(_stability_one_dataset)(ds_name, cfg) for ds_name in REAL_DATASETS
    )
    df = pd.DataFrame([r for sub in nested for r in sub])
    df.to_csv(RESULTS_DIR / "stability.csv", index=False)
    print(f"      Saved {len(df)} rows to results/stability.csv")
    return df


def run_ablations(cfg: Dict) -> pd.DataFrame:
    print("[6/7] Running ablation studies...")
    rows = []
    seeds = cfg["bn_seeds"][:3] if cfg["mode"] == "full" else [0]

    ds_heart = load_real_dataset("heart_cleveland", subsample_max=None, seed=42)
    X_h_raw, y_h = ds_heart["X"], ds_heart["y"]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    h_splits = list(skf.split(X_h_raw, y_h))

    def _eval_ablation(ablation_group: str, param_val: str, kwargs: Dict):
        for seed in seeds:
            bench = generate_synthetic_scm(
                n_nodes=20, n_samples=kwargs.get("n_samples", 1000 if cfg["mode"] == "full" else 400),
                mechanism="linear_gaussian", confounding_strength=1.0, seed=seed,
            )
            sel_kw = {
                "method": "pc",
                "alpha": kwargs.get("alpha", 0.05),
                "top_k": kwargs.get("top_k", cfg["top_k"]),
                "n_bootstrap": cfg["n_bootstrap"],
                "effect_estimator": kwargs.get("effect_estimator", "regression"),
                "use_bootstrap_ci": kwargs.get("use_bootstrap_ci", True),
                "max_cond_vars": cfg["max_cond_vars"],
                "target_is_sink": kwargs.get("target_is_sink", True),
                "n_graph_bootstrap": kwargs.get("n_graph_bootstrap", 1),
                "mode": kwargs.get("mode", "ancestors"),
                "random_state": seed,
            }
            t0 = time.perf_counter()
            s = CausalFeatureSelector(**sel_kw).fit(bench["X"], bench["y"])
            dt = time.perf_counter() - t0
            rec_p = compute_recovery_metrics(s.selected_features_, bench["true_parents"])

            aucs = []
            for f_i, (tr_i, te_i) in enumerate(h_splits):
                X_tr, X_te = preprocess_fold(X_h_raw.iloc[tr_i], X_h_raw.iloc[te_i])
                y_tr, y_te = y_h.iloc[tr_i].reset_index(drop=True), y_h.iloc[te_i].reset_index(drop=True)
                sel_h = CausalFeatureSelector(**{**sel_kw, "random_state": seed * 10 + f_i}).fit(X_tr, y_tr)
                sc = evaluate_downstream(X_tr, y_tr, X_te, y_te, sel_h.selected_features_, "classification", seed=seed)
                aucs.append(sc["logreg"]["auc"])

            rows.append({
                "ablation_group": ablation_group,
                "param_value": param_val,
                "seed": seed,
                "precision_parents": rec_p["precision"],
                "recall_parents": rec_p["recall"],
                "f1_parents": rec_p["f1"],
                "n_selected_synth": len(s.selected_features_),
                "heart_logreg_auc": float(np.nanmean(aucs)),
                "runtime_sec": dt,
            })

    for alpha in ([0.005, 0.01, 0.05, 0.1, 0.2, "cv"] if cfg["mode"] == "full" else [0.01, 0.05, "cv"]):
        _eval_ablation("alpha", str(alpha), {"alpha": alpha})
    for est in ["stratified", "regression", "ipw"]:
        _eval_ablation("effect_estimator", est, {"effect_estimator": est})
    for ci_flag in [True, False]:
        _eval_ablation("use_bootstrap_ci", str(ci_flag), {"use_bootstrap_ci": ci_flag})
    for tk in ([2, 4, 6, 8, None] if cfg["mode"] == "full" else [2, 5, None]):
        _eval_ablation("top_k", str(tk), {"top_k": tk})
    for ns in cfg["synth_sample_sizes"]:
        _eval_ablation("n_samples", str(ns), {"n_samples": ns})

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "ablations.csv", index=False)
    print(f"      Saved {len(df)} rows to results/ablations.csv")
    return df


def run_scalability_and_case_study(cfg: Dict) -> pd.DataFrame:
    print("[7/7] Running scalability and case-study experiments...")
    rows = []

    for p in cfg["scalability_features"]:
        bench = generate_synthetic_scm(
            n_nodes=p + 1, n_samples=500, mechanism="linear_gaussian", confounding_strength=1.0, seed=42
        )
        for prefilter_label, pf in [("prefilter_15", 15), ("no_prefilter", None)]:
            if pf is None and p > 80:
                continue
            tracemalloc.start()
            t0 = time.perf_counter()
            sel = CausalFeatureSelector(
                n_bootstrap=50,
                max_cond_vars=3,
                max_features_prefilter=pf,
                random_state=42,
            )
            sel.fit(bench["X"], bench["y"])
            elapsed = time.perf_counter() - t0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rows.append({
                "sweep": "n_features",
                "variant": prefilter_label,
                "n_features": bench["X"].shape[1],
                "n_samples": 500,
                "runtime_sec": elapsed,
                "peak_mb": peak_bytes / (1024 ** 2),
                "n_selected": len(sel.selected_features_),
            })

    for n in cfg["scalability_samples"]:
        bench = generate_synthetic_scm(
            n_nodes=20, n_samples=n, mechanism="linear_gaussian", confounding_strength=1.0, seed=42
        )
        tracemalloc.start()
        t0 = time.perf_counter()
        sel = CausalFeatureSelector(n_bootstrap=50, max_cond_vars=3, random_state=42)
        sel.fit(bench["X"], bench["y"])
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append({
            "sweep": "n_samples",
            "variant": "standard",
            "n_features": bench["X"].shape[1],
            "n_samples": n,
            "runtime_sec": elapsed,
            "peak_mb": peak_bytes / (1024 ** 2),
            "n_selected": len(sel.selected_features_),
        })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "scalability.csv", index=False)
    print(f"      Saved {len(df)} rows to results/scalability.csv")

    ds_h = load_real_dataset("heart_cleveland", subsample_max=None, seed=42)
    Xh, _ = preprocess_fold(ds_h["X"], ds_h["X"])
    yh = ds_h["y"].reset_index(drop=True)
    sel_h = CausalFeatureSelector(
        method="pc", alpha="cv", n_bootstrap=cfg["n_bootstrap"],
        max_cond_vars=3, effect_estimator="regression", target_is_sink=True, random_state=42,
    ).fit(Xh, yh)
    edge_df = pd.DataFrame(list(sel_h.causal_graph_.edges()), columns=["source", "target"])
    edge_df.to_csv(RESULTS_DIR / "case_study_heart_dag.csv", index=False)
    sel_h.get_report().to_csv(RESULTS_DIR / "case_study_heart_report.csv", index=False)
    print("      Saved Heart Cleveland case study CSVs.")
    return df


def run_synth_shift_oracle_patch(cfg: Dict) -> None:
    """Add true_parents_oracle rows to synthetic_interventional in existing distribution_shift.csv."""
    path = RESULTS_DIR / "distribution_shift.csv"
    df = pd.read_csv(path)
    df = df[df["method"] != "true_parents_oracle"].copy()
    oracle_rows = []
    for seed in cfg["seeds"]:
        tr_bench, te_bench = generate_interventional_shift_pair(
            n_nodes=20,
            n_samples=1000 if cfg["mode"] == "full" else 400,
            mechanism="linear_gaussian",
            confounding_strength=1.5,
            seed=seed,
        )
        oracle_sel = sorted(tr_bench["true_parents"])
        oracle_scores = evaluate_downstream(
            tr_bench["X"], tr_bench["y"], te_bench["X"], te_bench["y"],
            oracle_sel, "regression", seed=seed,
        )
        for model_name, m_dict in oracle_scores.items():
            for proto in ("matched_k", "fixed_5"):
                oracle_rows.append({
                    "shift_type": "synthetic_interventional",
                    "scenario": "spurious_intervened",
                    "task_type": "regression",
                    "seed": seed,
                    "k_protocol": proto,
                    "method": "true_parents_oracle",
                    "model": model_name,
                    "n_features_total": tr_bench["X"].shape[1],
                    "n_selected": len(oracle_sel),
                    "k_matched": len(oracle_sel),
                    "selected_alpha": np.nan,
                    "runtime_sec": 0.0,
                    **m_dict,
                })
    out = pd.concat([df, pd.DataFrame(oracle_rows)], ignore_index=True)
    out.to_csv(path, index=False)
    print(f"      Added {len(oracle_rows)} true_parents_oracle rows to results/distribution_shift.csv")


def main():
    parser = argparse.ArgumentParser(description="Run DAG-X Phase 2/2b/2c experiments")
    parser.add_argument("--config", required=True, help="Path to JSON config (smoke.json or full.json)")
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["pgmpy", "synthetic", "real_cv", "shift", "stability", "ablations", "scalability"],
        choices=["pgmpy", "synthetic", "real_cv", "shift", "synth_shift_oracle", "stability", "ablations", "scalability"],
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    print(f"=== Starting DAG-X experiments (mode={cfg['mode']}, steps={args.steps}) ===")

    if "pgmpy" in args.steps:
        run_pgmpy_benchmarks(cfg)
    if "synthetic" in args.steps:
        run_synthetic_benchmarks(cfg)
    if "real_cv" in args.steps:
        run_real_cv(cfg)
    if "shift" in args.steps:
        run_distribution_shift(cfg)
    if "synth_shift_oracle" in args.steps:
        run_synth_shift_oracle_patch(cfg)
    if "stability" in args.steps:
        run_stability(cfg)
    if "ablations" in args.steps:
        run_ablations(cfg)
    if "scalability" in args.steps:
        run_scalability_and_case_study(cfg)

    total_time = time.perf_counter() - t_start
    print(f"=== Selected steps completed in {total_time:.1f}s ===")


if __name__ == "__main__":
    main()
