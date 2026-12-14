"""
Master experiment runner for DAG-X (cfss) Phase 2 benchmarks.
Usage:
    python -m experiments.run_all --config experiments/configs/smoke.json
    python -m experiments.run_all --config experiments/configs/full.json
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

logging.getLogger("cfss").setLevel(logging.WARNING)

RESULTS_DIR = ROOT / "results"
REAL_DATASETS = [
    "heart_cleveland",
    "german_credit",
    "adult",
    "breast_cancer",
    "pima_diabetes",
    "california_housing",
]


def _run_one_pgmpy(bn_name: str, n_samples: int, seed: int, cfg: Dict) -> List[Dict]:
    bench = load_pgmpy_benchmark(bn_name, n_samples=n_samples, seed=seed)
    X, y = bench["X"], bench["y"]
    true_parents = bench["true_parents"]
    true_mb = bench["true_mb"]
    top_k = cfg["top_k"]
    task_type = "classification" if y.nunique() <= 10 else "regression"

    rows = []
    for method in ALL_METHODS:
        t0 = time.perf_counter()
        dagx_params = {
            "n_bootstrap": cfg["n_bootstrap"],
            "max_cond_vars": cfg["max_cond_vars"],
            "max_features_prefilter": cfg["max_features_prefilter"],
        }
        selected, _ = select_features(
            method, X, y, top_k=top_k, task_type=task_type,
            random_state=seed, dagx_params=dagx_params,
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
    for method in ALL_METHODS:
        t0 = time.perf_counter()
        dagx_params = {
            "n_bootstrap": cfg["n_bootstrap"],
            "max_cond_vars": cfg["max_cond_vars"],
            "max_features_prefilter": cfg["max_features_prefilter"],
            "effect_estimator": "regression",
        }
        selected, _ = select_features(
            method, X, y, top_k=top_k, task_type="regression",
            random_state=seed, dagx_params=dagx_params,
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
    # Sweep sample size at default conf=1.0, nodes=synth_nodes[0]
    base_nodes = cfg["synth_nodes"][0]
    for mech in ["linear_gaussian", "nonlinear"]:
        for n in cfg["synth_sample_sizes"]:
            for s in cfg["synth_seeds"]:
                tasks.append((mech, base_nodes, n, 1.0, s))
        # Sweep confounding strength at n=1000 (or max smoke sample size)
        n_conf = 1000 if 1000 in cfg["synth_sample_sizes"] else cfg["synth_sample_sizes"][-1]
        for conf in cfg["synth_confounding"]:
            if conf == 1.0:
                continue
            for s in cfg["synth_seeds"]:
                tasks.append((mech, base_nodes, n_conf, conf, s))
        # Sweep nodes at n_conf, conf=1.0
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


def _run_one_real_seed(ds_name: str, seed: int, cfg: Dict) -> List[Dict]:
    ds = load_real_dataset(ds_name, subsample_max=cfg["real_subsample_max"], seed=42)
    X, y, task_type = ds["X"], ds["y"], ds["task_type"]
    n_folds = cfg["n_folds"]
    top_k = cfg["top_k"]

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

        for method in ALL_METHODS:
            t0 = time.perf_counter()
            dagx_params = {
                "n_bootstrap": cfg["n_bootstrap"],
                "max_cond_vars": cfg["max_cond_vars"],
                "max_features_prefilter": cfg["max_features_prefilter"],
            }
            selected, _ = select_features(
                method, X_tr, y_tr, top_k=top_k, task_type=task_type,
                random_state=seed * 100 + fold_idx, dagx_params=dagx_params,
            )
            sel_time = time.perf_counter() - t0

            model_scores = evaluate_downstream(
                X_tr, y_tr, X_te, y_te, selected, task_type, seed=seed * 100 + fold_idx
            )
            for model_name, m_dict in model_scores.items():
                rows.append({
                    "dataset": ds_name,
                    "task_type": task_type,
                    "seed": seed,
                    "fold": fold_idx,
                    "method": method,
                    "model": model_name,
                    "n_features_total": X_tr.shape[1],
                    "n_selected": len(selected),
                    "runtime_sec": sel_time,
                    **m_dict,
                })
    return rows


def run_real_cv(cfg: Dict) -> pd.DataFrame:
    print("[3/7] Running real-dataset CV benchmarks...")
    # Pre-warm dataset cache sequentially before parallel dispatch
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
    top_k = cfg["top_k"]
    rows = []
    for seed in shift_seeds:
        for method in ALL_METHODS:
            t0 = time.perf_counter()
            selected, _ = select_features(
                method, X_tr, y_tr, top_k=top_k, task_type="classification",
                random_state=seed,
                dagx_params={
                    "n_bootstrap": cfg["n_bootstrap"],
                    "max_cond_vars": cfg["max_cond_vars"],
                },
            )
            sel_time = time.perf_counter() - t0
            scores = evaluate_downstream(
                X_tr, y_tr, X_te, y_te, selected, "classification", seed=seed
            )
            for model_name, m_dict in scores.items():
                rows.append({
                    "shift_type": "heart_site_shift",
                    "scenario": f"{train_site}->{test_site}",
                    "task_type": "classification",
                    "seed": seed,
                    "method": method,
                    "model": model_name,
                    "n_selected": len(selected),
                    "runtime_sec": sel_time,
                    **m_dict,
                })
    return rows


def _shift_covariate_dataset(ds_name: str, shift_seeds: List[int], cfg: Dict) -> List[Dict]:
    ds = load_real_dataset(ds_name, subsample_max=cfg["real_subsample_max"], seed=42)
    X_tr_raw, X_te_raw, y_tr, y_te, desc = make_covariate_shift_split(ds_name, ds["X"], ds["y"])
    X_tr, X_te = preprocess_fold(X_tr_raw, X_te_raw)
    task_type = ds["task_type"]
    top_k = cfg["top_k"]
    rows = []
    for seed in shift_seeds:
        for method in ALL_METHODS:
            t0 = time.perf_counter()
            selected, _ = select_features(
                method, X_tr, y_tr, top_k=top_k, task_type=task_type,
                random_state=seed,
                dagx_params={
                    "n_bootstrap": cfg["n_bootstrap"],
                    "max_cond_vars": cfg["max_cond_vars"],
                    "max_features_prefilter": cfg["max_features_prefilter"],
                },
            )
            sel_time = time.perf_counter() - t0
            scores = evaluate_downstream(
                X_tr, y_tr, X_te, y_te, selected, task_type, seed=seed
            )
            for model_name, m_dict in scores.items():
                rows.append({
                    "shift_type": "covariate_subgroup",
                    "scenario": f"{ds_name}:{desc}",
                    "task_type": task_type,
                    "seed": seed,
                    "method": method,
                    "model": model_name,
                    "n_selected": len(selected),
                    "runtime_sec": sel_time,
                    **m_dict,
                })
    return rows


def run_distribution_shift(cfg: Dict) -> pd.DataFrame:
    print("[4/7] Running distribution shift experiments...")
    rows = []
    top_k = cfg["top_k"]
    shift_seeds = cfg["seeds"][:5] if cfg["mode"] == "full" else cfg["seeds"]

    # (i) Heart Disease 4-site shift (parallel across site pairs)
    sites = load_heart_disease_sites()
    site_names = list(sites.keys())
    heart_pairs = [(tr_s, te_s) for tr_s in site_names for te_s in site_names if tr_s != te_s]
    nested_h = Parallel(n_jobs=cfg.get("n_jobs_outer", 1))(
        delayed(_shift_heart_pair)(tr_s, te_s, shift_seeds, cfg) for tr_s, te_s in heart_pairs
    )
    rows.extend(r for sub in nested_h for r in sub)

    # (ii) Synthetic & Semi-synthetic interventional spurious shift
    for seed in shift_seeds:
        tr_bench = generate_synthetic_scm(
            n_nodes=20, n_samples=1000 if cfg["mode"] == "full" else 400,
            mechanism="linear_gaussian", confounding_strength=1.5,
            seed=seed, intervene_spurious_test=False,
        )
        te_bench = generate_synthetic_scm(
            n_nodes=20, n_samples=1000 if cfg["mode"] == "full" else 400,
            mechanism="linear_gaussian", confounding_strength=1.5,
            seed=seed + 1000, intervene_spurious_test=True,
        )
        for method in ALL_METHODS:
            t0 = time.perf_counter()
            selected, _ = select_features(
                method, tr_bench["X"], tr_bench["y"], top_k=top_k, task_type="regression",
                random_state=seed,
                dagx_params={
                    "n_bootstrap": cfg["n_bootstrap"],
                    "max_cond_vars": cfg["max_cond_vars"],
                    "effect_estimator": "regression",
                },
            )
            sel_time = time.perf_counter() - t0
            scores = evaluate_downstream(
                tr_bench["X"], tr_bench["y"], te_bench["X"], te_bench["y"],
                selected, "regression", seed=seed,
            )
            for model_name, m_dict in scores.items():
                rows.append({
                    "shift_type": "synthetic_interventional",
                    "scenario": "spurious_intervened",
                    "task_type": "regression",
                    "seed": seed,
                    "method": method,
                    "model": model_name,
                    "n_selected": len(selected),
                    "runtime_sec": sel_time,
                    **m_dict,
                })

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
        for method in ALL_METHODS:
            t0 = time.perf_counter()
            selected, _ = select_features(
                method, X_tr_d, y_tr_d, top_k=top_k, task_type="classification",
                random_state=seed,
                dagx_params={
                    "n_bootstrap": cfg["n_bootstrap"],
                    "max_cond_vars": cfg["max_cond_vars"],
                },
            )
            sel_time = time.perf_counter() - t0
            scores = evaluate_downstream(
                X_tr_d, y_tr_d, X_te_d, y_te_d, selected, "classification", seed=seed
            )
            for model_name, m_dict in scores.items():
                rows.append({
                    "shift_type": "semi_synthetic",
                    "scenario": "diabetes_spurious_broken",
                    "task_type": "classification",
                    "seed": seed,
                    "method": method,
                    "model": model_name,
                    "n_selected": len(selected),
                    "runtime_sec": sel_time,
                    **m_dict,
                })

    # (iii) Real-data subgroup covariate shift (parallel across datasets)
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

    sets_by_method: Dict[str, List[set]] = {m: [] for m in ALL_METHODS if m != "all_features"}
    for b in range(n_boot):
        rng = np.random.RandomState(2026 + b)
        idx = rng.choice(n, size=n, replace=True)
        Xb = X_full.iloc[idx].reset_index(drop=True)
        yb = y_full.iloc[idx].reset_index(drop=True)
        for m in sets_by_method:
            sel, _ = select_features(
                m, Xb, yb, top_k=top_k, task_type=task_type, random_state=b,
                dagx_params={
                    "n_bootstrap": min(100, cfg["n_bootstrap"]),
                    "max_cond_vars": cfg["max_cond_vars"],
                    "max_features_prefilter": cfg["max_features_prefilter"],
                },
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
    print("[5/7] Running bootstrap stability experiments...")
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

    # Benchmark 1: Synthetic linear SCM (ground-truth recovery) + Heart Cleveland (downstream)
    ds_heart = load_real_dataset("heart_cleveland", subsample_max=None, seed=42)
    X_h_raw, y_h = ds_heart["X"], ds_heart["y"]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    h_splits = list(skf.split(X_h_raw, y_h))

    def _eval_ablation(ablation_group: str, param_val: str, kwargs: Dict):
        for seed in seeds:
            # Synthetic SCM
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
                "random_state": seed,
            }
            t0 = time.perf_counter()
            s = CausalFeatureSelector(**sel_kw).fit(bench["X"], bench["y"])
            dt = time.perf_counter() - t0
            rec_p = compute_recovery_metrics(s.selected_features_, bench["true_parents"])

            # Heart Cleveland fold 0..2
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

    for alpha in ([0.005, 0.01, 0.05, 0.1, 0.2] if cfg["mode"] == "full" else [0.01, 0.05, 0.2]):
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


def run_scalability(cfg: Dict) -> pd.DataFrame:
    print("[7/7] Running scalability and case-study experiments...")
    rows = []

    # Feature scaling (with and without prefilter)
    for p in cfg["scalability_features"]:
        bench = generate_synthetic_scm(
            n_nodes=p + 1, n_samples=500, mechanism="linear_gaussian", confounding_strength=1.0, seed=42
        )
        for prefilter_label, pf in [("prefilter_15", 15), ("no_prefilter", None)]:
            if pf is None and p > 80:
                # Avoid multi-hour O(p^k) PC blowup above 80 features without prefilter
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

    # Sample scaling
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

    # Case study on Heart Cleveland (save DAG edges and report to CSV)
    ds_h = load_real_dataset("heart_cleveland", subsample_max=None, seed=42)
    Xh, _ = preprocess_fold(ds_h["X"], ds_h["X"])
    yh = ds_h["y"].reset_index(drop=True)
    sel_h = CausalFeatureSelector(
        method="pc", alpha=0.05, n_bootstrap=cfg["n_bootstrap"],
        max_cond_vars=3, effect_estimator="regression", random_state=42,
    ).fit(Xh, yh)
    edge_df = pd.DataFrame(list(sel_h.causal_graph_.edges()), columns=["source", "target"])
    edge_df.to_csv(RESULTS_DIR / "case_study_heart_dag.csv", index=False)
    sel_h.get_report().to_csv(RESULTS_DIR / "case_study_heart_report.csv", index=False)
    print("      Saved Heart Cleveland case study CSVs.")
    return df


def main():
    parser = argparse.ArgumentParser(description="Run DAG-X Phase 2 experiments")
    parser.add_argument("--config", required=True, help="Path to JSON config (smoke.json or full.json)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    print(f"=== Starting DAG-X experiments (mode={cfg['mode']}) ===")

    run_pgmpy_benchmarks(cfg)
    run_synthetic_benchmarks(cfg)
    run_real_cv(cfg)
    run_distribution_shift(cfg)
    run_stability(cfg)
    run_ablations(cfg)
    run_scalability(cfg)

    total_time = time.perf_counter() - t_start
    print(f"=== All Phase 2 experiments completed in {total_time:.1f}s ===")


if __name__ == "__main__":
    main()
