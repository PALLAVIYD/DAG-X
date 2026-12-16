"""
Evaluate Invariant Causal Prediction (ICP) on multi-environment synthetic data
and across the 4 UCI Heart Disease sites (leave-one-site-out).
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.baselines import evaluate_downstream, select_features
from experiments.datasets import load_heart_disease_sites, preprocess_fold
from experiments.icp_baseline import fit_icp

RESULTS_DIR = ROOT / "results"


def main():
    # 1. Sanity check on synthetic multi-environment SCM
    rng = np.random.RandomState(42)
    envs, Xs, ys = [], [], []
    for e, shift in enumerate([-1.5, 0.0, 1.5]):
        n = 300
        X1 = rng.normal(shift, 1.0, n)
        X2 = rng.normal(0, 1.0 + 0.5 * e, n)
        Y = 1.2 * X1 - 0.8 * X2 + rng.normal(0, 0.4, n)
        X_child = (0.8 + 0.6 * e) * Y + rng.normal(0, 0.5, n)
        X_noise = rng.normal(shift, 1.0, n)
        Xs.append(pd.DataFrame({"X1": X1, "X2": X2, "X_child": X_child, "X_noise": X_noise}))
        ys.append(pd.Series(Y))
        envs.extend([e] * n)
    res_syn = fit_icp(
        pd.concat(Xs, ignore_index=True),
        pd.concat(ys, ignore_index=True),
        np.array(envs),
        task_type="regression",
    )
    print("Synthetic multi-env ICP:", res_syn)

    # 2. Heart Disease 4-site pooled ICP
    sites = load_heart_disease_sites()
    site_names = list(sites.keys())
    X_all_raw = pd.concat([sites[s][0] for s in site_names], ignore_index=True)
    y_all = pd.concat([sites[s][1] for s in site_names], ignore_index=True)
    env_all = np.concatenate([[i] * len(sites[s][0]) for i, s in enumerate(site_names)])
    X_all, _ = preprocess_fold(X_all_raw, X_all_raw)
    for alpha_icp in [0.05, 0.01]:
        res_pool = fit_icp(
            X_all, y_all, env_all, alpha=alpha_icp, max_screen_features=9, task_type="classification"
        )
        print(f"Heart 4-site pooled ICP (alpha={alpha_icp}):", res_pool)

    # 3. Leave-One-Site-Out (train on 3 sites -> test on held-out site)
    loso_rows = []
    for test_site in site_names:
        train_sites = [s for s in site_names if s != test_site]
        X_tr_raw = pd.concat([sites[s][0] for s in train_sites], ignore_index=True)
        y_tr = pd.concat([sites[s][1] for s in train_sites], ignore_index=True)
        env_tr = np.concatenate([[i] * len(sites[s][0]) for i, s in enumerate(train_sites)])
        X_te_raw, y_te = sites[test_site]
        X_tr, X_te = preprocess_fold(X_tr_raw, X_te_raw)

        icp_res = fit_icp(
            X_tr, y_tr, env_tr, alpha=0.05, max_screen_features=9, task_type="classification"
        )
        icp_sel = icp_res["selected_features"]
        icp_sc = evaluate_downstream(X_tr, y_tr, X_te, y_te, icp_sel, "classification", seed=42)

        dagx_sel, _ = select_features(
            "dag_x", X_tr, y_tr, top_k=5, task_type="classification", random_state=42,
            dagx_params={"alpha": "cv", "target_is_sink": True, "n_bootstrap": 100, "max_cond_vars": 3},
        )
        dagx_sc = evaluate_downstream(X_tr, y_tr, X_te, y_te, dagx_sel, "classification", seed=42)

        iamb_sel, _ = select_features("iamb", X_tr, y_tr, top_k=5, task_type="classification", random_state=42)
        iamb_sc = evaluate_downstream(X_tr, y_tr, X_te, y_te, iamb_sel, "classification", seed=42)

        lasso_sel, _ = select_features("lasso", X_tr, y_tr, top_k=5, task_type="classification", random_state=42)
        lasso_sc = evaluate_downstream(X_tr, y_tr, X_te, y_te, lasso_sel, "classification", seed=42)

        shap_sel, _ = select_features("shap_tree", X_tr, y_tr, top_k=5, task_type="classification", random_state=42)
        shap_sc = evaluate_downstream(X_tr, y_tr, X_te, y_te, shap_sel, "classification", seed=42)

        print(
            f"LOSO test={test_site}: ICP sel={icp_sel} (accepted={icp_res['n_accepted_subsets']}, "
            f"max_p={icp_res['max_invariance_p']:.4f}) RF_AUC={icp_sc['rf']['auc']:.3f} | "
            f"DAG-X sel={dagx_sel} RF_AUC={dagx_sc['rf']['auc']:.3f} | "
            f"IAMB RF_AUC={iamb_sc['rf']['auc']:.3f} | LASSO RF_AUC={lasso_sc['rf']['auc']:.3f} | SHAP RF_AUC={shap_sc['rf']['auc']:.3f}"
        )
        for mname, sel_l, sc_d in [
            ("icp", icp_sel, icp_sc),
            ("dag_x", dagx_sel, dagx_sc),
            ("iamb", iamb_sel, iamb_sc),
            ("lasso", lasso_sel, lasso_sc),
            ("shap_tree", shap_sel, shap_sc),
        ]:
            for mdl, md in sc_d.items():
                loso_rows.append({
                    "test_site": test_site,
                    "method": mname,
                    "model": mdl,
                    "n_sel": len(sel_l),
                    "n_accepted_icp": icp_res["n_accepted_subsets"],
                    "max_p_icp": icp_res["max_invariance_p"],
                    **md,
                })

    out_df = pd.DataFrame(loso_rows)
    out_df.to_csv(RESULTS_DIR / "heart_icp_loso.csv", index=False)
    print("\n=== Heart LOSO Mean AUC (all 3 models) ===")
    print(out_df.groupby("method")[["auc", "accuracy", "n_sel"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
