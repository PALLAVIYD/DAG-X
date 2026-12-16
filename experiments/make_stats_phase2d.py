"""
Compute independent-unit Phase 2d statistics:
- Friedman + Nemenyi across 5 dataset means and 15 (dataset, model) blocks
- Paired Wilcoxon + Holm + 95% CIs on n>6 independent units (8 non-trivial baselines)
- Exact win/loss counts on n<=6 independent units (no W/T/L labels)
- Synthetic interventional shift diagnosis table with oracle_at_5 & feature breakdown
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.metrics import (
    bootstrap_ci_mean,
    friedman_nemenyi,
    paired_comparison_table,
)

RESULTS_DIR = ROOT / "results"
NONTRIVIAL_8 = [
    "correlation", "mutual_info", "lasso", "rf_importance",
    "perm_importance", "shap_tree", "mrmr", "iamb",
]


def _counts_summary(df: pd.DataFrame, unit_col: str, value_col: str, ref_method: str, baselines: list, higher_is_better: bool = True) -> pd.DataFrame:
    piv = df.pivot_table(index=unit_col, columns="method", values=value_col, aggfunc="mean")
    rows = []
    ref_vals = piv[ref_method].dropna()
    rm, rlo, rhi = bootstrap_ci_mean(ref_vals.values)
    for b in baselines:
        if b == ref_method or b not in piv.columns:
            continue
        pair = piv[[ref_method, b]].dropna()
        n_u = len(pair)
        if higher_is_better:
            n_better = int((pair[ref_method] > pair[b]).sum())
            n_worse = int((pair[ref_method] < pair[b]).sum())
        else:
            n_better = int((pair[ref_method] < pair[b]).sum())
            n_worse = int((pair[ref_method] > pair[b]).sum())
        bm, blo, bhi = bootstrap_ci_mean(pair[b].values)
        rows.append({
            "ref_method": ref_method,
            "baseline": b,
            "n_units": n_u,
            "ref_mean": rm, "ref_ci_low": rlo, "ref_ci_high": rhi,
            "base_mean": bm, "base_ci_low": blo, "base_ci_high": bhi,
            "better_count": n_better,
            "worse_count": n_worse,
            "equal_count": n_u - n_better - n_worse,
        })
    return pd.DataFrame(rows)


def main():
    # 1. Synthetic interventional shift diagnosis (n=10 independent seeds, averaged over 3 models)
    diag = pd.read_csv(RESULTS_DIR / "synth_shift_diagnosis.csv")
    # Also check distribution_shift.csv synthetic_interventional for exact consistency
    diag_seed = diag.groupby(["seed", "method"], as_index=False)[
        ["r2", "n_sel", "true_parent", "spurious_intervened", "reverse_causal_child", "other"]
    ].mean()

    print("=== 1. SYNTHETIC INTERVENTIONAL SHIFT DIAGNOSIS (n=10 seeds, avg over 3 models) ===")
    feat_means = diag_seed.groupby("method")[
        ["r2", "n_sel", "true_parent", "spurious_intervened", "reverse_causal_child", "other"]
    ].mean().round(3).sort_values("r2", ascending=False)
    print(feat_means.to_string())

    t_si_10 = paired_comparison_table(
        diag_seed[diag_seed["method"].isin(["dag_x"] + NONTRIVIAL_8)],
        ["seed"], "r2", ref_method="dag_x", higher_is_better=True,
    )
    print("\n--- Paired Wilcoxon+Holm vs dag_x on n=10 independent seeds (8 non-trivial baselines) ---")
    print(t_si_10[["baseline","ref_mean","ref_ci_low","ref_ci_high","baseline_mean","baseline_ci_low","baseline_ci_high","advantage_mean","p_raw","p_holm","verdict"]].round(4).to_string(index=False))
    # Also check vs oracle_at_5, true_parents_oracle, dag_x_mb, all_features
    t_si_ref = paired_comparison_table(
        diag_seed[diag_seed["method"].isin(["dag_x", "dag_x_mb", "oracle_at_5", "true_parents_oracle", "all_features"])],
        ["seed"], "r2", ref_method="dag_x", higher_is_better=True,
    )
    print("\n--- Reference comparators vs dag_x (n=10 seeds) ---")
    print(t_si_ref[["baseline","baseline_mean","baseline_ci_low","baseline_ci_high","advantage_mean","p_holm","verdict"]].round(4).to_string(index=False))

    # 2. Real CV Classification (n=5 independent dataset means + 15 dataset x model blocks)
    rc = pd.read_csv(RESULTS_DIR / "real_cv.csv")
    for proto in ["matched_k", "fixed_5"]:
        clf = rc[(rc["k_protocol"] == proto) & (rc["task_type"] == "classification")]
        clf_ds = clf.groupby(["dataset", "method"], as_index=False)[["auc", "n_selected"]].mean()
        print(f"\n=== 2. REAL CV CLASSIFICATION ({proto}) — n=5 INDEPENDENT DATASET MEANS ===")
        mat5 = clf_ds[clf_ds["method"].isin(["dag_x"] + NONTRIVIAL_8)].pivot(index="dataset", columns="method", values="auc")
        fr5 = friedman_nemenyi(mat5, higher_is_better=True)
        print(f"Friedman (n=5 datasets, k=9 methods): chi2={fr5['friedman_stat']:.3f}, p={fr5['friedman_p']:.4g}, CD={fr5['nemenyi_cd']:.3f}")
        print("Avg ranks (5 datasets):", fr5["avg_ranks"].round(3).to_dict())

        mat15 = clf[clf["method"].isin(["dag_x"] + NONTRIVIAL_8)].groupby(["dataset", "model", "method"])["auc"].mean().unstack("method")
        fr15 = friedman_nemenyi(mat15, higher_is_better=True)
        print(f"Friedman (n=15 dataset x model blocks, k=9 methods): chi2={fr15['friedman_stat']:.3f}, p={fr15['friedman_p']:.4g}, CD={fr15['nemenyi_cd']:.3f}")
        print("Avg ranks (15 blocks):", fr15["avg_ranks"].round(3).to_dict())

        for ref_m in ["dag_x", "dag_x_mb"]:
            c_tbl = _counts_summary(clf_ds, "dataset", "auc", ref_m, NONTRIVIAL_8 + ["all_features"], higher_is_better=True)
            print(f"\nCounts across n=5 datasets ({proto}, ref={ref_m}):")
            print(c_tbl[["baseline","ref_mean","base_mean","better_count","worse_count"]].round(4).to_string(index=False))

    # California Housing LinReg & All models aggregated to n=10 independent seeds
    for proto in ["matched_k", "fixed_5"]:
        cal_lr = rc[(rc["k_protocol"] == proto) & (rc["dataset"] == "california_housing") & (rc["model"] == "linreg")]
        cal_lr_seed = cal_lr.groupby(["seed", "method"], as_index=False)["rmse"].mean()
        t_cal = paired_comparison_table(
            cal_lr_seed[cal_lr_seed["method"].isin(["dag_x"] + NONTRIVIAL_8)],
            ["seed"], "rmse", ref_method="dag_x", higher_is_better=False,
        )
        print(f"\n=== Cal Housing LinReg RMSE ({proto}, n=10 seeds, 8 non-trivial baselines) ===")
        print(t_cal[["baseline","ref_mean","baseline_mean","advantage_mean","p_raw","p_holm","verdict"]].round(4).to_string(index=False))

    # 3. pgmpy (n=5 BNs counts) & Synthetic recovery (n=18 configs & n=5 seeds)
    rp = pd.read_csv(RESULTS_DIR / "recovery_pgmpy.csv")
    rp_bn = rp.groupby(["benchmark", "method"], as_index=False)["f1_parents"].mean()
    print("\n=== 3. PGMPY RECOVERY (n=5 BNs counts) ===")
    for ref_m in ["dag_x", "dag_x_nosink", "dag_x_mb"]:
        print(_counts_summary(rp_bn, "benchmark", "f1_parents", ref_m, NONTRIVIAL_8 + ["all_features"], higher_is_better=True)[["ref_method","baseline","ref_mean","base_mean","better_count","worse_count"]].round(4).to_string(index=False))

    rs = pd.read_csv(RESULTS_DIR / "recovery_synthetic.csv")
    rs_cfg = rs.groupby(["mechanism", "n_nodes", "n_samples", "confounding", "method"], as_index=False)[["f1_parents", "spurious_selected"]].mean()
    print("\n=== 4. SYNTHETIC RECOVERY (n=18 independent configs, 8 non-trivial baselines) ===")
    for col, hib in [("f1_parents", True), ("spurious_selected", False)]:
        t_sc = paired_comparison_table(
            rs_cfg[rs_cfg["method"].isin(["dag_x_nosink"] + NONTRIVIAL_8)],
            ["mechanism", "n_nodes", "n_samples", "confounding"], col, ref_method="dag_x_nosink", higher_is_better=hib,
        )
        print(f"--- Synthetic {col} (n=18 configs) ---")
        print(t_sc[["baseline","ref_mean","baseline_mean","advantage_mean","p_holm","verdict"]].round(4).to_string(index=False))

    # 4. Distribution shift independent units: Heart site pairs (n=12), Semi-synth (n=10 seeds), Subgroup Clf (n=4 datasets)
    ds = pd.read_csv(RESULTS_DIR / "distribution_shift.csv")
    for proto in ["matched_k", "fixed_5"]:
        sub = ds[ds["k_protocol"] == proto]
        h_pair = sub[sub["shift_type"] == "heart_site_shift"].groupby(["scenario", "method"], as_index=False)["auc"].mean()
        th = paired_comparison_table(h_pair[h_pair["method"].isin(["dag_x"] + NONTRIVIAL_8)], ["scenario"], "auc", ref_method="dag_x", higher_is_better=True)
        print(f"\n=== 5. HEART 4-SITE SHIFT ({proto}, n=12 directed site pairs) ===")
        print(th[["baseline","ref_mean","baseline_mean","advantage_mean","p_holm","verdict"]].round(4).to_string(index=False))

        sm_seed = sub[sub["shift_type"] == "semi_synthetic"].groupby(["seed", "method"], as_index=False)["auc"].mean()
        tsm = paired_comparison_table(sm_seed[sm_seed["method"].isin(["dag_x"] + NONTRIVIAL_8)], ["seed"], "auc", ref_method="dag_x", higher_is_better=True)
        print(f"\n=== 6. SEMI-SYNTHETIC DIABETES SHIFT ({proto}, n=10 seeds) ===")
        print(tsm[["baseline","ref_mean","baseline_mean","advantage_mean","p_holm","verdict"]].round(4).to_string(index=False))

        cov_ds = sub[(sub["shift_type"] == "covariate_subgroup") & (sub["task_type"] == "classification")].groupby(["scenario", "method"], as_index=False)["auc"].mean()
        print(f"\n=== 7. SUBGROUP CLF SHIFT ({proto}, n=4 datasets counts) ===")
        print(_counts_summary(cov_ds, "scenario", "auc", "dag_x", NONTRIVIAL_8 + ["all_features"], higher_is_better=True)[["baseline","ref_mean","base_mean","better_count","worse_count"]].round(4).to_string(index=False))

    # 5. Stability (n=6 datasets counts)
    st = pd.read_csv(RESULTS_DIR / "stability.csv")
    print("\n=== 8. STABILITY (n=6 datasets counts) ===")
    for ref_m in ["dag_x", "dag_x_bootgraph", "dag_x_mb"]:
        print(_counts_summary(st, "dataset", "jaccard", ref_m, NONTRIVIAL_8 + ["dag_x", "dag_x_bootgraph", "dag_x_mb"], higher_is_better=True)[["ref_method","baseline","ref_mean","base_mean","better_count","worse_count"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
