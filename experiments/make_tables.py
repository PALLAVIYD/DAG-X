"""
Generate comprehensive summary CSVs (95% bootstrap CIs, Friedman+Nemenyi,
and paired Wilcoxon+Holm tests for every comparison) in results/, and
LaTeX tables in experiments/tables/ strictly from results/*.csv.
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
TABLES_DIR = ROOT / "experiments" / "tables"

METHOD_LABELS = {
    "dag_x": "DAG-X (Sink, CV-$\\alpha$)",
    "dag_x_nosink": "DAG-X (No-Sink, CV-$\\alpha$)",
    "dag_x_mb": "DAG-X (Ancestors+MB)",
    "dag_x_bootgraph": "DAG-X (BootGraph)",
    "true_parents_oracle": "True-Parents Oracle",
    "all_features": "All Features",
    "correlation": "Correlation",
    "mutual_info": "Mutual Info",
    "lasso": "LASSO",
    "rf_importance": "RF Importance",
    "perm_importance": "Permutation Imp.",
    "shap_tree": "SHAP (Tree)",
    "mrmr": "mRMR",
    "iamb": "IAMB (MB)",
}

BASELINES_9 = [
    "all_features", "correlation", "mutual_info", "lasso",
    "rf_importance", "perm_importance", "shap_tree", "mrmr", "iamb",
]


def _fmt(mean: float, std: float, digits: int = 3) -> str:
    if not np.isfinite(mean):
        return "--"
    if not np.isfinite(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"


def _fmt_ci(vals: np.ndarray, digits: int = 3) -> str:
    m, lo, hi = bootstrap_ci_mean(vals)
    if not np.isfinite(m):
        return "--"
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def make_recovery_table_and_stats() -> None:
    pgmpy_df = pd.read_csv(RESULTS_DIR / "recovery_pgmpy.csv")
    synth_df = pd.read_csv(RESULTS_DIR / "recovery_synthetic.csv")

    max_n = pgmpy_df["n_samples"].max()
    sub_p = pgmpy_df[pgmpy_df["n_samples"] == max_n]
    max_ns = synth_df["n_samples"].max()
    sub_s = synth_df[(synth_df["n_samples"] == max_ns) & (synth_df["confounding"] == 1.0)]

    # Paired Wilcoxon+Holm tests for BOTH dag_x (sink=True) and dag_x_nosink (sink=False) vs ALL 9 baselines
    rec_frames = []
    for ref_m in ["dag_x", "dag_x_nosink"]:
        if ref_m not in pgmpy_df["method"].unique():
            continue
        p_pa = paired_comparison_table(
            pgmpy_df[pgmpy_df["method"].isin([ref_m] + BASELINES_9)],
            ["benchmark", "n_samples", "seed"], "f1_parents",
            ref_method=ref_m, higher_is_better=True,
        )
        p_pa["ref_method"] = ref_m
        p_pa["comparison"] = f"pgmpy_f1_parents_{ref_m}"
        rec_frames.append(p_pa)

        p_mb = paired_comparison_table(
            pgmpy_df[pgmpy_df["method"].isin([ref_m] + BASELINES_9)],
            ["benchmark", "n_samples", "seed"], "f1_mb",
            ref_method=ref_m, higher_is_better=True,
        )
        p_mb["ref_method"] = ref_m
        p_mb["comparison"] = f"pgmpy_f1_mb_{ref_m}"
        rec_frames.append(p_mb)

    for ref_m in ["dag_x", "dag_x_nosink"]:
        if ref_m not in synth_df["method"].unique():
            continue
        s_pa = paired_comparison_table(
            synth_df[synth_df["method"].isin([ref_m, "true_parents_oracle"] + BASELINES_9)],
            ["mechanism", "n_nodes", "n_samples", "confounding", "seed"], "f1_parents",
            ref_method=ref_m, higher_is_better=True,
        )
        s_pa["ref_method"] = ref_m
        s_pa["comparison"] = f"synth_f1_parents_{ref_m}"
        rec_frames.append(s_pa)

        s_sp = paired_comparison_table(
            synth_df[synth_df["method"].isin([ref_m, "true_parents_oracle"] + BASELINES_9)],
            ["mechanism", "n_nodes", "n_samples", "confounding", "seed"], "spurious_selected",
            ref_method=ref_m, higher_is_better=False,
        )
        s_sp["ref_method"] = ref_m
        s_sp["comparison"] = f"synth_spurious_selected_{ref_m}"
        rec_frames.append(s_sp)

    # Also direct sink=True vs sink=False vs mb on pgmpy and synthetic
    for df_src, idx_cols, cname in [
        (pgmpy_df, ["benchmark", "n_samples", "seed"], "pgmpy"),
        (synth_df, ["mechanism", "n_nodes", "n_samples", "confounding", "seed"], "synth"),
    ]:
        sub_v = df_src[df_src["method"].isin(["dag_x", "dag_x_nosink", "dag_x_mb"])]
        if set(["dag_x", "dag_x_nosink"]).issubset(set(sub_v["method"].unique())):
            tv = paired_comparison_table(
                sub_v, idx_cols, "f1_parents", ref_method="dag_x_nosink", higher_is_better=True
            )
            tv["ref_method"] = "dag_x_nosink"
            tv["comparison"] = f"{cname}_variants_f1_parents"
            rec_frames.append(tv)

    pd.concat(rec_frames, ignore_index=True).to_csv(
        RESULTS_DIR / "stats_recovery.csv", index=False
    )

    p_agg = sub_p.groupby("method").agg(
        prec_p_mean=("precision_parents", "mean"),
        prec_p_std=("precision_parents", "std"),
        rec_p_mean=("recall_parents", "mean"),
        rec_p_std=("recall_parents", "std"),
        f1_p_mean=("f1_parents", "mean"),
        f1_p_std=("f1_parents", "std"),
        f1_mb_mean=("f1_mb", "mean"),
        f1_mb_std=("f1_mb", "std"),
    )
    s_agg = sub_s.groupby("method").agg(
        f1_s_mean=("f1_parents", "mean"),
        f1_s_std=("f1_parents", "std"),
        spur_mean=("spurious_selected", "mean"),
        spur_std=("spurious_selected", "std"),
    )

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Ground-truth feature recovery (mean $\\pm$ std) on \\texttt{{pgmpy}} Bayesian networks ($n={int(max_n)}$) and synthetic SCMs ($n={int(max_ns)}$, confounding $=1.0$).}}",
        "\\label{tab:recovery}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Method & BN Prec. (Pa) & BN Rec. (Pa) & BN F1 (Pa) & BN F1 (MB) & SCM F1 (Pa) & SCM Spurious Sel. \\\\",
        "\\midrule",
    ]
    for m, label in METHOD_LABELS.items():
        if m not in p_agg.index:
            continue
        pr = p_agg.loc[m]
        sr = s_agg.loc[m] if m in s_agg.index else None
        scm_f1 = _fmt(sr["f1_s_mean"], sr["f1_s_std"]) if sr is not None else "--"
        scm_sp = _fmt(sr["spur_mean"], sr["spur_std"], 2) if sr is not None else "--"
        lines.append(
            f"{label} & {_fmt(pr['prec_p_mean'], pr['prec_p_std'])} & "
            f"{_fmt(pr['rec_p_mean'], pr['rec_p_std'])} & "
            f"{_fmt(pr['f1_p_mean'], pr['f1_p_std'])} & "
            f"{_fmt(pr['f1_mb_mean'], pr['f1_mb_std'])} & "
            f"{scm_f1} & {scm_sp} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"]
    (TABLES_DIR / "tab_recovery.tex").write_text("\n".join(lines), encoding="utf-8")


def _write_real_cv_table(df_proto: pd.DataFrame, filename: str, caption: str, label: str) -> None:
    clf_df = df_proto[(df_proto["task_type"] == "classification") & (df_proto["model"] == "rf")]
    reg_df = df_proto[(df_proto["task_type"] == "regression") & (df_proto["model"] == "rf")]

    clf_datasets = sorted(clf_df["dataset"].unique())
    agg_clf = clf_df.groupby(["method", "dataset"])["auc"].agg(["mean", "std"]).reset_index()

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l" + "c" * (len(clf_datasets) + 2) + "}",
        "\\toprule",
        "Method & " + " & ".join(d.replace("_", "\\_") for d in clf_datasets) + " & cal\\_housing (RMSE) & Avg. Sel. \\\\",
        "\\midrule",
    ]
    for m, lbl in METHOD_LABELS.items():
        if m not in df_proto["method"].unique():
            continue
        cells = []
        for d in clf_datasets:
            sub = agg_clf[(agg_clf["method"] == m) & (agg_clf["dataset"] == d)]
            cells.append(_fmt(sub.iloc[0]["mean"], sub.iloc[0]["std"]) if len(sub) else "--")
        r_sub = reg_df[reg_df["method"] == m]["rmse"]
        cells.append(_fmt(r_sub.mean(), r_sub.std()) if len(r_sub) else "--")
        nsel = df_proto[(df_proto["method"] == m) & (df_proto["model"] == "rf")]["n_selected"]
        cells.append(f"{nsel.mean():.2f}")
        lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")

    lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"]
    (TABLES_DIR / filename).write_text("\n".join(lines), encoding="utf-8")


def make_real_cv_tables_and_stats() -> None:
    df = pd.read_csv(RESULTS_DIR / "real_cv.csv")
    has_proto = "k_protocol" in df.columns

    if not has_proto:
        _write_real_cv_table(
            df, "tab_real_cv.tex",
            "Downstream Random Forest performance (ROC-AUC $\\uparrow$, RMSE $\\downarrow$; mean $\\pm$ std).",
            "tab:real_cv",
        )
        return

    df_matched = df[df["k_protocol"] == "matched_k"]
    df_fixed = df[df["k_protocol"] == "fixed_5"]

    _write_real_cv_table(
        df_matched,
        "tab_real_cv_matched.tex",
        "Matched-$k$ downstream Random Forest performance (each baseline selects the exact $k$ features chosen by DAG-X per fold; mean $\\pm$ std over 5-fold CV $\\times$ 10 seeds).",
        "tab:real_cv_matched",
    )
    _write_real_cv_table(
        df_fixed,
        "tab_real_cv.tex",
        "Fixed-$k{=}5$ downstream Random Forest performance (mean $\\pm$ std over 5-fold CV $\\times$ 10 seeds).",
        "tab:real_cv_fixed5",
    )

    # Paired Wilcoxon + Holm + 95% bootstrap CIs for BOTH protocols and ALL downstream models
    stat_frames = []
    for proto, sub_p in [("matched_k", df_matched), ("fixed_5", df_fixed)]:
        clf_all = sub_p[sub_p["task_type"] == "classification"]
        # Compare dag_x against ALL 9 standard baselines (exclude other dag_x variants from baseline Holm family)
        sub_9 = clf_all[clf_all["method"].isin(["dag_x"] + BASELINES_9)]
        t_auc = paired_comparison_table(
            sub_9, ["dataset", "model", "seed", "fold"], "auc",
            ref_method="dag_x", higher_is_better=True,
        )
        t_auc["comparison"] = f"real_cv_{proto}_clf_auc_all_models"
        stat_frames.append(t_auc)

        # Compare dag_x_mb against ALL 9 standard baselines as well
        sub_mb9 = clf_all[clf_all["method"].isin(["dag_x_mb"] + BASELINES_9)]
        t_mb = paired_comparison_table(
            sub_mb9, ["dataset", "model", "seed", "fold"], "auc",
            ref_method="dag_x_mb", higher_is_better=True,
        )
        t_mb["comparison"] = f"real_cv_{proto}_dagx_mb_vs_9baselines_auc"
        stat_frames.append(t_mb)

        # Also compare dag_x variants against each other
        sub_var = clf_all[clf_all["method"].isin(["dag_x", "dag_x_nosink", "dag_x_mb"])]
        t_var = paired_comparison_table(
            sub_var, ["dataset", "model", "seed", "fold"], "auc",
            ref_method="dag_x", higher_is_better=True,
        )
        t_var["comparison"] = f"real_cv_{proto}_dagx_variants_auc"
        stat_frames.append(t_var)

        # Regression California Housing (LinReg & All models)
        reg_sub = sub_p[(sub_p["task_type"] == "regression") & (sub_p["method"].isin(["dag_x"] + BASELINES_9))]
        t_reg = paired_comparison_table(
            reg_sub, ["model", "seed", "fold"], "rmse",
            ref_method="dag_x", higher_is_better=False,
        )
        t_reg["comparison"] = f"real_cv_{proto}_cal_rmse_all_models"
        stat_frames.append(t_reg)

        reg_lr = reg_sub[reg_sub["model"] == "linreg"]
        t_lr = paired_comparison_table(
            reg_lr, ["seed", "fold"], "rmse",
            ref_method="dag_x", higher_is_better=False,
        )
        t_lr["comparison"] = f"real_cv_{proto}_cal_linreg_rmse"
        stat_frames.append(t_lr)

    pd.concat(stat_frames, ignore_index=True).to_csv(RESULTS_DIR / "stats_real_cv.csv", index=False)

    # Friedman + Nemenyi on matched_k (and fixed_5) across 15 dataset x model blocks for the 10 core methods
    for proto, sub_p, suffix in [("matched_k", df_matched, ""), ("fixed_5", df_fixed, "_fixed5")]:
        clf_core = sub_p[(sub_p["task_type"] == "classification") & (sub_p["method"].isin(["dag_x"] + BASELINES_9))]
        pivot_rows = []
        for (ds, mdl), grp in clf_core.groupby(["dataset", "model"]):
            means = grp.groupby("method")["auc"].mean()
            means.name = f"{ds}_{mdl}"
            pivot_rows.append(means)
        if pivot_rows:
            mat = pd.DataFrame(pivot_rows)
            res = friedman_nemenyi(mat, higher_is_better=True)
            pd.DataFrame({
                "friedman_stat": [res["friedman_stat"]],
                "friedman_p": [res["friedman_p"]],
                "nemenyi_cd": [res["nemenyi_cd"]],
                "n_blocks": [res["n_datasets"]],
                "k_methods": [res["k_methods"]],
            }).to_csv(RESULTS_DIR / f"stats_friedman{suffix}.csv", index=False)
            res["avg_ranks"].rename("avg_rank").to_csv(
                RESULTS_DIR / f"stats_avg_ranks{suffix}.csv", header=True
            )
            if not res["wilcoxon_vs_dagx"].empty:
                res["wilcoxon_vs_dagx"].to_csv(
                    RESULTS_DIR / f"stats_wilcoxon{suffix}.csv", index=False
                )


def make_shift_and_stability_tables_and_stats() -> None:
    shift_df = pd.read_csv(RESULTS_DIR / "distribution_shift.csv")
    stab_df = pd.read_csv(RESULTS_DIR / "stability.csv")
    has_proto = "k_protocol" in shift_df.columns

    # Paired stats for every shift type & protocol + stability
    stat_rows = []
    protos = ["matched_k", "fixed_5"] if has_proto else ["all"]
    for proto in protos:
        sub_s = shift_df[shift_df["k_protocol"] == proto] if has_proto else shift_df
        sub_9 = sub_s[sub_s["method"].isin(["dag_x"] + BASELINES_9)]
        sub_interv = sub_s[
            sub_s["method"].isin(["dag_x", "dag_x_mb", "true_parents_oracle"] + BASELINES_9)
        ]

        for stype, metric, hib in [
            ("heart_site_shift", "auc", True),
            ("covariate_subgroup", "auc", True),
            ("semi_synthetic", "auc", True),
            ("synthetic_interventional", "r2", True),
        ]:
            src = sub_interv if stype == "synthetic_interventional" else sub_9
            part = src[src["shift_type"] == stype].dropna(subset=[metric])
            if part.empty:
                continue
            tbl = paired_comparison_table(
                part, ["scenario", "model", "seed"], metric,
                ref_method="dag_x", higher_is_better=hib,
            )
            tbl["comparison"] = f"shift_{proto}_{stype}_{metric}"
            stat_rows.append(tbl)

    # Stability paired stats across 6 datasets (compare dag_x vs baselines AND dag_x_bootgraph vs dag_x)
    stab_base = stab_df[stab_df["method"].isin(["dag_x"] + [b for b in BASELINES_9 if b != "all_features"])]
    for metric in ("jaccard", "kuncheva"):
        tbl = paired_comparison_table(
            stab_base, ["dataset"], metric, ref_method="dag_x", higher_is_better=True
        )
        tbl["comparison"] = f"stability_{metric}_vs_baselines"
        stat_rows.append(tbl)

    stab_var = stab_df[stab_df["method"].isin(["dag_x", "dag_x_bootgraph", "dag_x_mb"])]
    for metric in ("jaccard", "kuncheva"):
        tbl = paired_comparison_table(
            stab_var, ["dataset"], metric, ref_method="dag_x", higher_is_better=True
        )
        tbl["comparison"] = f"stability_{metric}_dagx_variants"
        stat_rows.append(tbl)

    if stat_rows:
        pd.concat(stat_rows, ignore_index=True).to_csv(
            RESULTS_DIR / "stats_shift_stability.csv", index=False
        )

    # Build table for matched_k (or default)
    s_use = shift_df[shift_df["k_protocol"] == "matched_k"] if has_proto else shift_df
    s_rf = s_use[s_use["model"] == "rf"]
    heart_agg = s_rf[s_rf["shift_type"] == "heart_site_shift"].groupby("method")["auc"].agg(["mean", "std"])
    cov_agg = s_rf[(s_rf["shift_type"] == "covariate_subgroup") & (s_rf["task_type"] == "classification")].groupby("method")["auc"].agg(["mean", "std"])
    semi_agg = s_rf[s_rf["shift_type"] == "semi_synthetic"].groupby("method")["auc"].agg(["mean", "std"])
    synth_agg = s_rf[s_rf["shift_type"] == "synthetic_interventional"].groupby("method")["r2"].agg(["mean", "std"])
    stab_agg = stab_df.groupby("method")[["jaccard", "kuncheva"]].mean()

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Distribution-shift generalization (matched-$k$ RF) and 20-bootstrap selection stability (mean $\\pm$ std).}",
        "\\label{tab:shift_stability}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Method & Heart Sites (AUC) & Subgroup Shift (AUC) & Semi-Synth. (AUC) & Synth. Interv. ($R^2$) & Jaccard & Kuncheva \\\\",
        "\\midrule",
    ]
    for m, label in METHOD_LABELS.items():
        if m not in s_rf["method"].unique() and m not in stab_agg.index:
            continue
        h = _fmt(heart_agg.loc[m, "mean"], heart_agg.loc[m, "std"]) if m in heart_agg.index else "--"
        cv = _fmt(cov_agg.loc[m, "mean"], cov_agg.loc[m, "std"]) if m in cov_agg.index else "--"
        sm = _fmt(semi_agg.loc[m, "mean"], semi_agg.loc[m, "std"]) if m in semi_agg.index else "--"
        sy = _fmt(synth_agg.loc[m, "mean"], synth_agg.loc[m, "std"]) if m in synth_agg.index else "--"
        jc = f"{stab_agg.loc[m, 'jaccard']:.3f}" if m in stab_agg.index else "--"
        kc = f"{stab_agg.loc[m, 'kuncheva']:.3f}" if m in stab_agg.index else "--"
        lines.append(f"{label} & {h} & {cv} & {sm} & {sy} & {jc} & {kc} \\\\")

    lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"]
    (TABLES_DIR / "tab_shift_stability.tex").write_text("\n".join(lines), encoding="utf-8")


def make_ablation_table() -> None:
    df = pd.read_csv(RESULTS_DIR / "ablations.csv", keep_default_na=False)
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Ablation study of DAG-X hyperparameters on synthetic linear-Gaussian SCM (parent F1) and Heart Disease (Cleveland 3-fold Logistic Regression AUC).}",
        "\\label{tab:ablations}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Component & Setting & SCM F1 (Pa) & SCM $|S|$ & Heart AUC & Runtime (s) \\\\",
        "\\midrule",
    ]
    for grp, sub in df.groupby("ablation_group", sort=False):
        agg = sub.groupby("param_value", sort=False).agg(
            f1_m=("f1_parents", "mean"),
            f1_s=("f1_parents", "std"),
            ns_m=("n_selected_synth", "mean"),
            auc_m=("heart_logreg_auc", "mean"),
            auc_s=("heart_logreg_auc", "std"),
            rt_m=("runtime_sec", "mean"),
        )
        for pval, r in agg.iterrows():
            lines.append(
                f"{grp.replace('_', '\\_')} & {str(pval).replace('_', '\\_')} & "
                f"{_fmt(r['f1_m'], r['f1_s'])} & {r['ns_m']:.1f} & "
                f"{_fmt(r['auc_m'], r['auc_s'])} & {r['rt_m']:.2f} \\\\"
            )
        lines.append("\\midrule")
    if lines[-1] == "\\midrule":
        lines.pop()
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (TABLES_DIR / "tab_ablations.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    make_recovery_table_and_stats()
    make_real_cv_tables_and_stats()
    make_shift_and_stability_tables_and_stats()
    make_ablation_table()
    print("Generated LaTeX tables in experiments/tables/ and paired stats CSVs in results/.")


if __name__ == "__main__":
    main()
