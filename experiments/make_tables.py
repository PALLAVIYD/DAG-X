"""
Generate summary CSVs (statistical tests) in results/ and LaTeX tables
in experiments/tables/ strictly from results/*.csv.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.metrics import friedman_nemenyi

RESULTS_DIR = ROOT / "results"
TABLES_DIR = ROOT / "experiments" / "tables"

METHOD_LABELS = {
    "dag_x": "DAG-X (Ours)",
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


def _fmt(mean: float, std: float, digits: int = 3) -> str:
    if not np.isfinite(mean):
        return "--"
    if not np.isfinite(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"


def make_recovery_table() -> None:
    pgmpy_df = pd.read_csv(RESULTS_DIR / "recovery_pgmpy.csv")
    synth_df = pd.read_csv(RESULTS_DIR / "recovery_synthetic.csv")

    # Aggregate at largest sample size available for pgmpy
    max_n = pgmpy_df["n_samples"].max()
    sub_p = pgmpy_df[pgmpy_df["n_samples"] == max_n]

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

    max_ns = synth_df["n_samples"].max()
    sub_s = synth_df[(synth_df["n_samples"] == max_ns) & (synth_df["confounding"] == 1.0)]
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


def make_real_cv_table_and_stats() -> None:
    df = pd.read_csv(RESULTS_DIR / "real_cv.csv")

    # Classification AUC summary (using RandomForest downstream as representative, plus LogisticRegression)
    clf_df = df[(df["task_type"] == "classification") & (df["model"] == "rf")]
    reg_df = df[(df["task_type"] == "regression") & (df["model"] == "rf")]

    clf_datasets = sorted(clf_df["dataset"].unique())
    agg_clf = clf_df.groupby(["method", "dataset"])["auc"].agg(["mean", "std"]).reset_index()

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Downstream Random Forest performance (ROC-AUC $\\uparrow$ for classification, RMSE $\\downarrow$ for California Housing; mean $\\pm$ std over 5-fold CV $\\times$ seeds).}}",
        "\\label{tab:real_cv}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l" + "c" * (len(clf_datasets) + 2) + "}",
        "\\toprule",
        "Method & " + " & ".join(d.replace("_", "\\_") for d in clf_datasets) + " & cal\\_housing (RMSE) & Avg. Sel. \\\\",
        "\\midrule",
    ]

    for m, label in METHOD_LABELS.items():
        if m not in df["method"].unique():
            continue
        cells = []
        for d in clf_datasets:
            sub = agg_clf[(agg_clf["method"] == m) & (agg_clf["dataset"] == d)]
            if len(sub):
                cells.append(_fmt(sub.iloc[0]["mean"], sub.iloc[0]["std"]))
            else:
                cells.append("--")
        r_sub = reg_df[reg_df["method"] == m]["rmse"]
        cells.append(_fmt(r_sub.mean(), r_sub.std()) if len(r_sub) else "--")
        nsel = df[(df["method"] == m) & (df["model"] == "rf")]["n_selected"]
        cells.append(f"{nsel.mean():.1f}")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")

    lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"]
    (TABLES_DIR / "tab_real_cv.tex").write_text("\n".join(lines), encoding="utf-8")

    # Statistical tests across all (dataset, downstream_model) combinations for classification AUC
    pivot_rows = []
    for (ds, mdl), grp in df[df["task_type"] == "classification"].groupby(["dataset", "model"]):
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
        }).to_csv(RESULTS_DIR / "stats_friedman.csv", index=False)
        res["avg_ranks"].rename("avg_rank").to_csv(RESULTS_DIR / "stats_avg_ranks.csv", header=True)
        if not res["wilcoxon_vs_dagx"].empty:
            res["wilcoxon_vs_dagx"].to_csv(RESULTS_DIR / "stats_wilcoxon.csv", index=False)


def make_shift_and_stability_tables() -> None:
    shift_df = pd.read_csv(RESULTS_DIR / "distribution_shift.csv")
    stab_df = pd.read_csv(RESULTS_DIR / "stability.csv")

    # Shift table (RF downstream)
    s_rf = shift_df[shift_df["model"] == "rf"]
    heart_agg = s_rf[s_rf["shift_type"] == "heart_site_shift"].groupby("method")["auc"].agg(["mean", "std"])
    cov_agg = s_rf[(s_rf["shift_type"] == "covariate_subgroup") & (s_rf["task_type"] == "classification")].groupby("method")["auc"].agg(["mean", "std"])
    semi_agg = s_rf[s_rf["shift_type"] == "semi_synthetic"].groupby("method")["auc"].agg(["mean", "std"])
    synth_agg = s_rf[s_rf["shift_type"] == "synthetic_interventional"].groupby("method")["r2"].agg(["mean", "std"])
    stab_agg = stab_df.groupby("method")[["jaccard", "kuncheva", "mean_n_selected"]].mean()

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Distribution-shift generalization (RF) and 20-bootstrap selection stability (mean $\\pm$ std).}",
        "\\label{tab:shift_stability}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Method & Heart Sites (AUC) & Subgroup Shift (AUC) & Semi-Synth. (AUC) & Synth. Interv. ($R^2$) & Jaccard & Kuncheva \\\\",
        "\\midrule",
    ]
    for m, label in METHOD_LABELS.items():
        if m not in s_rf["method"].unique():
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
    make_recovery_table()
    make_real_cv_table_and_stats()
    make_shift_and_stability_tables()
    make_ablation_table()
    print("Generated LaTeX tables in experiments/tables/ and stats CSVs in results/.")


if __name__ == "__main__":
    main()
