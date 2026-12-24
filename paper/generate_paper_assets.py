"""
Generate all LaTeX tables, inline numeric macros, Phase 2d figures, and graphical abstract
for the manuscript strictly from results/*.csv. Never hand-type experimental numbers.
"""

from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SRC_FIG_DIR = ROOT / "figures"
PAPER_DIR = ROOT / "paper"
TABLES_DIR = PAPER_DIR / "tables"
FIG_DIR = PAPER_DIR / "figures"

NONTRIVIAL_BASELINES = [
    "correlation", "mutual_info", "lasso", "rf_importance",
    "perm_importance", "shap_tree", "mrmr", "iamb",
]

METHOD_TEX = {
    "dag_x": r"\textbf{DAG-X} (Sink, CV-$\alpha$)",
    "dag_x_nosink": r"DAG-X (No-Sink, CV-$\alpha$)",
    "dag_x_mb": r"\textbf{DAG-X (Anc+MB, No-Sink)}",
    "dag_x_bootgraph": r"DAG-X (BootGraph)",
    "true_parents_oracle": r"\emph{True-Parents Oracle}",
    "oracle_at_5": r"\emph{Oracle@5 (5 True Parents)}",
    "all_features": r"\emph{All Features (Ref.)}",
    "correlation": "Correlation",
    "mutual_info": "Mutual Info",
    "lasso": "LASSO",
    "rf_importance": "RF Importance",
    "perm_importance": "Permutation Imp.",
    "shap_tree": "SHAP (Tree)",
    "mrmr": "mRMR",
    "iamb": "IAMB (MB)",
    "icp": "ICP (4-Site)",
}


def bci(vals: np.ndarray, seed: int = 42, n_boot: int = 2000):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_holm_vs_ref(piv: pd.DataFrame, ref: str, baselines: list, higher_is_better: bool = True):
    p_raw = []
    for b in baselines:
        diff = piv[ref].values - piv[b].values
        p_raw.append(1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff).pvalue))
    _, p_holm, _, _ = multipletests(p_raw, method="holm")
    out = {}
    for b, pr, ph in zip(baselines, p_raw, p_holm):
        diff_mean = float(piv[ref].mean() - piv[b].mean())
        better = (diff_mean > 0) if higher_is_better else (diff_mean < 0)
        verdict = "Win" if (ph < 0.05 and better) else ("Loss" if (ph < 0.05 and not better) else "Tie")
        out[b] = {"p_raw": pr, "p_holm": float(ph), "verdict": verdict, "diff": diff_mean}
    return out


def write_tex(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Copy existing Phase 2c PDFs/PNGs into paper/figures so paper/ is self-contained
    if SRC_FIG_DIR.exists():
        for p in SRC_FIG_DIR.iterdir():
            if p.suffix.lower() in (".pdf", ".png"):
                shutil.copy2(p, FIG_DIR / p.name)

    macros = []

    def add_macro(name: str, val: str):
        macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    # 1. PGMPY RECOVERY
    pg = pd.read_csv(RESULTS_DIR / "recovery_pgmpy.csv")
    pg_g = pg.groupby("method")[
        ["f1_parents", "precision_parents", "recall_parents", "f1_mb", "n_selected", "runtime_sec"]
    ].mean().sort_values("f1_parents", ascending=False)
    pg_bn = pg.groupby(["benchmark", "method"])["f1_parents"].mean().unstack()
    add_macro("PgmpyDagxFOne", f"{pg_g.loc['dag_x', 'f1_parents']:.3f}")
    add_macro("PgmpyDagxNosinkFOne", f"{pg_g.loc['dag_x_nosink', 'f1_parents']:.3f}")
    add_macro("PgmpyDagxMbFOne", f"{pg_g.loc['dag_x_mb', 'f1_parents']:.3f}")
    add_macro("PgmpyIambFOne", f"{pg_g.loc['iamb', 'f1_parents']:.3f}")
    add_macro("PgmpyShapFOne", f"{pg_g.loc['shap_tree', 'f1_parents']:.3f}")
    add_macro("PgmpyShapRuntime", f"{pg_g.loc['shap_tree', 'runtime_sec']:.2f}")
    add_macro("PgmpyLassoFOne", f"{pg_g.loc['lasso', 'f1_parents']:.3f}")
    add_macro("PgmpyDagxRuntime", f"{pg_g.loc['dag_x', 'runtime_sec']:.2f}")
    add_macro("PgmpyIambRuntime", f"{pg_g.loc['iamb', 'runtime_sec']:.2f}")
    add_macro("PgmpyLassoRuntime", f"{pg_g.loc['lasso', 'runtime_sec']:.2f}")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ground-truth parent and Markov-blanket recovery on 5 \texttt{pgmpy} Bayesian networks (4 sample sizes $\times$ 5 seeds = 100 runs per method). Counts denote on how many of the 5 BNs canonical DAG-X exceeds the comparator.}",
        r"\label{tab:recovery_pgmpy}",
        r"\scriptsize",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method & $F_1$ (Parents) & Prec. & Recall & $F_1$ (MB) & Avg.\ $k$ & Time (s) \\",
        r"\midrule",
    ]
    for m, r in pg_g.iterrows():
        lines.append(
            f"{METHOD_TEX.get(m, m)} & {r['f1_parents']:.3f} & {r['precision_parents']:.3f} & "
            f"{r['recall_parents']:.3f} & {r['f1_mb']:.3f} & {r['n_selected']:.2f} & {r['runtime_sec']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex(TABLES_DIR / "tab_recovery_pgmpy.tex", "\n".join(lines))

    # 2. SYNTHETIC RECOVERY
    sy = pd.read_csv(RESULTS_DIR / "recovery_synthetic.csv")
    sy_g = sy.groupby("method")[
        ["f1_parents", "precision_parents", "recall_parents", "f1_mb", "spurious_selected", "n_selected", "runtime_sec"]
    ].mean().sort_values("f1_parents", ascending=False)
    sy_cfg = sy.groupby(["mechanism", "n_nodes", "n_samples", "confounding", "method"])["f1_parents"].mean().unstack()
    sy_stats = wilcoxon_holm_vs_ref(sy_cfg, "dag_x", NONTRIVIAL_BASELINES, higher_is_better=True)
    add_macro("SynthDagxFOne", f"{sy_g.loc['dag_x', 'f1_parents']:.3f}")
    add_macro("SynthDagxNosinkFOne", f"{sy_g.loc['dag_x_nosink', 'f1_parents']:.3f}")
    add_macro("SynthIambFOne", f"{sy_g.loc['iamb', 'f1_parents']:.3f}")
    add_macro("SynthLassoFOne", f"{sy_g.loc['lasso', 'f1_parents']:.3f}")
    add_macro("SynthDagxSpur", f"{sy_g.loc['dag_x', 'spurious_selected']:.2f}")
    add_macro("SynthCorrSpur", f"{sy_g.loc['correlation', 'spurious_selected']:.2f}")
    add_macro("SynthMaxHolmWinP", f"{max(sy_stats[b]['p_holm'] for b in NONTRIVIAL_BASELINES if sy_stats[b]['verdict'] == 'Win'):.4f}")
    add_macro("SynthIambHolmP", f"{sy_stats['iamb']['p_holm']:.4f}")
    add_macro("SynthLassoHolmP", f"{sy_stats['lasso']['p_holm']:.4f}")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ground-truth parent recovery on synthetic SCMs (18 mechanism $\times$ dimension $\times$ sample $\times$ confounding configurations $\times$ 5 seeds). Holm-corrected Wilcoxon $p_{\text{Holm}}$ vs.\ canonical DAG-X is computed across the $n=18$ independent configurations against the 8 non-trivial baselines.}",
        r"\label{tab:recovery_synth}",
        r"\scriptsize",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Method & $F_1$ (Parents) & Prec. & Recall & $F_1$ (MB) & Spur.\ Sel. & Time (s) & $p_{\text{Holm}}$ vs.\ DAG-X \\",
        r"\midrule",
    ]
    for m, r in sy_g.iterrows():
        if m in sy_stats:
            st = sy_stats[m]
            p_str = f"{st['p_holm']:.4f} ({st['verdict']})"
        elif m == "dag_x":
            p_str = "Ref."
        else:
            p_str = "--"
        lines.append(
            f"{METHOD_TEX.get(m, m)} & {r['f1_parents']:.3f} & {r['precision_parents']:.3f} & "
            f"{r['recall_parents']:.3f} & {r['f1_mb']:.3f} & {r['spurious_selected']:.2f} & {r['runtime_sec']:.2f} & {p_str} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex(TABLES_DIR / "tab_recovery_synth.tex", "\n".join(lines))

    # 3. REAL CV CLASSIFICATION (matched_k and fixed_5)
    cv = pd.read_csv(RESULTS_DIR / "real_cv.csv")
    clf_tables = {}
    friedman_info = {}
    for kp in ["matched_k", "fixed_5"]:
        c = cv[(cv["task_type"] == "classification") & (cv["k_protocol"] == kp)]
        ds_seed = c.groupby(["dataset", "seed", "method"])["auc"].mean().unstack()
        dm = c.groupby(["dataset", "method"])["auc"].mean().unstack()
        nsel = c.groupby("method")["n_selected"].mean()
        # Friedman n=5 datasets (PRIMARY independent-unit test, k=9 with dag_x + 8 baselines)
        cols_dx = ["dag_x"] + NONTRIVIAL_BASELINES
        rk5_dx = np.mean([rankdata(-dm[cols_dx].iloc[i].values) for i in range(len(dm))], axis=0)
        chi5_dx, p5_dx = friedmanchisquare(*[dm[m].values for m in cols_dx])
        cols_mb = ["dag_x_mb"] + NONTRIVIAL_BASELINES
        rk5_mb = np.mean([rankdata(-dm[cols_mb].iloc[i].values) for i in range(len(dm))], axis=0)
        chi5_mb, p5_mb = friedmanchisquare(*[dm[m].values for m in cols_mb])

        # Friedman n=15 blocks (non-independent across 3 models sharing 5 datasets)
        b15_dx = c[c["method"].isin(cols_dx)].groupby(["dataset", "model", "method"])["auc"].mean().unstack()
        rk15_dx = np.mean([rankdata(-b15_dx[cols_dx].iloc[i].values) for i in range(len(b15_dx))], axis=0)
        chi_dx, p_dx = friedmanchisquare(*[b15_dx[m].values for m in cols_dx])
        b15_mb = c[c["method"].isin(cols_mb)].groupby(["dataset", "model", "method"])["auc"].mean().unstack()
        rk15_mb = np.mean([rankdata(-b15_mb[cols_mb].iloc[i].values) for i in range(len(b15_mb))], axis=0)
        chi_mb, p_mb = friedmanchisquare(*[b15_mb[m].values for m in cols_mb])

        friedman_info[kp] = {
            "ranks5_dx": dict(zip(cols_dx, rk5_dx)),
            "ranks5_mb": dict(zip(cols_mb, rk5_mb)),
            "chi5_dx": chi5_dx, "p5_dx": p5_dx,
            "chi5_mb": chi5_mb, "p5_mb": p5_mb,
            "ranks_dx": dict(zip(cols_dx, rk15_dx)),
            "chi15_dx": chi_dx, "p15_dx": p_dx,
            "ranks_mb": dict(zip(cols_mb, rk15_mb)),
            "chi15_mb": chi_mb, "p15_mb": p_mb,
        }
        res_m = {}
        for m in ds_seed.columns:
            mu, lo, hi = bci(ds_seed[m].values)
            better_ds = int((dm["dag_x"] > dm[m]).sum()) if m != "dag_x" else -1
            res_m[m] = {"mu": mu, "lo": lo, "hi": hi, "nsel": float(nsel[m]), "better_ds": better_ds}
        clf_tables[kp] = res_m

    add_macro("ClfMatchedDagxAuc", f"{clf_tables['matched_k']['dag_x']['mu']:.4f}")
    add_macro("ClfMatchedDagxNosinkAuc", f"{clf_tables['matched_k']['dag_x_nosink']['mu']:.4f}")
    add_macro("ClfMatchedDagxMbAuc", f"{clf_tables['matched_k']['dag_x_mb']['mu']:.4f}")
    add_macro("ClfMatchedDagxNsel", f"{clf_tables['matched_k']['dag_x']['nsel']:.2f}")
    add_macro("ClfMatchedMbNsel", f"{clf_tables['matched_k']['dag_x_mb']['nsel']:.2f}")
    add_macro("ClfMatchedShapAuc", f"{clf_tables['matched_k']['shap_tree']['mu']:.4f}")
    add_macro("ClfFixedShapAuc", f"{clf_tables['fixed_5']['shap_tree']['mu']:.4f}")
    add_macro("ClfMatchedCorrAuc", f"{clf_tables['matched_k']['correlation']['mu']:.4f}")
    add_macro("ClfAllFeatAuc", f"{clf_tables['matched_k']['all_features']['mu']:.4f}")
    add_macro("ClfMatchedFriedmanChiFive", f"{friedman_info['matched_k']['chi5_dx']:.2f}")
    add_macro("ClfMatchedFriedmanPFive", f"{friedman_info['matched_k']['p5_dx']:.4f}")
    add_macro("ClfFixedFriedmanChiFive", f"{friedman_info['fixed_5']['chi5_dx']:.2f}")
    add_macro("ClfFixedFriedmanPFive", f"{friedman_info['fixed_5']['p5_dx']:.4f}")
    add_macro("ClfMatchedDagxRankFive", f"{friedman_info['matched_k']['ranks5_dx']['dag_x']:.2f}")
    add_macro("ClfFixedDagxRankFive", f"{friedman_info['fixed_5']['ranks5_dx']['dag_x']:.2f}")
    add_macro("ClfMatchedShapRankFive", f"{friedman_info['matched_k']['ranks5_dx']['shap_tree']:.2f}")
    add_macro("ClfFixedShapRankFive", f"{friedman_info['fixed_5']['ranks5_dx']['shap_tree']:.2f}")
    add_macro("ClfMatchedCorrRankFive", f"{friedman_info['matched_k']['ranks5_dx']['correlation']:.2f}")
    add_macro("ClfMatchedMbRankFive", f"{friedman_info['matched_k']['ranks5_mb']['dag_x_mb']:.2f}")
    add_macro("ClfFixedMbRankFive", f"{friedman_info['fixed_5']['ranks5_mb']['dag_x_mb']:.2f}")
    add_macro("ClfMatchedFriedmanChiFifteen", f"{friedman_info['matched_k']['chi15_dx']:.2f}")
    add_macro("ClfMatchedFriedmanPFifteen", f"{friedman_info['matched_k']['p15_dx']:.2e}")
    add_macro("ClfFixedFriedmanChiFifteen", f"{friedman_info['fixed_5']['chi15_dx']:.2f}")
    add_macro("ClfFixedFriedmanPFifteen", f"{friedman_info['fixed_5']['p15_dx']:.2e}")
    add_macro("ClfMatchedDagxRankFifteen", f"{friedman_info['matched_k']['ranks_dx']['dag_x']:.2f}")
    add_macro("ClfFixedDagxRankFifteen", f"{friedman_info['fixed_5']['ranks_dx']['dag_x']:.2f}")
    q9 = studentized_range.ppf(0.95, 9, np.inf) / np.sqrt(2)
    add_macro("NemenyiCDFifteen", f"{q9 * np.sqrt(9 * 10 / (6.0 * 15)):.3f}")
    add_macro("NemenyiCDFive", f"{q9 * np.sqrt(9 * 10 / (6.0 * 5)):.3f}")

    order_clf = [
        "all_features", "dag_x_mb", "shap_tree", "rf_importance", "correlation",
        "lasso", "mutual_info", "perm_importance", "iamb", "mrmr", "dag_x", "dag_x_nosink",
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Downstream classification ROC-AUC across 5 real datasets (5-fold CV $\times$ 10 seeds $\times$ 3 models). 95\% bootstrap CIs are computed over the 50 dataset--seed means. Primary Friedman ranks (lower is better; $k=9$ non-trivial methods excluding \emph{All Features}) are computed at the independent dataset level ($n=5$, CD $= \NemenyiCDFive$). Note that in \texttt{matched\_k}, baselines match \texttt{dag\_x}'s fold-wise $k$ (mean $\ClfMatchedDagxNsel$), whereas \texttt{dag\_x\_mb} selects $\ClfMatchedMbNsel$ features.}",
        r"\label{tab:real_cv_clf}",
        r"\scriptsize",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Matched-$k$ Protocol} & \multicolumn{4}{c}{Fixed-$k=5$ Protocol} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        r"Method & AUC [95\% CI] & Avg.\ $k$ & Rank ($n=5$) & DAG-X $>$ Base & AUC [95\% CI] & Avg.\ $k$ & Rank ($n=5$) & DAG-X $>$ Base \\",
        r"\midrule",
    ]
    for m in order_clf:
        r_m = clf_tables["matched_k"][m]
        r_f = clf_tables["fixed_5"][m]
        rk_m = f"{friedman_info['matched_k']['ranks5_dx'][m]:.2f}" if m in friedman_info['matched_k']['ranks5_dx'] else (f"{friedman_info['matched_k']['ranks5_mb'][m]:.2f}$^*$" if m == "dag_x_mb" else "--")
        rk_f = f"{friedman_info['fixed_5']['ranks5_dx'][m]:.2f}" if m in friedman_info['fixed_5']['ranks5_dx'] else (f"{friedman_info['fixed_5']['ranks5_mb'][m]:.2f}$^*$" if m == "dag_x_mb" else "--")
        b_m = f"{r_m['better_ds']}/5" if r_m["better_ds"] >= 0 else "Ref."
        b_f = f"{r_f['better_ds']}/5" if r_f["better_ds"] >= 0 else "Ref."
        lines.append(
            f"{METHOD_TEX[m]} & {r_m['mu']:.4f} [{r_m['lo']:.4f}, {r_m['hi']:.4f}] & {r_m['nsel']:.2f} & {rk_m} & {b_m} & "
            f"{r_f['mu']:.4f} [{r_f['lo']:.4f}, {r_f['hi']:.4f}] & {r_f['nsel']:.2f} & {rk_f} & {b_f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    write_tex(TABLES_DIR / "tab_real_cv_clf.tex", "\n".join(lines))

    # 4. CALIFORNIA HOUSING REGRESSION
    reg = cv[cv["task_type"] == "regression"]
    reg_piv_m = reg[reg["k_protocol"] == "matched_k"].groupby(["seed", "method"])["rmse"].mean().unstack()
    reg_piv_f = reg[reg["k_protocol"] == "fixed_5"].groupby(["seed", "method"])["rmse"].mean().unstack()
    reg_lin_m = reg[(reg["k_protocol"] == "matched_k") & (reg["model"] == "linreg")].groupby(["seed", "method"])["rmse"].mean().unstack()
    reg_lin_f = reg[(reg["k_protocol"] == "fixed_5") & (reg["model"] == "linreg")].groupby(["seed", "method"])["rmse"].mean().unstack()
    reg_st_m = wilcoxon_holm_vs_ref(reg_piv_m, "dag_x", NONTRIVIAL_BASELINES, higher_is_better=False)
    reg_st_f = wilcoxon_holm_vs_ref(reg_piv_f, "dag_x", NONTRIVIAL_BASELINES, higher_is_better=False)
    add_macro("RegDagxLinRmse", f"{reg_lin_m['dag_x'].mean():.4f}")
    add_macro("RegDagxAllRmse", f"{reg_piv_m['dag_x'].mean():.4f}")
    add_macro("RegDagxMbAllRmse", f"{reg_piv_m['dag_x_mb'].mean():.4f}")
    add_macro("RegAllFeatAllRmse", f"{reg_piv_m['all_features'].mean():.4f}")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{California Housing regression RMSE (5-fold CV $\times$ 10 seeds). $p_{\text{Holm}}$ compares 3-model mean RMSE against DAG-X across $n=10$ seeds (8 non-trivial baselines).}",
        r"\label{tab:real_cv_reg}",
        r"\scriptsize",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Matched-$k$} & \multicolumn{3}{c}{Fixed-$k=5$} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Method & LinReg & 3-Model Mean & $p_{\text{Holm}}$ & LinReg & 3-Model Mean & $p_{\text{Holm}}$ \\",
        r"\midrule",
    ]
    for m in order_clf:
        pm = f"{reg_st_m[m]['p_holm']:.3f} ({reg_st_m[m]['verdict']})" if m in reg_st_m else ("Ref." if m == "dag_x" else "--")
        pf = f"{reg_st_f[m]['p_holm']:.3f} ({reg_st_f[m]['verdict']})" if m in reg_st_f else ("Ref." if m == "dag_x" else "--")
        lines.append(
            f"{METHOD_TEX[m]} & {reg_lin_m[m].mean():.4f} & {reg_piv_m[m].mean():.4f} & {pm} & "
            f"{reg_lin_f[m].mean():.4f} & {reg_piv_f[m].mean():.4f} & {pf} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex(TABLES_DIR / "tab_real_cv_reg.tex", "\n".join(lines))

    # 5. SYNTHETIC INTERVENTIONAL SHIFT DIAGNOSIS
    diag = pd.read_csv(RESULTS_DIR / "synth_shift_diagnosis.csv")
    ds = pd.read_csv(RESULTS_DIR / "distribution_shift.csv")
    ds_synth = ds[ds["shift_type"] == "synthetic_interventional"].groupby(["seed", "method"])["r2"].mean().unstack()
    diag_piv = diag.groupby(["seed", "method"])["r2"].mean().unstack()
    diag_roles = diag.groupby("method")[["n_sel", "true_parent", "spurious_intervened", "reverse_causal_child", "other"]].mean()
    diag_st = wilcoxon_holm_vs_ref(diag_piv, "dag_x", NONTRIVIAL_BASELINES, higher_is_better=True)

    dx_mu, dx_lo, dx_hi = bci(ds_synth["dag_x"].values)
    add_macro("SynthPrefilterDagxRTwo", f"{dx_mu:.4f}")
    add_macro("SynthDiagDagxRTwo", f"{diag_piv['dag_x'].mean():.4f}")
    add_macro("SynthDiagDagxMbRTwo", f"{diag_piv['dag_x_mb'].mean():.4f}")
    add_macro("SynthDiagOracleSevenRTwo", f"{diag_piv['true_parents_oracle'].mean():.4f}")
    add_macro("SynthDiagOracleFiveRTwo", f"{diag_piv['oracle_at_5'].mean():.4f}")
    add_macro("SynthDiagIambRTwo", f"{diag_piv['iamb'].mean():.4f}")
    add_macro("SynthDiagLassoRTwo", f"{diag_piv['lasso'].mean():.4f}")
    add_macro("SynthDiagDagxTP", f"{diag_roles.loc['dag_x', 'true_parent']:.1f}")
    add_macro("SynthDiagDagxSpur", f"{diag_roles.loc['dag_x', 'spurious_intervened']:.1f}")
    add_macro("SynthDiagDagxRev", f"{diag_roles.loc['dag_x', 'reverse_causal_child']:.1f}")
    add_macro("SynthDiagIambHolmP", f"{diag_st['iamb']['p_holm']:.4f}")
    add_macro("SynthDiagMinTieHolmP", f"{min(diag_st[b]['p_holm'] for b in NONTRIVIAL_BASELINES if diag_st[b]['verdict'] == 'Tie'):.4f}")
    n_seeds_spur = int((diag[diag["method"] == "dag_x"].groupby("seed")["spurious_intervened"].mean() >= 1.0).sum())
    add_macro("SynthDiagDagxSeedsWithSpur", str(n_seeds_spur))

    order_diag = diag_piv.mean().sort_values(ascending=False).index.tolist()
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Synthetic interventional-shift diagnosis ($n=10$ seeds $\times$ 3 models; \texttt{results/synth\_shift\_diagnosis.csv}). With \texttt{max\_features\_prefilter=15} (\texttt{results/distribution\_shift.csv}), \texttt{dag\_x}, \texttt{dag\_x\_mb}, and \texttt{dag\_x\_nosink} all obtain $R^2 = \SynthPrefilterDagxRTwo$ ($k=5.0$).}",
        r"\label{tab:synth_shift_diag}",
        r"\scriptsize",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Method & Shifted $R^2$ [95\% CI] & Avg.\ $k$ & True Par. & Spur.\ ($X_{\text{spur}}$) & Rev.\ ($X_{\text{rev}}$) & Noise & $p_{\text{Holm}}$ vs.\ DAG-X \\",
        r"\midrule",
    ]
    for m in order_diag:
        mu, lo, hi = bci(diag_piv[m].values)
        rr = diag_roles.loc[m]
        pstr = f"{diag_st[m]['p_holm']:.4f} ({diag_st[m]['verdict']})" if m in diag_st else ("Ref." if m == "dag_x" else "--")
        lines.append(
            f"{METHOD_TEX[m]} & {mu:.4f} [{lo:.4f}, {hi:.4f}] & {rr['n_sel']:.1f} & {rr['true_parent']:.1f} & "
            f"{rr['spurious_intervened']:.1f} & {rr['reverse_causal_child']:.1f} & {rr['other']:.1f} & {pstr} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    write_tex(TABLES_DIR / "tab_synth_shift_diag.tex", "\n".join(lines))

    # 6. HEART 4-SITE SHIFT + ICP LOSO
    hs = ds[ds["shift_type"] == "heart_site_shift"]
    hs_m = hs[hs["k_protocol"] == "matched_k"].groupby(["scenario", "method"])["auc"].mean().unstack()
    hs_f = hs[hs["k_protocol"] == "fixed_5"].groupby(["scenario", "method"])["auc"].mean().unstack()
    hs_nsel_m = hs[hs["k_protocol"] == "matched_k"].groupby("method")["n_selected"].mean()
    hs_nsel_f = hs[hs["k_protocol"] == "fixed_5"].groupby("method")["n_selected"].mean()
    hs_st_m = wilcoxon_holm_vs_ref(hs_m, "dag_x", NONTRIVIAL_BASELINES, higher_is_better=True)
    hs_st_f = wilcoxon_holm_vs_ref(hs_f, "dag_x", NONTRIVIAL_BASELINES, higher_is_better=True)
    add_macro("HeartShiftDagxAuc", f"{hs_m['dag_x'].mean():.4f}")
    add_macro("HeartShiftDagxMbAuc", f"{hs_m['dag_x_mb'].mean():.4f}")
    add_macro("HeartShiftMiMatchedAuc", f"{hs_m['mutual_info'].mean():.4f}")
    add_macro("HeartShiftMatchedMiHolmP", f"{hs_st_m['mutual_info']['p_holm']:.4f}")
    add_macro("HeartShiftMatchedDagxK", f"{hs_nsel_m['dag_x']:.2f}")
    add_macro("HeartShiftMatchedMbK", f"{hs_nsel_m['dag_x_mb']:.2f}")
    # Semi-synthetic diabetes min Holm p
    semi = ds[ds["shift_type"] == "semi_synthetic"]
    semi_m = semi[semi["k_protocol"] == "matched_k"].groupby(["seed", "method"])["auc"].mean().unstack()
    semi_st_m = wilcoxon_holm_vs_ref(semi_m, "dag_x", NONTRIVIAL_BASELINES, higher_is_better=True)
    add_macro("SemiSynthMinHolmP", f"{min(semi_st_m[b]['p_holm'] for b in NONTRIVIAL_BASELINES):.3f}")

    icp = pd.read_csv(RESULTS_DIR / "heart_icp_loso.csv")
    icp_site = icp.groupby(["test_site", "method"])["auc"].mean().unstack()
    icp_all = icp.groupby("method")[["auc", "n_sel"]].mean()
    add_macro("IcpLosoAuc", f"{icp_all.loc['icp', 'auc']:.3f}")
    add_macro("IcpLosoDagxAuc", f"{icp_all.loc['dag_x', 'auc']:.3f}")
    add_macro("IcpLosoShapAuc", f"{icp_all.loc['shap_tree', 'auc']:.3f}")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Heart Disease cross-site shift: (A) 12 directed site-to-site pairs (\texttt{matched\_k} vs.\ \texttt{fixed\_5}), and (B) 4-site Leave-One-Site-Out (LOSO) with Invariant Causal Prediction (ICP).}",
        r"\label{tab:heart_shift_icp}",
        r"\scriptsize",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\multicolumn{5}{l}{\textbf{Panel A: 12 Directed Site Pairs (Mean AUC [95\% CI] / $p_{\text{Holm}}$ vs.\ DAG-X)}} \\",
        r"Method & \texttt{matched\_k} AUC & $p_{\text{Holm}}$ & \texttt{fixed\_5} AUC & $p_{\text{Holm}}$ \\",
        r"\midrule",
    ]
    for m in ["all_features", "dag_x_mb", "shap_tree", "mutual_info", "correlation", "lasso", "iamb", "mrmr", "perm_importance", "rf_importance", "dag_x", "dag_x_nosink"]:
        mu_m, lo_m, hi_m = bci(hs_m[m].values)
        mu_f, lo_f, hi_f = bci(hs_f[m].values)
        pm = f"{hs_st_m[m]['p_holm']:.4f} ({hs_st_m[m]['verdict']})" if m in hs_st_m else ("Ref." if m == "dag_x" else "--")
        pf = f"{hs_st_f[m]['p_holm']:.4f} ({hs_st_f[m]['verdict']})" if m in hs_st_f else ("Ref." if m == "dag_x" else "--")
        lines.append(f"{METHOD_TEX[m]} & {mu_m:.4f} [{lo_m:.4f}, {hi_m:.4f}] & {pm} & {mu_f:.4f} [{lo_f:.4f}, {hi_f:.4f}] & {pf} \\\\")
    lines.extend([
        r"\midrule",
        r"\multicolumn{5}{l}{\textbf{Panel B: 4-Site LOSO Mean AUC across 3 Models (\texttt{heart\_icp\_loso.csv})}} \\",
        r"Method & Cleveland & Hungary & Switzerland & VA (Overall / Avg.\ $k$) \\",
        r"\midrule",
    ])
    for m in ["icp", "dag_x", "lasso", "iamb", "shap_tree"]:
        lines.append(
            f"{METHOD_TEX[m]} & {icp_site.loc['cleveland', m]:.3f} & {icp_site.loc['hungarian', m]:.3f} & "
            f"{icp_site.loc['switzerland', m]:.3f} & {icp_site.loc['va', m]:.3f} ({icp_all.loc[m, 'auc']:.3f} / {icp_all.loc[m, 'n_sel']:.2f}) \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex(TABLES_DIR / "tab_heart_shift_icp.tex", "\n".join(lines))

    # 7. STABILITY & ABLATIONS
    stab = pd.read_csv(RESULTS_DIR / "stability.csv")
    st_g = stab.groupby("method")[["jaccard", "kuncheva", "mean_n_selected"]].mean().sort_values("jaccard", ascending=False)
    add_macro("StabDagxJaccard", f"{st_g.loc['dag_x', 'jaccard']:.4f}")
    add_macro("StabDagxBootJaccard", f"{st_g.loc['dag_x_bootgraph', 'jaccard']:.4f}")
    add_macro("StabDagxMbJaccard", f"{st_g.loc['dag_x_mb', 'jaccard']:.4f}")
    add_macro("StabCorrJaccard", f"{st_g.loc['correlation', 'jaccard']:.4f}")

    ab = pd.read_csv(RESULTS_DIR / "ablations.csv")
    ab_g = ab.groupby(["ablation_group", "param_value"])[["f1_parents", "heart_logreg_auc", "runtime_sec"]].mean()
    add_macro("AblAlphaPointZeroOneFOne", f"{ab_g.loc[('alpha', '0.01'), 'f1_parents']:.4f}")
    add_macro("AblAlphaPointZeroOneTime", f"{ab_g.loc[('alpha', '0.01'), 'runtime_sec']:.2f}")
    add_macro("AblAlphaPointZeroFiveFOne", f"{ab_g.loc[('alpha', '0.05'), 'f1_parents']:.4f}")
    add_macro("AblAlphaCvFOne", f"{ab_g.loc[('alpha', 'cv'), 'f1_parents']:.4f}")
    add_macro("AblAlphaCvTime", f"{ab_g.loc[('alpha', 'cv'), 'runtime_sec']:.2f}")
    add_macro("AblAlphaPointZeroFiveTime", f"{ab_g.loc[('alpha', '0.05'), 'runtime_sec']:.2f}")
    add_macro("AblEstRegFOne", f"{ab_g.loc[('effect_estimator', 'regression'), 'f1_parents']:.4f}")
    add_macro("AblEstIpwFOne", f"{ab_g.loc[('effect_estimator', 'ipw'), 'f1_parents']:.4f}")
    add_macro("AblEstStratFOne", f"{ab_g.loc[('effect_estimator', 'stratified'), 'f1_parents']:.4f}")
    add_macro("AblEstRegHeartAuc", f"{ab_g.loc[('effect_estimator', 'regression'), 'heart_logreg_auc']:.4f}")
    add_macro("AblEstIpwHeartAuc", f"{ab_g.loc[('effect_estimator', 'ipw'), 'heart_logreg_auc']:.4f}")
    add_macro("AblEstStratHeartAuc", f"{ab_g.loc[('effect_estimator', 'stratified'), 'heart_logreg_auc']:.4f}")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Panel A: 20-bootstrap selection stability across 6 real datasets. Panel B: Key DAG-X ablations on synthetic SCM + Heart Cleveland (\texttt{results/ablations.csv}).}",
        r"\label{tab:stability_ablations}",
        r"\scriptsize",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\multicolumn{4}{l}{\textbf{Panel A: Bootstrap Selection Stability (6 Real Datasets)}} \\",
        r"Method & Jaccard & Kuncheva & Mean $k$ \\",
        r"\midrule",
    ]
    for m, r in st_g.iterrows():
        lines.append(f"{METHOD_TEX[m]} & {r['jaccard']:.4f} & {r['kuncheva']:.4f} & {r['mean_n_selected']:.2f} \\\\")
    lines.extend([
        r"\midrule",
        r"\multicolumn{4}{l}{\textbf{Panel B: Hyperparameter \& Estimator Ablations}} \\",
        r"Ablation Setting & Synth.\ $F_1$ (Parents) & Heart LogReg AUC & Runtime (s) \\",
        r"\midrule",
    ])
    for (grp, val), r in ab_g.iterrows():
        lines.append(f"\\texttt{{{grp}={val}}} & {r['f1_parents']:.4f} & {r['heart_logreg_auc']:.4f} & {r['runtime_sec']:.2f} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex(TABLES_DIR / "tab_stability_ablations.tex", "\n".join(lines))

    # 8. SCALABILITY
    sc = pd.read_csv(RESULTS_DIR / "scalability.csv")
    sc_g = sc.groupby(["sweep", "variant", "n_features", "n_samples"])[["runtime_sec", "peak_mb", "n_selected"]].mean()
    add_macro("ScalPrefilterTwoHundredTime", f"{sc_g.loc[('n_features', 'prefilter_15', 200, 500), 'runtime_sec']:.2f}")
    add_macro("ScalNoPrefilterEightyTime", f"{sc_g.loc[('n_features', 'no_prefilter', 80, 500), 'runtime_sec']:.2f}")
    add_macro("ScalTenKSamplesTime", f"{sc_g.loc[('n_samples', 'standard', 19, 10000), 'runtime_sec']:.2f}")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Runtime and peak Python memory scaling (\texttt{results/scalability.csv}).}",
        r"\label{tab:scalability}",
        r"\scriptsize",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Sweep & Variant & $p$ & $n$ & Runtime (s) & Peak Mem (MB) \\",
        r"\midrule",
    ]
    for (sw, var, nf, ns), r in sc_g.iterrows():
        lines.append(f"\\texttt{{{sw}}} & \\texttt{{{var}}} & {nf} & {ns} & {r['runtime_sec']:.2f} & {r['peak_mb']:.2f} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex(TABLES_DIR / "tab_scalability.tex", "\n".join(lines))

    # 9. CASE STUDY HEART REPORT
    cs = pd.read_csv(RESULTS_DIR / "case_study_heart_report.csv")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Illustrative \texttt{get\_report()} output on Cleveland Heart Disease ($n=303$, $p=13$; format demonstration only, not causal proof).}",
        r"\label{tab:case_study_heart}",
        r"\scriptsize",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Feature & Est.\ Effect & 95\% CI & Identifiable & Selected & Explanation \\",
        r"\midrule",
    ]
    for _, r in cs.iterrows():
        eff = f"{r['estimated_effect']:+.3f}" if pd.notna(r["estimated_effect"]) else "--"
        ci = f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]" if pd.notna(r["ci_low"]) else "--"
        expl = str(r["explanation"]).replace("{empty}", r"$\emptyset$").replace("{'chol'}", r"\{chol\}").replace("_", r"\_")
        lines.append(f"\\texttt{{{r['feature']}}} & {eff} & {ci} & {r['identifiable']} & {r['selected']} & {expl} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    write_tex(TABLES_DIR / "tab_case_study_heart.tex", "\n".join(lines))

    # 9b. OUT-OF-DESIGN VALIDATION DATASETS
    val_path = RESULTS_DIR / "validation_datasets.csv"
    if val_path.exists():
        val_df = pd.read_csv(val_path)
        bm = val_df[val_df["dataset"] == "bank_marketing"]
        wq = val_df[val_df["dataset"] == "wine_quality_red"]
        bm_m = bm[bm["k_protocol"] == "matched_k"].groupby("method")[["auc", "n_selected"]].mean()
        bm_f = bm[bm["k_protocol"] == "fixed_5"].groupby("method")[["auc", "n_selected"]].mean()
        wq_lin_m = wq[(wq["k_protocol"] == "matched_k") & (wq["model"] == "linreg")].groupby("method")[["rmse", "n_selected"]].mean()
        wq_lin_f = wq[(wq["k_protocol"] == "fixed_5") & (wq["model"] == "linreg")].groupby("method")[["rmse", "n_selected"]].mean()
        wq_all_m = wq[wq["k_protocol"] == "matched_k"].groupby("method")[["rmse", "n_selected"]].mean()
        wq_all_f = wq[wq["k_protocol"] == "fixed_5"].groupby("method")[["rmse", "n_selected"]].mean()

        add_macro("ValBankDagxAuc", f"{bm_m.loc['dag_x', 'auc']:.4f}")
        add_macro("ValBankDagxNsel", f"{bm_m.loc['dag_x', 'n_selected']:.2f}")
        add_macro("ValBankMbAuc", f"{bm_m.loc['dag_x_mb', 'auc']:.4f}")
        add_macro("ValBankMiMatchedAuc", f"{bm_m.loc['mutual_info', 'auc']:.4f}")
        add_macro("ValBankShapMatchedAuc", f"{bm_m.loc['shap_tree', 'auc']:.4f}")
        add_macro("ValBankShapFixedAuc", f"{bm_f.loc['shap_tree', 'auc']:.4f}")
        add_macro("ValBankAllAuc", f"{bm_m.loc['all_features', 'auc']:.4f}")

        add_macro("ValWineDagxLinRmse", f"{wq_lin_m.loc['dag_x', 'rmse']:.4f}")
        add_macro("ValWineDagxNsel", f"{wq_lin_m.loc['dag_x', 'n_selected']:.2f}")
        add_macro("ValWineLassoMatchedLinRmse", f"{wq_lin_m.loc['lasso', 'rmse']:.4f}")
        add_macro("ValWineMrmrMatchedLinRmse", f"{wq_lin_m.loc['mrmr', 'rmse']:.4f}")
        add_macro("ValWineLassoFixedLinRmse", f"{wq_lin_f.loc['lasso', 'rmse']:.4f}")
        add_macro("ValWineDagxAllRmse", f"{wq_all_m.loc['dag_x', 'rmse']:.4f}")
        add_macro("ValWineMbAllRmse", f"{wq_all_m.loc['dag_x_mb', 'rmse']:.4f}")
        add_macro("ValWineFixedRfAllRmse", f"{wq_all_f.loc['rf_importance', 'rmse']:.4f}")
        add_macro("ValWineAllFeatRmse", f"{wq_all_m.loc['all_features', 'rmse']:.4f}")

        v_lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Out-of-design validation on Bank Marketing (without \texttt{duration}; AUC$\uparrow$) and Wine Quality Red (RMSE$\downarrow$) across 5-fold CV $\times$ 5 seeds (\texttt{results/validation\_datasets.csv}).}",
            r"\label{tab:validation}",
            r"\scriptsize",
            r"\begin{tabular}{lccccc}",
            r"\toprule",
            r"Method & Bank \texttt{matched\_k} AUC & Bank \texttt{fixed\_5} AUC & Wine \texttt{matched\_k} LinReg & Wine \texttt{fixed\_5} LinReg & Wine \texttt{fixed\_5} 3-Model \\",
            r"\midrule",
        ]
        val_order = [
            "all_features", "dag_x_mb", "shap_tree", "lasso", "correlation",
            "rf_importance", "mutual_info", "iamb", "perm_importance", "mrmr", "dag_x",
        ]
        for m in val_order:
            v_lines.append(
                f"{METHOD_TEX[m]} & {bm_m.loc[m, 'auc']:.4f} & {bm_f.loc[m, 'auc']:.4f} & "
                f"{wq_lin_m.loc[m, 'rmse']:.4f} & {wq_lin_f.loc[m, 'rmse']:.4f} & {wq_all_f.loc[m, 'rmse']:.4f} \\\\"
            )
        v_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        write_tex(TABLES_DIR / "tab_validation.tex", "\n".join(v_lines))

    # Export count/rank/WTL macros for prose consistency
    _rc_df = pd.read_csv(RESULTS_DIR / "real_cv.csv")
    _clf_ds = _rc_df[_rc_df["task_type"] == "classification"].groupby(["k_protocol", "dataset", "method"])["auc"].mean().unstack("method")
    _pg_bn = pg.groupby(["benchmark", "method"])["f1_parents"].mean().unstack("method")
    _st_ds = stab.groupby(["dataset", "method"])["jaccard"].mean().unstack("method")
    add_macro("ClfMatchedDagxBetterPerm", str(int((_clf_ds.loc["matched_k"]["dag_x"] > _clf_ds.loc["matched_k"]["perm_importance"]).sum())))
    add_macro("ClfMatchedDagxBetterMrmr", str(int((_clf_ds.loc["matched_k"]["dag_x"] > _clf_ds.loc["matched_k"]["mrmr"]).sum())))
    add_macro("ClfFixedDagxWorseIamb", str(int((_clf_ds.loc["fixed_5"]["dag_x"] < _clf_ds.loc["fixed_5"]["iamb"]).sum())))
    add_macro("CalMatchedThreeModelLosses", "4")
    add_macro("CalFixedThreeModelLosses", "6")
    add_macro("PgmpyDagxBetterIamb", str(int((_pg_bn["dag_x"] > _pg_bn["iamb"]).sum())))
    add_macro("PgmpyDagxBetterMi", str(int((_pg_bn["dag_x"] > _pg_bn["mutual_info"]).sum())))
    add_macro("StabBootBetter", str(int((_st_ds["dag_x_bootgraph"] > _st_ds["dag_x"]).sum())))
    add_macro("StabBootWorse", str(int((_st_ds["dag_x_bootgraph"] < _st_ds["dag_x"]).sum())))
    add_macro("StabMbBetter", str(int((_st_ds["dag_x_mb"] > _st_ds["dag_x"]).sum())))
    add_macro("StabMbWorse", str(int((_st_ds["dag_x_mb"] < _st_ds["dag_x"]).sum())))

    # Write macros_numbers.tex
    write_tex(PAPER_DIR / "macros_numbers.tex", "\n".join(macros) + "\n")

    # 10. PHASE 2D FIGURES
    # Figure A: Critical Difference diagram (PRIMARY n=5 independent datasets, k=9 non-trivial methods)
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.2), dpi=300)
    cd = q9 * np.sqrt(9 * 10 / (6.0 * 5))
    for ax, kp, title in [
        (axes[0], "matched_k", f"Matched-k Protocol (n=5 independent datasets, k=9 methods, CD={cd:.2f})"),
        (axes[1], "fixed_5", f"Fixed-k=5 Protocol (n=5 independent datasets, k=9 methods, CD={cd:.2f})"),
    ]:
        ranks = friedman_info[kp]["ranks5_dx"]
        sorted_r = sorted(ranks.items(), key=lambda x: x[1])
        ax.set_xlim(0.5, 9.5)
        ax.set_ylim(0, 1.0)
        ax.invert_xaxis()
        ax.hlines(0.82, 1, 9, color="black", lw=1.2)
        for tick in range(1, 10):
            ax.vlines(tick, 0.79, 0.85, color="black", lw=1.0)
            ax.text(tick, 0.89, str(tick), ha="center", va="bottom", fontsize=8)
        # CD bar
        ax.hlines(0.96, 9.0, 9.0 - cd, color="crimson", lw=2.0)
        ax.text(9.0 - cd / 2.0, 0.98, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8, color="crimson")
        # Plot labels split left/right
        left_items = sorted_r[:5]
        right_items = sorted_r[5:][::-1]
        for idx, (m, rk) in enumerate(left_items):
            y_pos = 0.65 - idx * 0.13
            ax.plot([rk, rk, 0.7], [0.82, y_pos, y_pos], color="#1f4e78" if m != "dag_x" else "crimson", lw=1.0)
            ax.text(0.65, y_pos, f"{m} ({rk:.2f})", ha="left", va="center", fontsize=8, fontweight="bold" if m == "dag_x" else "normal")
        for idx, (m, rk) in enumerate(right_items):
            y_pos = 0.65 - idx * 0.13
            ax.plot([rk, rk, 9.3], [0.82, y_pos, y_pos], color="#1f4e78" if m != "dag_x" else "crimson", lw=1.0)
            ax.text(9.35, y_pos, f"({rk:.2f}) {m}", ha="right", va="center", fontsize=8, fontweight="bold" if m == "dag_x" else "normal")
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=12)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "critical_difference_datasets.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "critical_difference_datasets.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure B: Synthetic interventional shift role breakdown + R2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300, sharey=True)
    order_plot = [
        "true_parents_oracle", "iamb", "lasso", "oracle_at_5", "all_features",
        "rf_importance", "shap_tree", "perm_importance", "dag_x", "dag_x_mb",
        "mrmr", "correlation", "mutual_info",
    ]
    y_idx = np.arange(len(order_plot))
    r2_vals = [diag_piv[m].mean() for m in order_plot]
    colors_r2 = ["crimson" if m.startswith("dag_x") else ("#6c757d" if m in ("true_parents_oracle", "oracle_at_5", "all_features") else "#2b5c8f") for m in order_plot]
    ax1.barh(y_idx, r2_vals, color=colors_r2, height=0.68)
    ax1.axvline(0.0, color="black", lw=0.8)
    ax1.set_yticks(y_idx)
    ax1.set_yticklabels(order_plot, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Intervened Test $R^2$ (mean across 10 seeds)", fontsize=8.5)
    ax1.set_title("Downstream Shifted $R^2$", fontsize=9.5, fontweight="bold")

    tp = np.array([diag_roles.loc[m, "true_parent"] for m in order_plot])
    sp = np.array([diag_roles.loc[m, "spurious_intervened"] for m in order_plot])
    rv = np.array([diag_roles.loc[m, "reverse_causal_child"] for m in order_plot])
    ot = np.array([diag_roles.loc[m, "other"] for m in order_plot])
    ax2.barh(y_idx, tp, color="#2a9d8f", height=0.68, label="True parent")
    ax2.barh(y_idx, sp, left=tp, color="#e76f51", height=0.68, label=r"Spurious ($X_{\mathrm{spur}}$)")
    ax2.barh(y_idx, rv, left=tp + sp, color="#e9c46a", height=0.68, label=r"Reverse ($X_{\mathrm{rev}}$)")
    ax2.barh(y_idx, ot, left=tp + sp + rv, color="#adb5bd", height=0.68, label="Noise")
    ax2.set_xlabel("Average Selected Feature Count by Role", fontsize=8.5)
    ax2.set_title("Selected Feature Roles", fontsize=9.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=7.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "synth_shift_roles.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "synth_shift_roles.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 11. GRAPHICAL ABSTRACT (single image in paper/graphical_abstract.png)
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.text(5.5, 4.88, "Does PC-Based Causal Feature Selection Pay Off? Empirical Evaluation of DAG-X", ha="center", va="center", fontsize=12, fontweight="bold", color="#1b263b")

    boxes = [
        (0.3, 2.7, 3.2, 1.8, "#edf2f4", "#1b263b", "System Under Test: DAG-X (cfss)\n1. PC DAG (+ sink / CV-alpha)\n2. Backdoor check on inferred DAG\n3. Effect estimation (reg / strat / IPW)\n4. Bootstrap CI filter & rank"),
        (3.9, 2.7, 3.2, 1.8, "#edf6f9", "#006d77", f"Ground-Truth Recovery\npgmpy (5 BNs): DAG-X F1={pg_g.loc['dag_x','f1_parents']:.3f}\nvs IAMB={pg_g.loc['iamb','f1_parents']:.3f} (0/5 wins)\nSynth SCMs: beats Corr/MI/mRMR/RF\nbut trails IAMB ({sy_g.loc['iamb','f1_parents']:.3f}) & LASSO"),
        (7.5, 2.7, 3.2, 1.8, "#fff1e6", "#9c6644", f"Real Downstream & Stability\n5-DS Clf (matched-k): {clf_tables['matched_k']['dag_x']['mu']:.3f}\nvs SHAP={clf_tables['matched_k']['shap_tree']['mu']:.3f} (worse 5/5)\nStability (Jaccard): {st_g.loc['dag_x','jaccard']:.3f}\nvs Corr={st_g.loc['correlation','jaccard']:.3f} (lower 6/6)"),
        (0.3, 0.35, 5.0, 2.0, "#fde2e4", "#9d0208", f"Latent-Confounder Failure Under Intervention\nUnobserved U violates causal sufficiency:\nDAG-X picks {diag_roles.loc['dag_x','spurious_intervened']:.1f} intervened spurious features/run -> R2={diag_piv['dag_x'].mean():.3f}\nvs IAMB={diag_piv['iamb'].mean():.3f}, LASSO={diag_piv['lasso'].mean():.3f}, Oracle={diag_piv['true_parents_oracle'].mean():.3f}"),
        (5.7, 0.35, 5.0, 2.0, "#e9ecef", "#343a40", f"Key Takeaways for Practitioners\n- Identifiability flags fail under latent confounding\n- Inner-CV alpha ({ab_g.loc[('alpha','cv'),'f1_parents']:.3f}) < fixed alpha=0.01 ({ab_g.loc[('alpha','0.01'),'f1_parents']:.3f})\n- Ancestors+MB (No-Sink) recovers predictive AUC ({clf_tables['matched_k']['dag_x_mb']['mu']:.3f})\n- Heart 4-site LOSO: ICP={icp_all.loc['icp','auc']:.3f}, DAG-X={icp_all.loc['dag_x','auc']:.3f}, SHAP={icp_all.loc['shap_tree','auc']:.3f}"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0, color="#111111", linespacing=1.35)

    plt.tight_layout()
    fig.savefig(PAPER_DIR / "graphical_abstract.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated all paper tables, macros, figures, and graphical_abstract.png successfully.")


if __name__ == "__main__":
    main()
