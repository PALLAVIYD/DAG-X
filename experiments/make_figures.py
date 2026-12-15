"""
Generate publication-quality vector PDF and 300 dpi PNG figures
in figures/ strictly from results/*.csv.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 150,
})

KEY_METHODS = ["dag_x", "iamb", "mrmr", "lasso", "shap_tree", "rf_importance", "mutual_info", "correlation"]
LABELS = {
    "dag_x": "DAG-X (Sink, CV-$\\alpha$)",
    "dag_x_nosink": "DAG-X (No-Sink)",
    "dag_x_mb": "DAG-X (Ancestors+MB)",
    "dag_x_bootgraph": "DAG-X (BootGraph)",
    "iamb": "IAMB",
    "mrmr": "mRMR",
    "lasso": "LASSO",
    "shap_tree": "SHAP",
    "rf_importance": "RF Imp.",
    "perm_importance": "Perm. Imp.",
    "mutual_info": "Mutual Info",
    "correlation": "Correlation",
    "all_features": "All Features",
}


def _save(fig, name: str):
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_recovery_vs_sample_size():
    df = pd.read_csv(RESULTS_DIR / "recovery_pgmpy.csv")
    sub = df[df["method"].isin(KEY_METHODS)]
    agg = sub.groupby(["method", "n_samples"])["f1_parents"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for m in KEY_METHODS:
        d = agg[agg["method"] == m].sort_values("n_samples")
        if d.empty:
            continue
        lw = 2.4 if m == "dag_x" else 1.3
        marker = "o" if m == "dag_x" else "s"
        ax.plot(d["n_samples"], d["mean"], marker=marker, linewidth=lw, label=LABELS.get(m, m))
    ax.set_xscale("log")
    ax.set_xlabel("Sample Size (n)")
    ax.set_ylabel("Parent Recovery F1")
    ax.set_title("Ground-Truth Parent Recovery vs. Sample Size (pgmpy BNs)")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, frameon=True)
    _save(fig, "recovery_vs_sample_size")


def plot_confounding_robustness():
    df = pd.read_csv(RESULTS_DIR / "recovery_synthetic.csv")
    max_n = 1000 if 1000 in df["n_samples"].unique() else df["n_samples"].max()
    sub = df[(df["n_samples"] == max_n) & (df["method"].isin(KEY_METHODS))]
    agg = sub.groupby(["method", "confounding"])[["f1_parents", "spurious_selected"]].mean().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for m in KEY_METHODS:
        d = agg[agg["method"] == m].sort_values("confounding")
        if d.empty:
            continue
        lw = 2.4 if m == "dag_x" else 1.3
        axes[0].plot(d["confounding"], d["f1_parents"], marker="o", linewidth=lw, label=LABELS.get(m, m))
        axes[1].plot(d["confounding"], d["spurious_selected"], marker="s", linewidth=lw, label=LABELS.get(m, m))
    axes[0].set_xlabel("Latent Confounding Strength")
    axes[0].set_ylabel("Parent Recovery F1")
    axes[0].set_title("Causal Recovery under Confounding")
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Latent Confounding Strength")
    axes[1].set_ylabel("Avg. Spurious Features Selected")
    axes[1].set_title("Spurious Feature Inclusion")
    axes[1].grid(alpha=0.3)
    axes[1].legend(ncol=2, fontsize=7, frameon=True)
    _save(fig, "confounding_robustness")


def plot_shift_performance():
    df = pd.read_csv(RESULTS_DIR / "distribution_shift.csv")
    if "k_protocol" in df.columns:
        df = df[df["k_protocol"] == "matched_k"]
    sub = df[(df["model"] == "rf") & (df["method"].isin(["dag_x", "dag_x_mb", "iamb", "mrmr", "lasso", "shap_tree", "correlation", "all_features"]))]
    clf_sub = sub[sub["task_type"] == "classification"]
    agg = clf_sub.groupby(["shift_type", "method"])["auc"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    shift_types = sorted(agg["shift_type"].unique())
    methods = [m for m in ["dag_x", "dag_x_mb", "iamb", "mrmr", "lasso", "shap_tree", "correlation", "all_features"] if m in agg["method"].unique()]
    x = np.arange(len(shift_types))
    w = 0.8 / max(1, len(methods))
    for i, m in enumerate(methods):
        means = [agg[(agg["shift_type"] == st) & (agg["method"] == m)]["mean"].values[0]
                 if len(agg[(agg["shift_type"] == st) & (agg["method"] == m)]) else 0.0
                 for st in shift_types]
        ax.bar(x + (i - len(methods) / 2 + 0.5) * w, means, width=w, label=LABELS.get(m, m))
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n") for s in shift_types])
    ax.set_ylabel("Downstream ROC-AUC (RF)")
    ax.set_title("Performance Under Distribution Shift")
    ax.set_ylim(0.45, 1.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    _save(fig, "shift_performance")


def plot_stability():
    df = pd.read_csv(RESULTS_DIR / "stability.csv")
    agg = df.groupby("method")[["jaccard", "kuncheva"]].mean().sort_values("jaccard", ascending=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    y = np.arange(len(agg))
    ax.barh(y - 0.18, agg["jaccard"], height=0.35, label="Jaccard")
    ax.barh(y + 0.18, agg["kuncheva"], height=0.35, label="Kuncheva")
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS.get(m, m) for m in agg.index])
    ax.set_xlabel("Stability Index")
    ax.set_title("Feature Selection Stability Across Bootstrap Resamples")
    ax.grid(axis="x", alpha=0.3)
    ax.legend()
    _save(fig, "stability_comparison")


def plot_scalability():
    df = pd.read_csv(RESULTS_DIR / "scalability.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    f_df = df[df["sweep"] == "n_features"]
    for var, grp in f_df.groupby("variant"):
        grp = grp.sort_values("n_features")
        axes[0].plot(grp["n_features"], grp["runtime_sec"], marker="o", label=var)
    axes[0].set_xlabel("Number of Features (p)")
    axes[0].set_ylabel("Runtime (s)")
    axes[0].set_title("Runtime Scaling vs. Feature Dimension")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    s_df = df[df["sweep"] == "n_samples"].sort_values("n_samples")
    axes[1].plot(s_df["n_samples"], s_df["runtime_sec"], marker="s", color="tab:green", label="Runtime (s)")
    axes[1].set_xlabel("Number of Samples (n)")
    axes[1].set_ylabel("Runtime (s)", color="tab:green")
    ax2 = axes[1].twinx()
    ax2.plot(s_df["n_samples"], s_df["peak_mb"], marker="^", linestyle="--", color="tab:orange", label="Peak RAM (MB)")
    ax2.set_ylabel("Peak Traced Memory (MB)", color="tab:orange")
    axes[1].set_title("Runtime & Memory Scaling vs. Sample Size")
    axes[1].grid(alpha=0.3)
    _save(fig, "scalability")


def plot_ablations():
    df = pd.read_csv(RESULTS_DIR / "ablations.csv", keep_default_na=False)
    groups = ["alpha", "effect_estimator", "use_bootstrap_ci", "top_k"]
    fig, axes = plt.subplots(1, len(groups), figsize=(12.0, 3.3))
    for ax, g in zip(axes, groups):
        sub = df[df["ablation_group"] == g].groupby("param_value")[["f1_parents", "heart_logreg_auc"]].mean()
        x = np.arange(len(sub))
        ax.bar(x - 0.18, sub["f1_parents"], width=0.35, label="SCM F1")
        ax.bar(x + 0.18, sub["heart_logreg_auc"], width=0.35, label="Heart AUC")
        ax.set_xticks(x)
        ax.set_xticklabels(sub.index, rotation=25)
        ax.set_title(g)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7)
    _save(fig, "ablations")


def plot_critical_difference():
    ranks_path = RESULTS_DIR / "stats_avg_ranks.csv"
    friedman_path = RESULTS_DIR / "stats_friedman.csv"
    if not ranks_path.exists() or not friedman_path.exists():
        return
    ranks_df = pd.read_csv(ranks_path, index_col=0)
    f_df = pd.read_csv(friedman_path)
    cd = float(f_df["nemenyi_cd"].iloc[0])
    avg_ranks = ranks_df.iloc[:, 0].sort_values()

    k = len(avg_ranks)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-1.0, k + 0.5)
    ax.hlines(k - 0.2, 1, k, color="black", linewidth=1.5)
    for tick in range(1, k + 1):
        ax.vlines(tick, k - 0.35, k - 0.05, color="black", linewidth=1.2)
        ax.text(tick, k + 0.08, str(tick), ha="center", va="bottom", fontsize=9)

    # Critical Difference bar
    ax.hlines(k - 0.6, 1, min(k, 1 + cd), color="crimson", linewidth=2.5)
    ax.text((1 + min(k, 1 + cd)) / 2, k - 0.5, f"CD = {cd:.2f}", ha="center", va="bottom", color="crimson", fontsize=9)

    for idx, (method, rnk) in enumerate(avg_ranks.items()):
        y_pos = k - 1.3 - idx * 0.75
        color = "tab:blue" if method == "dag_x" else "dimgray"
        ax.plot([rnk, rnk], [k - 0.2, y_pos], color=color, linewidth=1.2)
        ax.plot(rnk, y_pos, "o", color=color, markersize=5)
        ha = "left" if rnk < (k + 1) / 2 else "right"
        offset = 0.15 if ha == "left" else -0.15
        ax.text(rnk + offset, y_pos, f"{LABELS.get(method, method)} ({rnk:.2f})", ha=ha, va="center", fontsize=8.5,
                fontweight="bold" if method == "dag_x" else "normal")

    ax.axis("off")
    ax.set_title("Critical Difference Diagram (Classification ROC-AUC Ranks, Lower is Better)")
    _save(fig, "critical_difference")


def plot_case_study_dag():
    edges = pd.read_csv(RESULTS_DIR / "case_study_heart_dag.csv")
    rep = pd.read_csv(RESULTS_DIR / "case_study_heart_report.csv")
    selected = set(rep[rep["selected"]]["feature"].tolist())
    target = "heart_disease"

    G = nx.DiGraph()
    for col in rep["feature"]:
        G.add_node(col)
    G.add_node(target)
    for _, row in edges.iterrows():
        G.add_edge(row["source"], row["target"])

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    pos = nx.spring_layout(G, k=1.4, iterations=80, seed=42)
    colors = []
    for n in G.nodes():
        if n == target:
            colors.append("#e74c3c")
        elif n in selected:
            colors.append("#2ecc71")
        else:
            colors.append("#95a5a6")

    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#555555", arrows=True, arrowsize=14, alpha=0.75)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=950, edgecolors="black", linewidths=1.0)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8, font_weight="bold")
    ax.set_title("Case Study: Inferred Causal DAG on UCI Heart Disease (Cleveland)")
    ax.axis("off")
    _save(fig, "case_study_heart_dag")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_recovery_vs_sample_size()
    plot_confounding_robustness()
    plot_shift_performance()
    plot_stability()
    plot_scalability()
    plot_ablations()
    plot_critical_difference()
    plot_case_study_dag()
    print("Generated all PDF and 300 dpi PNG figures in figures/.")


if __name__ == "__main__":
    main()
