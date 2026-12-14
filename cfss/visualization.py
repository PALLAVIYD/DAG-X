"""
Visualization Module
====================

Plotting utilities for CFSS pipeline outputs:
- Causal DAG visualization
- Causal effect ranking charts
- Identifiability summary
"""

import logging
from typing import Optional, List
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

from cfss.utils import CausalEffectEstimate, IdentifiabilityResult, RankingResult, logger


# Color palette
COLORS = {
    "selected": "#00D4AA",
    "rejected": "#FF6B6B",
    "non_ident": "#FFB347",
    "backdoor": "#4ECDC4",
    "frontdoor": "#45B7D1",
    "ipw": "#96CEB4",
    "node_feature": "#667eea",
    "node_target": "#f093fb",
    "edge": "#a0a0a0",
    "bg": "#1a1a2e",
    "text": "#e0e0e0",
}


def plot_causal_graph(dag: nx.DiGraph, target: str = "target",
                      selected_features: Optional[List[str]] = None,
                      save_path: Optional[str] = None,
                      figsize: tuple = (12, 8)):
    """
    Visualize the causal DAG with color-coded nodes.

    Parameters
    ----------
    dag : nx.DiGraph
        The causal DAG.
    target : str
        Target variable name (highlighted differently).
    selected_features : list, optional
        Features selected by CFSS (highlighted in green).
    save_path : str, optional
        Path to save the figure.
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize, facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    # Layout
    pos = nx.spring_layout(dag, k=2, iterations=50, seed=42)

    # Node colors
    node_colors = []
    for node in dag.nodes():
        if node == target:
            node_colors.append(COLORS["node_target"])
        elif selected_features and node in selected_features:
            node_colors.append(COLORS["selected"])
        else:
            node_colors.append(COLORS["node_feature"])

    # Draw
    nx.draw_networkx_edges(dag, pos, ax=ax, edge_color=COLORS["edge"],
                           alpha=0.6, arrows=True, arrowsize=20,
                           connectionstyle="arc3,rad=0.1")
    nx.draw_networkx_nodes(dag, pos, ax=ax, node_color=node_colors,
                           node_size=800, alpha=0.9, edgecolors="white",
                           linewidths=2)
    nx.draw_networkx_labels(dag, pos, ax=ax, font_size=9,
                            font_color="white", font_weight="bold")

    # Legend
    legend_elements = [
        mpatches.Patch(color=COLORS["node_target"], label="Target"),
        mpatches.Patch(color=COLORS["selected"], label="Selected (causal)"),
        mpatches.Patch(color=COLORS["node_feature"], label="Other features"),
    ]
    ax.legend(handles=legend_elements, loc="upper left",
              facecolor=COLORS["bg"], edgecolor="white",
              labelcolor="white", fontsize=10)

    ax.set_title("Inferred Causal DAG", color="white", fontsize=16, pad=20)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=COLORS["bg"])
        logger.info(f"Saved causal graph to {save_path}")
    plt.close(fig)
    return fig


def plot_effect_ranking(ranking: RankingResult,
                        save_path: Optional[str] = None,
                        figsize: tuple = (10, 6)):
    """
    Plot causal effect magnitudes with confidence interval whiskers.
    """
    all_estimates = ranking.rankings + ranking.rejected_features
    if not all_estimates:
        logger.warning("No estimates to plot.")
        return None

    # Sort by absolute effect
    all_estimates.sort(key=lambda e: e.abs_effect, reverse=True)

    fig, ax = plt.subplots(1, 1, figsize=figsize, facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    features = [e.feature for e in all_estimates]
    effects = [e.effect_size for e in all_estimates]
    ci_lower = [e.ci_lower for e in all_estimates]
    ci_upper = [e.ci_upper for e in all_estimates]
    selected_set = set(ranking.selected_features)

    y_pos = range(len(features))
    colors = [COLORS["selected"] if f in selected_set else COLORS["rejected"]
              for f in features]

    # Error bars
    xerr_lower = [e - cl for e, cl in zip(effects, ci_lower)]
    xerr_upper = [cu - e for e, cu in zip(effects, ci_upper)]

    ax.barh(y_pos, effects, color=colors, alpha=0.8, edgecolor="white",
            linewidth=0.5, height=0.6)
    ax.errorbar(effects, y_pos, xerr=[xerr_lower, xerr_upper],
                fmt="none", ecolor="white", elinewidth=1.5, capsize=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(features, color=COLORS["text"], fontsize=10)
    ax.set_xlabel("Causal Effect (ATE)", color=COLORS["text"], fontsize=12)
    ax.set_title("Causal Effect Ranking", color="white", fontsize=16, pad=15)
    ax.axvline(x=0, color="white", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.tick_params(colors=COLORS["text"])

    for spine in ax.spines.values():
        spine.set_color(COLORS["text"])
        spine.set_alpha(0.3)

    # Legend
    legend_elements = [
        mpatches.Patch(color=COLORS["selected"], label="Selected"),
        mpatches.Patch(color=COLORS["rejected"], label="Rejected"),
    ]
    ax.legend(handles=legend_elements, loc="lower right",
              facecolor=COLORS["bg"], edgecolor="white",
              labelcolor="white")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=COLORS["bg"])
        logger.info(f"Saved effect ranking to {save_path}")
    plt.close(fig)
    return fig


def plot_identifiability_summary(results: dict,
                                 save_path: Optional[str] = None,
                                 figsize: tuple = (8, 6)):
    """
    Plot pie chart of identifiability classification.
    """
    strategies = {"backdoor": 0, "frontdoor": 0, "ipw": 0, "none": 0}
    for res in results.values():
        strategies[res.strategy] = strategies.get(res.strategy, 0) + 1

    labels = []
    sizes = []
    colors_list = []
    strategy_colors = {
        "backdoor": COLORS["backdoor"],
        "frontdoor": COLORS["frontdoor"],
        "ipw": COLORS["ipw"],
        "none": COLORS["non_ident"],
    }
    strategy_labels = {
        "backdoor": "Backdoor",
        "frontdoor": "Frontdoor",
        "ipw": "IPW",
        "none": "Non-identifiable",
    }

    for strategy, count in strategies.items():
        if count > 0:
            labels.append(f"{strategy_labels[strategy]} ({count})")
            sizes.append(count)
            colors_list.append(strategy_colors[strategy])

    fig, ax = plt.subplots(1, 1, figsize=figsize, facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors_list, autopct="%1.0f%%",
        startangle=90, textprops={"color": "white", "fontsize": 11},
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    for autotext in autotexts:
        autotext.set_fontsize(12)
        autotext.set_fontweight("bold")

    ax.set_title("Identifiability Classification",
                 color="white", fontsize=16, pad=20)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=COLORS["bg"])
        logger.info(f"Saved identifiability summary to {save_path}")
    plt.close(fig)
    return fig
