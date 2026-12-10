"""Plots for Part 1. All figures are saved as 300-dpi PNG files."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

DPI = 300


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_mean_curve(curves: pd.DataFrame, metric: str, path: Path) -> Path:
    """Mean cumulative ``metric`` ('reward' or 'regret') vs rounds, +/- 1 std band."""
    mean_col, std_col = f"mean_cumulative_{metric}", f"std_cumulative_{metric}"
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, group in curves.groupby("label", sort=False):
        ax.plot(group["round"], group[mean_col], label=label, linewidth=1.6)
        ax.fill_between(group["round"], group[mean_col] - group[std_col],
                        group[mean_col] + group[std_col], alpha=0.15)
    ax.set_xlabel("Round t")
    ax.set_ylabel(f"Mean cumulative {metric}")
    ax.set_title(f"Mean cumulative {metric} vs rounds (5 runs, shaded = +/-1 std)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    return _save(fig, path)


def plot_arm_probability_heatmap(arm_stats: pd.DataFrame, categories: tuple[str, ...],
                                 n_clusters: int, path: Path) -> Path:
    """Empirical fraud probability per (amount cluster, category); blank = empty arm."""
    grid = np.full((n_clusters, len(categories)), np.nan)
    category_index = {name: i for i, name in enumerate(categories)}
    for row in arm_stats.itertuples():
        grid[row.amount_cluster, category_index[row.merchant_category]] = row.fraud_probability
    fig, ax = plt.subplots(figsize=(13, 4.5))
    sns.heatmap(grid, annot=True, fmt=".3f", cmap="Reds", ax=ax, cbar_kws={"label": "mu_k"},
                xticklabels=categories, yticklabels=[f"cluster {i}" for i in range(n_clusters)],
                annot_kws={"fontsize": 7})
    ax.set_title("Empirical fraud probability per arm (hidden from the learners)")
    ax.set_xlabel("Merchant category")
    ax.set_ylabel("Amount cluster")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return _save(fig, path)


def plot_optimal_pull_share(comparison: pd.DataFrame, path: Path) -> Path:
    """Bar chart of the share of pulls allocated to the optimal arm(s)."""
    labels = (comparison["Algorithm"].str.replace("Epsilon-Greedy", "ε-Greedy") + "\n"
              + comparison["Configuration"].replace("-", "").str.replace("epsilon", "ε"))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(labels, comparison["Optimal-arm pulls (%)"], color=sns.color_palette("deep"))
    ax.bar_label(bars, fmt="%.1f%%", fontsize=8)
    ax.set_ylabel("Pulls of optimal arm(s) (%)")
    ax.set_title("Share of pulls allocated to optimal arm(s), mean over 5 runs")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)
