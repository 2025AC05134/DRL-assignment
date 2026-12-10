"""Plots for Part 2 (heatmaps, convergence, sensitivity). 300-dpi PNGs."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from dp_core import DPResult  # noqa: E402
from inventory_environment import HORIZON, InventoryEnv  # noqa: E402

DPI = 300
MONTH_LABELS = [str(m) for m in range(1, HORIZON + 1)]


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _heatmap(ax, grid: np.ndarray, env: InventoryEnv, title: str, cmap: str, label: str,
             annotate: bool, fmt: str) -> None:
    """Inventory level on the y-axis (high at top), month on the x-axis."""
    sns.heatmap(grid.T[::-1], ax=ax, cmap=cmap, annot=annotate, fmt=fmt,
                annot_kws={"fontsize": 6}, cbar_kws={"label": label},
                xticklabels=MONTH_LABELS, yticklabels=env.inventory_levels[::-1])
    ax.set_xlabel("Month i")
    ax.set_ylabel("Opening inventory a")
    ax.set_title(title, fontsize=10)
    step = max(1, len(env.inventory_levels) // 25)
    for index, tick in enumerate(ax.get_yticklabels()):
        tick.set_visible(index % step == 0)


def plot_policy_and_value(env: InventoryEnv, result: DPResult, path: Path) -> Path:
    """Side-by-side heatmaps: optimal order quantity and optimal state value."""
    annotate = len(env.inventory_levels) <= 35
    fig, axes = plt.subplots(1, 2, figsize=(15, max(5, 0.16 * len(env.inventory_levels) + 2)))
    _heatmap(axes[0], result.policy, env, f"Optimal order quantity x*(i,a) - {result.algorithm}",
             "Blues", "order quantity", annotate, "d")
    _heatmap(axes[1], result.values[:HORIZON], env, f"Optimal state value V*(i,a) - {result.algorithm}",
             "viridis", "V* (negative expected cost)", False, ".0f")
    fig.suptitle(f"{env.config.product}  (C={env.config.capacity}, Xmax={env.config.max_order}, "
                 f"delta={env.delta})", fontsize=12)
    return _save(fig, path)


def plot_policy_comparison(env: InventoryEnv, baseline: DPResult, alternative: DPResult,
                           titles: tuple[str, str], path: Path) -> Path:
    """Baseline vs alternative policy heatmaps plus their difference."""
    annotate = len(env.inventory_levels) <= 35
    fig, axes = plt.subplots(1, 3, figsize=(20, max(5, 0.16 * len(env.inventory_levels) + 2)))
    _heatmap(axes[0], baseline.policy, env, titles[0], "Blues", "order quantity", annotate, "d")
    _heatmap(axes[1], alternative.policy, env, titles[1], "Blues", "order quantity", annotate, "d")
    _heatmap(axes[2], alternative.policy - baseline.policy, env, "Difference (second - first)",
             "coolwarm", "change in order", annotate, "d")
    fig.suptitle(env.config.product, fontsize=12)
    return _save(fig, path)


def plot_convergence(results: dict[str, list[DPResult]], path: Path) -> Path:
    """Max |delta V| per Bellman sweep for VI and PI (log scale), one panel per product (2 columns)."""
    n_cols = min(2, len(results))
    n_rows = -(-len(results) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols, 4.2 * n_rows), squeeze=False)
    for ax in axes.flat[len(results):]:
        ax.set_visible(False)
    for ax, (product, product_results) in zip(axes.flat, results.items()):
        for result in product_results:
            history = np.maximum(result.delta_history, 1e-12)
            ax.semilogy(np.arange(1, len(history) + 1), history, marker="o", markersize=3,
                        label=result.algorithm)
        ax.axhline(1e-3, color="grey", linestyle="--", linewidth=1, label="theta = 1e-3")
        ax.set_title(product, fontsize=11)
        ax.set_xlabel("Bellman sweep")
        ax.set_ylabel("max |V_new - V_old|")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Convergence of Value Iteration and Policy Iteration (evaluation sweeps)")
    return _save(fig, path)
