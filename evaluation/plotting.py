"""
evaluation/plotting.py
──────────────────────
Publication-style figures for thesis / reports.
Import from notebooks after run_ablation() or load from CSV.
"""

from pathlib import Path
from typing import Dict, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Default order for ablation configs (Full AMARS first, then baselines)
DEFAULT_CONFIG_ORDER = [
    "Full AMARS",
    "CF+CB fixed blend",
    "CF only",
    "CB only",
    "AMARS – Temporal",
    "AMARS – Trending",
]

# Reference results from a full ML-20M run (update after new pipeline runs)
REFERENCE_ABLATION = {
    "Full AMARS": {"precision": 0.0261, "recall": 0.0443, "ndcg": 0.0438, "coverage": 0.0454},
    "CF only": {"precision": 0.0109, "recall": 0.0162, "ndcg": 0.0156, "coverage": 0.0299},
    "CB only": {"precision": 0.0082, "recall": 0.0167, "ndcg": 0.0140, "coverage": 0.2060},
    "CF+CB fixed blend": {"precision": 0.0259, "recall": 0.0445, "ndcg": 0.0448, "coverage": 0.0684},
    "AMARS – Temporal": {"precision": 0.0240, "recall": 0.0406, "ndcg": 0.0415, "coverage": 0.0540},
    "AMARS – Trending": {"precision": 0.0237, "recall": 0.0400, "ndcg": 0.0395, "coverage": 0.0334},
}


def apply_thesis_style():
    """Larger fonts and grid suitable for thesis chapters."""
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
    })
    sns.set_theme(style="whitegrid", context="paper")


def ablation_to_dataframe(
    results: Dict[str, dict],
    order: Optional[list] = None,
) -> pd.DataFrame:
    """Convert run_ablation() output to a sorted DataFrame."""
    order = order or DEFAULT_CONFIG_ORDER
    rows = []
    for name in order:
        if name in results:
            rows.append({"Config": name, **results[name]})
    for name, metrics in results.items():
        if name not in {r["Config"] for r in rows}:
            rows.append({"Config": name, **metrics})
    return pd.DataFrame(rows)


def save_ablation_csv(results: Dict[str, dict], path: Union[str, Path]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ablation_to_dataframe(results).to_csv(path, index=False)
    return path


def load_ablation_csv(path: Union[str, Path]) -> pd.DataFrame:
    return pd.read_csv(path)


def plot_ablation_grouped(
    df: pd.DataFrame,
    metrics=("precision", "recall", "ndcg"),
    k: int = 10,
    highlight: str = "Full AMARS",
    ax=None,
    save_path: Optional[Union[str, Path]] = None,
):
    """Grouped bar chart: Precision, Recall, NDCG@K by configuration."""
    apply_thesis_style()
    metric_labels = {
        "precision": f"Precision@{k}",
        "recall": f"Recall@{k}",
        "ndcg": f"NDCG@{k}",
    }
    plot_df = df.set_index("Config")[list(metrics)]
    x = np.arange(len(plot_df))
    width = 0.25
    colours = ["#2E86AB", "#28A745", "#E94F37"]

    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 5.5))
    else:
        fig = ax.figure

    for i, (m, colour) in enumerate(zip(metrics, colours)):
        offset = (i - 1) * width
        bars = ax.bar(x + offset, plot_df[m].values, width, label=metric_labels[m], color=colour, edgecolor="white")
        if highlight in plot_df.index:
            hi = list(plot_df.index).index(highlight)
            bars[hi].set_edgecolor("#1a1a1a")
            bars[hi].set_linewidth(1.5)

    ax.set_xticks(x)
    ax.set_xticklabels(plot_df.index, rotation=25, ha="right")
    ax.set_ylabel("Score")
    ax.set_title(f"Recommendation quality by system (@{k})")
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(plot_df.values.max() * 1.15, 0.05))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig, ax


def plot_ablation_ndcg_bars(
    df: pd.DataFrame,
    k: int = 10,
    highlight: str = "Full AMARS",
    ax=None,
    save_path: Optional[Union[str, Path]] = None,
):
    """Horizontal bar chart for NDCG@K (primary thesis metric)."""
    apply_thesis_style()
    plot_df = df.sort_values("ndcg", ascending=True)
    colours = ["#E94F37" if c == highlight else "#6C757D" for c in plot_df["Config"]]

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure

    ax.barh(plot_df["Config"], plot_df["ndcg"], color=colours, edgecolor="white")
    ax.set_xlabel(f"NDCG@{k}")
    ax.set_title(f"NDCG@{k} — ablation comparison")
    for i, v in enumerate(plot_df["ndcg"]):
        ax.text(v + 0.0005, i, f"{v:.4f}", va="center", fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig, ax


def plot_delta_ndcg(
    df: pd.DataFrame,
    baseline: str = "Full AMARS",
    k: int = 10,
    ax=None,
    save_path: Optional[Union[str, Path]] = None,
):
    """Lollipop chart: ΔNDCG relative to Full AMARS."""
    apply_thesis_style()
    if baseline not in df["Config"].values:
        raise ValueError(f"Baseline '{baseline}' not in DataFrame")

    base_ndcg = float(df.loc[df["Config"] == baseline, "ndcg"].iloc[0])
    plot_df = df.copy()
    plot_df["delta_ndcg"] = plot_df["ndcg"] - base_ndcg
    plot_df = plot_df.sort_values("delta_ndcg")

    colours = ["#28A745" if d >= 0 else "#E94F37" for d in plot_df["delta_ndcg"]]

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure

    y = np.arange(len(plot_df))
    ax.hlines(y, 0, plot_df["delta_ndcg"], color=colours, linewidth=2, alpha=0.7)
    ax.scatter(plot_df["delta_ndcg"], y, color=colours, s=80, zorder=3, edgecolors="white")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["Config"])
    ax.set_xlabel(f"ΔNDCG@{k} vs {baseline}")
    ax.set_title(f"Marginal NDCG change vs {baseline}")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig, ax


def plot_coverage_tradeoff(
    df: pd.DataFrame,
    highlight: str = "Full AMARS",
    ax=None,
    save_path: Optional[Union[str, Path]] = None,
):
    """Scatter: NDCG vs catalogue coverage (accuracy vs diversity)."""
    apply_thesis_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5.5))
    else:
        fig = ax.figure

    for _, row in df.iterrows():
        is_hi = row["Config"] == highlight
        ax.scatter(
            row["coverage"], row["ndcg"],
            s=120 if is_hi else 70,
            c="#E94F37" if is_hi else "#2E86AB",
            edgecolors="black" if is_hi else "white",
            linewidths=1.2 if is_hi else 0.5,
            zorder=3 if is_hi else 2,
        )
        ax.annotate(
            row["Config"], (row["coverage"], row["ndcg"]),
            textcoords="offset points", xytext=(6, 4), fontsize=8,
        )

    ax.set_xlabel("Catalogue coverage")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Accuracy vs diversity trade-off")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig, ax


def plot_metrics_heatmap(
    df: pd.DataFrame,
    metrics=("precision", "recall", "ndcg", "coverage"),
    ax=None,
    save_path: Optional[Union[str, Path]] = None,
):
    """Heatmap of normalised metrics across configurations."""
    apply_thesis_style()
    plot_df = df.set_index("Config")[list(metrics)].astype(float)
    # Row-normalise for colour scale (each metric 0–1 within column)
    normed = (plot_df - plot_df.min()) / (plot_df.max() - plot_df.min() + 1e-9)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, max(4, 0.45 * len(plot_df))))
    else:
        fig = ax.figure

    sns.heatmap(
        normed, annot=plot_df.round(4), fmt=".4f", cmap="YlGnBu",
        linewidths=0.5, ax=ax, cbar_kws={"label": "Normalised score (per metric)"},
    )
    ax.set_title("Ablation metrics (colour = relative; cell = actual)")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig, ax


def plot_fusion_weight_stacked(
    weights_df: pd.DataFrame,
    agents=("cf", "cb", "temporal", "trending"),
    n_sample: int = 30,
    ax=None,
    save_path: Optional[Union[str, Path]] = None,
):
    """Stacked bar: per-user fusion weights for a sample of users."""
    apply_thesis_style()
    sample = weights_df.head(n_sample) if len(weights_df) > n_sample else weights_df
    colours = {"cf": "#2E86AB", "cb": "#E94F37", "temporal": "#28A745", "trending": "#9B59B6"}

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4.5))
    else:
        fig = ax.figure

    bottom = np.zeros(len(sample))
    x = np.arange(len(sample))
    for agent in agents:
        if agent not in sample.columns:
            continue
        ax.bar(x, sample[agent], bottom=bottom, label=agent.upper(), color=colours.get(agent, "gray"))
        bottom += sample[agent].values

    ax.set_xticks(x)
    ax.set_xticklabels([f"U{i}" for i in sample.get("user", sample.index)], rotation=0, fontsize=8)
    ax.set_ylabel("Weight")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", ncol=4)
    ax.set_title("Learned fusion weights (sample users)")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig, ax


def plot_all_ablation_figures(
    results: Dict[str, dict],
    output_dir: Union[str, Path],
    k: int = 10,
) -> Dict[str, Path]:
    """Generate the full thesis figure set and return paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = ablation_to_dataframe(results)
    save_ablation_csv(results, output_dir / "ablation_results.csv")

    paths = {}
    _, _ = plot_ablation_grouped(df, k=k, save_path=output_dir / "fig_ablation_grouped_metrics.png")
    paths["grouped"] = output_dir / "fig_ablation_grouped_metrics.png"
    plt.close()

    _, _ = plot_ablation_ndcg_bars(df, k=k, save_path=output_dir / "fig_ablation_ndcg.png")
    paths["ndcg"] = output_dir / "fig_ablation_ndcg.png"
    plt.close()

    _, _ = plot_delta_ndcg(df, k=k, save_path=output_dir / "fig_delta_ndcg.png")
    paths["delta"] = output_dir / "fig_delta_ndcg.png"
    plt.close()

    _, _ = plot_coverage_tradeoff(df, save_path=output_dir / "fig_coverage_vs_ndcg.png")
    paths["coverage"] = output_dir / "fig_coverage_vs_ndcg.png"
    plt.close()

    _, _ = plot_metrics_heatmap(df, save_path=output_dir / "fig_ablation_heatmap.png")
    paths["heatmap"] = output_dir / "fig_ablation_heatmap.png"
    plt.close()

    return paths
