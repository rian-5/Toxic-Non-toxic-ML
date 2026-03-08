"""
src/eda.py
----------
EDAAnalyzer: generates all exploratory data analysis plots and
prints statistical summaries.

Plots produced
--------------
- Class distribution (bar + pie)
- Feature variance distribution
- Skewness distribution
- |Correlation| with target
- Top-N features correlated with target
- Violin plots of top features per class
- Inter-feature correlation heatmap (top-30)
- Class separability scatter plots
"""

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)


class EDAAnalyzer:
    """
    Perform and visualise exploratory data analysis.

    Parameters
    ----------
    class_names : list[str]
        Ordered list of class labels, e.g. ``["NonToxic", "Toxic"]``.
    save_dir : Path or str, optional
        Directory where figures are saved. If None, figures are not saved.
    show : bool
        Whether to call ``plt.show()`` after each figure.
    dpi : int
        Figure resolution for saved images.
    """

    CLASS_COLORS = ["#2196F3", "#F44336"]  # NonToxic, Toxic

    def __init__(
        self,
        class_names: list,
        save_dir: Optional[Path] = None,
        show: bool = True,
        dpi: int = 150,
    ):
        self.class_names = class_names
        self.save_dir = Path(save_dir) if save_dir else None
        self.show = show
        self.dpi = dpi
        sns.set_theme(style="whitegrid", palette="muted", font_scale=1.0)

    # ──────────────────────────────────────────────────────────────────────────
    def run(self, X: pd.DataFrame, y: np.ndarray, y_raw: pd.Series):
        """Run all EDA steps in sequence."""
        self.plot_class_distribution(y, y_raw)
        self.print_statistics(X)
        self.plot_feature_statistics(X, y)
        self.plot_top_feature_distributions(X, y, y_raw)
        self.plot_correlation_heatmap(X, y)
        self.plot_separability(X, y)

    # ──────────────────────────────────────────────────────────────────────────
    def plot_class_distribution(self, y: np.ndarray, y_raw: pd.Series):
        """Bar chart + pie chart of class balance."""
        counts = pd.Series(y).value_counts().sort_index()

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        fig.suptitle("Class Distribution", fontsize=13, fontweight="bold")

        bars = axes[0].bar(self.class_names, counts.values,
                           color=self.CLASS_COLORS, edgecolor="black", lw=0.8)
        for bar, val in zip(bars, counts.values):
            axes[0].text(bar.get_x() + bar.get_width() / 2,
                         bar.get_height() + 0.5, str(val),
                         ha="center", va="bottom", fontweight="bold", fontsize=11)
        axes[0].set_title("Absolute Counts")
        axes[0].set_ylabel("Count")
        axes[0].set_ylim(0, max(counts.values) * 1.2)

        axes[1].pie(counts.values, labels=self.class_names, autopct="%1.1f%%",
                    startangle=140, colors=self.CLASS_COLORS,
                    wedgeprops=dict(edgecolor="black"))
        axes[1].set_title("Class Proportions")

        plt.tight_layout()
        self._save_and_show(fig, "01_class_distribution.png")

        ratio = counts.max() / counts.min()
        print(f"\n  Imbalance ratio  : {ratio:.2f}x  (majority / minority)")
        print(f"  Class counts     : {dict(zip(self.class_names, counts.values))}")

    # ──────────────────────────────────────────────────────────────────────────
    def print_statistics(self, X: pd.DataFrame):
        """Print descriptive statistics with skewness and kurtosis."""
        desc = X.describe().T
        desc["skewness"] = X.skew()
        desc["kurtosis"] = X.kurtosis()
        print("\n  Descriptive Statistics (first 8 features):")
        print(desc[["mean", "std", "min", "max", "skewness", "kurtosis"]]
              .head(8).round(3).to_string())
        print(f"\n  Highly skewed features (|skew| > 2) : "
              f"{(desc['skewness'].abs() > 2).sum()}")

    # ──────────────────────────────────────────────────────────────────────────
    def plot_feature_statistics(self, X: pd.DataFrame, y: np.ndarray):
        """Four-panel: variance, skewness, corr-with-target histograms + top-25 bar."""
        corr_target = X.corrwith(pd.Series(y, name="y")).abs()
        top25 = corr_target.nlargest(25)

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle("Feature Statistics Overview", fontsize=13, fontweight="bold")

        # Variance
        axes[0, 0].hist(np.log1p(X.var()), bins=40,
                        color="#009688", edgecolor="black", alpha=0.85)
        axes[0, 0].set_title("Log(1 + Variance) per Feature")
        axes[0, 0].set_xlabel("log(1 + variance)")
        axes[0, 0].set_ylabel("Number of Features")

        # Skewness
        axes[0, 1].hist(X.skew(), bins=40,
                        color="#7E57C2", edgecolor="black", alpha=0.85)
        axes[0, 1].axvline(0, color="black", lw=1.5, ls="--")
        axes[0, 1].axvline(2, color="red", lw=1.2, ls=":", label="|skew|=2")
        axes[0, 1].axvline(-2, color="red", lw=1.2, ls=":")
        axes[0, 1].set_title("Skewness Distribution")
        axes[0, 1].set_xlabel("Skewness")
        axes[0, 1].legend(fontsize=8)

        # Corr with target
        axes[1, 0].hist(corr_target, bins=40,
                        color="#EF5350", edgecolor="black", alpha=0.85)
        q90 = corr_target.quantile(0.9)
        axes[1, 0].axvline(q90, color="navy", lw=1.5, ls="--",
                           label=f"90th pct = {q90:.3f}")
        axes[1, 0].set_title("|Correlation| with Target")
        axes[1, 0].set_xlabel("|Pearson r|")
        axes[1, 0].legend(fontsize=8)

        # Top 25
        axes[1, 1].barh(range(25), top25.values,
                        color="coral", edgecolor="black", lw=0.5)
        axes[1, 1].set_yticks(range(25))
        axes[1, 1].set_yticklabels([f[:22] for f in top25.index], fontsize=7)
        axes[1, 1].invert_yaxis()
        axes[1, 1].set_title("Top 25 Features Correlated with Toxicity")
        axes[1, 1].set_xlabel("|Pearson r|")

        plt.tight_layout()
        self._save_and_show(fig, "02_feature_statistics.png")

    # ──────────────────────────────────────────────────────────────────────────
    def plot_top_feature_distributions(
        self, X: pd.DataFrame, y: np.ndarray, y_raw: pd.Series, n: int = 6
    ):
        """Violin plots of top-N correlated features split by class."""
        corr_target = X.corrwith(pd.Series(y, name="y")).abs()
        top_n = corr_target.nlargest(n).index.tolist()

        plot_df = X[top_n].copy()
        plot_df["Class"] = y_raw.values

        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        fig.suptitle(f"Distribution of Top {n} Features by Class",
                     fontsize=13, fontweight="bold")
        axes = axes.flatten()

        palette_dict = dict(zip(self.class_names, self.CLASS_COLORS))
        for i, feat in enumerate(top_n):
            sns.violinplot(data=plot_df, x="Class", y=feat,
                           palette=palette_dict, ax=axes[i],
                           inner="box", linewidth=0.8, order=self.class_names)
            axes[i].set_title(feat[:28], fontsize=9, fontweight="bold")
            axes[i].set_xlabel("")

        plt.tight_layout()
        self._save_and_show(fig, "03_top_feature_distributions.png")

    # ──────────────────────────────────────────────────────────────────────────
    def plot_correlation_heatmap(self, X: pd.DataFrame, y: np.ndarray, n: int = 30):
        """Heatmap of pairwise correlations among the top-N correlated features."""
        corr_target = X.corrwith(pd.Series(y, name="y")).abs()
        top_n = corr_target.nlargest(n).index.tolist()
        corr_mat = X[top_n].corr()

        fig, ax = plt.subplots(figsize=(14, 12))
        mask = np.triu(np.ones_like(corr_mat, dtype=bool))
        sns.heatmap(corr_mat, mask=mask, cmap="RdYlBu_r", vmin=-1, vmax=1,
                    center=0, annot=False, linewidths=0.3, ax=ax,
                    cbar_kws={"label": "Pearson r", "shrink": 0.7})
        ax.set_title(f"Inter-Feature Correlation (Top {n} Features)",
                     fontweight="bold", fontsize=13)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=7)

        plt.tight_layout()
        self._save_and_show(fig, "04_correlation_heatmap.png")

        n_high = int((corr_mat.abs().values > 0.95).sum() // 2)
        print(f"\n  High-corr pairs (|r|>0.95) in top-{n}: {n_high}")

    # ──────────────────────────────────────────────────────────────────────────
    def plot_separability(self, X: pd.DataFrame, y: np.ndarray):
        """Scatter plots of top feature pairs coloured by class."""
        corr_target = X.corrwith(pd.Series(y, name="y")).abs()
        top4 = corr_target.nlargest(4).index.tolist()
        colors = [self.CLASS_COLORS[0] if c == 0 else self.CLASS_COLORS[1]
                  for c in y]

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle("Class Separability — Top Feature Pairs",
                     fontsize=13, fontweight="bold")

        pairs = [(0, 1), (0, 2), (1, 2)]
        for ax, (i, j) in zip(axes, pairs):
            ax.scatter(X[top4[i]], X[top4[j]], c=colors,
                       alpha=0.65, s=40, edgecolors="white", lw=0.3)
            ax.set_xlabel(top4[i][:20], fontsize=8)
            ax.set_ylabel(top4[j][:20], fontsize=8)
            ax.set_title(f"{top4[i][:14]} vs {top4[j][:14]}", fontsize=9)

        patches = [mpatches.Patch(fc=c, label=n)
                   for c, n in zip(self.CLASS_COLORS, self.class_names)]
        axes[-1].legend(handles=patches, fontsize=9)

        plt.tight_layout()
        self._save_and_show(fig, "05_separability.png")

    # ──────────────────────────────────────────────────────────────────────────
    def _save_and_show(self, fig, filename: str):
        if self.save_dir:
            path = self.save_dir / filename
            fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
            logger.info("Saved figure: %s", path)
        if self.show:
            plt.show()
        plt.close(fig)
