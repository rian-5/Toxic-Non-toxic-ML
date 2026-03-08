"""
src/evaluation.py
-----------------
ModelEvaluator: comprehensive evaluation plots and report generation.

Plots produced
--------------
- Grouped metric bar chart (all models)
- ROC curves overlay
- Confusion matrices grid
- Best-model 4-panel deep-dive (confusion matrix, ROC, PR curve, score distribution)
- AUC comparison with error bars
"""

import logging
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

logger = logging.getLogger(__name__)

_PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#9467BD"]


class ModelEvaluator:
    """
    Visualise and report cross-validation results.

    Parameters
    ----------
    class_names : list[str]
        Ordered class labels, e.g. ``["NonToxic", "Toxic"]``.
    y_true : np.ndarray
        Ground-truth integer labels.
    results : dict
        Output of ``ModelTrainer.run()``.
    best_model_name : str
        Key in ``results`` for the champion model.
    save_dir : Path, optional
        Directory for saving plots.
    show : bool
        Whether to call ``plt.show()``.
    dpi : int
    """

    def __init__(
        self,
        class_names: List[str],
        y_true: np.ndarray,
        results: dict,
        best_model_name: str,
        save_dir: Optional[Path] = None,
        show: bool = True,
        dpi: int = 150,
    ):
        self.class_names = class_names
        self.y = y_true
        self.results = results
        self.best_model_name = best_model_name
        self.save_dir = Path(save_dir) if save_dir else None
        self.show = show
        self.dpi = dpi
        self.model_list = list(results.keys())

    # ──────────────────────────────────────────────────────────────────────────
    def run_all(self):
        """Run every evaluation plot in sequence."""
        self.plot_metric_comparison()
        self.plot_roc_curves()
        self.plot_confusion_matrices()
        self.plot_best_model_deep_dive()
        self.plot_auc_comparison()
        self.print_classification_report()

    # ──────────────────────────────────────────────────────────────────────────
    def plot_metric_comparison(self):
        """Grouped bar chart: all models × all metrics."""
        metric_keys   = ["acc", "f1", "auc", "precision", "recall"]
        metric_labels = ["Accuracy", "F1", "ROC-AUC", "Precision", "Recall"]
        x  = np.arange(len(metric_keys))
        bw = 0.14

        fig, ax = plt.subplots(figsize=(14, 6))
        fig.suptitle("5-Fold CV Performance — All Models", fontsize=13, fontweight="bold")

        for i, mn in enumerate(self.model_list):
            vals = [self.results[mn][mk] for mk in metric_keys]
            ax.bar(x + i * bw, vals, bw, label=mn,
                   color=_PALETTE[i % len(_PALETTE)], alpha=0.88,
                   edgecolor="black", lw=0.4)

        ax.set_xticks(x + bw * 2)
        ax.set_xticklabels(metric_labels, fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Score")
        ax.legend(fontsize=8, loc="upper right")
        ax.axhline(0.5, color="grey", ls="--", lw=0.8)
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        self._save_and_show(fig, "06_metric_comparison.png")

    # ──────────────────────────────────────────────────────────────────────────
    def plot_roc_curves(self):
        """ROC curves for all models on OOF predictions."""
        fig, ax = plt.subplots(figsize=(9, 7))
        fig.suptitle("ROC Curves (Out-of-Fold CV Predictions)",
                     fontsize=13, fontweight="bold")

        for i, mn in enumerate(self.model_list):
            proba = self.results[mn]["oof_proba"]
            fpr, tpr, _ = roc_curve(self.y, proba)
            roc_auc = auc(fpr, tpr)
            lw = 3.0 if mn == self.best_model_name else 1.4
            ls = "-" if mn == self.best_model_name else "--"
            ax.plot(fpr, tpr, lw=lw, ls=ls,
                    color=_PALETTE[i % len(_PALETTE)],
                    label=f"{mn}  (AUC = {roc_auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.5)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=9, loc="lower right")
        ax.set_xlim([-0.01, 1.01])
        ax.set_ylim([-0.01, 1.05])
        ax.grid(alpha=0.3)

        plt.tight_layout()
        self._save_and_show(fig, "07_roc_curves.png")

    # ──────────────────────────────────────────────────────────────────────────
    def plot_confusion_matrices(self):
        """2×3 grid of confusion matrices for all models."""
        n = len(self.model_list)
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle("Confusion Matrices (OOF Predictions)",
                     fontsize=13, fontweight="bold")
        axes = axes.flatten()

        for i, mn in enumerate(self.model_list):
            cm = confusion_matrix(self.y, self.results[mn]["oof_pred"])
            ConfusionMatrixDisplay(cm, display_labels=self.class_names).plot(
                ax=axes[i], colorbar=False, cmap="Blues"
            )
            acc = self.results[mn]["acc"]
            f1v = self.results[mn]["f1"]
            axes[i].set_title(f"{mn}\nAcc={acc:.3f}  F1={f1v:.3f}",
                               fontsize=9, fontweight="bold")

        for j in range(n, len(axes)):
            axes[j].axis("off")

        plt.tight_layout()
        self._save_and_show(fig, "08_confusion_matrices.png")

    # ──────────────────────────────────────────────────────────────────────────
    def plot_best_model_deep_dive(self):
        """Four-panel detailed view of the best model."""
        br = self.results[self.best_model_name]
        oof_pred  = br["oof_pred"]
        oof_proba = br["oof_proba"]

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f"Best Model Deep-Dive: {self.best_model_name}",
                     fontsize=14, fontweight="bold")

        # Confusion matrix
        cm = confusion_matrix(self.y, oof_pred)
        ConfusionMatrixDisplay(cm, display_labels=self.class_names).plot(
            ax=axes[0, 0], colorbar=False, cmap="Blues"
        )
        axes[0, 0].set_title("Confusion Matrix", fontweight="bold")

        # ROC curve
        fpr, tpr, _ = roc_curve(self.y, oof_proba)
        roc_auc = auc(fpr, tpr)
        axes[0, 1].plot(fpr, tpr, color="#1E88E5", lw=2.5,
                        label=f"ROC AUC = {roc_auc:.3f}")
        axes[0, 1].fill_between(fpr, tpr, alpha=0.12, color="#1E88E5")
        axes[0, 1].plot([0, 1], [0, 1], "k--", lw=1)
        axes[0, 1].set_xlabel("False Positive Rate")
        axes[0, 1].set_ylabel("True Positive Rate")
        axes[0, 1].set_title("ROC Curve", fontweight="bold")
        axes[0, 1].legend(fontsize=10)
        axes[0, 1].grid(alpha=0.3)

        # Precision-Recall curve
        prec_c, rec_c, _ = precision_recall_curve(self.y, oof_proba)
        ap = average_precision_score(self.y, oof_proba)
        axes[1, 0].plot(rec_c, prec_c, color="darkorange", lw=2.5,
                        label=f"AP = {ap:.3f}")
        axes[1, 0].fill_between(rec_c, prec_c, alpha=0.12, color="darkorange")
        baseline = self.y.mean()
        axes[1, 0].axhline(baseline, color="navy", ls="--", lw=1.2,
                           label=f"Baseline = {baseline:.2f}")
        axes[1, 0].set_xlabel("Recall")
        axes[1, 0].set_ylabel("Precision")
        axes[1, 0].set_title("Precision-Recall Curve", fontweight="bold")
        axes[1, 0].legend(fontsize=10)
        axes[1, 0].grid(alpha=0.3)

        # Probability distributions
        axes[1, 1].hist(oof_proba[self.y == 0], bins=22, alpha=0.65,
                        color="#2196F3", label=self.class_names[0],
                        edgecolor="black", lw=0.4)
        axes[1, 1].hist(oof_proba[self.y == 1], bins=22, alpha=0.65,
                        color="#F44336", label=self.class_names[1],
                        edgecolor="black", lw=0.4)
        axes[1, 1].axvline(0.5, color="black", ls="--", lw=2,
                           label="Threshold = 0.5")
        axes[1, 1].set_xlabel("P(Toxic)")
        axes[1, 1].set_ylabel("Count")
        axes[1, 1].set_title("Predicted Probability Distribution", fontweight="bold")
        axes[1, 1].legend(fontsize=9)

        plt.tight_layout()
        self._save_and_show(fig, "09_best_model_deep_dive.png")

    # ──────────────────────────────────────────────────────────────────────────
    def plot_auc_comparison(self):
        """Bar chart of AUC ± std for every model."""
        aucs_m = [self.results[m]["auc"]     for m in self.model_list]
        aucs_s = [self.results[m]["auc_std"] for m in self.model_list]

        fig, ax = plt.subplots(figsize=(10, 5))
        fig.suptitle("ROC-AUC Comparison  (5-Fold CV ± Std)",
                     fontsize=13, fontweight="bold")

        bars = ax.bar(range(len(self.model_list)), aucs_m, yerr=aucs_s,
                      capsize=6, color=_PALETTE, alpha=0.88,
                      edgecolor="black", lw=0.5,
                      error_kw={"lw": 2})
        for i, (bar, val) in enumerate(zip(bars, aucs_m)):
            star = " ★" if self.model_list[i] == self.best_model_name else ""
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.03,
                    f"{val:.3f}{star}",
                    ha="center", fontsize=9, fontweight="bold")

        ax.set_xticks(range(len(self.model_list)))
        ax.set_xticklabels(self.model_list, rotation=15, fontsize=9)
        ax.axhline(0.5, color="grey", ls="--", lw=1, label="Random")
        ax.set_ylim(0, 1.18)
        ax.set_ylabel("ROC-AUC")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        self._save_and_show(fig, "10_auc_comparison.png")

    # ──────────────────────────────────────────────────────────────────────────
    def print_classification_report(self):
        """Print the full classification report for the best model."""
        br = self.results[self.best_model_name]
        print("\n" + "=" * 55)
        print(f"  Best Model : {self.best_model_name}")
        print("=" * 55)
        print(classification_report(
            self.y, br["oof_pred"],
            target_names=self.class_names,
            digits=4,
        ))

    # ──────────────────────────────────────────────────────────────────────────
    def write_markdown_report(self, path: Path):
        """Write a markdown summary report to disk."""
        lines = [
            "# Toxicity Prediction — Results Summary\n",
            f"**Best Model:** {self.best_model_name}\n",
            "\n## 5-Fold CV Results\n",
            "| Model | Accuracy | F1 Score | ROC-AUC | Precision | Recall |",
            "|---|---|---|---|---|---|",
        ]
        for m, r in self.results.items():
            star = " ⭐" if m == self.best_model_name else ""
            lines.append(
                f"| {m}{star} | "
                f"{r['acc']:.4f} ± {r['acc_std']:.3f} | "
                f"{r['f1']:.4f} ± {r['f1_std']:.3f} | "
                f"{r['auc']:.4f} ± {r['auc_std']:.3f} | "
                f"{r['precision']:.4f} | "
                f"{r['recall']:.4f} |"
            )

        br = self.results[self.best_model_name]
        lines += [
            "\n## Best Model Classification Report\n",
            "```",
            classification_report(
                self.y, br["oof_pred"],
                target_names=self.class_names, digits=4,
            ),
            "```",
        ]

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines))
        logger.info("Report written: %s", path)
        print(f"\n  Report saved → {path}")

    # ──────────────────────────────────────────────────────────────────────────
    def _save_and_show(self, fig, filename: str):
        if self.save_dir:
            fpath = self.save_dir / filename
            fig.savefig(fpath, dpi=self.dpi, bbox_inches="tight")
            logger.info("Saved: %s", fpath)
        if self.show:
            plt.show()
        plt.close(fig)
