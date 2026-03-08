"""
src/feature_selection.py
------------------------
FeatureSelector: two-stage dimensionality reduction.

Stage 1 — Mutual Information (non-parametric, captures non-linear relationships)
Stage 2 — Random Forest Feature Importance (tree-based, handles interactions)

The class is sklearn-compatible and exposes ``fit``, ``transform``, and
``fit_transform``.  After fitting, ``selected_features_`` lists the surviving
column names.
"""

import logging
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

logger = logging.getLogger(__name__)


class FeatureSelector(BaseEstimator, TransformerMixin):
    """
    Two-stage feature selector.

    Parameters
    ----------
    mi_top : int
        Number of features to retain after Mutual Information ranking.
    rf_top : int
        Number of features to retain after RF importance ranking.
    rf_n_estimators : int
        Trees in the selector RF.
    rf_min_samples_leaf : int
        Minimum leaf size for the selector RF.
    random_state : int

    Attributes
    ----------
    mi_scores_ : pd.Series
        Mutual information score for each input feature (after fitting).
    rf_importance_ : pd.Series
        RF importance score for the MI-selected features (after fitting).
    selected_features_ : list[str]
        Final list of selected feature names.
    """

    def __init__(
        self,
        mi_top: int = 150,
        rf_top: int = 40,
        rf_n_estimators: int = 300,
        rf_min_samples_leaf: int = 2,
        random_state: int = 42,
    ):
        self.mi_top = mi_top
        self.rf_top = rf_top
        self.rf_n_estimators = rf_n_estimators
        self.rf_min_samples_leaf = rf_min_samples_leaf
        self.random_state = random_state

        self.mi_scores_: pd.Series | None = None
        self.rf_importance_: pd.Series | None = None
        self.selected_features_: List[str] = []

    # ──────────────────────────────────────────────────────────────────────────
    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "FeatureSelector":
        # ── Stage 1: Mutual Information ───────────────────────────────────────
        logger.info("Computing Mutual Information scores...")
        mi_raw = mutual_info_classif(X, y, random_state=self.random_state, n_neighbors=5)
        self.mi_scores_ = (
            pd.Series(mi_raw, index=X.columns)
            .sort_values(ascending=False)
        )
        top_mi_cols = self.mi_scores_.head(self.mi_top).index.tolist()
        X_mi = X[top_mi_cols]
        logger.info("Stage 1 done: %d → %d features.", X.shape[1], len(top_mi_cols))

        # ── Stage 2: Random Forest Importance ────────────────────────────────
        logger.info("Fitting Random Forest for feature importance...")
        rf = RandomForestClassifier(
            n_estimators=self.rf_n_estimators,
            min_samples_leaf=self.rf_min_samples_leaf,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1,
        )
        rf.fit(X_mi, y)
        self.rf_importance_ = (
            pd.Series(rf.feature_importances_, index=X_mi.columns)
            .sort_values(ascending=False)
        )
        self.selected_features_ = self.rf_importance_.head(self.rf_top).index.tolist()
        logger.info("Stage 2 done: %d → %d features.", len(top_mi_cols), self.rf_top)
        return self

    # ──────────────────────────────────────────────────────────────────────────
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.selected_features_:
            raise RuntimeError("Call fit() before transform().")
        missing = [f for f in self.selected_features_ if f not in X.columns]
        if missing:
            raise ValueError(f"Missing columns in transform input: {missing}")
        return X[self.selected_features_].copy()

    # ──────────────────────────────────────────────────────────────────────────
    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        self.fit(X, y)
        self._print_summary(X.shape[1])
        return self.transform(X)

    # ──────────────────────────────────────────────────────────────────────────
    def plot_importance(
        self,
        save_path: Optional[Path] = None,
        show: bool = True,
    ):
        """Three-panel feature importance visualisation."""
        if self.rf_importance_ is None:
            raise RuntimeError("Call fit() first.")

        fig, axes = plt.subplots(1, 3, figsize=(20, 7))
        fig.suptitle("Feature Selection Analysis", fontsize=13, fontweight="bold")

        # Top-30 MI
        top30_mi = self.mi_scores_.head(30)
        axes[0].barh(range(30), top30_mi.values,
                     color="#7E57C2", edgecolor="black", lw=0.4)
        axes[0].set_yticks(range(30))
        axes[0].set_yticklabels([f[:22] for f in top30_mi.index], fontsize=6.5)
        axes[0].invert_yaxis()
        axes[0].set_title("Top 30 — Mutual Information Score", fontweight="bold")
        axes[0].set_xlabel("MI Score")

        # Top-K RF importance
        top_k = self.rf_importance_.head(self.rf_top)
        axes[1].barh(range(self.rf_top), top_k.values,
                     color="#26A69A", edgecolor="black", lw=0.4)
        axes[1].set_yticks(range(self.rf_top))
        axes[1].set_yticklabels([f[:22] for f in top_k.index], fontsize=5.8)
        axes[1].invert_yaxis()
        axes[1].set_title(f"Top {self.rf_top} — RF Feature Importance", fontweight="bold")
        axes[1].set_xlabel("Importance Score")

        # Cumulative importance
        cumsum = self.rf_importance_.cumsum() / self.rf_importance_.sum()
        axes[2].plot(range(1, len(cumsum) + 1), cumsum.values,
                     color="#EF5350", lw=2.5)
        axes[2].axvline(self.rf_top, color="#1E88E5", ls="--", lw=2,
                        label=f"Selected = {self.rf_top}")
        axes[2].axhline(0.80, color="grey", ls=":", lw=1.2, label="80%")
        axes[2].axhline(0.95, color="orange", ls=":", lw=1.2, label="95%")
        axes[2].fill_between(range(1, self.rf_top + 1), 0,
                             cumsum.values[: self.rf_top],
                             alpha=0.15, color="#1E88E5")
        axes[2].set_xlabel("Number of Features")
        axes[2].set_ylabel("Cumulative Importance")
        axes[2].set_title("Cumulative Feature Importance", fontweight="bold")
        axes[2].legend(fontsize=8)
        axes[2].grid(alpha=0.3)

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)

    # ──────────────────────────────────────────────────────────────────────────
    def _print_summary(self, n_in: int):
        print("\n" + "=" * 55)
        print("  FEATURE SELECTION SUMMARY")
        print("=" * 55)
        print(f"  Input features       : {n_in}")
        print(f"  After MI (top {self.mi_top:3d})  : {self.mi_top}")
        print(f"  After RF (top {self.rf_top:3d})  : {self.rf_top}  ← FINAL")
        print(f"\n  Top 10 selected features:")
        for i, (feat, score) in enumerate(
            self.rf_importance_.head(10).items(), 1
        ):
            print(f"    {i:2d}. {feat:<30}  {score:.5f}")
        print("=" * 55)
