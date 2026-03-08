"""
src/models.py
-------------
ModelTrainer: trains and cross-validates multiple classifiers.

Key design choices
------------------
- **Stratified K-Fold CV** preserves class proportions in every fold.
- **In-fold minority oversampling** (manual upsampling) prevents data leakage
  that would occur if we oversampled the whole dataset before CV.
- All OOF (out-of-fold) predictions are collected, enabling unbiased
  metrics across the full dataset.

Supported models
----------------
Random Forest, Gradient Boosting, Extra Trees, Logistic Regression, SVM (RBF)
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.utils import resample

logger = logging.getLogger(__name__)


def _balance_upsample(
    X: np.ndarray, y: np.ndarray, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Upsample the minority class inside a single training fold.

    Parameters
    ----------
    X, y : arrays for the training fold.

    Returns
    -------
    X_bal, y_bal : balanced arrays.
    """
    y_s = pd.Series(y)
    majority_idx = y_s[y_s == 0].index
    minority_idx = y_s[y_s == 1].index

    minority_up = resample(
        minority_idx,
        replace=True,
        n_samples=len(majority_idx),
        random_state=random_state,
    )
    bal_idx = majority_idx.tolist() + minority_up.tolist()
    return X[bal_idx], y[bal_idx]


class ModelTrainer:
    """
    Train and cross-validate a suite of classifiers.

    Parameters
    ----------
    cv_folds : int
        Number of stratified CV folds.
    random_state : int
    models : dict, optional
        Custom ``{name: estimator}`` dict.  If None, the default five
        models are used.

    Attributes
    ----------
    results_ : dict
        Per-model aggregated metrics and OOF predictions.
    best_model_name_ : str
        Name of the model with the highest mean ROC-AUC.
    """

    def __init__(
        self,
        cv_folds: int = 5,
        random_state: int = 42,
        models: Optional[Dict] = None,
    ):
        self.cv_folds = cv_folds
        self.random_state = random_state

        self.results_: dict = {}
        self.best_model_name_: str = ""

        self._models = models or self._default_models()

    # ──────────────────────────────────────────────────────────────────────────
    def _default_models(self) -> dict:
        rs = self.random_state
        return {
            "Random Forest": RandomForestClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=2,
                class_weight="balanced", random_state=rs, n_jobs=-1,
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                subsample=0.8, random_state=rs,
            ),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=300, max_depth=7, min_samples_leaf=2,
                class_weight="balanced", random_state=rs, n_jobs=-1,
            ),
            "Logistic Regression": LogisticRegression(
                C=0.05, max_iter=1000, class_weight="balanced", random_state=rs,
            ),
            "SVM (RBF)": SVC(
                C=1.0, kernel="rbf", gamma="scale",
                class_weight="balanced", probability=True, random_state=rs,
            ),
        }

    # ──────────────────────────────────────────────────────────────────────────
    def run(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
    ) -> dict:
        """
        Execute cross-validation for every model.

        Parameters
        ----------
        X : pd.DataFrame  (n_samples × n_features)
        y : np.ndarray    (n_samples,)  integer labels

        Returns
        -------
        results_ : dict  — same as ``self.results_``
        """
        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
        )
        X_np = X.values

        print("\n" + "=" * 60)
        print(f"  MODEL TRAINING  —  {self.cv_folds}-Fold Stratified CV")
        print("=" * 60)

        for model_name, model in self._models.items():
            logger.info("Training: %s", model_name)
            fold_acc, fold_f1, fold_auc = [], [], []
            fold_prec, fold_rec = [], []
            oof_pred  = np.zeros(len(y), dtype=int)
            oof_proba = np.zeros(len(y))

            for train_idx, val_idx in cv.split(X_np, y):
                X_tr, y_tr   = X_np[train_idx], y[train_idx]
                X_val, y_val = X_np[val_idx],   y[val_idx]

                # In-fold oversampling (training split only)
                X_tr_b, y_tr_b = _balance_upsample(
                    X_tr, y_tr, random_state=self.random_state
                )

                model.fit(X_tr_b, y_tr_b)
                y_pred = model.predict(X_val)
                y_prob = model.predict_proba(X_val)[:, 1]

                oof_pred[val_idx]  = y_pred
                oof_proba[val_idx] = y_prob

                fold_acc.append(accuracy_score(y_val, y_pred))
                fold_f1.append(f1_score(y_val, y_pred, zero_division=0))
                fold_prec.append(precision_score(y_val, y_pred, zero_division=0))
                fold_rec.append(recall_score(y_val, y_pred, zero_division=0))
                if len(np.unique(y_val)) > 1:
                    fold_auc.append(roc_auc_score(y_val, y_prob))

            self.results_[model_name] = {
                "acc"       : np.mean(fold_acc),
                "acc_std"   : np.std(fold_acc),
                "f1"        : np.mean(fold_f1),
                "f1_std"    : np.std(fold_f1),
                "auc"       : float(np.nanmean(fold_auc)),
                "auc_std"   : float(np.nanstd(fold_auc)),
                "precision" : np.mean(fold_prec),
                "recall"    : np.mean(fold_rec),
                "oof_pred"  : oof_pred.copy(),
                "oof_proba" : oof_proba.copy(),
            }

            r = self.results_[model_name]
            print(f"\n  {model_name}")
            print(f"    Accuracy  : {r['acc']:.4f} ± {r['acc_std']:.4f}")
            print(f"    F1 Score  : {r['f1']:.4f} ± {r['f1_std']:.4f}")
            print(f"    ROC-AUC   : {r['auc']:.4f} ± {r['auc_std']:.4f}")
            print(f"    Precision : {r['precision']:.4f}   Recall: {r['recall']:.4f}")

        self.best_model_name_ = max(
            self.results_, key=lambda k: self.results_[k]["auc"]
        )
        print(f"\n  ★  Best model by AUC: {self.best_model_name_} "
              f"(AUC = {self.results_[self.best_model_name_]['auc']:.4f})")
        print("=" * 60)

        return self.results_

    # ──────────────────────────────────────────────────────────────────────────
    def print_summary(self, results: Optional[dict] = None):
        """Print a formatted results table."""
        r = results or self.results_
        print("\n" + "=" * 66)
        print("  RESULTS SUMMARY")
        print("=" * 66)
        hdr = f"  {'Model':<22} {'Accuracy':>14} {'F1 Score':>14} {'ROC-AUC':>14}"
        print(hdr)
        print("  " + "─" * 62)
        for m, vals in r.items():
            star = " ★" if m == self.best_model_name_ else ""
            print(
                f"  {m:<22} "
                f"{vals['acc']:.4f}±{vals['acc_std']:.3f}  "
                f"{vals['f1']:.4f}±{vals['f1_std']:.3f}  "
                f"{vals['auc']:.4f}±{vals['auc_std']:.3f}{star}"
            )
        print("=" * 66)

    # ──────────────────────────────────────────────────────────────────────────
    def to_dataframe(self) -> pd.DataFrame:
        """Return results as a tidy DataFrame."""
        rows = []
        for name, r in self.results_.items():
            rows.append({
                "Model"    : name,
                "Accuracy" : r["acc"],
                "Acc_Std"  : r["acc_std"],
                "F1"       : r["f1"],
                "F1_Std"   : r["f1_std"],
                "AUC"      : r["auc"],
                "AUC_Std"  : r["auc_std"],
                "Precision": r["precision"],
                "Recall"   : r["recall"],
            })
        return pd.DataFrame(rows).set_index("Model")
