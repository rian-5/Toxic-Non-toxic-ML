"""
src/preprocessing.py
--------------------
Preprocessor: three-stage feature preprocessing pipeline.

Stages
------
1. Zero-variance removal   (VarianceThreshold)
2. High-correlation removal (removes one from each redundant pair)
3. Feature scaling          (StandardScaler by default)

The transformer is sklearn-compatible — it exposes ``fit``,
``transform``, and ``fit_transform`` methods, and stores
``feature_names_out_`` after fitting.
"""

import logging
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

logger = logging.getLogger(__name__)


class Preprocessor(BaseEstimator, TransformerMixin):
    """
    Three-stage preprocessing transformer.

    Parameters
    ----------
    variance_threshold : float
        Minimum variance for a feature to be kept.  Default 0.0.
    correlation_threshold : float
        Features with a pairwise |correlation| above this value will have
        one member of the pair removed.  Default 0.95.
    scaler : str
        One of ``"standard"`` (default), ``"minmax"``, or ``"robust"``.

    Attributes
    ----------
    feature_names_out_ : list[str]
        Names of features that survived all three stages.
    n_features_in_ : int
    n_features_out_ : int
    """

    _SCALERS = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
    }

    def __init__(
        self,
        variance_threshold: float = 0.0,
        correlation_threshold: float = 0.95,
        scaler: str = "standard",
    ):
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        self.scaler = scaler

        self._vt: VarianceThreshold | None = None
        self._high_corr_cols: List[str] = []
        self._scaler_obj = None
        self.feature_names_out_: List[str] = []
        self.n_features_in_: int = 0
        self.n_features_out_: int = 0

    # ──────────────────────────────────────────────────────────────────────────
    def fit(self, X: pd.DataFrame, y=None) -> "Preprocessor":
        self.n_features_in_ = X.shape[1]

        # ── Stage 1: Variance threshold ───────────────────────────────────────
        self._vt = VarianceThreshold(threshold=self.variance_threshold)
        self._vt.fit(X)
        X_vt = pd.DataFrame(
            self._vt.transform(X),
            columns=X.columns[self._vt.get_support()],
        )

        # ── Stage 2: High-correlation removal ────────────────────────────────
        corr_mat  = X_vt.corr().abs()
        upper_tri = corr_mat.where(
            np.triu(np.ones(corr_mat.shape, dtype=bool), k=1)
        )
        self._high_corr_cols = [
            col for col in upper_tri.columns
            if any(upper_tri[col] > self.correlation_threshold)
        ]
        X_nc = X_vt.drop(columns=self._high_corr_cols)

        # ── Stage 3: Scaler ───────────────────────────────────────────────────
        scaler_cls = self._SCALERS.get(self.scaler, StandardScaler)
        self._scaler_obj = scaler_cls()
        self._scaler_obj.fit(X_nc)

        self.feature_names_out_ = X_nc.columns.tolist()
        self.n_features_out_ = len(self.feature_names_out_)
        return self

    # ──────────────────────────────────────────────────────────────────────────
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self._vt is None:
            raise RuntimeError("Call fit() before transform().")

        X_vt = pd.DataFrame(
            self._vt.transform(X),
            columns=X.columns[self._vt.get_support()],
            index=X.index,
        )
        X_nc = X_vt.drop(columns=[c for c in self._high_corr_cols if c in X_vt.columns])
        X_sc = pd.DataFrame(
            self._scaler_obj.transform(X_nc),
            columns=self.feature_names_out_,
            index=X.index,
        )
        return X_sc

    # ──────────────────────────────────────────────────────────────────────────
    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        self.fit(X, y)
        result = self.transform(X)
        self._print_summary(X.shape[1])
        return result

    # ──────────────────────────────────────────────────────────────────────────
    def _print_summary(self, n_in: int):
        n_after_vt  = n_in - (n_in - (self.n_features_out_ + len(self._high_corr_cols)))
        print("\n" + "=" * 55)
        print("  PREPROCESSING SUMMARY")
        print("=" * 55)
        print(f"  Input features          : {n_in}")
        print(f"  After zero-var removal  : {self._vt.get_support().sum()}")
        print(f"  After high-corr removal : {self.n_features_out_}")
        print(f"  Scaler applied          : {self.scaler}")
        print(f"  Output features         : {self.n_features_out_}")
        print(f"  Reduction               : {n_in} → {self.n_features_out_} "
              f"({100*(n_in - self.n_features_out_)/n_in:.1f}% removed)")
        print("=" * 55)
