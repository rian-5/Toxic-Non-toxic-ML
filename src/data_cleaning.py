"""
src/data_cleaning.py
--------------------
DataCleaner: handles all raw-data hygiene steps before preprocessing.

Steps performed
---------------
1. Separate features (X) and encoded target (y)
2. Detect and report missing values
3. Drop columns exceeding a missing-value threshold
4. Impute remaining missing values (median by default)
5. Remove exact duplicate rows
6. Keep only numeric feature columns
7. Log a cleaning summary
"""

import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class DataCleaner:
    """
    Clean a raw DataFrame ready for ML.

    Parameters
    ----------
    target_col : str
        Name of the target column.
    positive_class : str
        The class label that should be encoded as 1.
    missing_drop_threshold : float
        Columns with a missing-value fraction above this value are dropped.
        Default 0.50 (50 %).
    impute_strategy : str
        Strategy for imputing remaining NaNs. Supports ``"median"`` (default)
        and ``"mean"``.

    Attributes
    ----------
    label_encoder_ : LabelEncoder
        Fitted encoder; access ``.classes_`` for the label mapping.
    cleaning_log_ : dict
        Summary of every cleaning step (counts, column lists).
    """

    def __init__(
        self,
        target_col: str = "Class",
        positive_class: str = "Toxic",
        missing_drop_threshold: float = 0.50,
        impute_strategy: str = "median",
    ):
        self.target_col = target_col
        self.positive_class = positive_class
        self.missing_drop_threshold = missing_drop_threshold
        self.impute_strategy = impute_strategy

        self.label_encoder_: LabelEncoder | None = None
        self.cleaning_log_: dict = {}

    # ──────────────────────────────────────────────────────────────────────────
    def fit_transform(
        self, df: pd.DataFrame, target_col: str | None = None
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Run all cleaning steps.

        Parameters
        ----------
        df : pd.DataFrame
            Raw DataFrame including the target column.
        target_col : str, optional
            Override the target column name set in ``__init__``.

        Returns
        -------
        X : pd.DataFrame
            Cleaned, numeric feature matrix.
        y : np.ndarray
            Integer-encoded target array (positive class = 1).
        """
        if target_col:
            self.target_col = target_col

        df = df.copy()
        log = {}

        # ── 1. Separate target ────────────────────────────────────────────────
        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found.")

        y_raw = df.pop(self.target_col)
        self.label_encoder_ = LabelEncoder()
        y = self.label_encoder_.fit_transform(y_raw)

        # Ensure positive class is encoded as 1
        classes = list(self.label_encoder_.classes_)
        if self.positive_class in classes and classes.index(self.positive_class) == 0:
            y = 1 - y  # flip

        log["n_samples_raw"] = len(df)
        log["n_features_raw"] = df.shape[1]
        log["class_counts"] = dict(zip(*np.unique(y, return_counts=True)))
        logger.info("Target separated. Classes: %s", log["class_counts"])

        # ── 2. Missing value analysis ──────────────────────────────────────────
        miss_frac = df.isnull().mean()
        miss_total = df.isnull().sum().sum()
        log["missing_total"] = int(miss_total)
        log["missing_cols"] = int((miss_frac > 0).sum())

        # ── 3. Drop high-missing columns ──────────────────────────────────────
        drop_miss = miss_frac[miss_frac > self.missing_drop_threshold].index.tolist()
        df.drop(columns=drop_miss, inplace=True)
        log["dropped_high_missing"] = len(drop_miss)
        if drop_miss:
            logger.info("Dropped %d columns with >%.0f%% missing.",
                        len(drop_miss), self.missing_drop_threshold * 100)

        # ── 4. Impute remaining NaNs ──────────────────────────────────────────
        remaining_na = df.isnull().sum().sum()
        if remaining_na > 0:
            if self.impute_strategy == "median":
                df.fillna(df.median(numeric_only=True), inplace=True)
            else:
                df.fillna(df.mean(numeric_only=True), inplace=True)
            logger.info("Imputed %d NaN values using %s.", remaining_na, self.impute_strategy)
        log["imputed_cells"] = int(remaining_na)

        # ── 5. Remove duplicate rows ──────────────────────────────────────────
        n_before = len(df)
        df.drop_duplicates(inplace=True)
        df.reset_index(drop=True, inplace=True)
        y = y[:len(df)]   # align y after row drops
        n_dups = n_before - len(df)
        log["duplicate_rows_removed"] = n_dups
        if n_dups:
            logger.info("Removed %d duplicate rows.", n_dups)

        # ── 6. Keep only numeric columns ─────────────────────────────────────
        obj_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        df.drop(columns=obj_cols, inplace=True)
        log["non_numeric_dropped"] = len(obj_cols)

        log["n_samples_clean"] = len(df)
        log["n_features_clean"] = df.shape[1]
        self.cleaning_log_ = log

        self._print_summary()
        return df, y

    # ──────────────────────────────────────────────────────────────────────────
    def _print_summary(self):
        log = self.cleaning_log_
        print("=" * 55)
        print("  DATA CLEANING SUMMARY")
        print("=" * 55)
        print(f"  Raw shape        : {log['n_samples_raw']} rows × {log['n_features_raw']} cols")
        print(f"  Missing values   : {log['missing_total']} total  |  {log['missing_cols']} columns affected")
        print(f"  Dropped (>50% NA): {log['dropped_high_missing']} columns")
        print(f"  Imputed          : {log['imputed_cells']} cells  ({self.impute_strategy})")
        print(f"  Duplicates rm    : {log['duplicate_rows_removed']} rows")
        print(f"  Non-numeric rm   : {log['non_numeric_dropped']} columns")
        print(f"  Clean shape      : {log['n_samples_clean']} rows × {log['n_features_clean']} cols")
        print(f"  Class counts     : {log['class_counts']}")
        print("=" * 55)
