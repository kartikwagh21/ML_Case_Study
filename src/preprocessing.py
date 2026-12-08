"""
Preprocessing and leakage-free data splitting utilities for Case Study No. 27.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.data_generation import (
    CATEGORICAL_FEATURES,
    CREDIT_HISTORY_ORDER,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
)


def inspect_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize missing counts and percentages across all feature columns."""
    records = []
    total = len(df)
    for col in FEATURE_COLUMNS:
        missing = int(df[col].isna().sum())
        records.append(
            {
                "attribute": col,
                "missing_count": missing,
                "missing_pct": round((missing / total) * 100.0, 2),
                "non_missing_count": total - missing,
            }
        )
    return pd.DataFrame(records)


def encode_target(series: pd.Series) -> np.ndarray:
    """Encode 'Approved' -> 1 and 'Rejected' -> 0."""
    return (series == "Approved").astype(int).to_numpy()


def build_preprocessor() -> ColumnTransformer:
    """
    Build a scikit-learn ColumnTransformer that:
    - Applies median imputation to numerical attributes (robust to skewed incomes/savings)
    - Applies mode imputation + ordinal encoding ('Poor'=0, 'Fair'=1, 'Good'=2)
      to Credit History
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[["Poor", "Fair", "Good"]],
                    dtype=float,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_transformed_feature_names() -> list[str]:
    """Return exact feature order emitted by build_preprocessor()."""
    return [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]


def split_and_preprocess(
    df: pd.DataFrame,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    Create a stratified 60% train / 20% validation / 20% test split, then fit
    the preprocessing pipeline strictly on X_train to prevent data leakage.
    """
    X = df[FEATURE_COLUMNS].copy()
    y = encode_target(df[TARGET_COLUMN])

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=seed,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,  # 0.25 * 0.80 = 0.20 of full dataset
        stratify=y_train_val,
        random_state=seed,
    )

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)

    feature_names = get_transformed_feature_names()
    num_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    cat_imputer = preprocessor.named_transformers_["cat"].named_steps["imputer"]

    imputation_summary = {
        col: float(val)
        for col, val in zip(NUMERIC_FEATURES, num_imputer.statistics_)
    }
    imputation_summary["credit_history"] = str(cat_imputer.statistics_[0])

    return {
        "X_train_raw": X_train,
        "X_val_raw": X_val,
        "X_test_raw": X_test,
        "X_train_val_raw": X_train_val,
        "X_train": X_train_proc,
        "X_val": X_val_proc,
        "X_test": X_test_proc,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "y_train_val": y_train_val,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "imputation_summary": imputation_summary,
    }


def encode_manual_dataset(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Encode the clean 14-row manual dataset into numerical matrix X and target y."""
    X_df = df[FEATURE_COLUMNS].copy()
    X_df["credit_history"] = X_df["credit_history"].map(CREDIT_HISTORY_ORDER).astype(float)
    ordered_cols = get_transformed_feature_names()
    X = X_df[ordered_cols].to_numpy(dtype=float)
    y = encode_target(df[TARGET_COLUMN])
    return X, y, ordered_cols
