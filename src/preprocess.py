"""Preprocessing utilities using sklearn pipelines."""

from typing import Iterable, List, Sequence, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def get_feature_columns(
    df: pd.DataFrame, target_columns: Iterable[str] = ("quality", "high_quality")
) -> Tuple[List[str], List[str]]:
    """Auto-detect numeric and categorical features, excluding target columns."""
    feature_cols: Sequence[str] = [
        col for col in df.columns if col not in set(target_columns)
    ]

    # wine_type is the only categorical feature
    numeric_features: List[str] = [
        col
        for col in feature_cols
        if pd.api.types.is_numeric_dtype(df[col]) and col != "wine_type"
    ]
    categorical_features: List[str] = [
        col for col in feature_cols if col not in numeric_features
    ]

    return numeric_features, categorical_features


def build_preprocessor(
    numeric_features: Sequence[str], categorical_features: Sequence[str]
) -> ColumnTransformer:
    """Build sklearn pipeline with standard scaling and one-hot encoding."""
    numeric_pipeline = Pipeline(
        steps=[("scaler", StandardScaler())]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(numeric_features)),
            ("categorical", categorical_pipeline, list(categorical_features)),
        ]
    )

    return preprocessor
