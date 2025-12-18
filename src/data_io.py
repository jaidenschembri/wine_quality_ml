"""Data loading and inspection utilities for the wine dataset."""

import logging
from typing import Any, Dict, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
import config

logger = logging.getLogger(__name__)


def load_raw_data() -> pd.DataFrame:
    """Load raw red and white wine data with a wine_type label."""

    red_path = config.RAW_DATA_DIR / "winequality-red.csv"
    white_path = config.RAW_DATA_DIR / "winequality-white.csv"

    red_df = pd.read_csv(red_path, sep=";")
    red_df["wine_type"] = "red"

    white_df = pd.read_csv(white_path, sep=";")
    white_df["wine_type"] = "white"

    combined_df = pd.concat([red_df, white_df], axis=0, ignore_index=True)
    return combined_df


def derive_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    """Threshold quality at 7 to create binary classification target."""
    df_copy = df.copy()
    df_copy["high_quality"] = (df_copy["quality"] >= 7).astype(int)

    class_counts = df_copy["high_quality"].value_counts().to_dict()
    logger.info(f"Binary target class counts: {class_counts}")

    return df_copy


def train_val_split(
    df: pd.DataFrame, test_size: float = 0.2, target: str = "quality"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=config.RANDOM_SEED
    )
    return X_train, X_val, y_train, y_val


def inspect_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize schema details for reporting."""

    if "quality" not in df.columns:
        raise ValueError("DataFrame must contain 'quality' column for target.")

    schema_report: Dict[str, Any] = {
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "unique_values": {
            col: int(df[col].nunique(dropna=False)) for col in df.columns
        },
        "target_distribution": {
            int(label): int(count)
            for label, count in df["quality"].value_counts(sort=False, dropna=False)
            .sort_index()
            .items()
        },
    }
    return schema_report
