from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


def load_raw_data(config: Dict[str, Any]) -> pd.DataFrame:
    """raw housing csv loading and performing a minimal schema validation."""
    dataset_cfg = config["dataset"]
    path = Path(dataset_cfg["path"])
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset has not been found at '{path}'. please download it from {dataset_cfg.get('url')} "
            "and place it in the configured path."
        )

    df = pd.read_csv(path, encoding=dataset_cfg.get("encoding", "utf-8"))
    cols_cfg = config["columns"]
    target_col = cols_cfg["target"]

    required = [target_col, cols_cfg["city"], cols_cfg["district"]]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing necessary columns in dataset: {missing}")

    # a clean target is numeric, finite, positive
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[target_col]).copy()
    df = df[df[target_col] > 0].copy()

    # safely standardize numeric feature types
    for col in cols_cfg.get("numeric_features", []):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    #   standardiz categorical feature types
    for col in cols_cfg.get("categorical_features", []):
        if col in df.columns:
            df[col] = df[col].fillna("UNKNOWN").astype(str).str.strip()

    # Parse date column if exists and properly cvonfigured
    date_col = cols_cfg.get("date")
    if date_col and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    return df.reset_index(drop=True)


def split_train_test(
    df: pd.DataFrame, config: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Split data into train and test sets with leakage prevention."""
    split_cfg = config["split"]
    cols_cfg = config["columns"]
    date_col = cols_cfg.get("date")
    test_size = float(split_cfg.get("test_size", 0.2))
    random_state = int(split_cfg.get("random_state", 42))

    use_time_split = (
        bool(split_cfg.get("use_time_split", True))
        and date_col
        and date_col in df.columns
        and df[date_col].notna().sum() > 0
    )

    if use_time_split:
        df_sorted = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)
        cutoff_idx = int(len(df_sorted) * (1.0 - test_size))
        cutoff_idx = max(1, min(cutoff_idx, len(df_sorted) - 1))
        train_df = df_sorted.iloc[:cutoff_idx].copy()
        test_df = df_sorted.iloc[cutoff_idx:].copy()
        return train_df, test_df, f"time_split (cutoff={test_df[date_col].min().date()})"

    # Fallback: stratify by city when each city has >= 2 rows
    city_col = cols_cfg["city"]
    city_counts = df[city_col].value_counts()
    stratify = df[city_col] if (len(city_counts) > 1 and city_counts.min() >= 2) else None

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    return train_df.copy(), test_df.copy(), "stratified_random_split"