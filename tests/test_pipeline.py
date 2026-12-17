from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loader import split_train_test
from src.evaluate import compute_metrics
from src.features import DistrictFeatureBuilder


def _sample_config() -> dict:
    return {
        "dataset": {"path": "unused.csv", "url": "https://example.com"},
        "columns": {
            "target": "price_per_sqm",
            "city": "city",
            "district": "district",
            "date": "year_month",
            "numeric_features": ["living_space_sqm", "num_rooms"],
            "categorical_features": ["city", "district"],
        },
        "split": {"test_size": 0.25, "random_state": 42, "use_time_split": True},
        "output": {"metrics_dir": "data/processed", "figures_dir": "outputs/figures"},
    }


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "year_month": pd.date_range("2023-01-01", periods=12, freq="MS"),
            "city": ["Berlin"] * 6 + ["Munich"] * 6,
            "district": ["Mitte", "Neukoelln"] * 6,
            "living_space_sqm": [55, 70, 62, 80, 48, 90, 60, 75, 50, 85, 65, 95],
            "num_rooms": [2, 3, 2, 3, 1, 4, 2, 3, 2, 3, 2, 4],
            "price_per_sqm": [16.5, 13.0, 17.2, 13.5, 18.0, 14.2, 22.0, 20.1, 23.0, 21.0, 22.5, 21.5],
        }
    )


def test_time_split_has_no_future_leakage() -> None:
    cfg = _sample_config()
    df = _sample_df()
    train_df, test_df, desc = split_train_test(df, cfg)
    assert "time_split" in desc
    assert train_df["year_month"].max() < test_df["year_month"].min()
    assert len(train_df) + len(test_df) == len(df)


def test_feature_builder_handles_unseen_district() -> None:
    cfg = _sample_config()
    df = _sample_df()
    train_df = df.iloc[:8].copy()
    test_df = df.iloc[8:].copy()
    test_df.loc[test_df.index[0], "district"] = "BrandNewDistrict"

    builder = DistrictFeatureBuilder(cfg).fit(train_df)
    X_train, y_train = builder.transform(train_df)
    X_test, y_test = builder.transform(test_df)

    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert X_test["district_median_price"].notna().all()


def test_compute_metrics_finite() -> None:
    y_true = np.array([15.0, 18.0, 21.0])
    y_pred = np.array([14.5, 18.5, 20.0])
    metrics = compute_metrics(y_true, y_pred)
    assert all(np.isfinite(v) for v in metrics.values())
    assert metrics["mae"] >= 0.0
    assert metrics["rmse"] >= metrics["mae"]