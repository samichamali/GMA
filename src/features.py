from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


class DistrictFeatureBuilder:
    """Builds leak-free district-level baseline and time features fit on training data only."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        cols_cfg = config["columns"]
        self.target_col: str = cols_cfg["target"]
        self.city_col: str = cols_cfg["city"]
        self.district_col: str = cols_cfg["district"]
        self.date_col: str | None = cols_cfg.get("date")
        self.numeric_cols: List[str] = list(cols_cfg.get("numeric_features", []))
        self.categorical_cols: List[str] = list(cols_cfg.get("categorical_features", []))

        self.global_median_: float = 0.0
        self.city_stats_: pd.DataFrame | None = None
        self.district_stats_: pd.DataFrame | None = None

    def fit(self, train_df: pd.DataFrame) -> "DistrictFeatureBuilder":
        y = train_df[self.target_col]
        self.global_median_ = float(y.median())

        self.city_stats_ = (
            train_df.groupby(self.city_col)[self.target_col]
            .agg(city_median_price="median", city_mean_price="mean")
            .reset_index()
        )

        group_cols = list(dict.fromkeys([self.city_col, self.district_col]))
        self.district_stats_ = (
            train_df.groupby(group_cols)[self.target_col]
            .agg(
                district_median_price="median",
                district_std_price="std",
                district_train_count="count",
            )
            .reset_index()
        )
        self.district_stats_["district_std_price"] = (
            self.district_stats_["district_std_price"].fillna(0.0)
        )
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        if self.city_stats_ is None or self.district_stats_ is None:
            raise RuntimeError("DistrictFeatureBuilder must be fit() before transform().")

        out = df.copy()
        y = out[self.target_col].copy()

        # Merge city & district aggregates computed on train only
        group_cols = list(dict.fromkeys([self.city_col, self.district_col]))
        out = out.merge(self.city_stats_, on=self.city_col, how="left")
        out = out.merge(self.district_stats_, on=group_cols, how="left")

        # Fallback hierarchy for unseen districts / cities at test time
        out["city_median_price"] = out["city_median_price"].fillna(self.global_median_)
        out["city_mean_price"] = out["city_mean_price"].fillna(self.global_median_)
        out["district_median_price"] = out["district_median_price"].fillna(
            out["city_median_price"]
        )
        out["district_std_price"] = out["district_std_price"].fillna(0.0)
        out["district_train_count"] = out["district_train_count"].fillna(0.0)

        # Relative premium of district vs. metropolitan average
        out["district_to_city_ratio"] = np.where(
            out["city_median_price"] > 0,
            out["district_median_price"] / out["city_median_price"],
            1.0,
        )

        # Extract calendar features if date column is present
        derived_numeric = [
            "city_median_price",
            "district_median_price",
            "district_std_price",
            "district_train_count",
            "district_to_city_ratio",
        ]
        if self.date_col and self.date_col in out.columns:
            dt = pd.to_datetime(out[self.date_col], errors="coerce")
            out["year"] = dt.dt.year
            out["month"] = dt.dt.month
            derived_numeric.extend(["year", "month"])

        existing_num = [c for c in self.numeric_cols if c in out.columns]
        existing_cat = [c for c in self.categorical_cols if c in out.columns]

        feature_cols = existing_num + derived_numeric + existing_cat
        X = out[feature_cols].copy()
        return X, y