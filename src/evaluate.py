from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def compute_district_errors(
    meta_df: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    city_col: str,
    district_col: str,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            city_col: meta_df[city_col].values,
            district_col: meta_df[district_col].values,
            "actual": y_true.values,
            "predicted": y_pred,
        }
    )
    df["abs_error"] = (df["actual"] - df["predicted"]).abs()
    df["sq_error"] = (df["actual"] - df["predicted"]) ** 2

    grouped = (
        df.groupby([city_col, district_col], as_index=False)
        .agg(
            n_samples=("actual", "count"),
            mean_actual=("actual", "mean"),
            mean_predicted=("predicted", "mean"),
            mae=("abs_error", "mean"),
            rmse=("sq_error", lambda s: float(np.sqrt(s.mean()))),
        )
        .sort_values("mae", ascending=False)
        .reset_index(drop=True)
    )
    return grouped


def plot_model_comparison(results_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    axes[0].bar(results_df["model"], results_df["mae"], color="#2E5EAA")
    axes[0].set_title("Model Comparison — MAE (Lower is Better)")
    axes[0].set_ylabel("MAE")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(results_df["model"], results_df["rmse"], color="#4B8B7B")
    axes[1].set_title("Model Comparison — RMSE (Lower is Better)")
    axes[1].set_ylabel("RMSE")
    axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_actual_vs_predicted(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str, out_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(y_true, y_pred, alpha=0.45, s=18, color="#2E5EAA", edgecolors="none")

    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#C0392B", linewidth=1.5)

    ax.set_title(f"Actual vs. Predicted ({model_name})")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_top_district_errors(
    district_df: pd.DataFrame,
    city_col: str,
    district_col: str,
    out_path: Path,
    top_n: int = 12,
) -> None:
    subset = district_df.head(top_n).copy().iloc[::-1]
    labels = subset[city_col].astype(str) + " — " + subset[district_col].astype(str)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(labels, subset["mae"], color="#D97706")
    ax.set_title(f"Top {len(subset)} Districts by Prediction MAE")
    ax.set_xlabel("Mean Absolute Error (MAE)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)