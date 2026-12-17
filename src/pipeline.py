from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import yaml

from src.data_loader import load_raw_data, split_train_test
from src.evaluate import (
    compute_district_errors,
    compute_metrics,
    plot_actual_vs_predicted,
    plot_model_comparison,
    plot_top_district_errors,
)
from src.features import DistrictFeatureBuilder
from src.models import build_models


def run_pipeline(config_path: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    metrics_dir = Path(config["output"]["metrics_dir"])
    figures_dir = Path(config["output"]["figures_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw_data(config)
    train_df, test_df, split_desc = split_train_test(df, config)
    print(f"Loaded {len(df)} rows | Split: {split_desc} (train={len(train_df)}, test={len(test_df)})")

    feat_builder = DistrictFeatureBuilder(config).fit(train_df)
    X_train, y_train = feat_builder.transform(train_df)
    X_test, y_test = feat_builder.transform(test_df)

    # Naive baseline: predict district median learned strictly from training set
    baseline_pred = X_test["district_median_price"].to_numpy()
    baseline_metrics = compute_metrics(y_test.to_numpy(), baseline_pred)
    rows = [{"model": "baseline_district_median", **baseline_metrics, "train_time_s": 0.0}]
    predictions = {"baseline_district_median": baseline_pred}

    models = build_models(X_train, random_state=int(config["split"].get("random_state", 42)))
    for name, pipeline in models.items():
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        preds = pipeline.predict(X_test)
        m = compute_metrics(y_test.to_numpy(), preds)
        rows.append({"model": name, **m, "train_time_s": round(elapsed, 3)})
        predictions[name] = preds

    results_df = pd.DataFrame(rows).sort_values("rmse", ascending=True).reset_index(drop=True)
    best_model = str(results_df.iloc[0]["model"])

    print("\n=== Model Evaluation Summary (Test Set) ===")
    print(results_df.to_string(index=False))

    # Save tables & metadata
    results_df.to_csv(metrics_dir / "model_metrics.csv", index=False)
    district_errors = compute_district_errors(
        meta_df=test_df,
        y_true=y_test,
        y_pred=predictions[best_model],
        city_col=config["columns"]["city"],
        district_col=config["columns"]["district"],
    )
    district_errors.to_csv(metrics_dir / "district_errors.csv", index=False)

    summary_json = {
        "dataset_url": config["dataset"].get("url"),
        "split_strategy": split_desc,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "best_model": best_model,
    }
    (metrics_dir / "run_summary.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )

    # Generate figures
    plot_model_comparison(results_df, figures_dir / "model_comparison.png")
    plot_actual_vs_predicted(
        y_test.to_numpy(),
        predictions[best_model],
        best_model,
        figures_dir / "actual_vs_predicted.png",
    )
    plot_top_district_errors(
        district_errors,
        city_col=config["columns"]["city"],
        district_col=config["columns"]["district"],
        out_path=figures_dir / "top_district_errors.png",
    )
    print(f"\nSaved metrics to '{metrics_dir}' and figures to '{figures_dir}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="German Metro Housing & Rental Forecast Pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML configuration file")
    args = parser.parse_args()
    run_pipeline(args.config)