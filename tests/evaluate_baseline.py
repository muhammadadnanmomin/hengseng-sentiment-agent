
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "baseline_predictions.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "per_stock_evaluation.csv"


def calculate_metrics(actual, predicted):
    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    actual_direction = np.asarray(actual) > 0
    predicted_direction = np.asarray(predicted) > 0

    direction_accuracy = (
        actual_direction == predicted_direction
    ).mean() * 100

    return mae, rmse, direction_accuracy


def main():
    print("\nPER-STOCK BASELINE EVALUATION")
    print("=" * 75)

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "ticker",
        "asset_name",
        "next_return",
        "baseline_prediction",
        "model_prediction",
        "gradient_prediction",
        "majority_direction_prediction",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.dropna(
        subset=[
            "next_return",
            "baseline_prediction",
            "model_prediction",
            "gradient_prediction",
            "majority_direction_prediction",
        ]
    ).copy()

    results = []

    for ticker, group in df.groupby("ticker"):

        actual = group["next_return"]

        baseline = group["baseline_prediction"]
        majority = group["majority_direction_prediction"]
        random_forest = group["model_prediction"]
        gradient = group["gradient_prediction"]

        baseline_metrics = calculate_metrics(
            actual, baseline
        )

        majority_metrics = calculate_metrics(
            actual, majority
        )

        rf_metrics = calculate_metrics(
            actual, random_forest
        )

        gradient_metrics = calculate_metrics(
            actual, gradient
        )

        results.append({
            "ticker": ticker,
            "asset": group["asset_name"].iloc[0],
            "test_records": len(group),

            "zero_MAE": baseline_metrics[0],
            "zero_RMSE": baseline_metrics[1],
            "zero_direction_%": baseline_metrics[2],

            "majority_direction_%": majority_metrics[2],

            "RF_MAE": rf_metrics[0],
            "RF_RMSE": rf_metrics[1],
            "RF_direction_%": rf_metrics[2],

            "gradient_MAE": gradient_metrics[0],
            "gradient_RMSE": gradient_metrics[1],
            "gradient_direction_%": gradient_metrics[2],
        })

    result_df = pd.DataFrame(results)

    print("\nPER-STOCK RESULTS")
    print("-" * 75)

    print(result_df.round(4).to_string(index=False))

    print("\nOVERALL RESULT")
    print("-" * 75)

    print("Stocks evaluated:", len(result_df))
    print("Total test records:", result_df["test_records"].sum())

    print(
        "Stocks where Random Forest improves MAE:",
        (
            result_df["RF_MAE"] < result_df["zero_MAE"]
        ).sum()
    )

    print(
        "Stocks where Gradient Boosting improves MAE:",
        (
            result_df["gradient_MAE"] < result_df["zero_MAE"]
        ).sum()
    )

    print(
        "Stocks where Random Forest improves direction:",
        (
            result_df["RF_direction_%"]
            > result_df["zero_direction_%"]
        ).sum()
    )

    print(
        "Stocks where Gradient Boosting improves direction:",
        (
            result_df["gradient_direction_%"]
            > result_df["zero_direction_%"]
        ).sum()
    )

    result_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSaved evaluation to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
