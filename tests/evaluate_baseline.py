
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "baseline_predictions.csv"


def main():
    print("\nPER-STOCK BASELINE EVALUATION")
    print("=" * 65)

    df = pd.read_csv(INPUT_FILE)

    results = []

    for ticker, group in df.groupby("ticker") if "ticker" in df.columns else []:
        pass

    # The prediction file currently contains asset_name rather than ticker.
    for asset_name, group in df.groupby("asset_name"):

        actual = group["next_return"]
        baseline = group["baseline_prediction"]
        predicted = group["model_prediction"]

        baseline_mae = mean_absolute_error(actual, baseline)
        model_mae = mean_absolute_error(actual, predicted)

        baseline_rmse = np.sqrt(
            mean_squared_error(actual, baseline)
        )

        model_rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        actual_direction = actual > 0
        model_direction = predicted > 0

        baseline_direction = baseline > 0

        baseline_accuracy = (
            actual_direction == baseline_direction
        ).mean() * 100

        model_accuracy = (
            actual_direction == model_direction
        ).mean() * 100

        results.append({
            "asset": asset_name,
            "test_records": len(group),
            "baseline_MAE": baseline_mae,
            "model_MAE": model_mae,
            "baseline_RMSE": baseline_rmse,
            "model_RMSE": model_rmse,
            "baseline_direction_%": baseline_accuracy,
            "model_direction_%": model_accuracy,
        })

    result_df = pd.DataFrame(results)

    print(result_df.round(4).to_string(index=False))

    print("\nOVERALL RESULT")
    print("Stocks evaluated:", len(result_df))

    print(
        "Stocks where Random Forest has lower MAE:",
        (result_df["model_MAE"] < result_df["baseline_MAE"]).sum()
    )

    print(
        "Stocks where Random Forest has better directional accuracy:",
        (
            result_df["model_direction_%"]
            > result_df["baseline_direction_%"]
        ).sum()
    )


if __name__ == "__main__":
    main()
