
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "processed" / "per_stock_evaluation.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "model_comparison_summary.csv"


def main():
    df = pd.read_csv(INPUT_FILE)

    print("\nMODEL COMPARISON REPORT")
    print("=" * 65)

    print("Stocks evaluated:", len(df))
    print("Total test records:", df["test_records"].sum())

    print("\nMODEL PERFORMANCE")

    summary = pd.DataFrame([
        {
            "model": "Zero-return baseline",
            "average_MAE": df["zero_MAE"].mean(),
            "average_RMSE": df["zero_RMSE"].mean(),
            "average_direction_accuracy": df["zero_direction_%"].mean(),
        },
        {
            "model": "Random Forest",
            "average_MAE": df["RF_MAE"].mean(),
            "average_RMSE": df["RF_RMSE"].mean(),
            "average_direction_accuracy": df["RF_direction_%"].mean(),
        },
        {
            "model": "Gradient Boosting",
            "average_MAE": df["gradient_MAE"].mean(),
            "average_RMSE": df["gradient_RMSE"].mean(),
            "average_direction_accuracy": df["gradient_direction_%"].mean(),
        },
    ])

    print(summary.round(4).to_string(index=False))

    print("\nSTOCKS WITH BEST RANDOM FOREST DIRECTIONAL ACCURACY")

    print(
        df.sort_values(
            "RF_direction_%",
            ascending=False
        )[
            ["ticker", "asset", "RF_direction_%", "RF_MAE"]
        ].head(5).round(4).to_string(index=False)
    )

    print("\nSTOCKS WITH BEST GRADIENT BOOSTING DIRECTIONAL ACCURACY")

    print(
        df.sort_values(
            "gradient_direction_%",
            ascending=False
        )[
            ["ticker", "asset", "gradient_direction_%", "gradient_MAE"]
        ].head(5).round(4).to_string(index=False)
    )

    print("\nCONCLUSION")

    print(
        "Random Forest improves MAE over zero baseline:",
        int((df["RF_MAE"] < df["zero_MAE"]).sum()),
        "of",
        len(df)
    )

    print(
        "Gradient Boosting improves MAE over zero baseline:",
        int((df["gradient_MAE"] < df["zero_MAE"]).sum()),
        "of",
        len(df)
    )

    print(
        "This experiment does not demonstrate that either trained "
        "model improves on the zero-return baseline."
    )

    summary.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
