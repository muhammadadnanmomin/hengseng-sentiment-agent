
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "combined_market_sentiment.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "baseline_predictions.csv"

RANDOM_STATE = 42


def create_features(df):
    """Create features using only information available by that day's close."""

    df = df.sort_values(
        ["ticker", "trade_date"]
    ).copy()

    grouped = df.groupby("ticker", group_keys=False)

    # Daily historical return.
    df["daily_return"] = grouped["close"].pct_change()

    # Previous session returns.
    df["lag_return_1"] = grouped["daily_return"].shift(1)
    df["lag_return_2"] = grouped["daily_return"].shift(2)

    # Rolling historical returns.
    df["rolling_mean_5"] = grouped["daily_return"].transform(
        lambda x: x.rolling(5).mean()
    )

    df["rolling_mean_10"] = grouped["daily_return"].transform(
        lambda x: x.rolling(10).mean()
    )

    df["rolling_volatility_5"] = grouped["daily_return"].transform(
        lambda x: x.rolling(5).std()
    )

    # Today's trading range.
    df["daily_range"] = (
        (df["high"] - df["low"]) / df["close"]
    )

    # Today's volume change.
    df["volume_change"] = grouped["volume"].pct_change()

    # Today's close relative to recent average prices.
    df["close_vs_sma_5"] = (
        df["close"]
        / grouped["close"].transform(
            lambda x: x.rolling(5).mean()
        ) - 1
    )

    df["close_vs_sma_10"] = (
        df["close"]
        / grouped["close"].transform(
            lambda x: x.rolling(10).mean()
        ) - 1
    )

    # Replace infinite values with NaN.
    df = df.replace([np.inf, -np.inf], np.nan)

    return df


def calculate_metrics(actual, predicted):
    """Calculate regression and directional evaluation metrics."""

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    actual_direction = np.asarray(actual) > 0
    predicted_direction = np.asarray(predicted) > 0

    direction_accuracy = np.mean(
        actual_direction == predicted_direction
    )

    return mae, rmse, direction_accuracy


def main():

    print("\nNEXT-DAY STOCK RETURN BASELINE")
    print("=" * 55)

    # Load combined market and sentiment dataset.
    df = pd.read_csv(INPUT_FILE)

    df["trade_date"] = pd.to_datetime(df["trade_date"])

    # Create historical features.
    df = create_features(df)

    feature_columns = [
        "ticker",
        "daily_return",
        "lag_return_1",
        "lag_return_2",
        "rolling_mean_5",
        "rolling_mean_10",
        "rolling_volatility_5",
        "daily_range",
        "volume_change",
        "close_vs_sma_5",
        "close_vs_sma_10",
    ]

    # Remove rows containing invalid feature or target values.
    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.dropna(
        subset=feature_columns + ["next_return"]
    ).copy()

    # Encode ticker as categorical numerical features.
    df = pd.get_dummies(
        df,
        columns=["ticker"],
        dtype=int
    )

    ticker_columns = [
        column for column in df.columns
        if column.startswith("ticker_")
    ]

    feature_columns = [
        column for column in feature_columns
        if column != "ticker"
    ] + ticker_columns

    # Chronological split: earlier dates for training, later dates for testing.
    dates = sorted(df["trade_date"].unique())

    split_index = int(len(dates) * 0.80)
    test_start_date = dates[split_index]

    train = df[
        df["trade_date"] < test_start_date
    ].copy()

    test = df[
        df["trade_date"] >= test_start_date
    ].copy()

    X_train = train[feature_columns]
    y_train = train["next_return"]

    X_test = test[feature_columns]
    y_test = test["next_return"]

    print("\nDATA SPLIT")
    print("-" * 55)

    print("Training records:", len(train))
    print("Testing records:", len(test))
    print("Training ends:", train["trade_date"].max().date())
    print("Testing starts:", test["trade_date"].min().date())

    # --------------------------------------------------
    # BASELINE 1: ZERO-RETURN BASELINE
    # --------------------------------------------------

    baseline_predictions = np.zeros(len(test))

    # --------------------------------------------------
    # BASELINE 2: MAJORITY-DIRECTION BASELINE
    # --------------------------------------------------

    training_up_ratio = (y_train > 0).mean()

    majority_direction = int(training_up_ratio > 0.5)

    majority_predictions = np.full(
        len(test),
        majority_direction
    )

    majority_actual_direction = (
        y_test > 0
    ).astype(int)

    majority_accuracy = np.mean(
        majority_actual_direction == majority_predictions
    )

    print("\nTRAINING DIRECTION DISTRIBUTION")
    print("-" * 55)

    print(f"Up days: {training_up_ratio * 100:.2f}%")

    print(
        "Majority direction:",
        "UP" if majority_direction else "DOWN"
    )

    # --------------------------------------------------
    # MODEL 1: RANDOM FOREST
    # --------------------------------------------------

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # --------------------------------------------------
    # MODEL 2: HIST GRADIENT BOOSTING
    # --------------------------------------------------

    gradient_model = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=RANDOM_STATE
    )

    gradient_model.fit(X_train, y_train)

    gradient_predictions = gradient_model.predict(X_test)

    # --------------------------------------------------
    # MODEL EVALUATION
    # --------------------------------------------------

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    model_metrics = calculate_metrics(
        y_test,
        predictions
    )

    gradient_metrics = calculate_metrics(
        y_test,
        gradient_predictions
    )

    print("\nMODEL EVALUATION")
    print("=" * 55)

    print("\nZero-return baseline:")
    print(f"MAE: {baseline_metrics[0]:.6f}")
    print(f"RMSE: {baseline_metrics[1]:.6f}")
    print(
        f"Directional accuracy: "
        f"{baseline_metrics[2] * 100:.2f}%"
    )

    print("\nMajority-direction baseline:")
    print(
        f"Directional accuracy: "
        f"{majority_accuracy * 100:.2f}%"
    )

    print("\nRandom Forest:")
    print(f"MAE: {model_metrics[0]:.6f}")
    print(f"RMSE: {model_metrics[1]:.6f}")
    print(
        f"Directional accuracy: "
        f"{model_metrics[2] * 100:.2f}%"
    )

    print("\nHist Gradient Boosting:")
    print(f"MAE: {gradient_metrics[0]:.6f}")
    print(f"RMSE: {gradient_metrics[1]:.6f}")
    print(
        f"Directional accuracy: "
        f"{gradient_metrics[2] * 100:.2f}%"
    )

    # --------------------------------------------------
    # SAVE TEST PREDICTIONS
    # --------------------------------------------------

    results = test[
    [
        "trade_date",
        "asset_name",
        "exchange",
        "close",
        "next_return",
    ]
    ].copy()

    # Restore ticker from the encoded ticker columns.
    results["ticker"] = test[ticker_columns].idxmax(axis=1)

    results["ticker"] = (
    results["ticker"]
    .str.replace("ticker_", "", regex=False)
    )

    results["baseline_prediction"] = baseline_predictions

    results["model_prediction"] = predictions

    results["gradient_prediction"] = gradient_predictions

    results["actual_direction"] = (
        results["next_return"] > 0
    ).astype(int)

    results["predicted_direction"] = (
        results["model_prediction"] > 0
    ).astype(int)

    results["gradient_direction"] = (
        results["gradient_prediction"] > 0
    ).astype(int)

    results["majority_direction_prediction"] = majority_direction

    results.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------------

    importance = pd.Series(
        model.feature_importances_,
        index=feature_columns
    ).sort_values(ascending=False)

    print("\nTOP 10 IMPORTANT FEATURES")
    print("-" * 55)

    print(
        importance.head(10).to_string()
    )

    print("\nSAVED PREDICTIONS TO:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
