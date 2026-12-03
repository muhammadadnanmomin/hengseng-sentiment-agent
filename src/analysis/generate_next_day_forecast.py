from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "combined_market_sentiment.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "next_day_forecast.csv"

RANDOM_STATE = 42


def create_features(df):
    df = df.sort_values(["ticker", "trade_date"]).copy()
    grouped = df.groupby("ticker", group_keys=False)

    df["daily_return"] = grouped["close"].pct_change()
    df["lag_return_1"] = grouped["daily_return"].shift(1)
    df["lag_return_2"] = grouped["daily_return"].shift(2)

    df["rolling_mean_5"] = grouped["daily_return"].transform(
        lambda x: x.rolling(5).mean()
    )
    df["rolling_mean_10"] = grouped["daily_return"].transform(
        lambda x: x.rolling(10).mean()
    )
    df["rolling_volatility_5"] = grouped["daily_return"].transform(
        lambda x: x.rolling(5).std()
    )

    df["daily_range"] = (df["high"] - df["low"]) / df["close"]
    df["volume_change"] = grouped["volume"].pct_change()

    df["close_vs_sma_5"] = (
        df["close"]
        / grouped["close"].transform(lambda x: x.rolling(5).mean())
        - 1
    )

    df["close_vs_sma_10"] = (
        df["close"]
        / grouped["close"].transform(lambda x: x.rolling(10).mean())
        - 1
    )

    return df.replace([np.inf, -np.inf], np.nan)


def main():
    print("\nNEXT-TRADING-SESSION FORECAST")
    print("=" * 65)

    df = pd.read_csv(INPUT_FILE)
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    df = create_features(df)

    numeric_features = [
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

    # Preserve the original ticker before one-hot encoding.
    latest = (
        df.sort_values("trade_date")
        .groupby("ticker", group_keys=False)
        .tail(1)
        .copy()
    )

    # Training uses historical rows with known next-day returns.
    training = df.dropna(
        subset=numeric_features + ["next_return"]
    ).copy()

    # Fit the ticker encoding on the complete known ticker universe.
    encoded = pd.get_dummies(
        df,
        columns=["ticker"],
        dtype=int,
    )

    ticker_columns = sorted(
        column for column in encoded.columns
        if column.startswith("ticker_")
    )

    feature_columns = numeric_features + ticker_columns

    # Recreate the same encoded feature table for historical training.
    training_encoded = encoded.loc[training.index].copy()

    # The latest records also need the same ticker columns.
    latest_encoded = encoded.loc[latest.index].copy()

    training_encoded = training_encoded.dropna(
        subset=feature_columns + ["next_return"]
    )

    latest_encoded = latest_encoded.dropna(
        subset=feature_columns
    )

    if training_encoded.empty:
        raise ValueError("No valid historical training records.")

    if latest_encoded.empty:
        raise ValueError("No valid latest records for forecasting.")

    X_train = training_encoded[feature_columns]
    y_train = training_encoded["next_return"]

    X_latest = latest_encoded[feature_columns]

    print("Historical training records:", len(training_encoded))
    print("Assets available for forecasting:", len(latest_encoded))
    print("Training data ends:", training_encoded["trade_date"].max().date())
    print("Latest market data:", latest["trade_date"].max().date())

    random_forest = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    random_forest.fit(X_train, y_train)
    rf_returns = random_forest.predict(X_latest)

    gradient_model = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )

    gradient_model.fit(X_train, y_train)
    gradient_returns = gradient_model.predict(X_latest)

    # Use the original ticker identifiers, not the dummy columns.
    # Get descriptive columns from the original data because
    # get_dummies() removes the original ticker column.
    results = latest.loc[
        latest_encoded.index,
        ["ticker", "asset_name", "exchange", "trade_date", "close"]
    ].copy()

    results = results.rename(
        columns={
            "trade_date": "price_as_of",
            "close": "latest_close",
        }
    )

    results["random_forest_predicted_return_pct"] = rf_returns * 100
    results["random_forest_predicted_price"] = (
        results["latest_close"] * (1 + rf_returns)
    )

    results["gradient_boosting_predicted_return_pct"] = (
        gradient_returns * 100
    )
    results["gradient_boosting_predicted_price"] = (
        results["latest_close"] * (1 + gradient_returns)
    )

    results["zero_return_baseline_pct"] = 0.0
    results["zero_return_baseline_price"] = results["latest_close"]

    results["random_forest_direction"] = np.where(
        rf_returns > 0, "UP",
        np.where(rf_returns < 0, "DOWN", "FLAT")
    )

    results["gradient_boosting_direction"] = np.where(
        gradient_returns > 0, "UP",
        np.where(gradient_returns < 0, "DOWN", "FLAT")
    )

    results["forecast_horizon"] = "Next available trading session"
    results["model_type"] = "Price-only; sentiment not used"
    results["forecast_status"] = (
        "Experimental; not a validated trading signal"
    )

    results = results.sort_values("ticker").reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nFORECAST RESULTS")
    print("-" * 65)

    display_columns = [
        "ticker",
        "latest_close",
        "random_forest_predicted_price",
        "gradient_boosting_predicted_price",
        "zero_return_baseline_price",
        "random_forest_direction",
        "gradient_boosting_direction",
    ]

    print(
        results[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:,.4f}",
        )
    )

    print("\nSaved forecast to:", OUTPUT_FILE)
    print("\nForecast generation completed.")


if __name__ == "__main__":
    main()
