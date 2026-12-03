
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

PRICE_FILE = ROOT / "data" / "processed" / "market_prices.csv"
SENTIMENT_FILE = ROOT / "data" / "processed" / "daily_korean_sentiment.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "korean_sentiment_price_dataset.csv"

STOCK_TICKERS = {
    "LG전자": "066570.KS",
    "SK하이닉스": "000660.KS",
    "기아": "000270.KS",
    "삼성전자": "005930.KS",
    "현대차": "005380.KS",
}

SENTIMENT_COLUMNS = [
    "total_posts",
    "board_average_sentiment",
    "target_mention_posts",
    "financial_posts",
    "financial_average_sentiment",
    "positive_count",
    "negative_count",
    "mixed_count",
    "neutral_count",
    "financial_target_mentions",
]


def main():
    print("\nKOREAN SENTIMENT-PRICE ALIGNMENT")
    print("=" * 65)

    prices = pd.read_csv(PRICE_FILE)
    sentiment = pd.read_csv(SENTIMENT_FILE)

    prices["trade_date"] = pd.to_datetime(
        prices["trade_date"]
    ).dt.normalize()

    sentiment["trade_date"] = pd.to_datetime(
        sentiment["trade_date"]
    ).dt.normalize()

    # Keep Korean market prices only.
    prices = prices[
        prices["ticker"].str.endswith(".KS")
    ].copy()

    sentiment["ticker"] = sentiment["stockName"].map(
        STOCK_TICKERS
    )

    if sentiment["ticker"].isna().any():
        raise ValueError(
            "Some Korean stock names could not be mapped to tickers."
        )

    # Map each sentiment date to the next available trading date.
    aligned_records = []

    for _, row in sentiment.iterrows():
        ticker = row["ticker"]

        ticker_prices = prices[
            prices["ticker"] == ticker
        ].sort_values("trade_date")

        trading_dates = ticker_prices[
            "trade_date"
        ].to_numpy(dtype="datetime64[ns]")

        sentiment_date = np.datetime64(row["trade_date"])

        next_position = np.searchsorted(
            trading_dates,
            sentiment_date,
            side="right",
        )

        if next_position >= len(trading_dates):
            print(
                "WARNING: No future trading date for",
                ticker,
                row["trade_date"].date(),
            )
            continue

        next_trading_date = pd.Timestamp(
            trading_dates[next_position]
        )

        record = row.to_dict()
        record["sentiment_date"] = row["trade_date"]
        record["trade_date"] = next_trading_date

        aligned_records.append(record)

    aligned = pd.DataFrame(aligned_records)

    if aligned.empty:
        raise ValueError("No sentiment records could be aligned.")

    if aligned.duplicated(["ticker", "trade_date"]).any():
        raise ValueError(
            "Multiple sentiment records mapped to the same stock/date."
        )

    # Join sentiment features to all Korean price records.
    dataset = prices.merge(
        aligned[
            ["ticker", "trade_date", "sentiment_date"]
            + SENTIMENT_COLUMNS
        ],
        on=["ticker", "trade_date"],
        how="left",
    )

    dataset["has_social_data"] = (
        dataset["sentiment_date"].notna().astype(int)
    )

    # Missing counts mean no collected posts for that date.
    count_columns = [
        "total_posts",
        "target_mention_posts",
        "financial_posts",
        "positive_count",
        "negative_count",
        "mixed_count",
        "neutral_count",
        "financial_target_mentions",
    ]

    dataset[count_columns] = dataset[count_columns].fillna(0)

    # Keep sentiment averages as NaN when no social data exists.
    # No collected posts does NOT mean neutral sentiment.

    dataset = dataset.sort_values(
        ["ticker", "trade_date"]
    ).reset_index(drop=True)

    # Create next-session prediction targets.
    grouped = dataset.groupby("ticker", sort=False)

    dataset["next_close"] = grouped["close"].shift(-1)

    dataset["next_return"] = (
        dataset["next_close"] / dataset["close"] - 1
    )

    dataset["next_direction"] = np.where(
        dataset["next_return"].isna(),
        np.nan,
        np.where(dataset["next_return"] > 0, 1, 0),
    )

    dataset.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nALIGNMENT SUMMARY")
    print("-" * 65)

    print("Korean price records:", len(prices))
    print("Daily sentiment records:", len(sentiment))
    print("Successfully aligned records:", len(aligned))
    print(
        "Price rows with social data:",
        int(dataset["has_social_data"].sum()),
    )

    print("\nALIGNED SENTIMENT DATES")
    print("-" * 65)

    print(
        aligned[
            [
                "stockName",
                "sentiment_date",
                "trade_date",
                "financial_posts",
                "financial_average_sentiment",
            ]
        ].to_string(index=False)
    )

    print("\nSENTIMENT COVERAGE BY STOCK")
    print("-" * 65)

    print(
        dataset.groupby("asset_name")["has_social_data"]
        .agg(["count", "sum"])
        .to_string()
    )

    print("\nSAVED TO:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
