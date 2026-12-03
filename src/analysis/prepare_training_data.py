
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

PRICE_FILE = ROOT / "data" / "processed" / "market_prices.csv"
NEWS_FILE = ROOT / "data" / "processed" / "daily_news_sentiment.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "combined_market_sentiment.csv"


NEWS_FEATURES = [
    "average_sentiment",
    "positive_count",
    "negative_count",
    "mixed_count",
    "neutral_count",
    "total_articles",
    "unique_sources",
]


def main():
    print("\nPREPARING PRICE AND SENTIMENT DATA")
    print("=" * 55)

    prices = pd.read_csv(PRICE_FILE)
    news = pd.read_csv(NEWS_FILE)

    prices["trade_date"] = pd.to_datetime(
        prices["trade_date"], errors="raise"
    ).dt.normalize()

    news["trade_date"] = pd.to_datetime(
        news["trade_date"], errors="raise"
    ).dt.normalize()

    prices = prices.sort_values(
        ["ticker", "trade_date"]
    ).reset_index(drop=True)

    if prices.duplicated(["ticker", "trade_date"]).any():
        raise ValueError("Duplicate ticker/trade_date records in prices.")

    if news.duplicated(["ticker", "trade_date"]).any():
        raise ValueError("Duplicate ticker/trade_date records in news.")

    mapped_news = []

    for ticker, ticker_news in news.groupby("ticker"):
        ticker_prices = prices[
            prices["ticker"] == ticker
        ].sort_values("trade_date")

        if ticker_prices.empty:
            print(f"Warning: No price data for {ticker}")
            continue

        trading_dates = pd.DatetimeIndex(ticker_prices["trade_date"])

        for _, row in ticker_news.iterrows():
            next_index = trading_dates.searchsorted(
                row["trade_date"], side="right"
            )

            if next_index >= len(trading_dates):
                print(
                    f"Skipped {ticker} news from "
                    f"{row['trade_date'].date()}: "
                    "no later trading session."
                )
                continue

            mapped_row = row.copy()
            mapped_row["trade_date"] = trading_dates[next_index]
            mapped_news.append(mapped_row)

    if mapped_news:
        mapped_news_df = pd.DataFrame(mapped_news)

        session_news = (
            mapped_news_df.groupby(
                ["ticker", "trade_date"],
                as_index=False
            )
            .agg(
                average_sentiment=("average_sentiment", "mean"),
                positive_count=("positive_count", "sum"),
                negative_count=("negative_count", "sum"),
                mixed_count=("mixed_count", "sum"),
                neutral_count=("neutral_count", "sum"),
                total_articles=("total_articles", "sum"),
                source_count_sum=("unique_sources", "sum"),
            )
        )

        session_news["has_news"] = 1

        # Retain the original feature name for compatibility.
        # This is a sum, not a distinct-source count.
        session_news["unique_sources"] = session_news[
            "source_count_sum"
        ]

    else:
        session_news = pd.DataFrame(
            columns=[
                "ticker", "trade_date",
                *NEWS_FEATURES, "has_news", "source_count_sum"
            ]
        )

    combined = prices.merge(
        session_news,
        on=["ticker", "trade_date"],
        how="left",
        validate="one_to_one"
    )

    combined["has_news"] = (
        combined["has_news"].fillna(0).astype(int)
    )

    combined["sentiment_observed"] = combined["has_news"]

    for column in NEWS_FEATURES + ["source_count_sum"]:
        combined[column] = combined[column].fillna(0)

    # Calculate the next session's close independently per ticker.
    grouped = combined.groupby("ticker", sort=False)

    combined["next_close"] = grouped["close"].shift(-1)

    combined["next_return"] = (
        combined["next_close"] / combined["close"] - 1
    )

    combined["next_direction"] = pd.Series(
        pd.NA, index=combined.index, dtype="Int64"
    )

    valid_target = combined["next_return"].notna()

    combined.loc[valid_target, "next_direction"] = (
        combined.loc[valid_target, "next_return"] > 0
    ).astype(int)

    combined = combined.sort_values(
        ["ticker", "trade_date"]
    ).reset_index(drop=True)

    if combined.duplicated(["ticker", "trade_date"]).any():
        raise ValueError("Duplicate records after merging.")

    # Verify that next_close is the next row's close for the same ticker.
    expected_next_close = (
        combined.groupby("ticker")["close"].shift(-1)
    )

    valid = combined["next_close"].notna()

    if not combined.loc[valid, "next_close"].equals(
        expected_next_close.loc[valid]
    ):
        raise ValueError("Next-day target validation failed.")

    combined.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDATASET SUMMARY")
    print("Total price records:", len(combined))
    print("Unique tickers:", combined["ticker"].nunique())
    print("Records with observed news:", int(combined["has_news"].sum()))
    print("Records without news:", int((combined["has_news"] == 0).sum()))
    print("Records with next-day target:", int(valid_target.sum()))
    print("Missing next-day targets:", int((~valid_target).sum()))

    print("\nNEWS-ALIGNED RECORDS")
    print(
        combined.loc[
            combined["has_news"] == 1,
            [
                "ticker", "trade_date", "average_sentiment",
                "total_articles", "source_count_sum", "next_return"
            ]
        ].to_string(index=False)
    )

    print("\nSAVED TO:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
