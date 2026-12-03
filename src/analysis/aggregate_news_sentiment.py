
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "news_sentiment.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "daily_news_sentiment.csv"

TIMEZONES = {
    ".HK": "Asia/Hong_Kong",
    ".KS": "Asia/Seoul",
}

SENTIMENT_LABELS = ["Positive", "Negative", "Mixed", "Neutral"]


def get_local_date(row):
    """Convert UTC publication time into the stock exchange's local date."""
    ticker = str(row["ticker"])

    for suffix, timezone in TIMEZONES.items():
        if ticker.endswith(suffix):
            return row["published_at"].tz_convert(timezone).date()

    raise ValueError(f"Unknown ticker timezone: {ticker}")


def main():
    print("\nDAILY NEWS SENTIMENT AGGREGATION")
    print("=" * 50)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    if df.empty:
        raise ValueError("News sentiment dataset is empty.")

    required_columns = [
        "ticker",
        "published_at",
        "sentiment_score",
        "sentiment_label",
        "source",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Parse publication timestamps as UTC.
    df["published_at"] = pd.to_datetime(
        df["published_at"],
        utc=True,
        errors="coerce"
    )

    invalid_dates = df["published_at"].isna().sum()

    if invalid_dates:
        print(f"Warning: Removing {invalid_dates} rows with invalid timestamps.")
        df = df.dropna(subset=["published_at"])

    if df.empty:
        raise ValueError("No valid publication timestamps found.")

    df["sentiment_score"] = pd.to_numeric(
        df["sentiment_score"],
        errors="coerce"
    )

    if df["sentiment_score"].isna().any():
        raise ValueError("Some sentiment scores are missing or invalid.")

    df["sentiment_label"] = df["sentiment_label"].astype(str).str.title()

    # Convert timestamps to the relevant exchange's local date.
    df["trade_date"] = df.apply(get_local_date, axis=1)

    # Create one count column for each sentiment category.
    for label in SENTIMENT_LABELS:
        df[f"{label.lower()}_count"] = (
            df["sentiment_label"] == label
        ).astype(int)

    # Aggregate article-level data into ticker-level daily data.
    daily = (
        df.groupby(["ticker", "trade_date"], as_index=False)
        .agg(
            average_sentiment=("sentiment_score", "mean"),
            positive_count=("positive_count", "sum"),
            negative_count=("negative_count", "sum"),
            mixed_count=("mixed_count", "sum"),
            neutral_count=("neutral_count", "sum"),
            total_articles=("sentiment_score", "count"),
            unique_sources=("source", "nunique"),
        )
    )

    daily["average_sentiment"] = daily["average_sentiment"].round(4)

    daily = daily.sort_values(
        ["ticker", "trade_date"]
    ).reset_index(drop=True)

    daily.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDAILY SENTIMENT RESULTS")
    print(daily.to_string(index=False))

    print("\nSUMMARY")
    print("Total daily records:", len(daily))
    print("Unique tickers:", daily["ticker"].nunique())
    print("Total articles:", daily["total_articles"].sum())

    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
