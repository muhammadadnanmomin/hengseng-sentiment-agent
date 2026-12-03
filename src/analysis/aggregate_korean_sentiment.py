
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "naver_target_relevance.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "daily_korean_sentiment.csv"


def main():
    print("\nDAILY KOREAN SENTIMENT AGGREGATION")
    print("=" * 65)

    df = pd.read_csv(INPUT_FILE)

    required = [
        "stockName",
        "writtenAt",
        "sentiment_score",
        "sentiment_label",
        "is_financially_relevant",
        "is_target_asset_relevant_v2",
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Convert UTC timestamps to Korean local time.
    timestamps = pd.to_datetime(df["writtenAt"], utc=True, errors="coerce")

    df["trade_date"] = (
        timestamps.dt.tz_convert("Asia/Seoul")
        .dt.strftime("%Y-%m-%d")
    )

    df["sentiment_score"] = pd.to_numeric(
        df["sentiment_score"], errors="coerce"
    )

    df["is_financially_relevant"] = (
        df["is_financially_relevant"].fillna(False).astype(bool)
    )

    df["is_target_asset_relevant_v2"] = (
        df["is_target_asset_relevant_v2"].fillna(False).astype(bool)
    )

    df["is_positive"] = df["sentiment_label"].eq("Positive")
    df["is_negative"] = df["sentiment_label"].eq("Negative")
    df["is_mixed"] = df["sentiment_label"].eq("Mixed")
    df["is_neutral"] = df["sentiment_label"].eq("Neutral")

    # Financial subset: keep only posts classified as financially relevant.
    financial = df[df["is_financially_relevant"]].copy()

    # Aggregate all board posts.
    board_daily = (
        df.groupby(["stockName", "trade_date"])
        .agg(
            total_posts=("sentiment_score", "count"),
            board_average_sentiment=("sentiment_score", "mean"),
            target_mention_posts=("is_target_asset_relevant_v2", "sum"),
        )
        .reset_index()
    )

    # Aggregate financially relevant posts separately.
    financial_daily = (
        financial.groupby(["stockName", "trade_date"])
        .agg(
            financial_posts=("sentiment_score", "count"),
            financial_average_sentiment=("sentiment_score", "mean"),
            positive_count=("is_positive", "sum"),
            negative_count=("is_negative", "sum"),
            mixed_count=("is_mixed", "sum"),
            neutral_count=("is_neutral", "sum"),
            financial_target_mentions=(
                "is_target_asset_relevant_v2", "sum"
            ),
        )
        .reset_index()
    )

    result = board_daily.merge(
        financial_daily,
        on=["stockName", "trade_date"],
        how="left",
    )

    count_columns = [
        "financial_posts",
        "positive_count",
        "negative_count",
        "mixed_count",
        "neutral_count",
        "financial_target_mentions",
    ]

    result[count_columns] = result[count_columns].fillna(0).astype(int)

    result = result.sort_values(
        ["stockName", "trade_date"]
    ).reset_index(drop=True)

    result.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("Input posts:", len(df))
    print("Financially relevant posts:", len(financial))
    print("Daily stock-date records:", len(result))

    print("\nDAILY SENTIMENT RESULTS")
    print("-" * 65)
    print(result.to_string(index=False))

    print("\nSAVED TO:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
