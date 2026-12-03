
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FILE = (
    ROOT
    / "data"
    / "processed"
    / "korean_sentiment_price_dataset.csv"
)


def main():
    df = pd.read_csv(FILE)

    print("\nKOREAN SENTIMENT-PRICE DATASET CHECK")
    print("=" * 65)

    print("\nDATASET SHAPE")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    print("\nMISSING VALUES")
    print(df.isna().sum().to_string())

    print("\nSOCIAL DATA COVERAGE")
    print(df["has_social_data"].value_counts().to_string())

    print("\nSENTIMENT DATA")
    social = df[df["has_social_data"] == 1]

    print(
        social[
            [
                "asset_name",
                "sentiment_date",
                "trade_date",
                "financial_posts",
                "financial_average_sentiment",
                "positive_count",
                "negative_count",
                "mixed_count",
                "neutral_count",
                "next_return",
                "next_direction",
            ]
        ].to_string(index=False)
    )

    print("\nTARGET DISTRIBUTION")
    print(df["next_direction"].value_counts(dropna=False).to_string())

    print("\nDATE RANGE")
    print("Start:", df["trade_date"].min())
    print("End:", df["trade_date"].max())

    print("\nVALIDATION")
    print(
        "Duplicate ticker/date:",
        df.duplicated(["ticker", "trade_date"]).sum(),
    )

    print(
        "Social rows without sentiment date:",
        (
            (df["has_social_data"] == 1)
            & df["sentiment_date"].isna()
        ).sum(),
    )

    print("\nINSPECTION COMPLETED")


if __name__ == "__main__":
    main()
