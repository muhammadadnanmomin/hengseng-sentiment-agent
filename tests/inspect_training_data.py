
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FILE = ROOT / "data" / "processed" / "combined_market_sentiment.csv"


def main():

    df = pd.read_csv(FILE)

    print("\nCOMBINED TRAINING DATA INSPECTION")
    print("=" * 60)

    print("\nDATASET SHAPE")
    print(df.shape)

    print("\nALL COLUMNS")
    print(df.columns.tolist())

    print("\nSAMPLE RECORDS")
    print(df.head(5).to_string())

    print("\nMISSING VALUES")
    print(df.isna().sum().to_string())

    print("\nSENTIMENT-RELATED COLUMNS")

    sentiment_columns = [
        col for col in df.columns
        if any(
            word in col.lower()
            for word in [
                "sentiment",
                "article",
                "news",
                "social",
                "mention",
            ]
        )
    ]

    if not sentiment_columns:
        print("No sentiment-related columns found.")
    else:
        print(df[sentiment_columns].describe().to_string())

    if "has_news" in df.columns:
        print("\nNEWS COVERAGE")
        print(df["has_news"].value_counts(dropna=False))

    if "ticker" in df.columns:
        print("\nRECORDS PER STOCK")
        print(df.groupby("ticker").size().to_string())


if __name__ == "__main__":
    main()
