
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SOCIAL_FILE = ROOT / "data" / "processed" / "naver_social_clean.csv"
SENTIMENT_FILE = ROOT / "data" / "processed" / "naver_social_sentiment.csv"
RELEVANCE_FILE = ROOT / "data" / "processed" / "naver_target_relevance.csv"
PRICE_FILE = ROOT / "data" / "processed" / "market_prices.csv"
DAILY_FILE = ROOT / "data" / "processed" / "daily_korean_sentiment.csv"


def main():
    social = pd.read_csv(SOCIAL_FILE)
    sentiment = pd.read_csv(SENTIMENT_FILE)
    relevance = pd.read_csv(RELEVANCE_FILE)
    prices = pd.read_csv(PRICE_FILE)
    daily = pd.read_csv(DAILY_FILE)

    print("\nKOREAN DATA COVERAGE REPORT")
    print("=" * 65)

    print("\n1. SOCIAL DATA")
    print("-" * 65)
    print("Total unique posts:", len(social))
    print("Unique stocks:", social["stockName"].nunique())
    print("Unique authors:", social["author"].nunique())

    print("\nPosts per stock:")
    print(social.groupby("stockName").size().to_string())

    print("\nDate coverage:")
    print("Earliest:", social["writtenAt"].min())
    print("Latest:", social["writtenAt"].max())

    print("\n2. SENTIMENT")
    print("-" * 65)
    print("Sentiment records:", len(sentiment))
    print(sentiment["sentiment_label"].value_counts().to_string())

    print("\n3. RELEVANCE")
    print("-" * 65)
    print(
        "Financially relevant:",
        int(relevance["is_financially_relevant"].sum()),
    )
    print(
        "Explicit target mentions:",
        int(relevance["is_target_asset_relevant_v2"].sum()),
    )

    print("\n4. MARKET DATA")
    print("-" * 65)

    korean_prices = prices[
        prices["ticker"].str.endswith(".KS")
    ]

    print("Korean price records:", len(korean_prices))
    print("Korean stocks:", korean_prices["ticker"].nunique())
    print("Daily sentiment records:", len(daily))

    print("\n5. DATA LIMITATIONS")
    print("-" * 65)

    print("Social sources collected: 1 (Naver Finance)")
    print("Second Korean social source: Not collected")
    print("Author follower counts: Not available")
    print("Historical social coverage: Limited")
    print("Usable sentiment prediction observations: 1")

    print("\nREPORT COMPLETED")


if __name__ == "__main__":
    main()
