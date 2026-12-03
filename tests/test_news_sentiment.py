
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "processed" / "news_clean.csv"

analyzer = SentimentIntensityAnalyzer()


def classify_sentiment(score):
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    return "Neutral"


def main():
    print("\nNEWS SENTIMENT ANALYSIS")
    print("=" * 45)

    df = pd.read_csv(INPUT_FILE)

    if df.empty:
        raise ValueError("No news articles found.")

    # Analyze article title and available highlights
    df["analysis_text"] = (
        df["title"].fillna("")
        + ". "
        + df["highlights"].fillna("")
    )

    # Calculate sentiment
    sentiment_results = df["analysis_text"].apply(
        analyzer.polarity_scores
    )

    df["sentiment_score"] = sentiment_results.apply(
        lambda result: result["compound"]
    )

    df["sentiment_label"] = df["sentiment_score"].apply(
        classify_sentiment
    )

    print("\nARTICLE-WISE RESULTS")
    print("-" * 45)

    for _, row in df.iterrows():
        print("\nTicker:", row["ticker"])
        print("Title:", row["title"])
        print("Score:", round(row["sentiment_score"], 4))
        print("Sentiment:", row["sentiment_label"])

    print("\nSENTIMENT SUMMARY")
    print("-" * 45)

    print(df["sentiment_label"].value_counts())

    output_file = ROOT / "data" / "processed" / "news_sentiment.csv"

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSaved to:", output_file)


if __name__ == "__main__":
    main()
