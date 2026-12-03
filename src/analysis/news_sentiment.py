
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "news_clean.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "news_sentiment.csv"

analyzer = SentimentIntensityAnalyzer()


POSITIVE_PHRASES = [
    "strong revenue growth",
    "profit increased",
    "earnings increased",
    "record growth",
    "revenue growth",
    "higher profit",
    "positive outlook",
    "strong demand"
]

NEGATIVE_PHRASES = [
    "cuts target price",
    "cuts tencent",
    "target price cut",
    "earnings under pressure",
    "cash flow under pressure",
    "remain under pressure",
    "rising ai costs",
    "reduce operating profit",
    "profit declined",
    "revenue declined",
    "negative outlook",
    "downgraded",
    "down 6% year-on-year"
]

NEUTRAL_RATING_PHRASES = [
    "outperform",
    "market perform",
    "sector perform",
    "equal weight"
]


def financial_sentiment(text):
    text = str(text).lower()

    vader_score = analyzer.polarity_scores(text)["compound"]

    positive_matches = [
        phrase for phrase in POSITIVE_PHRASES
        if phrase in text
    ]

    negative_matches = [
        phrase for phrase in NEGATIVE_PHRASES
        if phrase in text
    ]

    rating_matches = [
        phrase for phrase in NEUTRAL_RATING_PHRASES
        if phrase in text
    ]

    # Calculate the score using financial phrase evidence
    if positive_matches and negative_matches:
        score = (
            0.5 * len(positive_matches)
            - 0.5 * len(negative_matches)
        ) / (
            len(positive_matches) + len(negative_matches)
        )

        label = "Mixed"

    elif negative_matches:
        score = min(vader_score, -0.50)
        label = "Negative"

    elif positive_matches:
        score = max(vader_score, 0.50)
        label = "Positive"

    elif rating_matches:
        score = 0.0
        label = "Neutral"

    else:
        score = vader_score

        if score >= 0.05:
            label = "Positive"
        elif score <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"

    return {
        "vader_score": vader_score,
        "sentiment_score": score,
        "sentiment_label": label,
        "positive_matches": positive_matches,
        "negative_matches": negative_matches
    }



def main():
    print("\nFINANCIAL NEWS SENTIMENT PIPELINE")
    print("=" * 50)

    df = pd.read_csv(INPUT_FILE)

    if df.empty:
        raise ValueError("News dataset is empty.")

    df["analysis_text"] = (
        df["title"].fillna("").astype(str)
        + ". "
        + df["highlights"].fillna("").astype(str)
    )

    results = df["analysis_text"].apply(financial_sentiment)

    df["vader_score"] = results.apply(
        lambda x: x["vader_score"]
    )

    df["sentiment_score"] = results.apply(
        lambda x: x["sentiment_score"]
    )

    df["sentiment_label"] = results.apply(
        lambda x: x["sentiment_label"]
    )

    df["positive_matches"] = results.apply(
        lambda x: ", ".join(x["positive_matches"])
    )

    df["negative_matches"] = results.apply(
        lambda x: ", ".join(x["negative_matches"])
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nARTICLE SENTIMENT RESULTS")

    for _, row in df.iterrows():
        print("\nTicker:", row["ticker"])
        print("Title:", row["title"])
        print("Score:", round(row["sentiment_score"], 4))
        print("Sentiment:", row["sentiment_label"])

    print("\nSENTIMENT SUMMARY")
    print(df["sentiment_label"].value_counts())

    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
