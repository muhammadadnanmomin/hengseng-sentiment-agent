
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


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
    "target price cut",
    "earnings under pressure",
    "cash flow under pressure",
    "rising ai costs",
    "reduce operating profit",
    "profit declined",
    "revenue declined",
    "negative outlook",
    "downgraded"
]


def financial_sentiment(text):
    text = text.lower()

    vader_score = analyzer.polarity_scores(text)["compound"]

    neutral_rating_phrases = [
        "outperform",
        "market perform",
        "sector perform",
        "equal weight"
    ]

    rating_only = any(
        phrase in text for phrase in neutral_rating_phrases
    ) and not any(
        phrase in text for phrase in POSITIVE_PHRASES + NEGATIVE_PHRASES
    )

    if rating_only:
        return {
            "vader_score": vader_score,
            "financial_score": 0.0,
            "sentiment": "Neutral",
            "positive_matches": [],
            "negative_matches": []
        }

    positive_matches = [
        phrase for phrase in POSITIVE_PHRASES
        if phrase in text
    ]

    negative_matches = [
        phrase for phrase in NEGATIVE_PHRASES
        if phrase in text
    ]

    # Financial phrase adjustment
    if positive_matches and not negative_matches:
        score = max(vader_score, 0.50)

    elif negative_matches and not positive_matches:
        score = min(vader_score, -0.50)

    elif positive_matches and negative_matches:
        score = 0.0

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
        "financial_score": score,
        "sentiment": label,
        "positive_matches": positive_matches,
        "negative_matches": negative_matches
    }


def main():
    headlines = [
        "Tencent cuts its target price by 9%.",
        "Tencent retains its Outperform rating.",
        "Tencent reports strong revenue growth.",
        "Tencent earnings and cash flow remain under pressure.",
        "Tencent AI usage reaches a new record.",
        "Rising AI costs reduce operating profit."
    ]

    print("\nFINANCIAL SENTIMENT COMPARISON")
    print("=" * 60)

    for headline in headlines:
        result = financial_sentiment(headline)

        print("\nHeadline:", headline)
        print("Original VADER:", round(result["vader_score"], 4))
        print("Financial score:", round(result["financial_score"], 4))
        print("Final sentiment:", result["sentiment"])

        if result["positive_matches"]:
            print("Positive phrases:", result["positive_matches"])

        if result["negative_matches"]:
            print("Negative phrases:", result["negative_matches"])


if __name__ == "__main__":
    main()
