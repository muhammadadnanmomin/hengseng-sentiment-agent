
import pandas as pd

INPUT_FILE = "data/processed/lihkg_social_clean.csv"
OUTPUT_FILE = "data/processed/lihkg_sentiment.csv"

POSITIVE_TERMS = [
    "增長", "上升", "盈利", "利好", "突破",
    "看好", "創新高", "回升", "增強", "受惠"
]

NEGATIVE_TERMS = [
    "下跌", "虧損", "利淡", "走私", "制裁",
    "黑名單", "違規", "風險", "受限", "下滑", "崩盤"
]

POLITICAL_TERMS = [
    "美帝", "國安法", "國家安全", "政治",
    "美國政府", "中國政府", "制裁"
]


def count_matches(text, terms):
    text = str(text).lower()
    return sum(text.count(term.lower()) for term in terms)


def classify_post(row):
    text = str(row["text"])

    positive = count_matches(text, POSITIVE_TERMS)
    negative = count_matches(text, NEGATIVE_TERMS)
    political = count_matches(text, POLITICAL_TERMS)

    explicit_target = bool(row["explicit_target_mention"])

    if not explicit_target:
        label = "Not target-specific"
        scope = "General discussion"
        score = None

    elif positive > negative:
        label = "Positive"
        scope = "Target opinion unclear"
        score = (positive - negative) / (positive + negative)

    elif negative > positive:
        label = "Negative"
        scope = "News-related language"
        score = (positive - negative) / (positive + negative)

    elif positive == 0 and negative == 0:
        label = "Neutral"
        scope = "Target opinion unclear"
        score = 0.0

    else:
        label = "Mixed"
        scope = "Target opinion unclear"
        score = 0.0

    return pd.Series({
        "positive_hits": positive,
        "negative_hits": negative,
        "political_hits": political,
        "sentiment_label": label,
        "sentiment_score": score,
        "sentiment_scope": scope,
        "target_sentiment_usable": False,
    })


def main():
    df = pd.read_csv(INPUT_FILE)

    results = df.apply(classify_post, axis=1)
    df = pd.concat([df, results], axis=1)

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("=" * 55)
    print("REVISED LIHKG SENTIMENT REVIEW")
    print("=" * 55)

    print("\nSentiment distribution:")
    print(df["sentiment_label"].value_counts().to_string())

    print("\nSentiment scope:")
    print(df["sentiment_scope"].value_counts().to_string())

    print("\nPost-level results:")
    print(
        df[
            [
                "post_type",
                "explicit_target_mention",
                "sentiment_label",
                "sentiment_scope",
                "target_sentiment_usable",
            ]
        ].to_string(index=False)
    )

    print("\nUsable target-direction observations:",
          df["target_sentiment_usable"].sum())

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
