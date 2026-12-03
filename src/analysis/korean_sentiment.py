
from pathlib import Path
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "naver_social_clean.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "naver_social_sentiment.csv"


POSITIVE_WORDS = [
    "상승", "급등", "호재", "흑자", "성장",
    "상향", "돌파", "강세", "수익", "반등",
    "증가", "최고", "신고가", "좋다", "좋은",
    "긍정", "호황", "개선", "회복", "강력",
]

NEGATIVE_WORDS = [
    "하락", "급락", "악재", "적자", "감소",
    "하향", "약세", "손실", "폭락", "부진",
    "최저", "실망", "나쁘다", "안좋", "침체",
    "위험", "기피", "빠지", "내려가", "떨어지",
    "하락세", "불안", "악화", "공매도",
    "침몰", "싫",
]

NEUTRAL_WORDS = [
    "관망", "보합", "횡보",
]


# Positive expressions followed by Korean negation.
# Examples: 상승하지 않았다, 개선되지 않았다.
NEGATED_POSITIVE_PATTERN = re.compile(
    r"(상승|개선|증가|반등|성장|회복)"
    r"(?:하|되)?지\s*(?:않|못)"
)


def count_matches(text, words):
    return sum(text.count(word) for word in words)


def analyze_sentiment(text):

    if not isinstance(text, str) or not text.strip():
        return {
            "positive_matches": 0,
            "negative_matches": 0,
            "neutral_matches": 0,
            "sentiment_score": 0.0,
            "sentiment_label": "Neutral",
        }

    text = text.lower()

    positive_matches = count_matches(text, POSITIVE_WORDS)
    negative_matches = count_matches(text, NEGATIVE_WORDS)
    neutral_matches = count_matches(text, NEUTRAL_WORDS)

    # Handle negated positive expressions.
    negated_positive = list(
        NEGATED_POSITIVE_PATTERN.finditer(text)
    )

    for match in negated_positive:
        word = match.group(1)

        # Remove the original positive match.
        positive_matches = max(
            0,
            positive_matches - text.count(word)
        )

        negative_matches += 1

    # Handle contrast:
    # "호재가 있어도 주가가 하락한다"
    # The positive mention is not treated as positive sentiment.
    contrast_pattern = re.compile(
        r"(호재|긍정|좋은).{0,12}"
        r"(있어도|에도|지만|불구하고)"
    )

    if contrast_pattern.search(text) and negative_matches > 0:
        positive_matches = 0

    total_matches = positive_matches + negative_matches

    if total_matches == 0:
        score = 0.0
        label = "Neutral"

    else:
        score = (
            positive_matches - negative_matches
        ) / total_matches

        if score > 0:
            label = "Positive"
        elif score < 0:
            label = "Negative"
        else:
            label = "Mixed"

    return {
        "positive_matches": positive_matches,
        "negative_matches": negative_matches,
        "neutral_matches": neutral_matches,
        "sentiment_score": round(score, 4),
        "sentiment_label": label,
    }


def main():

    print("\nKOREAN FINANCIAL SENTIMENT ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)

    print("Input records:", len(df))

    results = df["post_text"].apply(analyze_sentiment)

    sentiment_df = pd.DataFrame(results.tolist())

    df = pd.concat(
        [df.reset_index(drop=True), sentiment_df],
        axis=1
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSENTIMENT DISTRIBUTION")
    print("-" * 60)
    print(df["sentiment_label"].value_counts().to_string())

    print("\nAVERAGE SENTIMENT PER STOCK")
    print("-" * 60)

    print(
        df.groupby("stockName")["sentiment_score"]
        .agg(["count", "mean"])
        .to_string()
    )

    print("\nSAVED TO:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
