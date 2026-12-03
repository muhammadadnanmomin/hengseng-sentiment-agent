
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "processed" /
    "naver_social_sentiment.csv"
)


def main():

    df = pd.read_csv(INPUT_FILE)

    print("\nREAL-WORLD KOREAN SENTIMENT REVIEW")
    print("=" * 75)

    print("Total posts:", len(df))

    for label in ["Positive", "Negative", "Mixed", "Neutral"]:

        group = df[df["sentiment_label"] == label]

        print(f"\n{label.upper()} EXAMPLES")
        print("-" * 75)

        sample = group.sample(
            n=min(5, len(group)),
            random_state=42
        )

        for _, row in sample.iterrows():

            print("\nStock:", row["stockName"])
            print("Text:", row["post_text"])
            print("Score:", row["sentiment_score"])
            print("Predicted:", row["sentiment_label"])

    print("\nREVIEW COMPLETE")


if __name__ == "__main__":
    main()
