
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "naver_social_relevance.csv"
OUTPUT_FILE = ROOT / "data" / "processed" / "naver_target_relevance.csv"

# More specific company aliases.
# Avoid ambiguous short terms such as 삼성 and 닉스.
TARGET_TERMS = {
    "LG전자": [
        "lg전자",
        "엘지전자",
        "엘전",
    ],
    "SK하이닉스": [
        "sk하이닉스",
        "sk 하이닉스",
        "에스케이하이닉스",
        "하이닉스",
        "하닉",
    ],
    "기아": [
        "기아자동차",
        "기아차",
        "기아",
        "kia",
    ],
    "삼성전자": [
        "삼성전자",
        "삼전",
        "19만전자",
        "20만전자",
    ],
    "현대차": [
        "현대자동차",
        "현대차",
        "현차",
    ],
}


def find_target_matches(row):
    text = str(row["post_text"]).lower()
    stock = row["stockName"]

    terms = TARGET_TERMS.get(stock, [])

    matches = []

    for term in terms:
        if term.lower() in text:
            matches.append(term)

    return bool(matches), ", ".join(sorted(set(matches)))


def main():
    print("\nIMPROVED KOREAN TARGET RELEVANCE")
    print("=" * 65)

    df = pd.read_csv(INPUT_FILE)

    results = df.apply(find_target_matches, axis=1)

    df["is_target_asset_relevant_v2"] = [
        result[0] for result in results
    ]

    df["matched_target_terms_v2"] = [
        result[1] for result in results
    ]

    print("Total posts:", len(df))

    print(
        "Previous target matches:",
        int(df["is_target_asset_relevant"].sum())
        if "is_target_asset_relevant" in df.columns
        else "Previous column unavailable",
    )

    print(
        "Improved target matches:",
        int(df["is_target_asset_relevant_v2"].sum()),
    )

    print("\nSUMMARY BY STOCK")
    print("-" * 65)

    print(
        df.groupby("stockName")[
            "is_target_asset_relevant_v2"
        ].agg(["count", "sum", "mean"]).to_string()
    )

    print("\nFINANCIAL POSTS WITHOUT EXPLICIT TARGET NAME")
    print("-" * 65)

    examples = df[
        df["is_financially_relevant"]
        & (~df["is_target_asset_relevant_v2"])
    ].head(10)

    for _, row in examples.iterrows():
        print("\nStock:", row["stockName"])
        print("Text:", str(row["post_text"])[:250])

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nSAVED TO:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
