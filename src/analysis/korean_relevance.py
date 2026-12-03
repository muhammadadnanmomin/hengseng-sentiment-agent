
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "processed" /
    "naver_social_sentiment.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" /
    "naver_social_relevance.csv"
)


FINANCIAL_KEYWORDS = [
    # Stock and market
    "주가", "주식", "종목", "주주", "주식시장",
    "코스피", "코스닥", "나스닥", "다우",

    # Trading
    "매수", "매도", "공매도", "거래량",
    "외국인", "기관", "개인", "수급",
    "물량", "매집", "차익", "손절",

    # Price movements
    "상승", "하락", "급등", "급락", "반등",
    "폭등", "폭락", "보합", "횡보", "돌파",
    "탈환", "빠지", "떨어지", "올라",
    "내려", "누르", "뽑아올리", "날아가",

    # Financial performance
    "실적", "매출", "영업이익", "순이익",
    "배당", "성장", "흑자", "적자",
    "저평가", "고평가", "목표가", "시총",

    # Company and industry
    "반도체", "판매량", "자동차", "전기차",
    "삼성전자", "하이닉스", "기아", "현대차",
    "lg전자", "테슬라", "오토에버",

    # Investment opinions
    "투자", "수익", "손실", "호재", "악재",
    "좋다", "나쁘다", "기대", "전망",
    "버텨라", "잡주", "저점", "고점",
    "만원", "원대", "주포", "세력",
]


def check_relevance(text):

    if not isinstance(text, str) or not text.strip():
        return False, 0

    matches = sum(
        1 for word in FINANCIAL_KEYWORDS
        if word in text.lower()
    )

    return matches > 0, matches


def main():

    print("\nKOREAN FINANCIAL RELEVANCE ANALYSIS")
    print("=" * 65)

    df = pd.read_csv(INPUT_FILE)

    results = df["post_text"].apply(check_relevance)

    df["is_financially_relevant"] = [
        result[0] for result in results
    ]

    df["financial_keyword_matches"] = [
        result[1] for result in results
    ]

    relevant = df["is_financially_relevant"].sum()
    irrelevant = len(df) - relevant

    print("Total posts:", len(df))
    print("Financially relevant:", relevant)
    print("Potentially unrelated:", irrelevant)

    print("\nRELEVANCE BY STOCK")
    print("-" * 65)

    print(
        df.groupby("stockName")["is_financially_relevant"]
        .agg(["count", "sum", "mean"])
        .to_string()
    )

    print("\nPOTENTIALLY UNRELATED EXAMPLES")
    print("-" * 65)

    examples = df[
        ~df["is_financially_relevant"]
    ].head(15)

    for _, row in examples.iterrows():
        print("\nStock:", row["stockName"])
        print("Text:", row["post_text"])

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSAVED TO:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
