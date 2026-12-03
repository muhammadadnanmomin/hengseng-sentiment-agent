
from pathlib import Path
import pandas as pd

PRICE_FILE = Path("data/processed/market_prices.csv")
NAVER_FILE = Path("data/processed/naver_social_clean.csv")
KOREAN_SENTIMENT_FILE = Path("data/processed/daily_korean_sentiment.csv")
LIHKG_FILE = Path("data/processed/lihkg_social_clean.csv")
NEWS_FILE = Path("data/processed/daily_news_sentiment.csv")

KOREAN_TICKERS = {
    "삼성전자": "005930.KS",
    "SK하이닉스": "000660.KS",
    "현대차": "005380.KS",
    "LG전자": "066570.KS",
    "기아": "000270.KS",
}

HK_TICKERS = ["0700.HK", "9988.HK", "3690.HK", "1810.HK", "0005.HK"]


def read_csv(path):
    if not path.exists():
        print(f"WARNING: Missing file: {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


def main():
    prices = read_csv(PRICE_FILE)
    naver = read_csv(NAVER_FILE)
    korean_daily = read_csv(KOREAN_SENTIMENT_FILE)
    lihkg = read_csv(LIHKG_FILE)
    news = read_csv(NEWS_FILE)

    rows = []

    # Hong Kong assets
    for ticker in HK_TICKERS:
        price_count = (
            int((prices["ticker"] == ticker).sum())
            if not prices.empty else 0
        )

        naver_count = 0

        lihkg_count = (
            int((lihkg["thread_ticker_context"] == ticker).sum())
            if not lihkg.empty else 0
        )

        explicit_mentions = (
            int(
                (
                    (lihkg["thread_ticker_context"] == ticker)
                    & (lihkg["explicit_target_mention"] == True)
                ).sum()
            )
            if not lihkg.empty else 0
        )

        news_count = (
            int(news.loc[news["ticker"] == ticker, "total_articles"].sum())
            if not news.empty else 0
        )

        rows.append({
            "ticker": ticker,
            "exchange": "HK",
            "price_rows": price_count,
            "naver_posts": naver_count,
            "lihkg_thread_posts": lihkg_count,
            "explicit_target_mentions": explicit_mentions,
            "news_articles": news_count,
        })

    # South Korean assets
    for stock_name, ticker in KOREAN_TICKERS.items():
        price_count = (
            int((prices["ticker"] == ticker).sum())
            if not prices.empty else 0
        )

        naver_count = (
            int((naver["stockName"] == stock_name).sum())
            if not naver.empty else 0
        )

        news_count = (
            int(news.loc[news["ticker"] == ticker, "total_articles"].sum())
            if not news.empty else 0
        )

        rows.append({
            "ticker": ticker,
            "exchange": "KR",
            "price_rows": price_count,
            "naver_posts": naver_count,
            "lihkg_thread_posts": 0,
            "explicit_target_mentions": 0,
            "news_articles": news_count,
        })

    report = pd.DataFrame(rows)

    output = Path("data/processed/assessment_coverage.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output, index=False)

    print("=" * 75)
    print("ASSESSMENT DATA COVERAGE REPORT")
    print("=" * 75)

    print("\nCoverage by asset:")
    print(report.to_string(index=False))

    print("\nEXCHANGE SUMMARY")
    print(
        report.groupby("exchange")[
            [
                "price_rows",
                "naver_posts",
                "lihkg_thread_posts",
                "explicit_target_mentions",
                "news_articles",
            ]
        ].sum().to_string()
    )

    print("\nDATASET TOTALS")
    print("Market price rows:", len(prices))
    print("Naver social posts:", len(naver))
    print("Korean daily sentiment records:", len(korean_daily))
    print("LIHKG posts:", len(lihkg))
    print("LIHKG explicit target mentions:",
          int(lihkg["explicit_target_mention"].sum()) if not lihkg.empty else 0)
    print("News articles:", int(news["total_articles"].sum()) if not news.empty else 0)

    print("\nLIMITATIONS")
    print("- Only one social source was collected per exchange.")
    print("- LIHKG data represents one Alibaba-related thread.")
    print("- Naver post volume is heavily imbalanced across stocks.")
    print("- News data covers Tencent only.")
    print("- Follower counts are unavailable in the recovered LIHKG data.")
    print("- Sentiment-based next-day prediction is not yet validated.")

    print(f"\nSaved report: {output}")


if __name__ == "__main__":
    main()
