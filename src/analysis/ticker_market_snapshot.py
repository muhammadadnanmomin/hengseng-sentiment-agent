from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"

PRICE_FILE = DATA_DIR / "market_prices.csv"
NAVER_FILE = DATA_DIR / "naver_target_relevance.csv"
LIHKG_FILE = DATA_DIR / "lihkg_sentiment.csv"
NEWS_FILE = DATA_DIR / "news_sentiment.csv"

OUTPUT_FILE = DATA_DIR / "ticker_market_snapshot.csv"


# Naver stock codes mapped to the tickers in config/assets.py.
NAVER_TICKER_MAP = {
    "005930": "005930.KS",
    "000660": "000660.KS",
    "005380": "005380.KS",
    "066570": "066570.KS",
    "000270": "000270.KS",
}


def as_bool(value):
    """Safely interpret boolean values read from CSV files."""
    if pd.isna(value):
        return False

    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in {"true", "1", "yes"}


def sentiment_label(score):
    """Apply a simple label to an aggregate lexicon score."""
    if pd.isna(score):
        return "Unavailable"

    if score > 0.10:
        return "Positive"

    if score < -0.10:
        return "Negative"

    return "Neutral"


def load_prices():
    prices = pd.read_csv(PRICE_FILE)
    prices["trade_date"] = pd.to_datetime(
        prices["trade_date"], errors="coerce"
    )
    prices["close"] = pd.to_numeric(prices["close"], errors="coerce")
    prices["low"] = pd.to_numeric(prices["low"], errors="coerce")
    prices["high"] = pd.to_numeric(prices["high"], errors="coerce")

    prices = prices.dropna(
        subset=["ticker", "trade_date", "close", "low", "high"]
    )

    return prices.sort_values(["ticker", "trade_date"])


def build_price_snapshot(prices):
    """Create one latest-price record per ticker."""
    records = []

    for ticker, group in prices.groupby("ticker"):
        group = group.sort_values("trade_date")
        latest = group.iloc[-1]

        previous_close = (
            float(group.iloc[-2]["close"]) if len(group) >= 2 else np.nan
        )

        latest_close = float(latest["close"])

        if pd.notna(previous_close) and previous_close != 0:
            daily_change_pct = (
                (latest_close - previous_close) / previous_close
            ) * 100
        else:
            daily_change_pct = np.nan

        if pd.isna(daily_change_pct):
            direction = "Unavailable"
        elif daily_change_pct > 0:
            direction = "UP"
        elif daily_change_pct < 0:
            direction = "DOWN"
        else:
            direction = "FLAT"

        # These are rolling 20-trading-session range proxies,
        # not analyst-verified support and resistance levels.
        recent = group.tail(20)

        records.append({
            "ticker": ticker,
            "asset_name": latest["asset_name"],
            "exchange": latest["exchange"],
            "currency": latest["currency"],
            "price_as_of": latest["trade_date"].strftime("%Y-%m-%d"),
            "latest_close": latest_close,
            "previous_close": previous_close,
            "daily_change_pct": daily_change_pct,
            "price_direction": direction,
            "support_20d_proxy": float(recent["low"].min()),
            "resistance_20d_proxy": float(recent["high"].max()),
            "price_sessions_used": len(recent),
        })

    return records


def add_naver_data(records):
    """Add strict target-relevant Korean discussion sentiment."""
    naver = pd.read_csv(NAVER_FILE)

    naver["stockCode"] = (
        pd.to_numeric(naver["stockCode"], errors="coerce")
        .astype("Int64")
        .astype("string")
        .str.zfill(6)
    )

    naver["ticker"] = naver["stockCode"].map(NAVER_TICKER_MAP)
    naver["writtenAt"] = pd.to_datetime(
        naver["writtenAt"], utc=True, errors="coerce"
    )
    naver["sentiment_score"] = pd.to_numeric(
        naver["sentiment_score"], errors="coerce"
    )

    naver["is_target_asset_relevant_v2"] = (
        naver["is_target_asset_relevant_v2"].apply(as_bool)
    )

    for record in records:
        ticker = record["ticker"]

        if ticker not in NAVER_TICKER_MAP.values():
            continue

        ticker_posts = naver[naver["ticker"] == ticker]
        target_posts = ticker_posts[
            ticker_posts["is_target_asset_relevant_v2"]
        ]

        record["social_source"] = "Naver Finance"
        record["social_posts_collected"] = len(ticker_posts)
        record["social_mentions"] = len(target_posts)

        valid_scores = target_posts["sentiment_score"].dropna()

        if len(valid_scores) > 0:
            score = float(valid_scores.mean())
            record["social_sentiment_score"] = score
            record["social_sentiment_label"] = sentiment_label(score)
        else:
            record["social_sentiment_score"] = np.nan
            record["social_sentiment_label"] = "Unavailable"

        latest_post_date = target_posts["writtenAt"].max()

        record["social_data_as_of"] = (
            latest_post_date.strftime("%Y-%m-%d %H:%M UTC")
            if pd.notna(latest_post_date)
            else None
        )


def add_lihkg_data(records):
    """Count explicit Alibaba mentions without inventing sentiment."""
    lihkg = pd.read_csv(LIHKG_FILE)

    if lihkg.empty:
        return

    lihkg["explicit_target_mention"] = (
        lihkg["explicit_target_mention"].apply(as_bool)
    )
    lihkg["target_sentiment_usable"] = (
        lihkg["target_sentiment_usable"].apply(as_bool)
    )

    for record in records:
        if record["ticker"] != "9988.HK":
            continue

        ticker_posts = lihkg[
            lihkg["thread_ticker_context"].astype(str) == "9988.HK"
        ]

        explicit_posts = ticker_posts[
            ticker_posts["explicit_target_mention"]
        ]

        usable_posts = ticker_posts[
            ticker_posts["target_sentiment_usable"]
        ]

        record["social_source"] = "LIHKG"
        record["social_posts_collected"] = len(ticker_posts)
        record["social_mentions"] = len(explicit_posts)

        # Only use sentiment if the existing analysis explicitly
        # marked the post as suitable for target-specific sentiment.
        valid_scores = pd.to_numeric(
            usable_posts["sentiment_score"], errors="coerce"
        ).dropna()

        if len(valid_scores) > 0:
            score = float(valid_scores.mean())
            record["social_sentiment_score"] = score
            record["social_sentiment_label"] = sentiment_label(score)
        else:
            record["social_sentiment_score"] = np.nan
            record["social_sentiment_label"] = "Unavailable"

        record["social_data_as_of"] = "2026-12-01"


def add_news_data(records):
    """Aggregate the available article sentiment for each ticker."""
    news = pd.read_csv(NEWS_FILE)

    news["sentiment_score"] = pd.to_numeric(
        news["sentiment_score"], errors="coerce"
    )
    news["published_at"] = pd.to_datetime(
        news["published_at"], utc=True, errors="coerce"
    )

    for record in records:
        ticker_news = news[news["ticker"] == record["ticker"]]
        valid_scores = ticker_news["sentiment_score"].dropna()

        record["news_source"] = "Exa" if len(ticker_news) else None
        record["news_article_count"] = len(ticker_news)

        if len(valid_scores) > 0:
            score = float(valid_scores.mean())
            record["news_sentiment_score"] = score
            record["news_sentiment_label"] = sentiment_label(score)
        else:
            record["news_sentiment_score"] = np.nan
            record["news_sentiment_label"] = "Unavailable"

        valid_dates = ticker_news["published_at"].dropna()

        record["news_date_start"] = (
            valid_dates.min().strftime("%Y-%m-%d")
            if len(valid_dates)
            else None
        )
        record["news_date_end"] = (
            valid_dates.max().strftime("%Y-%m-%d")
            if len(valid_dates)
            else None
        )


def add_status_and_notes(records):
    for record in records:
        social_available = pd.notna(
            record.get("social_sentiment_score", np.nan)
        )
        news_available = pd.notna(
            record.get("news_sentiment_score", np.nan)
        )

        if social_available and news_available:
            status = "Social and news sentiment available"
        elif social_available:
            status = "Social sentiment available"
        elif news_available:
            status = "News sentiment available"
        elif record.get("social_mentions", 0) > 0:
            status = "Mentions found; usable sentiment unavailable"
        else:
            status = "Insufficient sentiment data"

        record["sentiment_status"] = status
        record["support_resistance_method"] = (
            "Lowest low / highest high over latest 20 trading sessions"
        )


def main():
    for path in [PRICE_FILE, NAVER_FILE, LIHKG_FILE, NEWS_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    prices = load_prices()
    records = build_price_snapshot(prices)

    add_naver_data(records)
    add_lihkg_data(records)
    add_news_data(records)
    add_status_and_notes(records)

    snapshot = pd.DataFrame(records)

    # Keep the output in a predictable order.
    snapshot = snapshot.sort_values(["exchange", "ticker"])

    snapshot.to_csv(OUTPUT_FILE, index=False)

    print("\nTICKER MARKET SNAPSHOT")
    print("=" * 85)
    print("Assets:", len(snapshot))
    print("Price data as of:", snapshot["price_as_of"].max())
    print("Output:", OUTPUT_FILE.relative_to(ROOT))

    display_columns = [
        "ticker",
        "asset_name",
        "latest_close",
        "daily_change_pct",
        "price_direction",
        "social_mentions",
        "social_sentiment_label",
        "news_article_count",
        "news_sentiment_label",
        "sentiment_status",
    ]

    print("\nSNAPSHOT SUMMARY")
    print("-" * 85)
    print(snapshot[display_columns].to_string(index=False))

    print("\nSUPPORT / RESISTANCE")
    print("-" * 85)
    print(snapshot[
        [
            "ticker",
            "support_20d_proxy",
            "resistance_20d_proxy",
            "price_sessions_used",
        ]
    ].to_string(index=False))

    print("\nSaved successfully.")


if __name__ == "__main__":
    main()
