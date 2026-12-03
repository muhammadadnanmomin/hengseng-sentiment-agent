
import json
from pathlib import Path

import pandas as pd


# Project directories
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

OUTPUT_FILE = PROCESSED_DIR / "news_clean.csv"


def load_news_files():
    """Load all saved Exa JSON files without making API requests."""

    all_articles = []

    json_files = sorted(RAW_DIR.glob("exa_*.json"))

    if not json_files:
        raise FileNotFoundError(
            f"No Exa JSON files found in {RAW_DIR}"
        )

    for file_path in json_files:
        print(f"Loading: {file_path.name}")

        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        asset = data.get("asset", {})

        for article in data.get("articles", []):
            record = {
                "ticker": asset.get("ticker"),
                "asset_name": asset.get("name"),
                "exchange": asset.get("exchange"),
                "currency": asset.get("currency"),
                "source": data.get("source", "Exa"),
                "title": article.get("title"),
                "url": article.get("url"),
                "publisher": article.get("publisher"),
                "author": article.get("author"),
                "published_at": article.get("published_at"),
                "highlights": " ".join(
                    article.get("highlights", [])
                ),
                "categories": ", ".join(
                    article.get("categories", [])
                ),
            }

            all_articles.append(record)

    return all_articles


def clean_news(articles):
    """Validate, normalize and remove duplicate articles."""

    df = pd.DataFrame(articles)

    if df.empty:
        raise ValueError("No news articles were loaded.")

    required_columns = [
        "ticker",
        "title",
        "url",
        "published_at",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    # Remove records without essential information
    df = df.dropna(
        subset=["ticker", "title", "url", "published_at"]
    )

    # Normalize timestamps to UTC
    df["published_at"] = pd.to_datetime(
        df["published_at"],
        utc=True,
        errors="coerce"
    )

    # Remove invalid timestamps
    df = df.dropna(subset=["published_at"])

    # Remove duplicate articles using URL
    df = df.drop_duplicates(
        subset=["url"],
        keep="first"
    )

    # Sort oldest to newest
    df = df.sort_values(
        by="published_at"
    ).reset_index(drop=True)

    return df


def main():
    print("\nEXA NEWS INGESTION")
    print("=" * 40)

    articles = load_news_files()

    print(f"\nArticles loaded: {len(articles)}")

    df = clean_news(articles)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nNEWS DATA QUALITY REPORT")
    print("=" * 40)

    print("Total clean articles:", len(df))
    print("Unique tickers:", df["ticker"].nunique())
    print("Missing titles:", df["title"].isna().sum())
    print("Missing URLs:", df["url"].isna().sum())
    print("Missing timestamps:", df["published_at"].isna().sum())
    print("Duplicate URLs:", df["url"].duplicated().sum())

    print("\nArticles per ticker:")
    print(df.groupby("ticker").size())

    print("\nSaved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
