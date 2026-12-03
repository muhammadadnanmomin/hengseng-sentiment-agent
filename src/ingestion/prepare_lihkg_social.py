
import json
from pathlib import Path

import pandas as pd


INPUT_FILE = Path("data/raw/lihkg_thread_4186810.json")
OUTPUT_FILE = Path("data/processed/lihkg_social_clean.csv")

# This thread is about a story involving Alibaba.
# Keep thread context separate from explicit mentions in each individual post.
THREAD_TICKER = "9988.HK"

ALIBABA_TERMS = [
    "阿里巴巴",
    "阿里",
    "馬雲",
    "马云",
    "09988",
    "9988",
    "alibaba",
]


def get_author(record):
    """Handle author fields stored as either text or a dictionary."""
    author = record.get("author")

    if isinstance(author, dict):
        return (
            author.get("name")
            or author.get("username")
            or author.get("user_name")
            or None
        )

    return author


def get_text(record, is_reply):
    """Get the post text, with a fallback for the original thread."""
    if is_reply:
        return record.get("content") or record.get("text") or ""

    return (
        record.get("content")
        or record.get("own_text")
        or record.get("text")
        or ""
    )


def contains_alibaba_term(text):
    text = str(text).lower()
    return any(term.lower() in text for term in ALIBABA_TERMS)


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Expected the LIHKG JSON file to contain a list.")

    cleaned_rows = []

    for record in records:
        is_reply = "reply_id" in record

        text = get_text(record, is_reply)
        title = record.get("title") or ""

        likes = record.get("like_count", 0) or 0
        dislikes = record.get("dislike_count", 0) or 0

        try:
            likes = int(likes)
        except (TypeError, ValueError):
            likes = 0

        try:
            dislikes = int(dislikes)
        except (TypeError, ValueError):
            dislikes = 0

        created_at = record.get("created_at")

        cleaned_rows.append({
            "source": "LIHKG",
            "thread_id": record.get("thread_id"),
            "post_id": (
                record.get("reply_id")
                if is_reply
                else record.get("thread_id")
            ),
            "post_type": "reply" if is_reply else "original",
            "floor": record.get("floor"),
            "title": title,
            "author": get_author(record),
            "text": text,
            "created_at": created_at,
            "likes": likes,
            "dislikes": dislikes,
            "total_engagement": likes + dislikes,
            "thread_ticker_context": THREAD_TICKER,
            "explicit_target_mention": contains_alibaba_term(
                title + " " + text
            ),
            "follower_count": None,
            "views": None,
            "reposts": None,
            "url": record.get("url"),
        })

    df = pd.DataFrame(cleaned_rows)

    # Convert timestamps to timezone-aware UTC values.
    df["created_at"] = pd.to_datetime(
        df["created_at"],
        errors="coerce",
        utc=True,
    )

    # Basic validation.
    if df["text"].fillna("").str.strip().eq("").any():
        print("WARNING: Some records have empty text.")

    if df["created_at"].isna().any():
        print("WARNING: Some records have missing or invalid timestamps.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("=" * 55)
    print("LIHKG SOCIAL DATA PREPARATION")
    print("=" * 55)
    print(f"Input records: {len(records)}")
    print(f"Output records: {len(df)}")
    print(f"Original posts: {(df['post_type'] == 'original').sum()}")
    print(f"Replies: {(df['post_type'] == 'reply').sum()}")
    print(f"Unique threads: {df['thread_id'].nunique()}")
    print(f"Explicit Alibaba mentions: {df['explicit_target_mention'].sum()}")
    print(f"Missing follower counts: {df['follower_count'].isna().sum()}")
    print(f"Missing timestamps: {df['created_at'].isna().sum()}")
    print(f"Date range: {df['created_at'].min()} to {df['created_at'].max()}")
    print(f"\nSaved to: {OUTPUT_FILE}")

    print("\nPOST PREVIEW")
    print("-" * 55)

    for _, row in df.iterrows():
        print(
            f"{row['post_type']} | "
            f"{row['created_at']} | "
            f"{row['author']} | "
            f"Likes: {row['likes']} | "
            f"Dislikes: {row['dislikes']}"
        )
        print(str(row["text"])[:180].replace("\n", " "))
        print("-" * 55)


if __name__ == "__main__":
    main()
