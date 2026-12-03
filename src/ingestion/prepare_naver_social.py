
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed"

INPUT_FILES = [
    "naver_posts.json",
    "naver_posts_extended.json",
    "naver_samsung_history_test.json",
]

OUTPUT_FILE = OUTPUT_DIR / "naver_social_clean.csv"


def load_json_file(file_path):
    """Load one JSON file and return its records."""

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {file_path.name}")

    print(f"{file_path.name}: {len(data)} records")

    return data


def main():

    print("\nNAVER SOCIAL DATA CONSOLIDATION")
    print("=" * 60)

    # Create output directory if it does not exist.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load all available Naver datasets.
    all_records = []

    for filename in INPUT_FILES:

        file_path = RAW_DIR / filename

        if not file_path.exists():
            print(f"WARNING: Missing file: {filename}")
            continue

        records = load_json_file(file_path)

        all_records.extend(records)

    if not all_records:
        print("No social-media records found.")
        return

    # Convert records into a DataFrame.
    df = pd.DataFrame(all_records)

    print("\nRAW DATA SUMMARY")
    print("-" * 60)
    print("Total records loaded:", len(df))

    # Normalize timestamps to UTC.
    df["writtenAt"] = pd.to_datetime(
        df["writtenAt"],
        utc=True,
        errors="coerce"
    )

    df["scrapedAt"] = pd.to_datetime(
        df["scrapedAt"],
        utc=True,
        errors="coerce"
    )

    # Convert engagement fields into numeric values.
    engagement_columns = [
        "views",
        "likes",
        "dislikes",
    ]

    for column in engagement_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove duplicate posts.
    # If a post appears more than once, retain its latest scrape.
    df = df.sort_values(
        "scrapedAt",
        na_position="first"
    )

    known_ids = df[df["postId"].notna()].copy()
    missing_ids = df[df["postId"].isna()].copy()

    known_ids = known_ids.drop_duplicates(
        subset=["postId"],
        keep="last"
    )

    df = pd.concat(
        [known_ids, missing_ids],
        ignore_index=True
    )

    print("\nDEDUPLICATION")
    print("-" * 60)
    print("Unique post records:", len(df))

    # Create a combined text field.
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)

    df["post_text"] = (
        df["title"].str.strip()
        + " "
        + df["text"].str.strip()
    ).str.strip()

    # Calculate total engagement.
    df["total_engagement"] = (
        df["likes"].fillna(0)
        + df["dislikes"].fillna(0)
    )

    # Calculate engagement rate where views are available.
    df["engagement_rate"] = (
        df["total_engagement"]
        / df["views"].where(df["views"] > 0)
    )

    # Select standardized output columns.
    output_columns = [
        "postId",
        "stockCode",
        "stockName",
        "market",
        "writtenAt",
        "author",
        "authorProfileId",
        "title",
        "text",
        "post_text",
        "views",
        "likes",
        "dislikes",
        "total_engagement",
        "engagement_rate",
        "url",
        "scrapedAt",
    ]

    # Keep only columns available in the input data.
    output_columns = [
        column for column in output_columns
        if column in df.columns
    ]

    clean_df = df[output_columns].copy()

    # Sort chronologically.
    clean_df = clean_df.sort_values(
        "writtenAt"
    )

    # Save cleaned data.
    clean_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------
    # DATA QUALITY REPORT
    # --------------------------------------------------

    print("\nDATA QUALITY REPORT")
    print("-" * 60)

    print("Final records:", len(clean_df))
    print("Missing post IDs:", clean_df["postId"].isna().sum())
    print("Missing timestamps:", clean_df["writtenAt"].isna().sum())
    print("Missing text:", (clean_df["post_text"].str.len() == 0).sum())

    print(
        "Missing author follower counts: Not available in source data"
    )

    valid_dates = clean_df["writtenAt"].dropna()

    if not valid_dates.empty:
        print("Earliest post:", valid_dates.min())
        print("Latest post:", valid_dates.max())

    print("\nRECORDS PER STOCK")
    print("-" * 60)

    print(
        clean_df.groupby(
            ["stockCode", "stockName"]
        ).size().to_string()
    )

    print("\nRECORDS PER DATE")
    print("-" * 60)

    print(
        clean_df.groupby(
            clean_df["writtenAt"].dt.date
        ).size().to_string()
    )

    print("\nSAVED CLEAN DATA TO:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
