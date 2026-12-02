
import json
from pathlib import Path

import pandas as pd


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "naver_posts.json"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "naver_posts_clean.csv"


def load_json(file_path):
    """Load the original Naver JSON dataset."""

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Expected a JSON list of posts.")

    print(f"Successfully loaded {len(data)} posts.")

    return data


def prepare_dataframe(records):
    """Convert raw records into a structured DataFrame."""

    df = pd.DataFrame(records)

    required_columns = [
        "stockCode",
        "stockName",
        "postId",
        "title",
        "text",
        "writtenAt",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert timestamps into a consistent UTC format
    df["writtenAt"] = pd.to_datetime(
        df["writtenAt"],
        utc=True,
        errors="coerce"
    )

    # Convert engagement values into numeric data
    numeric_columns = ["views", "likes", "dislikes"]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            ).fillna(0).astype(int)

    # Remove duplicate posts
    df = df.drop_duplicates(subset=["postId"])

    # Report missing data
    print("\nData quality report:")
    print(f"Total records: {len(df)}")
    print(f"Missing text: {df['text'].isna().sum()}")
    print(f"Missing timestamps: {df['writtenAt'].isna().sum()}")

    # Stock-wise post count
    print("\nPosts per stock:")
    print(df.groupby(
        ["stockCode", "stockName"]
    ).size().to_string())

    return df


def save_dataframe(df, output_path):
    """Save structured data separately from raw data."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nClean dataset saved to: {output_path}")


def main():
    records = load_json(RAW_FILE)

    df = prepare_dataframe(records)

    save_dataframe(df, OUTPUT_FILE)


if __name__ == "__main__":
    main()
