
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FILE_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "naver_posts_extended.json"
)

with open(FILE_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)

df = pd.DataFrame(records)

print("========== EXTENDED NAVER DATA ==========")

print("\n1. Total posts:", len(df))

print("\n2. Posts per stock:")
print(df.groupby(["stockCode", "stockName"]).size())

df["writtenAt"] = pd.to_datetime(
    df["writtenAt"],
    utc=True,
    errors="coerce"
)

print("\n3. Date coverage:")
print("Earliest:", df["writtenAt"].min())
print("Latest:", df["writtenAt"].max())

print("\n4. Posts by date:")
print(
    df.groupby(df["writtenAt"].dt.date)
    .size()
    .to_string()
)

print("\n5. Unique authors per stock:")
print(df.groupby("stockCode")["author"].nunique())

print("\n6. Duplicate post IDs:")
print(df["postId"].duplicated().sum())

print("\n7. Missing values:")
for column in [
    "text",
    "writtenAt",
    "author",
    "views",
    "likes",
    "dislikes",
]:
    if column in df.columns:
        print(f"{column}: {df[column].isna().sum()}")

print("\n8. Possible follower-count fields:")
follower_columns = [
    column for column in df.columns
    if "follower" in column.lower()
]

print(follower_columns if follower_columns else "Not available")

print("\n9. Available columns:")
print(df.columns.tolist())

print("\n=========================================")
