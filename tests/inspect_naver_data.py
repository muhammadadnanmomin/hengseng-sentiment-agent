
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FILE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "naver_posts_clean.csv"
)

df = pd.read_csv(FILE_PATH)

df["writtenAt"] = pd.to_datetime(
    df["writtenAt"],
    utc=True,
    errors="coerce"
)

print("========== NAVER DATA INSPECTION ==========")

print("\n1. Overall date coverage:")
print("Earliest post:", df["writtenAt"].min())
print("Latest post:", df["writtenAt"].max())

print("\n2. Posts per stock:")
print(df.groupby("stockName").size())

print("\n3. Unique authors per stock:")
print(df.groupby("stockName")["author"].nunique())

print("\n4. Missing author records:")
print(df["author"].isna().sum())

print("\n5. Duplicate post IDs:")
print(df["postId"].duplicated().sum())

print("\n6. Engagement summary:")
print(df[["views", "likes", "dislikes"]].describe())

print("\n7. Posts by date:")
print(
    df.groupby(df["writtenAt"].dt.date)
    .size()
    .to_string()
)

print("\n============================================")
