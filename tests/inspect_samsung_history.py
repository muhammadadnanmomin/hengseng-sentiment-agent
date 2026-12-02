
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FILE = ROOT / "data" / "raw" / "naver_samsung_history_test.json"

with open(FILE, "r", encoding="utf-8") as f:
    records = json.load(f)

df = pd.DataFrame(records)

df["writtenAt"] = pd.to_datetime(
    df["writtenAt"],
    utc=True,
    errors="coerce"
)

print("Total posts:", len(df))
print("Earliest:", df["writtenAt"].min())
print("Latest:", df["writtenAt"].max())

print("\nPosts by date:")
print(df.groupby(df["writtenAt"].dt.date).size())

print("\nUnique authors:", df["author"].nunique())
