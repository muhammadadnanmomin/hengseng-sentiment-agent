
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FILE = ROOT / "data" / "processed" / "market_prices.csv"

df = pd.read_csv(FILE)

print("=" * 55)
print("MARKET PRICE DATA QUALITY CHECK")
print("=" * 55)

# 1. Basic information
print("\n1. Dataset information")
print("Total records:", len(df))
print("Unique assets:", df["ticker"].nunique())

# 2. Records per ticker
print("\n2. Records per ticker")
print(df.groupby("ticker").size().to_string())

# 3. Date coverage
print("\n3. Date coverage")

df["trade_date"] = pd.to_datetime(
    df["trade_date"],
    errors="coerce"
)

for ticker, group in df.groupby("ticker"):
    print(
        f"{ticker}: "
        f"{group['trade_date'].min().date()} to "
        f"{group['trade_date'].max().date()}"
    )

# 4. Missing values
print("\n4. Missing values")
print(df.isna().sum().to_string())

# 5. Duplicate trading records
print("\n5. Duplicate ticker/date combinations")

duplicates = df.duplicated(
    subset=["ticker", "trade_date"]
).sum()

print("Duplicates:", duplicates)

# 6. OHLC validation
print("\n6. OHLC price validation")

invalid_prices = df[
    (df["high"] < df["low"])
    | (df["high"] < df["open"])
    | (df["high"] < df["close"])
    | (df["low"] > df["open"])
    | (df["low"] > df["close"])
]

print("Invalid OHLC records:", len(invalid_prices))

# 7. Zero or negative prices
price_columns = ["open", "high", "low", "close"]

for column in price_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

invalid_close = (df["close"] <= 0).sum()

print("Zero/negative closing prices:", invalid_close)

# 8. Daily returns
df = df.sort_values(["ticker", "trade_date"])

df["daily_return_pct"] = (
    df.groupby("ticker")["close"]
    .pct_change() * 100
)

print("\n8. Daily return summary")
print(
    df.groupby("ticker")["daily_return_pct"]
    .agg(["mean", "std", "min", "max"])
    .round(2)
    .to_string()
)

# 9. Latest available price
print("\n9. Latest available prices")

latest = (
    df.sort_values("trade_date")
    .groupby("ticker")
    .tail(1)
)

print(
    latest[
        ["ticker", "trade_date", "close", "currency"]
    ].to_string(index=False)
)

print("\n" + "=" * 55)
print("VALIDATION COMPLETED")
print("=" * 55)
