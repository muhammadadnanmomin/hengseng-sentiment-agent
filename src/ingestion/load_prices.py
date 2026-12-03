
from pathlib import Path

import pandas as pd
import yfinance as yf

from config.assets import get_all_assets


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "market_prices.csv"


# Exchange time zones
EXCHANGE_TIMEZONES = {
    "HKEX": "Asia/Hong_Kong",
    "KRX": "Asia/Seoul",
}


def download_asset_prices(asset):
    """Download historical daily prices for one asset."""

    ticker = asset["ticker"]

    print(f"\nDownloading {ticker} - {asset['name']}")

    try:
        stock = yf.Ticker(ticker)

        data = stock.history(
            period="2y",
            interval="1d",
            auto_adjust=False
        )

        if data.empty:
            print(f"WARNING: No price data found for {ticker}")
            return None

        data = data.dropna(subset=["Close"])

        if data.empty:
            print(f"WARNING: No valid closing prices for {ticker}")
            return None

        # Preserve the exchange-local trading date.
        data.index = pd.to_datetime(data.index)

        records = []

        for date, row in data.iterrows():

            records.append({
                "ticker": ticker,
                "asset_name": asset["name"],
                "exchange": asset["exchange"],
                "currency": asset["currency"],
                "exchange_timezone": EXCHANGE_TIMEZONES[
                    asset["exchange"]
                ],
                "trade_date": date.strftime("%Y-%m-%d"),
                "open": row.get("Open"),
                "high": row.get("High"),
                "low": row.get("Low"),
                "close": row.get("Close"),
                "adj_close": row.get("Adj Close"),
                "volume": row.get("Volume"),
            })

        df = pd.DataFrame(records)

        print(f"SUCCESS: {len(df)} trading records downloaded.")
        print(f"Latest close: {df['close'].iloc[-1]} {asset['currency']}")

        return df

    except Exception as error:
        print(f"ERROR downloading {ticker}: {error}")
        return None


def main():
    """Download prices for all configured assets."""

    assets = get_all_assets()

    print("=" * 55)
    print("HENGSENG MARKET PRICE INGESTION")
    print("=" * 55)

    all_data = []

    for asset in assets:

        df = download_asset_prices(asset)

        if df is not None:
            all_data.append(df)

    if not all_data:
        print("\nNo market data was downloaded.")
        return

    combined_df = pd.concat(
        all_data,
        ignore_index=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    combined_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 55)
    print("MARKET DATA SUMMARY")
    print("=" * 55)

    print("\nRecords per stock:")
    print(
        combined_df.groupby("ticker").size().to_string()
    )

    print("\nDate coverage per stock:")

    for ticker, group in combined_df.groupby("ticker"):
        print(
            f"{ticker}: "
            f"{group['trade_date'].min()} "
            f"to {group['trade_date'].max()}"
        )

    print("\nTotal records:", len(combined_df))
    print("Successful assets:", combined_df["ticker"].nunique())
    print("Expected assets:", len(assets))

    print(f"\nSaved market data to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
