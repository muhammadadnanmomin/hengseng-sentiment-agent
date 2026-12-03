
import os
from pathlib import Path
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv
from exa_py import Exa


# Load API key from .env
ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

api_key = os.getenv("EXA_API_KEY")

if not api_key:
    raise ValueError("EXA_API_KEY not found in .env")


# Initialize Exa
exa = Exa(api_key=api_key)


def main():
    # Test with one Hong Kong asset only
    ticker = "0700.HK"
    asset_name = "Tencent Holdings"

    start_date = (
        datetime.now(timezone.utc) - timedelta(days=10)
    ).strftime("%Y-%m-%d")

    query = (
        f"Latest financial news about {asset_name} "
        f"({ticker}), stock performance, earnings, "
        "business developments and market outlook"
    )

    print("Searching Exa...")
    print("Asset:", asset_name)
    print("Ticker:", ticker)
    print("Start date:", start_date)

    response = exa.search(
        query,
        type="auto",
        num_results=3,
        start_published_date=start_date,
        contents={"highlights": True},
    )

    print("\nNEWS RESULTS")

    for index, article in enumerate(response.results, start=1):
        print(f"\nArticle {index}")
        print("Title:", article.title)
        print("URL:", article.url)
        print("Published:", article.published_date)
        print("Author:", article.author)

        highlights = getattr(article, "highlights", None)

        if highlights:
            print("Highlights:")
            for highlight in highlights:
                print("-", highlight)

    # Display usage cost if provided by the API
    cost = getattr(response, "cost_dollars", None)

    print("\nEXA USAGE INFORMATION")

    if cost is not None:
        print("Reported cost:", cost)
        print("Total cost (USD):", getattr(cost, "total", None))
    else:
        print("Cost information was not returned.")

    print("\nTotal articles:", len(response.results))


if __name__ == "__main__":
    main()
