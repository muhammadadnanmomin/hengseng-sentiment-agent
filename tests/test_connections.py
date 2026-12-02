
import os
from dotenv import load_dotenv
from exa_py import Exa
from apify_client import ApifyClient

# Load environment variables from .env
load_dotenv()

EXA_API_KEY = os.getenv("EXA_API_KEY")
APIFY_API_TOKEN = os.getenv("APIFY_API_TOKEN")


def test_exa():
    print("\nTesting Exa API...")

    if not EXA_API_KEY:
        print("ERROR: Exa API key not found.")
        return

    try:
        exa = Exa(api_key=EXA_API_KEY)

        response = exa.search(
            "Latest financial news about Samsung Electronics stock",
            num_results=2,
            type="auto"
        )

        print("SUCCESS: Exa connection working!")

        for article in response.results:
            print("\nTitle:", article.title)
            print("URL:", article.url)

    except Exception as error:
        print("Exa connection failed:", error)



def test_apify():
    print("\nTesting Apify API...")

    if not APIFY_API_TOKEN:
        print("ERROR: Apify API token not found.")
        return

    try:
        client = ApifyClient(APIFY_API_TOKEN)

        user = client.user().get()

        if user is not None:
            print("SUCCESS: Apify connection working!")
            print("Account username:", user.username)
            print("Account ID:", user.id)
        else:
            print("Could not retrieve Apify account.")

    except Exception as error:
        print("Apify connection failed:", error)


if __name__ == "__main__":
    test_exa()
    test_apify()
