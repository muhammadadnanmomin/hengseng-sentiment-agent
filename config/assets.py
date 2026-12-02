
"""
Stock configuration for the CrowdWisdomTrading assessment.

5 Hong Kong assets
5 South Korean assets
"""

ASSETS = {
    "HONG_KONG": [
        {
            "ticker": "0700.HK",
            "name": "Tencent Holdings",
            "exchange": "HKEX",
            "currency": "HKD",
            "search_terms": [
                "Tencent",
                "0700.HK",
                "$0700",
                "Tencent stock"
            ]
        },
        {
            "ticker": "9988.HK",
            "name": "Alibaba Group",
            "exchange": "HKEX",
            "currency": "HKD",
            "search_terms": [
                "Alibaba",
                "9988.HK",
                "$9988",
                "Alibaba stock"
            ]
        },
        {
            "ticker": "3690.HK",
            "name": "Meituan",
            "exchange": "HKEX",
            "currency": "HKD",
            "search_terms": [
                "Meituan",
                "3690.HK",
                "$3690",
                "Meituan stock"
            ]
        },
        {
            "ticker": "1810.HK",
            "name": "Xiaomi Corporation",
            "exchange": "HKEX",
            "currency": "HKD",
            "search_terms": [
                "Xiaomi",
                "1810.HK",
                "$1810",
                "Xiaomi stock"
            ]
        },
        {
            "ticker": "0005.HK",
            "name": "HSBC Holdings",
            "exchange": "HKEX",
            "currency": "HKD",
            "search_terms": [
                "HSBC",
                "0005.HK",
                "$0005",
                "HSBC stock"
            ]
        }
    ],

    "SOUTH_KOREA": [
        {
            "ticker": "005930.KS",
            "name": "Samsung Electronics",
            "exchange": "KRX",
            "currency": "KRW",
            "search_terms": [
                "Samsung Electronics",
                "005930.KS",
                "$005930",
                "Samsung stock"
            ]
        },
        {
            "ticker": "000660.KS",
            "name": "SK Hynix",
            "exchange": "KRX",
            "currency": "KRW",
            "search_terms": [
                "SK Hynix",
                "000660.KS",
                "$000660",
                "SK Hynix stock"
            ]
        },
        {
            "ticker": "005380.KS",
            "name": "Hyundai Motor",
            "exchange": "KRX",
            "currency": "KRW",
            "search_terms": [
                "Hyundai Motor",
                "005380.KS",
                "$005380",
                "Hyundai stock"
            ]
        },
        {
            "ticker": "066570.KS",
            "name": "LG Electronics",
            "exchange": "KRX",
            "currency": "KRW",
            "search_terms": [
                "LG Electronics",
                "066570.KS",
                "$066570",
                "LG Electronics stock"
            ]
        },
        {
            "ticker": "000270.KS",
            "name": "Kia Corporation",
            "exchange": "KRX",
            "currency": "KRW",
            "search_terms": [
                "Kia",
                "000270.KS",
                "$000270",
                "Kia stock"
            ]
        }
    ]
}


def get_all_assets():
    """Return all configured assets."""
    return (
        ASSETS["HONG_KONG"]
        + ASSETS["SOUTH_KOREA"]
    )


def get_assets_by_exchange(exchange):
    """Return assets belonging to a particular exchange."""
    return ASSETS.get(exchange, [])


if __name__ == "__main__":

    all_assets = get_all_assets()

    print("CROWDWISDOMTRADING - ASSET CONFIGURATION")
    print("=" * 50)

    for exchange, assets in ASSETS.items():
        print(f"\n{exchange}: {len(assets)} assets")

        for asset in assets:
            print(
                f"{asset['ticker']} - "
                f"{asset['name']}"
            )

    print("\nTotal assets:", len(all_assets))
