
from config.assets import (
    ASSETS,
    get_all_assets,
    get_assets_by_exchange
)


def test_asset_configuration():

    all_assets = get_all_assets()

    assert len(all_assets) == 10
    assert len(ASSETS["HONG_KONG"]) == 5
    assert len(ASSETS["SOUTH_KOREA"]) == 5

    tickers = [asset["ticker"] for asset in all_assets]

    assert len(tickers) == len(set(tickers))

    print("All asset configuration tests passed!")


def test_exchange_filter():

    hk_assets = get_assets_by_exchange("HONG_KONG")
    kr_assets = get_assets_by_exchange("SOUTH_KOREA")

    assert len(hk_assets) == 5
    assert len(kr_assets) == 5

    print("Exchange filtering tests passed!")


if __name__ == "__main__":
    test_asset_configuration()
    test_exchange_filter()
