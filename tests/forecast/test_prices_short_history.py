import numpy as np
import pandas as pd

from sg_ev_rl.forecast.prices import PriceForecast

PRICE = "usep_price"
TZ = "Asia/Singapore"


def _timestamps(*values):
    return pd.DatetimeIndex(values, tz=TZ)


def _market(timestamps, prices):
    return pd.DataFrame({"interval_start": _timestamps(*timestamps), PRICE: prices})


def test_profile7_averages_only_available_days():
    market = _market(
        ["2025-01-01 00:30", "2025-01-02 00:00", "2025-01-02 00:30", "2025-01-03 00:00"],
        [10.0, 40.0, 30.0, 90.0],
    )
    now = pd.Timestamp("2025-01-03 00:00", tz=TZ)
    steps = _timestamps("2025-01-03 00:30")

    forecast = PriceForecast(market, method="profile7", cols=(PRICE,))

    # The only historical 00:30 prices are Jan 1 and Jan 2: (10 + 30) / 2 = 20.
    np.testing.assert_array_equal(forecast.predict(PRICE, now, steps), [20.0])


def test_last_week_falls_back_to_last_day():
    market = _market(
        ["2025-01-01 00:30", "2025-01-02 00:00", "2025-01-02 00:30"],
        [30.0, 90.0, 120.0],
    )
    now = pd.Timestamp("2025-01-02 00:00", tz=TZ)
    steps = _timestamps("2025-01-02 00:30")

    forecast = PriceForecast(market, method="last_week", cols=(PRICE,))

    # Jan 2 00:30 - 7 days = Dec 26 00:30, which is absent.
    # Jan 2 00:30 - 1 day = Jan 1 00:30, which has price 30.
    np.testing.assert_array_equal(forecast.predict(PRICE, now, steps), [30.0])


def test_last_day_falls_back_to_price_at_now():
    market = _market(["2025-01-01 00:00", "2025-01-01 00:30"], [90.0, 120.0])
    now = pd.Timestamp("2025-01-01 00:00", tz=TZ)
    steps = _timestamps("2025-01-01 00:30")

    forecast = PriceForecast(market, method="last_day", cols=(PRICE,))

    # Jan 1 00:30 - 1 day = Dec 31 00:30, which is absent.
    # Jan 1 00:30 - 30 minutes = Jan 1 00:00 (now), which has price 90.
    np.testing.assert_array_equal(forecast.predict(PRICE, now, steps), [90.0])
