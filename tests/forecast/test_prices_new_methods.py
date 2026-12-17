import numpy as np
import pandas as pd
import pytest

from sg_ev_rl.forecast.prices import ALL_METHODS, METHODS, NEW_METHODS, STEP, PriceForecast

TZ = "Asia/Singapore"
COLS = ("usep_price", "reserve_price_CONRESA")


def market(days=20, seed=0, scale_last_day=1.0):
    """Daily-periodic prices with noise; the last day before `now` can be rescaled."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-01", periods=48 * days, freq="30min", tz=TZ)
    slot = np.asarray(ts.hour * 2 + ts.minute // 30)
    base = 100 + 40 * np.sin(slot / 48 * 2 * np.pi)
    usep = base * rng.uniform(0.9, 1.1, len(ts))
    return pd.DataFrame({"interval_start": ts, "usep_price": usep,
                         "reserve_price_CONRESA": 10 + 5 * np.cos(slot / 48 * 2 * np.pi) + rng.uniform(0, 2, len(ts))})


def test_old_method_tuple_is_unchanged():
    assert METHODS == ("perfect", "last_day", "last_week", "profile7")
    assert set(NEW_METHODS) == {"ewma", "profile7_level", "ewma_level"}
    assert ALL_METHODS == METHODS + NEW_METHODS


@pytest.mark.parametrize("method", NEW_METHODS)
def test_new_methods_read_no_future_prices(method):
    m = market()
    now = pd.Timestamp(m["interval_start"].iloc[16 * 48 + 7])
    steps = pd.date_range(now, periods=100, freq="30min")
    before = {c: PriceForecast(m, method).predict(c, now, steps) for c in COLS}
    later = m.copy()
    later.loc[later["interval_start"] > now, list(COLS)] = 1e6
    for c in COLS:
        np.testing.assert_array_equal(before[c], PriceForecast(later, method).predict(c, now, steps))
        assert before[c][0] == m.loc[m["interval_start"] == now, c].item()


def test_ewma_with_long_halflife_is_the_mean_of_fourteen_days():
    m = market()
    now = pd.Timestamp(m["interval_start"].iloc[17 * 48 + 3])
    steps = pd.DatetimeIndex([now + 5 * STEP])
    s = m.set_index("interval_start")["usep_price"]
    out = PriceForecast(m, "ewma", halflife_days=1e9).predict("usep_price", now, steps)
    assert out[0] == pytest.approx(np.mean([s[steps[0] - j * 48 * STEP] for j in range(1, 15)]))


def test_ewma_with_short_halflife_follows_the_latest_day():
    m = market()
    now = pd.Timestamp(m["interval_start"].iloc[17 * 48 + 3])
    steps = pd.DatetimeIndex([now + 5 * STEP])
    s = m.set_index("interval_start")["usep_price"]
    out = PriceForecast(m, "ewma", halflife_days=0.05).predict("usep_price", now, steps)
    assert out[0] == pytest.approx(s[steps[0] - 48 * STEP], rel=1e-3)


def test_ewma_uses_the_days_it_has():
    m = market(days=5)
    now = pd.Timestamp(m["interval_start"].iloc[3 * 48 + 3])
    steps = pd.DatetimeIndex([now + 5 * STEP])
    s = m.set_index("interval_start")["usep_price"]
    out = PriceForecast(m, "ewma", halflife_days=1e9).predict("usep_price", now, steps)
    assert out[0] == pytest.approx(np.mean([s[steps[0] - j * 48 * STEP] for j in (1, 2, 3)]))


@pytest.mark.parametrize("method", ["profile7_level", "ewma_level"])
def test_level_correction_scales_with_the_last_day_and_fades(method):
    m = market()
    now = pd.Timestamp(m["interval_start"].iloc[17 * 48 + 3])
    base_method = "profile7" if method == "profile7_level" else "ewma"
    steps = pd.DatetimeIndex([now + k * STEP for k in (1, 6, 40)])
    flat = PriceForecast(m, base_method).predict("usep_price", now, steps)
    hot = m.copy()
    hot.loc[(hot["interval_start"] > now - 48 * STEP) & (hot["interval_start"] <= now), "usep_price"] *= 1.5
    plain = PriceForecast(hot, base_method).predict("usep_price", now, steps)
    lev = PriceForecast(hot, method, level_tau=6.0).predict("usep_price", now, steps)
    assert (lev > plain).all() and (lev <= 1.5 * plain + 1e-9).all()
    ratio = lev / plain
    assert ratio[0] > ratio[1] > ratio[2] >= 1.0  # the correction fades with the horizon
    assert ratio[0] == pytest.approx(1 + 0.5 * np.exp(-1 / 6), rel=0.1)
    assert (np.abs(PriceForecast(m, method).predict("usep_price", now, steps) / flat - 1) < 0.1).all()


def test_level_correction_is_clipped_and_defined_for_zero_prices():
    m = market()
    m["reserve_price_CONRESA"] = 0.0
    now = pd.Timestamp(m["interval_start"].iloc[17 * 48 + 3])
    steps = pd.date_range(now, periods=10, freq="30min")
    out = PriceForecast(m, "profile7_level").predict("reserve_price_CONRESA", now, steps)
    np.testing.assert_array_equal(out, 0.0)
    wild = m.copy()
    wild.loc[(wild["interval_start"] > now - 48 * STEP) & (wild["interval_start"] <= now), "usep_price"] *= 50
    a = PriceForecast(wild, "profile7_level", level_tau=1e9).predict("usep_price", now, steps[1:])
    b = PriceForecast(wild, "profile7").predict("usep_price", now, steps[1:])
    assert (a / b <= 2.0 + 1e-9).all()


def test_unknown_method_message_lists_new_methods():
    with pytest.raises(ValueError, match="ewma_level"):
        PriceForecast(market(), "nope")
