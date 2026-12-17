import numpy as np
import pandas as pd
import pytest

from sg_ev_rl.forecast.quantile import QuantileForecast
from sg_ev_rl.forecast.spike_scenarios import DAY, PRICE_CAP, SpikePool, trailing_median

TZ = "Asia/Singapore"


def series(days=40, seed=0, spike_slot=36, spike_days=range(10, 40, 3)):
    """Flat 100 with noise, and a 3-step spike of 5x at `spike_slot` on `spike_days`."""
    rng = np.random.default_rng(seed)
    y = 100 * np.exp(rng.normal(0, 0.05, days * DAY))
    for d in spike_days:
        y[d * DAY + spike_slot:d * DAY + spike_slot + 3] *= 5
    return y


def test_trailing_median_uses_only_the_past():
    y = np.arange(1000.0)
    m = trailing_median(y, 10)
    assert np.isnan(m[:9]).all()
    assert m[9] == np.median(y[:10]) and m[500] == np.median(y[491:501])
    y2 = y.copy()
    y2[600:] = 1e9
    np.testing.assert_array_equal(trailing_median(y2, 10)[:600], m[:600])


def test_pool_finds_the_events_and_their_slot():
    y = series()
    slots = np.arange(len(y)) % DAY
    pool = SpikePool.fit(y, len(y), slots)
    assert len(pool.ratios) == 10
    assert all(len(r) == 3 and (r > 4).all() and (r < 6).all() for r in pool.ratios)
    assert np.argmax(pool.onset_rate) in range(34, 39)
    assert pool.onset_rate.sum() == pytest.approx(pool.rate_per_day, rel=1e-9)
    assert pool.rate_per_day == pytest.approx(10 / (40 - 7 + 1 / DAY), rel=0.05)


def test_pool_ignores_everything_after_end():
    y = series()
    slots = np.arange(len(y)) % DAY
    end = 20 * DAY
    a = SpikePool.fit(y, end, slots)
    y2 = y.copy()
    y2[end:] = 1e6
    b = SpikePool.fit(y2, end, slots)
    assert a.rate_per_day == b.rate_per_day and len(a.ratios) == len(b.ratios)
    np.testing.assert_array_equal(a.onset_rate, b.onset_rate)


def test_pool_without_spikes_raises():
    with pytest.raises(ValueError, match="no spike"):
        SpikePool.fit(np.full(20 * DAY, 100.0), 20 * DAY, np.arange(20 * DAY) % DAY)


def test_overlay_never_lowers_prices_keeps_step0_and_caps():
    y = series()
    pool = SpikePool.fit(y, len(y), np.arange(len(y)) % DAY)
    rng = np.random.default_rng(0)
    base = np.full((200, 96), 100.0)
    slots = np.arange(96) % DAY
    out = pool.overlay(base, slots, 100.0, rng, rate_scale=3.0)
    assert (out >= base).all() and (out[:, 0] == 100).all() and out.max() <= PRICE_CAP
    assert (out > base).any()
    np.testing.assert_array_equal(pool.overlay(base, slots, 100.0, rng, rate_scale=0.0), base)


def test_overlay_spikes_start_in_the_spike_hours_and_scale_with_the_level():
    y = series(spike_days=range(10, 40))
    pool = SpikePool.fit(y, len(y), np.arange(len(y)) % DAY)
    slots = np.arange(DAY) % DAY
    base = np.full((400, DAY), 100.0)
    out1 = pool.overlay(base, slots, 100.0, np.random.default_rng(1), rate_scale=1.0)
    hit = np.nonzero((out1 > base).any(axis=0))[0]
    assert hit.min() >= 30 and hit.max() <= 45  # spikes only around slot 36 (+ smoothing, + run length)
    out2 = pool.overlay(base, slots, 200.0, np.random.default_rng(1), rate_scale=1.0)
    assert out2.max() == pytest.approx(2 * out1.max(), rel=1e-9)  # the spike size follows the level


def test_overlay_event_frequency_follows_rate_scale():
    y = series(spike_days=range(10, 40))  # one event per day
    pool = SpikePool.fit(y, len(y), np.arange(len(y)) % DAY)
    base = np.full((2000, 2 * DAY), 100.0)
    slots = np.arange(2 * DAY) % DAY
    n1 = ((pool.overlay(base, slots, 100.0, np.random.default_rng(2), 1.0) > 300).any(axis=1)).mean()
    n2 = ((pool.overlay(base, slots, 100.0, np.random.default_rng(2), 0.5) > 300).any(axis=1)).mean()
    assert n1 > n2 > 0.3  # about 1 - exp(-2) at scale 1 over two days, about 1 - exp(-1) at 0.5
    assert n1 == pytest.approx(1 - np.exp(-2), abs=0.08)


def test_pool_from_forecast_uses_the_fit_period_only():
    y = series()
    ts = pd.date_range("2026-01-01", periods=len(y), freq="30min", tz=TZ)
    mkt = pd.DataFrame({"interval_start": ts, "usep_price": y, "reserve_price_CONRESA": 10.0})
    qf = QuantileForecast(mkt, ts[20 * DAY])
    pool = SpikePool.from_forecast(qf)
    ref = SpikePool.fit(y, 20 * DAY, np.arange(len(y)) % DAY)
    assert len(pool.ratios) == len(ref.ratios)
    np.testing.assert_allclose(pool.onset_rate, ref.onset_rate)
