"""Regime detector (design note section 3): no look-ahead, the MPC's own forecast, 2025-only thresholds, hysteresis."""
import numpy as np
import pandas as pd
import pytest

from sg_ev_rl.forecast.crossfit import CrossFitForecast
from sg_ev_rl.forecast.quantile import TAUS, QuantileForecast
from sg_ev_rl.forecast.regime import (
    HOLD,
    LEVELS,
    LONG,
    SIGNALS,
    WEEK,
    RegimeDetector,
    cusum,
    errors,
    one_step_forecast,
    signals,
)

TZ = "Asia/Singapore"
T0 = pd.Timestamp("2026-01-01", tz=TZ)
DAYS = 50
KW = {"max_rows": 800, "origin_stride": 8}


def market(seed=0, days=DAYS):
    rng = np.random.default_rng(seed)
    ts = pd.date_range(T0, periods=48 * days, freq="30min")
    slot = np.asarray(ts.hour * 2 + ts.minute // 30)
    usep = (100 + 40 * np.sin(slot / 48 * 2 * np.pi)) * np.exp(rng.normal(0, 0.2, len(ts)))
    usep[rng.random(len(ts)) < 0.01] *= 4
    conres = np.maximum(2, 10 + 8 * np.cos(slot / 48 * 2 * np.pi) + rng.normal(0, 3, len(ts)))
    return pd.DataFrame({"interval_start": ts, "usep_price": usep, "reserve_price_CONRESA": conres})


@pytest.fixture(scope="module")
def qf():
    return QuantileForecast(market(), T0 + pd.Timedelta(days=30), **KW).fit()


def test_one_step_forecast_is_the_mpc_forecast(qf):
    f = one_step_forecast(qf)
    ts = pd.DatetimeIndex(market()["interval_start"])
    assert np.isnan(f[:WEEK]).all() and np.isfinite(f[WEEK + 1:]).all()  # h = 1 needs 7 days of history
    for t in (14 * 48 + 1, 900, 2000, len(f) - 1):
        q = qf.quantiles("usep_price", ts[t - 1], ts[t - 1:t + 1])
        assert f[t] == pytest.approx(q[1, TAUS.index(0.5)], rel=1e-12)


def test_crossfit_one_step_uses_the_fold_of_the_decision_time():
    m = market()
    d = [T0 + pd.Timedelta(days=x) for x in (14, 22, 30)]
    folds = [(d[0], d[1]), (d[1], d[2])]
    cf = CrossFitForecast.fit(m, T0 + pd.Timedelta(days=30), folds=folds, buffer=pd.Timedelta(days=2), **KW)
    f = one_step_forecast(cf)
    t = 20 * 48 + 7
    np.testing.assert_allclose(f[t], one_step_forecast(cf.folds[0].model)[t], rtol=1e-12)
    t = 25 * 48
    np.testing.assert_allclose(f[t], one_step_forecast(cf.folds[1].model)[t], rtol=1e-12)
    assert np.isnan(f[31 * 48])  # outside every fold


def test_nothing_reads_the_future(qf):
    m = market()
    y = m["usep_price"].to_numpy()
    det = RegimeDetector.fit(y, one_step_forecast(qf), np.arange(len(y)) < 40 * 48)
    base = det.evaluate(y, one_step_forecast(qf))
    cut = 41 * 48 + 5
    m2 = m.copy()
    m2.loc[cut + 1:, "usep_price"] = 5000.0
    y2 = m2["usep_price"].to_numpy()
    alt = det.evaluate(y2, one_step_forecast(qf.with_series(m2)))
    pd.testing.assert_frame_equal(base.iloc[:cut + 1], alt.iloc[:cut + 1])
    assert alt["gate_q99"].iloc[cut + 2:].all()  # and the change is seen once it happens


def test_signal_definitions():
    rng = np.random.default_rng(3)
    y = 100 * np.exp(rng.normal(0, 0.05, LONG + 200))
    y[-10] = 1000.0
    f = np.full(len(y), 100.0)
    sig = signals(y, f, k=0.05)
    assert np.isnan(sig["spike_count"][:2 * WEEK - 2]).all() and np.isnan(sig["level_ratio"][:LONG - 1]).all()
    assert sig["spike_count"].iloc[-1] == 1.0
    assert sig["level_ratio"].iloc[-1] == pytest.approx(np.median(y[-144:]) / np.median(y[-LONG:]))
    e = errors(y, f)
    assert np.isnan(e[:WEEK]).all()
    assert e[-10] == pytest.approx(900 / y[-10 - WEEK:-10].mean())


def test_cusum():
    e = np.array([np.nan, 0.1, 0.5, 0.5, np.nan, 0.0, 0.0, 0.0])
    g = cusum(e, 0.2)
    assert np.isnan(g[0])
    np.testing.assert_allclose(g[1:], [0.0, 0.3, 0.6, 0.6, 0.4, 0.2, 0.0], atol=1e-12)


def test_thresholds_come_from_the_mask_only(qf):
    y = market()["usep_price"].to_numpy()
    f = one_step_forecast(qf)
    mask = np.arange(len(y)) < 40 * 48
    det = RegimeDetector.fit(y, f, mask)
    y2 = y.copy()
    y2[40 * 48:] *= 10
    det2 = RegimeDetector.fit(y2, f, mask)
    assert det.to_dict() == det2.to_dict()
    for name in LEVELS:
        assert set(det.thresholds[name]) == set(SIGNALS)
    assert all(det.thresholds["q99"][s] >= det.thresholds["q95"][s] for s in SIGNALS)
    assert RegimeDetector.from_dict(det.to_dict()) == det


def test_gate_holds_for_a_day_after_the_last_alarm():
    det = RegimeDetector(0.1, {"q99": {"cusum": 1.0, "spike_count": 1e9, "level_ratio": 1e9}})
    n = 200
    sig = pd.DataFrame({"cusum": np.zeros(n), "spike_count": np.zeros(n), "level_ratio": np.ones(n)})
    sig.loc[[50, 60], "cusum"] = 2.0
    sig.loc[:9, "cusum"] = np.nan  # undefined = no alarm
    g = det.gate(sig, "q99")
    assert not g[:50].any()
    assert g[50:60 + HOLD].all()
    assert not g[60 + HOLD:].any()


def test_in_control_cusum_does_not_drift():
    # right-skewed errors like the real ones: with k = 1.5 x mean the CUSUM keeps resetting
    rng = np.random.default_rng(0)
    y = 100 * np.exp(rng.normal(0, 0.3, 48 * 400))
    f = np.full(len(y), 100.0)
    det = RegimeDetector.fit(y, f, np.ones(len(y), bool))
    g = signals(y, f, det.k)["cusum"].to_numpy()
    assert det.k == pytest.approx(1.5 * np.nanmean(errors(y, f)))
    assert np.nanmax(g) < 5 and (g == 0).mean() > 0.3
