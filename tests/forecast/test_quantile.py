import numpy as np
import pandas as pd
import pytest

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.forecast.quantile import (
    BUCKET_EDGES,
    TAUS,
    QuantileForecast,
    QuantilePoint,
    bucket_of,
    features,
    fit_quantile_regression,
    pinball,
)

TZ = "Asia/Singapore"
COLS = ("usep_price", "reserve_price_CONRESA")
DAYS, FIT_DAY = 40, 28


def market(seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-01", periods=48 * DAYS, freq="30min", tz=TZ)
    slot = np.asarray(ts.hour * 2 + ts.minute // 30)
    usep = (100 + 40 * np.sin(slot / 48 * 2 * np.pi)) * np.exp(rng.normal(0, 0.2, len(ts)))
    conres = np.maximum(0, 10 + 8 * np.cos(slot / 48 * 2 * np.pi) + rng.normal(0, 5, len(ts)))
    return pd.DataFrame({"interval_start": ts, "usep_price": usep, "reserve_price_CONRESA": conres})


def fit_end():
    return pd.Timestamp("2026-01-01", tz=TZ) + pd.Timedelta(days=FIT_DAY)


@pytest.fixture(scope="module")
def mkt():
    return market()


@pytest.fixture(scope="module")
def qf(mkt):
    return QuantileForecast(mkt, fit_end(), max_rows=1500, origin_stride=8).fit()


def test_quantile_regression_recovers_empirical_quantile():
    rng = np.random.default_rng(1)
    y = rng.exponential(2.0, 400)
    for tau in (0.1, 0.5, 0.9):
        b = fit_quantile_regression(np.ones((400, 1)), y, tau)
        assert b[0] == pytest.approx(np.quantile(y, tau), abs=0.05)


def test_quantile_regression_with_a_slope():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 1, 2000)
    y = 1 + 2 * x + rng.normal(0, 0.1, 2000)
    b = fit_quantile_regression(np.column_stack([np.ones(2000), x]), y, 0.5)
    assert b == pytest.approx([1.0, 2.0], abs=0.05)


def test_pinball_is_zero_for_exact_quantiles_and_asymmetric():
    y = np.array([1.0, 2.0])
    assert pinball(y, np.tile(y[:, None], (1, len(TAUS)))) == 0.0
    assert pinball(np.array([1.0]), np.array([[0.0]]), taus=(0.9,)) == pytest.approx(0.9)  # under-forecast costs tau
    assert pinball(np.array([0.0]), np.array([[1.0]]), taus=(0.9,)) == pytest.approx(0.1)


def test_buckets():
    h = np.array([1, 2, 3, 4, 7, 8, 63, 64, 127, 128, 500])
    b = bucket_of(h)
    assert b.tolist() == [0, 1, 1, 2, 2, 3, 5, 6, 6, 6, 6]
    assert b.max() == len(BUCKET_EDGES) - 2


def test_features_match_the_point_forecast_and_scale(mkt):
    n, h = 25 * 48 + 11, np.array([1, 5, 49, 100])
    f, scale = features(mkt["usep_price"].to_numpy(), np.full(4, n), h, halflife_days=3.0)
    now = mkt["interval_start"].iloc[n]
    steps = pd.DatetimeIndex([now + k * pd.Timedelta(minutes=30) for k in h])
    prof = PriceForecast(mkt, "profile7").predict("usep_price", now, steps)
    ewma = PriceForecast(mkt, "ewma", halflife_days=3.0).predict("usep_price", now, steps)
    np.testing.assert_allclose(f[:, 1] * scale, prof)
    np.testing.assert_allclose(f[:, 2] * scale, ewma)
    assert scale[0] == pytest.approx(mkt["usep_price"].iloc[n - 335:n + 1].mean())


def test_features_with_too_little_history_are_nan(mkt):
    f, _ = features(mkt["usep_price"].to_numpy(), np.array([100]), np.array([3]), 3.0)
    assert np.isnan(f).any()


def test_fit_reads_nothing_after_fit_end(mkt):
    later = mkt.copy()
    later.loc[later["interval_start"] >= fit_end(), list(COLS)] = 1e6
    a = QuantileForecast(mkt, fit_end(), max_rows=800, origin_stride=8).fit()
    b = QuantileForecast(later, fit_end(), max_rows=800, origin_stride=8).fit()
    for c in COLS:
        np.testing.assert_array_equal(a.coef[c], b.coef[c])
    assert a.rho_time == b.rho_time and a.rho_cross == b.rho_cross


def test_predictions_read_no_price_after_now(mkt, qf):
    now = pd.Timestamp(mkt["interval_start"].iloc[(FIT_DAY + 3) * 48 + 9])
    steps = pd.date_range(now, periods=70, freq="30min")
    later = mkt.copy()
    later.loc[later["interval_start"] > now, list(COLS)] = 1e6
    qf2 = QuantileForecast(later, fit_end(), max_rows=1500, origin_stride=8)
    qf2.coef, qf2.rho_time, qf2.rho_cross = qf.coef, qf.rho_time, qf.rho_cross  # same fitted model, other future
    for c in COLS:
        np.testing.assert_array_equal(qf.quantiles(c, now, steps), qf2.quantiles(c, now, steps))
        np.testing.assert_array_equal(qf.predict_mean(c, now, steps), qf2.predict_mean(c, now, steps))
    s1 = qf.sample(now, steps, 6, np.random.default_rng(3))
    s2 = qf2.sample(now, steps, 6, np.random.default_rng(3))
    for c in COLS:
        np.testing.assert_array_equal(s1[c], s2[c])


def test_quantiles_are_sorted_nonnegative_and_known_now(mkt, qf):
    now = pd.Timestamp(mkt["interval_start"].iloc[(FIT_DAY + 2) * 48 + 4])
    steps = pd.date_range(now, periods=120, freq="30min")
    for c in COLS:
        q = qf.quantiles(c, now, steps)
        assert q.shape == (120, len(TAUS))
        assert (np.diff(q, axis=1) >= 0).all() and (q >= 0).all()
        assert (q[0] == mkt[c].iloc[(FIT_DAY + 2) * 48 + 4]).all()
    with pytest.raises(ValueError, match="before now"):
        qf.quantiles(COLS[0], now, pd.DatetimeIndex([now - pd.Timedelta(minutes=30)]))


def test_quantiles_are_roughly_calibrated_out_of_sample(mkt, qf):
    truth = mkt.set_index("interval_start")
    hits, n = {t: 0 for t in (1, 3, 5)}, 0
    for o in pd.date_range(fit_end() + pd.Timedelta(days=1), periods=40, freq="6h"):
        steps = pd.date_range(o, periods=24, freq="30min")
        q = qf.quantiles(COLS[0], o, steps)[1:]
        y = truth[COLS[0]].reindex(steps).to_numpy()[1:]
        for j in hits:
            hits[j] += (y <= q[:, j]).sum()
        n += len(y)
    # tau = 0.1, 0.5, 0.9: coverage within 0.12 on 900 correlated points of synthetic data
    for j, tau in zip(hits, (0.1, 0.5, 0.9), strict=True):
        assert hits[j] / n == pytest.approx(tau, abs=0.12)


def test_samples_shape_known_now_and_marginals(mkt, qf):
    now = pd.Timestamp(mkt["interval_start"].iloc[(FIT_DAY + 2) * 48 + 4])
    steps = pd.date_range(now, periods=30, freq="30min")
    s = qf.sample(now, steps, 400, np.random.default_rng(0))
    for c in COLS:
        assert s[c].shape == (400, 30)
        assert (s[c][:, 0] == mkt[c].iloc[(FIT_DAY + 2) * 48 + 4]).all()
        q = qf.quantiles(c, now, steps)
        # the sample median at a step is the median quantile (within sampling noise)
        assert np.median(s[c][:, 10]) == pytest.approx(q[10, 3], rel=0.15, abs=2.0)
        assert s[c].min() >= q[:, 0].min() - 1e-9 and s[c].max() <= q[:, -1].max() + 1e-9
    # antithetic pairs: the mean over the sample is close to the predictive mean
    assert s[COLS[0]][:, 10].mean() == pytest.approx(qf.predict_mean(COLS[0], now, steps)[10], rel=0.1)


def test_samples_are_autocorrelated_and_reproducible(mkt, qf):
    now = pd.Timestamp(mkt["interval_start"].iloc[(FIT_DAY + 2) * 48 + 4])
    steps = pd.date_range(now, periods=40, freq="30min")
    a = qf.sample(now, steps, 300, np.random.default_rng(5))[COLS[0]]
    b = qf.sample(now, steps, 300, np.random.default_rng(5))[COLS[0]]
    np.testing.assert_array_equal(a, b)
    z = (a - a.mean(axis=0)) / (a.std(axis=0) + 1e-9)
    lag1 = np.mean(z[:, 5:-1] * z[:, 6:])
    assert lag1 == pytest.approx(qf.rho_time[COLS[0]], abs=0.2)


def test_point_adapters(mkt, qf):
    now = pd.Timestamp(mkt["interval_start"].iloc[(FIT_DAY + 2) * 48 + 4])
    steps = pd.date_range(now, periods=20, freq="30min")
    med, mean = QuantilePoint(qf, "median"), QuantilePoint(qf, "mean")
    assert (med.method, mean.method) == ("qr_median", "qr_mean")
    np.testing.assert_array_equal(med.predict(COLS[0], now, steps), qf.quantiles(COLS[0], now, steps)[:, 3])
    assert mean.predict(COLS[0], now, steps).shape == (20,)
    with pytest.raises(ValueError):
        QuantilePoint(qf, "mode")


def test_unfitted_and_short_history_errors(mkt):
    raw = QuantileForecast(mkt, fit_end())
    now = pd.Timestamp(mkt["interval_start"].iloc[100])
    with pytest.raises(RuntimeError, match="fit"):
        raw.quantiles(COLS[0], now, pd.DatetimeIndex([now]))
    qf = QuantileForecast(mkt, fit_end(), max_rows=800, origin_stride=8).fit()
    with pytest.raises(ValueError, match="too short"):
        qf.quantiles(COLS[0], now, pd.date_range(now, periods=5, freq="30min"))
    with pytest.raises(ValueError, match="grid"):
        QuantileForecast(mkt.iloc[::2], fit_end())
