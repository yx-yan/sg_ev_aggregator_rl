"""Cross-fitting and other-series use of the quantile forecast (reports/13_mpc_residual)."""
import numpy as np
import pandas as pd
import pytest

from sg_ev_rl.forecast.crossfit import CrossFitForecast
from sg_ev_rl.forecast.quantile import QuantileForecast

TZ = "Asia/Singapore"
T0 = pd.Timestamp("2026-01-01", tz=TZ)
DAYS = 44
KW = {"max_rows": 800, "origin_stride": 8}


def market(seed=0, days=DAYS):
    rng = np.random.default_rng(seed)
    ts = pd.date_range(T0, periods=48 * days, freq="30min")
    slot = np.asarray(ts.hour * 2 + ts.minute // 30)
    usep = (100 + 40 * np.sin(slot / 48 * 2 * np.pi)) * np.exp(rng.normal(0, 0.2, len(ts)))
    conres = np.maximum(2, 10 + 8 * np.cos(slot / 48 * 2 * np.pi) + rng.normal(0, 3, len(ts)))
    return pd.DataFrame({"interval_start": ts, "usep_price": usep, "reserve_price_CONRESA": conres})


def day(d):
    return T0 + pd.Timedelta(days=d)


def test_target_mask():
    qf = QuantileForecast(market(), day(30), exclude=[(day(20), day(25))])
    m = qf._pos([day(19), day(20), day(24) + pd.Timedelta(hours=23), day(25)])
    assert qf.target_ok(m).tolist() == [True, False, False, True]


def test_excluded_targets_do_not_enter_the_fit():
    # the excluded range is the end of the fit period, so the only rows that read it are rows with targets in it
    a = market()
    b = a.copy()
    late = b["interval_start"] >= day(25)
    b.loc[late, "usep_price"] *= 3
    ex = [(day(25), day(31))]
    fa = QuantileForecast(a, day(30), exclude=ex, **KW).fit()
    fb = QuantileForecast(b, day(30), exclude=ex, **KW).fit()
    np.testing.assert_array_equal(fa.coef["usep_price"], fb.coef["usep_price"])
    ga = QuantileForecast(a, day(30), **KW).fit()
    gb = QuantileForecast(b, day(30), **KW).fit()
    assert not np.allclose(ga.coef["usep_price"], gb.coef["usep_price"])


def test_no_exclusion_is_the_plain_fit():
    a = QuantileForecast(market(), day(30), **KW).fit()
    b = QuantileForecast(market(), day(30), exclude=(), **KW).fit()
    for c in a.coef:
        np.testing.assert_array_equal(a.coef[c], b.coef[c])


@pytest.fixture(scope="module")
def qf():
    return QuantileForecast(market(), day(30), **KW).fit()


def test_with_series_same_series_same_forecast_and_no_look_ahead(qf):
    now = day(33) + pd.Timedelta(hours=7)
    steps = pd.date_range(now, periods=60, freq="30min")
    same = qf.with_series(market())
    np.testing.assert_array_equal(same.predict("usep_price", now, steps), qf.predict("usep_price", now, steps))
    m2 = market()
    m2.loc[m2["interval_start"] > now, "usep_price"] = 1e6
    np.testing.assert_array_equal(qf.with_series(m2).predict("usep_price", now, steps),
                                  qf.predict("usep_price", now, steps))
    assert qf.coef  # the original keeps its own series
    assert qf.y["usep_price"].max() < 1e6


def test_level_equivariance(qf):
    now = day(36)
    steps = pd.date_range(now, periods=100, freq="30min")
    m = market()
    for k in (0.5, 2.0, 3.3):
        mk = m.copy()
        mk["usep_price"] *= k
        np.testing.assert_allclose(qf.with_series(mk).quantiles("usep_price", now, steps),
                                   k * qf.quantiles("usep_price", now, steps), rtol=1e-9)


def test_history_window(qf):
    now = day(20)
    h = qf.history("usep_price", now, 336)
    assert len(h) == 336 and h[-1] == qf.y["usep_price"][qf._pos([now])[0]]
    assert len(qf.history("usep_price", T0 + pd.Timedelta(hours=2), 336)) == 5


def test_crossfit_dispatches_by_fold_and_leaves_its_targets_out():
    folds = [(day(14), day(22)), (day(22), day(30))]
    cf = CrossFitForecast.fit(market(), day(30), folds=folds, buffer=pd.Timedelta(days=2), **KW)
    assert cf.model(day(15)) is cf.folds[0].model and cf.model(day(29)) is cf.folds[1].model
    with pytest.raises(ValueError):
        cf.model(day(31))
    f0 = cf.folds[0].model
    assert f0.exclude == ((day(14), day(24)),)
    now = day(21)
    steps = pd.date_range(now, periods=48, freq="30min")
    assert f0.target_ok(f0._pos(steps)).sum() == 0  # every target of a forecast from fold 0 was left out
    np.testing.assert_array_equal(cf.predict("usep_price", now, steps), f0.predict("usep_price", now, steps))
    m2 = market(seed=1)
    cf2 = cf.with_series(m2)
    np.testing.assert_array_equal(cf2.predict("usep_price", now, steps),
                                  f0.with_series(m2).predict("usep_price", now, steps))
