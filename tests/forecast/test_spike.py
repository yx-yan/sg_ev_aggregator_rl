import numpy as np
import pandas as pd
import pytest

from sg_ev_rl.forecast.quantile import COLS, TAUS
from sg_ev_rl.forecast.spike import (
    EXOG_COLS,
    N_EXOG_FEATURES,
    CausalExogenousTable,
    ExogenousPoint,
    ExogenousQuantileForecast,
    SpikeClassifier,
    SpikeScenarioForecast,
    SpikeUpliftForecast,
    fit_logistic_regression,
)
from sg_ev_rl.scenarios.episodes import Episode
from sg_ev_rl.scheduling.mpc import RollingMPC
from sg_ev_rl.scheduling.scenario_mpc import ScenarioMPC
from sg_ev_rl.sim.fleet_env import FleetCore

TZ = "Asia/Singapore"
ALL_INPUT_COLS = (*COLS, *EXOG_COLS)
DAYS, FIT_DAY = 42, 30


def synthetic_market(seed: int = 0) -> pd.DataFrame:
    """Synthetic half-hourly market whose USEP spikes are driven by net-demand peaks and solar drops."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-01", periods=48 * DAYS, freq="30min", tz=TZ)
    slot = np.asarray(ts.hour * 2 + ts.minute // 30)
    wknd = np.asarray(ts.day_of_week >= 5, float)

    solar_clear = np.maximum(0.0, np.sin((slot - 14) / 20 * np.pi)) * 500.0
    solar_clear[(slot < 14) | (slot > 34)] = 0.0
    cloud = rng.uniform(0.3, 1.0, len(ts))
    solar = solar_clear * cloud

    gross = 6800.0 - 450.0 * wknd + 650.0 * np.sin((slot - 10) / 48 * 2 * np.pi) + rng.normal(0, 90, len(ts))
    net_dem = gross - solar
    tight = (net_dem > 7150.0).astype(float)
    tcl = np.where(tight > 0, rng.uniform(0, 25, len(ts)), 0.0)

    base_usep = 105.0 + 0.03 * (net_dem - 6400.0) + rng.normal(0, 6.0, len(ts))
    spike_jump = np.where((net_dem > 7100.0) & (rng.uniform(0, 1, len(ts)) < 0.45), rng.uniform(140, 280, len(ts)), 0.0)
    usep = np.maximum(40.0, base_usep + spike_jump)
    conres = np.maximum(0.5, 6.0 + 12.0 * tight + rng.normal(0, 2.0, len(ts)))

    return pd.DataFrame({
        "interval_start": ts,
        "usep_price": usep,
        "reserve_price_CONRESA": conres,
        "demand_mw": net_dem,
        "solar_mw": solar,
        "tcl_mw": tcl,
    })


def fit_end() -> pd.Timestamp:
    return pd.Timestamp("2026-01-01", tz=TZ) + pd.Timedelta(days=FIT_DAY)


@pytest.fixture(scope="module")
def mkt() -> pd.DataFrame:
    return synthetic_market()


@pytest.fixture(scope="module")
def fitted(mkt):
    fe = fit_end()
    tbl = CausalExogenousTable(mkt)
    exqf = ExogenousQuantileForecast(mkt, fe, max_rows=1200, origin_stride=8, seed=0, table=tbl).fit()
    clf = SpikeClassifier(mkt, fe, exogenous=True, max_rows=2000, origin_stride=6, seed=0, table=tbl).fit()
    clf_p = SpikeClassifier(mkt, fe, exogenous=False, max_rows=2000, origin_stride=6, seed=0).fit()
    return exqf, clf, clf_p


def test_logistic_regression_recovers_parameters_and_handles_constant_target():
    rng = np.random.default_rng(7)
    x1 = rng.normal(0, 1, 3000)
    x = np.column_stack([np.ones(len(x1)), x1])
    p = 1.0 / (1.0 + np.exp(-(-1.2 + 1.8 * x1)))
    y = rng.binomial(1, p).astype(float)
    w, mu, sd = fit_logistic_regression(x, y, l2=0.1)
    logits = ((x - mu) / sd) @ w
    probs = 1.0 / (1.0 + np.exp(-logits))
    assert np.corrcoef(probs, p)[0, 1] > 0.99
    assert probs.mean() == pytest.approx(y.mean(), abs=0.02)

    w0, _, _ = fit_logistic_regression(x[:50], np.zeros(50))
    w1, _, _ = fit_logistic_regression(x[:50], np.ones(50))
    assert w0[0] < -10.0 and w1[0] > 10.0


def test_fit_reads_nothing_after_fit_end(mkt):
    fe = fit_end()
    corrupted = mkt.copy()
    corrupted.loc[corrupted["interval_start"] >= fe, list(ALL_INPUT_COLS)] = 1e6

    q1 = ExogenousQuantileForecast(mkt, fe, max_rows=600, origin_stride=10, seed=0).fit()
    q2 = ExogenousQuantileForecast(corrupted, fe, max_rows=600, origin_stride=10, seed=0).fit()
    for c in COLS:
        np.testing.assert_array_equal(q1.coef[c], q2.coef[c])
    assert q1.rho_time == q2.rho_time and q1.rho_cross == q2.rho_cross

    for exog in (True, False):
        c1 = SpikeClassifier(mkt, fe, exogenous=exog, max_rows=800, origin_stride=10, seed=0).fit()
        c2 = SpikeClassifier(corrupted, fe, exogenous=exog, max_rows=800, origin_stride=10, seed=0).fit()
        np.testing.assert_array_equal(c1.weights, c2.weights)
        np.testing.assert_array_equal(c1.mean, c2.mean)
        np.testing.assert_array_equal(c1.std, c2.std)
        np.testing.assert_array_equal(c1.spike_ratio, c2.spike_ratio)
        np.testing.assert_array_equal(c1.spike_p90_ratio, c2.spike_p90_ratio)


def test_predictions_and_scenarios_read_nothing_after_now(mkt, fitted):
    exqf, clf, clf_p = fitted
    fe = fit_end()
    now = pd.Timestamp(mkt["interval_start"].iloc[(FIT_DAY + 4) * 48 + 13])
    steps = pd.date_range(now, periods=72, freq="30min")

    future_mut = mkt.copy()
    future_mut.loc[future_mut["interval_start"] > now, list(ALL_INPUT_COLS)] = 1e6

    # Fresh instances built on the future-corrupted table, fitted on < fit_end (which is <= now).
    tbl2 = CausalExogenousTable(future_mut)
    exqf2 = ExogenousQuantileForecast(future_mut, fe, max_rows=1200, origin_stride=8, seed=0, table=tbl2).fit()
    clf2 = SpikeClassifier(future_mut, fe, exogenous=True, max_rows=2000, origin_stride=6, seed=0, table=tbl2).fit()
    clf_p2 = SpikeClassifier(future_mut, fe, exogenous=False, max_rows=2000, origin_stride=6, seed=0).fit()

    for c in COLS:
        np.testing.assert_array_equal(exqf.quantiles(c, now, steps), exqf2.quantiles(c, now, steps))
        np.testing.assert_array_equal(exqf.predict(c, now, steps), exqf2.predict(c, now, steps))
        np.testing.assert_array_equal(exqf.predict_mean(c, now, steps), exqf2.predict_mean(c, now, steps))

    assert clf.threshold(now) == clf2.threshold(now)
    np.testing.assert_array_equal(clf.predict_proba(now, steps), clf2.predict_proba(now, steps))
    np.testing.assert_array_equal(clf_p.predict_proba(now, steps), clf_p2.predict_proba(now, steps))

    up1 = SpikeUpliftForecast(exqf, clf, alpha=1.0)
    up2 = SpikeUpliftForecast(exqf2, clf2, alpha=1.0)
    for c in COLS:
        np.testing.assert_array_equal(up1.predict(c, now, steps), up2.predict(c, now, steps))

    sc1 = SpikeScenarioForecast(exqf, clf).sample(now, steps, 8, np.random.default_rng(11))
    sc2 = SpikeScenarioForecast(exqf2, clf2).sample(now, steps, 8, np.random.default_rng(11))
    for c in COLS:
        np.testing.assert_array_equal(sc1[c], sc2[c])


def test_ex_post_and_audited_out_columns_are_never_read(mkt):
    fe = fit_end()
    now = pd.Timestamp(mkt["interval_start"].iloc[(FIT_DAY + 2) * 48 + 5])
    steps = pd.date_range(now, periods=48, freq="30min")

    with_expost = mkt.copy()
    for bad_col in (
        "nem_demand_forecast_mw",
        "nem_demand_actual_mw",
        "system_demand_actual_mw",
        "gen_ccgt_cogen_trigen_mwh",
        "gen_import_mwh",
        "wep_price",
        "afp_price",
        "heur_price",
        "regulation_ref_price",
    ):
        with_expost[bad_col] = np.nan

    q1 = ExogenousQuantileForecast(mkt, fe, max_rows=500, origin_stride=12, seed=0).fit()
    c1 = SpikeClassifier(mkt, fe, max_rows=500, origin_stride=12, seed=0).fit()

    with_expost["nem_demand_forecast_mw"] = 1e9
    with_expost["wep_price"] = -1e9
    q2 = ExogenousQuantileForecast(with_expost, fe, max_rows=500, origin_stride=12, seed=0).fit()
    c2 = SpikeClassifier(with_expost, fe, max_rows=500, origin_stride=12, seed=0).fit()

    np.testing.assert_array_equal(
        SpikeUpliftForecast(q1, c1, 1.0).predict("usep_price", now, steps),
        SpikeUpliftForecast(q2, c2, 1.0).predict("usep_price", now, steps),
    )


def test_mpc_controllers_do_not_peek_past_now(mkt, fitted):
    exqf, clf, _ = fitted
    fe = fit_end()
    start_idx = (FIT_DAY + 3) * 48
    sub_mkt = mkt.iloc[start_idx : start_idx + 24].reset_index(drop=True)
    ts = pd.DatetimeIndex(sub_mkt["interval_start"])
    sessions = pd.DataFrame({
        "battery_kwh": [60.0],
        "soc_arrival": [0.3],
        "p_charge_max_kw": [7.4],
        "p_discharge_max_kw": [0.0],
        "v2g_capable": [False],
        "need_kwh": [18.0],
    })
    ep = Episode(
        scenario_id="t",
        start=ts[0].date(),
        n_steps=len(ts),
        sessions=sessions,
        avail=np.ones((1, len(ts))),
        usep=sub_mkt["usep_price"].to_numpy(),
        regulation_price=np.zeros(len(ts)),
        demand_gross_mw=sub_mkt["demand_mw"].to_numpy() + sub_mkt["solar_mw"].to_numpy(),
        usep_pct_7d=np.full(len(ts), 0.5),
        timestamps=ts,
        n_ports=1,
        fleet_kw=7.4,
        contingency_reserve_price=sub_mkt["reserve_price_CONRESA"].to_numpy(),
    )
    now = ep.timestamps[0]
    mut = mkt.copy()
    mut.loc[mut["interval_start"] > now, list(ALL_INPUT_COLS)] = 1e6
    tbl2 = CausalExogenousTable(mut)
    exqf2 = ExogenousQuantileForecast(mut, fe, max_rows=1200, origin_stride=8, seed=0, table=tbl2).fit()
    clf2 = SpikeClassifier(mut, fe, exogenous=True, max_rows=2000, origin_stride=6, seed=0, table=tbl2).fit()

    c_up1 = RollingMPC(SpikeUpliftForecast(exqf, clf, alpha=1.0))
    c_up2 = RollingMPC(SpikeUpliftForecast(exqf2, clf2, alpha=1.0))
    for a, b in zip(c_up1.plan(FleetCore(ep)), c_up2.plan(FleetCore(ep)), strict=True):
        np.testing.assert_allclose(a, b)

    c_sc1 = ScenarioMPC(SpikeScenarioForecast(exqf, clf), n_scenarios=4, seed=0)
    c_sc2 = ScenarioMPC(SpikeScenarioForecast(exqf2, clf2), n_scenarios=4, seed=0)
    for a, b in zip(c_sc1.plan(FleetCore(ep)), c_sc2.plan(FleetCore(ep)), strict=True):
        np.testing.assert_allclose(a, b)


def test_exogenous_features_improve_out_of_sample_spike_auc(mkt, fitted):
    _, clf_exog, clf_price = fitted
    truth = mkt["usep_price"].to_numpy()
    p_ex, p_pr, ys = [], [], []
    for idx in range((FIT_DAY + 1) * 48, len(mkt) - 24, 8):
        now = pd.Timestamp(mkt["interval_start"].iloc[idx])
        steps = pd.date_range(now, periods=24, freq="30min")
        thr = clf_exog.threshold(now)
        ys.append((truth[idx + 1 : idx + 24] >= thr).astype(float))
        p_ex.append(clf_exog.predict_proba(now, steps)[1:])
        p_pr.append(clf_price.predict_proba(now, steps)[1:])
    y = np.concatenate(ys)
    pe, pp = np.concatenate(p_ex), np.concatenate(p_pr)

    def auc(scores):
        ranks = np.argsort(np.argsort(scores)) + 1.0
        n1 = y.sum()
        return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))

    assert auc(pe) > auc(pp) + 0.05


def test_shapes_monotonic_uplift_and_errors(mkt, fitted):
    exqf, clf, _ = fitted
    now = pd.Timestamp(mkt["interval_start"].iloc[(FIT_DAY + 2) * 48 + 6])
    steps = pd.date_range(now, periods=30, freq="30min")

    f, scale = exqf.table.build("usep_price", np.full(5, (FIT_DAY + 2) * 48 + 6), np.arange(1, 6))
    assert f.shape == (5, N_EXOG_FEATURES) and np.isfinite(f).all() and (scale > 0).all()

    q = exqf.quantiles("usep_price", now, steps)
    assert q.shape == (30, len(TAUS))
    assert (np.diff(q, axis=1) >= 0).all() and (q >= 0).all()

    med = ExogenousPoint(exqf, "median").predict("usep_price", now, steps)
    up0 = SpikeUpliftForecast(exqf, clf, alpha=0.0).predict("usep_price", now, steps)
    up1 = SpikeUpliftForecast(exqf, clf, alpha=1.0).predict("usep_price", now, steps)
    up2 = SpikeUpliftForecast(exqf, clf, alpha=2.0).predict("usep_price", now, steps)
    np.testing.assert_allclose(up0, med)
    assert up1[0] == med[0] == up2[0]
    assert (up2 >= up1 - 1e-12).all() and (up1 >= up0 - 1e-12).all()
    assert (up1[1:] > up0[1:]).any()
    np.testing.assert_array_equal(
        SpikeUpliftForecast(exqf, clf, alpha=1.0).predict("reserve_price_CONRESA", now, steps),
        exqf.predict("reserve_price_CONRESA", now, steps),
    )

    prob = clf.predict_proba(now, steps)
    assert prob.shape == (30,) and ((prob >= 0.0) & (prob <= 1.0)).all()
    assert prob[0] in (0.0, 1.0)

    scen = SpikeScenarioForecast(exqf, clf).sample(now, steps, 10, np.random.default_rng(4))
    for c in COLS:
        assert scen[c].shape == (10, 30)
        assert (scen[c][:, 0] == scen[c][0, 0]).all()

    with pytest.raises(ValueError, match="missing required columns"):
        CausalExogenousTable(mkt.drop(columns=["demand_mw"]))
    with pytest.raises(ValueError, match="non-negative"):
        SpikeUpliftForecast(exqf, clf, alpha=-0.1)
    with pytest.raises(ValueError, match="unknown statistic"):
        ExogenousPoint(exqf, "mode")
    with pytest.raises(RuntimeError, match="fit"):
        SpikeClassifier(mkt, fit_end()).predict_proba(now, steps)
    early = pd.Timestamp(mkt["interval_start"].iloc[100])
    with pytest.raises(ValueError, match="too short"):
        clf.predict_proba(early, pd.date_range(early, periods=4, freq="30min"))
