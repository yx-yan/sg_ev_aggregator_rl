from dataclasses import replace
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from test_fleet_env import ETA, START, fake_market, make_sessions, random_episode

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.forecast.quantile import QuantileForecast, QuantilePoint
from sg_ev_rl.scenarios import episodes as E
from sg_ev_rl.scheduling.mpc import RollingMPC, run_mpc
from sg_ev_rl.scheduling.scenario_mpc import ScenarioMPC, solve_scenario_lp
from sg_ev_rl.scheduling.service_lp import ServiceConfig, solve_service_lp
from sg_ev_rl.settlement.report import settle_episode
from sg_ev_rl.sim.fleet_env import EnvConfig, FleetCore

CFG = ServiceConfig(interruptible_load=True)
HISTORY_DAYS = 30


def sessions_at_start(n=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        dwell = rng.uniform(1.0, 12.0)
        kw = float(rng.choice([7.4, 11.0]))
        rows.append((0.0, dwell, kw, ETA * kw * dwell * rng.uniform(0.2, 0.9)))
    return make_sessions(rows)


def episode():
    return E.episode_from_sessions(sessions_at_start(), fake_market(2), START, 1, n_ports=12, fleet_kw=120.0,
                                   scenario_id="t")


def scenarios(ep, k, spread, seed=0):
    rng = np.random.default_rng(seed)
    usep = ep.usep[None, :] * np.exp(spread * rng.standard_normal((k, ep.n_steps)))
    conres = np.maximum(0, ep.contingency_reserve_price[None, :] * (1 + spread * rng.standard_normal((k, ep.n_steps))))
    usep[:, 0], conres[:, 0] = ep.usep[0], ep.contingency_reserve_price[0]
    return usep, conres


def with_prices(ep, usep, conres):
    return replace(ep, usep=usep, contingency_reserve_price=conres)


def test_one_scenario_is_the_deterministic_lp():
    ep = episode()
    lp = solve_service_lp(ep, CFG)
    plan = solve_scenario_lp(ep, ep.usep[None, :], ep.contingency_reserve_price[None, :], CFG)
    assert plan.expected_cost == pytest.approx(lp.total_cost_sgd, rel=1e-8)
    np.testing.assert_allclose(plan.charge0.sum(), lp.charge[:, 0].sum(), rtol=1e-6, atol=1e-8)


def test_identical_scenarios_give_the_deterministic_plan():
    ep = episode()
    lp = solve_service_lp(ep, CFG)
    plan = solve_scenario_lp(ep, np.tile(ep.usep, (5, 1)), np.tile(ep.contingency_reserve_price, (5, 1)), CFG)
    assert plan.expected_cost == pytest.approx(lp.total_cost_sgd, rel=1e-8)
    assert plan.il0.sum() == pytest.approx(lp.il_kw[:, 0].sum(), rel=1e-6, abs=1e-8)


def test_expected_cost_lies_between_clairvoyant_and_open_loop():
    ep = episode()
    usep, conres = scenarios(ep, 6, 0.4)
    plan = solve_scenario_lp(ep, usep, conres, CFG)
    free = np.mean([solve_service_lp(with_prices(ep, usep[k], conres[k]), CFG).total_cost_sgd for k in range(6)])
    open_loop = solve_service_lp(with_prices(ep, usep.mean(axis=0), conres.mean(axis=0)), CFG).total_cost_sgd
    assert free - 1e-9 <= plan.expected_cost <= open_loop + 1e-9  # sharing step 0 costs, recourse helps
    assert plan.expected_cost < open_loop - 1e-6  # the price spread is wide enough for recourse to be worth something


def test_first_step_respects_limits():
    ep = episode()
    usep, conres = scenarios(ep, 4, 0.5, seed=3)
    plan = solve_scenario_lp(ep, usep, conres, CFG)
    cap = ep.p_max * ep.avail[:, 0] * 0.5
    assert (plan.charge0 >= -1e-9).all() and (plan.charge0 <= cap + 1e-9).all()
    assert (plan.il0 * 0.5 <= plan.charge0 + 1e-9).all()


def test_sessions_must_all_start_at_step_zero():
    ep = E.episode_from_sessions(make_sessions([(0.0, 5.0, 7.4, 5.0), (3.0, 8.0, 7.4, 5.0)]), fake_market(2), START, 1,
                                 n_ports=2, fleet_kw=20.0, scenario_id="t")
    with pytest.raises(ValueError, match="first step"):
        solve_scenario_lp(ep, ep.usep[None, :], ep.contingency_reserve_price[None, :], CFG)


@pytest.fixture(scope="module")
def long_market():
    m = fake_market(HISTORY_DAYS + 3, 0)
    m["interval_start"] = m["interval_start"] - timedelta(days=HISTORY_DAYS)
    rng = np.random.default_rng(1)
    m["reserve_price_CONRESA"] = 12 + 8 * rng.random(len(m))
    return m


@pytest.fixture(scope="module")
def qf(long_market):
    return QuantileForecast(long_market, pd.Timestamp(START).tz_localize("Asia/Singapore"), max_rows=1200,
                            origin_stride=8).fit()


def test_scenario_mpc_meets_targets_and_respects_the_perfect_bound(long_market, qf):
    sess = random_episode(n=30, seed=5).sessions.drop(columns=["need_kwh", "truncated"])
    ep = E.episode_from_sessions(sess, long_market, START, 2, n_ports=30, fleet_kw=300.0, scenario_id="s")
    lp = solve_service_lp(ep, CFG)
    mpc = ScenarioMPC(qf, n_scenarios=4, seed=1)
    k = settle_episode(run_mpc(ep, mpc))
    assert k["unmet_kwh"] < 1e-6
    assert k["net_cost_sgd"] >= lp.total_cost_sgd - 1e-6
    assert mpc.stats.solves > 0 and mpc.name == "B4_mpc_scen4_aggregate"
    again = settle_episode(run_mpc(ep, ScenarioMPC(qf, n_scenarios=4, seed=1)))
    assert again["net_cost_sgd"] == k["net_cost_sgd"]  # same seed, same decisions


def test_scenario_mpc_targets_hold_when_every_offer_is_activated(long_market, qf):
    sess = random_episode(n=20, seed=7).sessions.drop(columns=["need_kwh", "truncated"])
    ep = E.episode_from_sessions(sess, long_market, START, 2, n_ports=20, fleet_kw=200.0, scenario_id="s")
    core = run_mpc(ep, ScenarioMPC(qf, n_scenarios=4), EnvConfig(il_activation_prob=1.0), seed=0)
    k = settle_episode(core)
    assert k["il_activations"] > 0 and k["unmet_kwh"] < 1e-6


def test_scenario_mpc_does_not_read_future_prices(long_market, qf):
    sess = random_episode(n=15, seed=9).sessions.drop(columns=["need_kwh", "truncated"])
    ep = E.episode_from_sessions(sess, long_market, START, 1, n_ports=15, fleet_kw=150.0, scenario_id="s")
    # the same episode, but the market after the first decision time is garbage in the forecaster's copy only
    core = FleetCore(ep, seed=0)
    ok = ScenarioMPC(qf, n_scenarios=4, seed=2).plan(core)
    later = long_market.copy()
    now = ep.timestamps[0]
    later.loc[later["interval_start"] > now, ["usep_price", "reserve_price_CONRESA"]] = 1e6
    qf2 = QuantileForecast(later, qf.fit_end, max_rows=1200, origin_stride=8)
    qf2.coef, qf2.rho_time, qf2.rho_cross = qf.coef, qf.rho_time, qf.rho_cross
    other = ScenarioMPC(qf2, n_scenarios=4, seed=2).plan(core)
    for a, b in zip(ok, other, strict=True):
        np.testing.assert_array_equal(a, b)


def test_point_mpc_with_quantile_median_runs(long_market, qf):

    sess = random_episode(n=15, seed=9).sessions.drop(columns=["need_kwh", "truncated"])
    ep = E.episode_from_sessions(sess, long_market, START, 1, n_ports=15, fleet_kw=150.0, scenario_id="s")
    k = settle_episode(run_mpc(ep, RollingMPC(QuantilePoint(qf, "median"))))
    assert k["unmet_kwh"] < 1e-6
    ref = settle_episode(run_mpc(ep, RollingMPC(PriceForecast(long_market, "profile7"))))
    assert abs(k["net_cost_sgd"] / ref["net_cost_sgd"] - 1) < 0.5
