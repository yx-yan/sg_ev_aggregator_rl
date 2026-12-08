"""V2G + degradation scenario: environment accounting, LP replay and the per-EV rolling MPC."""
from dataclasses import replace

import numpy as np
import pytest
from test_fleet_env import START, random_episode
from test_mpc import market_with_history

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.scenarios import episodes as E
from sg_ev_rl.scheduling import fleet_rules as R
from sg_ev_rl.scheduling.mpc import RollingMPC, run_mpc
from sg_ev_rl.scheduling.service_lp import ServiceConfig, solve_service_lp
from sg_ev_rl.settlement.report import settle_episode
from sg_ev_rl.sim.fleet_env import EnvConfig, FleetCore

# the fake market's daily spread is small, so a low degradation cost keeps V2G worth using in the tests
DEG = 0.01
V2G_IL = ServiceConfig(interruptible_load=True, v2g=True, deg_cost_sgd_per_kwh=DEG)
CFG = EnvConfig(deg_cost_sgd_per_kwh=DEG)
UNMET_TOL = 1e-4  # kWh, rounding in the rolling re-plans


@pytest.fixture
def market():
    return market_with_history()


@pytest.fixture
def ep(market):
    s = random_episode(n=40, seed=5).sessions.drop(columns=["need_kwh", "truncated"])
    s["v2g_capable"] = (s["p_charge_max_kw"] < 20) & (np.arange(len(s)) % 2 == 0)
    s["p_discharge_max_kw"] = np.where(s["v2g_capable"], s["p_charge_max_kw"], 0.0)
    return E.episode_from_sessions(s, market, START, 2, n_ports=40, fleet_kw=400.0, scenario_id="v2g")


def test_lp_replay_matches_lp_cost(ep):
    lp = solve_service_lp(ep, V2G_IL)
    assert lp.discharge.sum() > 0
    core = FleetCore(ep, CFG)
    while not core.done:
        t = core.t
        core.step_schedule(lp.charge[:, t], lp.il_kw[:, t], lp.discharge[:, t])
    k = settle_episode(core)
    assert k["net_cost_sgd"] == pytest.approx(lp.total_cost_sgd, rel=1e-6)
    assert k["deg_cost_sgd"] == pytest.approx(lp.degradation_sgd, rel=1e-6)
    assert k["unmet_kwh"] < UNMET_TOL
    assert k["v2g_efc_per_v2g_session"] > 0
    assert k["min_net_kw"] < k["peak_kw"]


def test_v2g_never_costs_more_than_charge_only_and_prohibitive_degradation_switches_it_off(ep):
    charge_only = solve_service_lp(ep, ServiceConfig(interruptible_load=True))
    v2g = solve_service_lp(ep, V2G_IL)
    assert v2g.total_cost_sgd <= charge_only.total_cost_sgd + 1e-6
    off = solve_service_lp(ep, replace(V2G_IL, deg_cost_sgd_per_kwh=100.0))
    assert off.discharge.sum() < 1e-6
    assert off.total_cost_sgd == pytest.approx(charge_only.total_cost_sgd, rel=1e-6)


def test_per_ev_v2g_mpc_with_perfect_prices_matches_lp(ep, market):
    lp = solve_service_lp(ep, V2G_IL)
    mpc = RollingMPC(PriceForecast(market, "perfect"), "per_ev", v2g=True)
    k = settle_episode(run_mpc(ep, mpc, CFG))
    assert mpc.name == "B4_mpc_perfect_per_ev_v2g"
    assert k["net_cost_sgd"] == pytest.approx(lp.total_cost_sgd, rel=1e-6)
    assert k["unmet_kwh"] < UNMET_TOL


def test_forecast_v2g_mpc_meets_targets_and_respects_bound(ep, market):
    lp = solve_service_lp(ep, V2G_IL)
    k = settle_episode(run_mpc(ep, RollingMPC(PriceForecast(market, "profile7"), "per_ev", v2g=True), CFG))
    assert k["unmet_kwh"] < UNMET_TOL
    assert k["net_cost_sgd"] >= lp.total_cost_sgd - 1e-6


def test_v2g_targets_hold_when_every_il_offer_is_activated(ep, market):
    mpc = RollingMPC(PriceForecast(market, "profile7"), "per_ev", v2g=True)
    k = settle_episode(run_mpc(ep, mpc, replace(CFG, il_activation_prob=1.0), seed=0))
    assert k["il_activations"] > 0
    assert k["unmet_kwh"] < UNMET_TOL


def test_v2g_needs_per_ev_control(market):
    with pytest.raises(ValueError):
        RollingMPC(PriceForecast(market, "perfect"), "aggregate", v2g=True)


def test_env_rejects_discharge_from_non_v2g_ev_and_below_floor(ep):
    core = FleetCore(ep, EnvConfig())
    while not (core.avail[:, core.t] > 0).any():
        core.step_schedule(np.zeros(len(ep.sessions)))
    on = np.flatnonzero(core.avail[:, core.t] > 0)
    non = [i for i in on if core.p_dis[i] == 0]
    if non:
        d = np.zeros(len(ep.sessions))
        d[non[0]] = 0.1
        with pytest.raises(ValueError):
            core.step_schedule(np.zeros(len(ep.sessions)), discharge=d)
    # an EV at its floor cannot discharge: soc_min above every arrival level makes the floor the arrival level
    core = FleetCore(ep, EnvConfig(soc_min=0.99))
    v = np.flatnonzero((ep.avail[:, 0] >= 0) & (core.p_dis > 0))[0]
    while core.avail[v, core.t] == 0:
        core.step_schedule(np.zeros(len(ep.sessions)))
    d = np.zeros(len(ep.sessions))
    d[v] = 0.5
    with pytest.raises(ValueError):
        core.step_schedule(np.zeros(len(ep.sessions)), discharge=d)


def test_charge_only_runs_have_no_v2g_or_degradation(ep):
    k = settle_episode(R.run(ep, R.Uncontrolled(), il_share=1.0))
    assert k["deg_cost_sgd"] == 0 and k["v2g_export_kwh"] == 0
    assert k["net_cost_sgd"] == pytest.approx(k["energy_cost_sgd"] - k["il_revenue_sgd"])
