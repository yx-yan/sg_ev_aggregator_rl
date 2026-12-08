"""Full-service environment (V2G, IL, regulation, DR, peak tariff), its benchmarks and the M1/M2/M3 interfaces."""
from dataclasses import replace

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from test_fleet_env import START, random_episode
from test_mpc import market_with_history

from sg_ev_rl.forecast.prices import PriceForecast
from sg_ev_rl.scenarios import episodes as E
from sg_ev_rl.scenarios.requests import RequestConfig, add_requests
from sg_ev_rl.scheduling.service_control import (
    ServiceMPC,
    b1_uncontrolled,
    b2_rules,
    lp_config,
    lp_perfect,
    run_actions,
    run_mpc,
)
from sg_ev_rl.scheduling.service_lp import ServiceConfig, solve_service_lp
from sg_ev_rl.sim.service_env import ServiceCore, ServiceEnv, ServiceEnvConfig, settle_service, uncontrolled_profile

# the fake market's spread is small: a low degradation cost keeps V2G in play; a low cap makes the tariff bind
CFG = ServiceEnvConfig(deg_cost_sgd_per_kwh=0.01, peak_cap_kw_per_port=4.0)
NO_EARLY = RequestConfig(early_prob=0.0, dr_day_prob=1.0)
UNMET_TOL = 1e-4


@pytest.fixture
def market():
    return market_with_history()


def base_episode(market, seed=5):
    s = random_episode(n=40, seed=seed).sessions.drop(columns=["need_kwh", "truncated"])
    s["v2g_capable"] = (s["p_charge_max_kw"] < 20) & (np.arange(len(s)) % 2 == 0)
    s["p_discharge_max_kw"] = np.where(s["v2g_capable"], s["p_charge_max_kw"], 0.0)
    return E.episode_from_sessions(s, market, START, 2, n_ports=40, fleet_kw=400.0, scenario_id="svc")


@pytest.fixture
def ep(market):
    return add_requests(base_episode(market), replace(NO_EARLY, il_call_prob=0.2), seed=1)


def random_policy(seed):
    rng = np.random.default_rng(seed)
    return lambda core: rng.uniform(-1, 1, 4)


def test_requests_are_reproducible_and_early_departures_only_shorten(market):
    base = base_episode(market)
    a, b = add_requests(base, seed=3), add_requests(base, seed=3)
    assert np.array_equal(a.il_call, b.il_call) and np.array_equal(a.reg_signal, b.reg_signal)
    assert np.all(a.avail <= a.avail_declared + 1e-12)
    early = a.sessions["early_departure"].to_numpy(bool)
    assert np.allclose(a.avail[~early], a.avail_declared[~early])
    assert np.all(np.abs(a.reg_signal) <= 1)


def test_gym_interface(ep):
    check_env(ServiceEnv([ep], CFG), skip_render_check=True)


@pytest.mark.parametrize("seed", range(4))
def test_safety_layer_meets_every_on_time_target_and_delivers_every_request(ep, seed):
    core = run_actions(ep, CFG, random_policy(seed))
    k = settle_service(core)
    assert k["unmet_kwh"] < UNMET_TOL
    assert k["il_calls"] > 0 and k["il_reliability"] == pytest.approx(1.0)
    assert k["reg_reliability"] == pytest.approx(1.0, abs=1e-9)
    assert np.all(core.level >= core.l_min - 1e-6) and np.all(core.level <= core.l_max + 1e-6)
    assert np.all(core.schedule >= -1e-12) and np.all(core.discharge >= -1e-12)


def test_penalty_interface_can_miss_targets_and_requests(ep):
    misses = [settle_service(run_actions(ep, replace(CFG, method="M1"), random_policy(s))) for s in range(4)]
    assert max(k["unmet_kwh"] for k in misses) > 1.0
    assert min(k["il_reliability"] for k in misses) < 1.0


def test_uncontrolled_baseline_is_the_dr_baseline_and_earns_no_services(ep):
    core = b1_uncontrolled(ep, CFG)
    assert np.allclose(core.log["energy_kwh"], uncontrolled_profile(ep, CFG.eta_charge))
    k = settle_service(core)
    assert k["dr_value_per_port_day_sgd"] == 0 and k["il_mw"] == 0 and k["reg_mw"] == 0
    assert k["unmet_kwh"] < UNMET_TOL


@pytest.mark.parametrize("variant", ["peak_and_dr", "v2g"])
def test_lp_replay_matches_lp_without_random_requests(market, variant):
    """Replay equals the LP objective; each variant makes sure the path it covers is exercised on any platform."""
    ep = add_requests(base_episode(market), replace(NO_EARLY, il_call_prob=0.0, reg_sd=0.0), seed=2)
    assert ep.dr_event.any()
    cfg = (replace(CFG, peak_cap_kw_per_port=1.0) if variant == "peak_and_dr"  # a cap that always binds
           else replace(CFG, peak=False, deg_cost_sgd_per_kwh=0.0))  # V2G worth using whatever the LP's tie-breaks
    core, res = lp_perfect(ep, cfg)
    k = settle_service(core)
    days = ep.n_steps / 48
    assert k["net_cost_per_port_day_sgd"] * ep.n_ports * days == pytest.approx(res.total_cost_sgd, rel=1e-6)
    assert k["unmet_kwh"] < UNMET_TOL
    if variant == "peak_and_dr":
        assert res.peak_cost_sgd > 0 and res.dr_value_sgd != 0
    else:
        assert res.discharge.sum() > 0


def test_more_services_never_cost_more_in_the_lp(market):
    ep = add_requests(base_episode(market), NO_EARLY, seed=2)
    full = lp_config(CFG, ep.n_ports)
    core = ServiceCore(ep, CFG)
    dr = {"dr_base": core.base, "dr_req": core.dr_req}
    costs = [solve_service_lp(ep, replace(full, v2g=False, regulation=False, interruptible_load=False), **dr),
             solve_service_lp(ep, replace(full, v2g=False, regulation=False), **dr),
             solve_service_lp(ep, replace(full, v2g=False), **dr),
             solve_service_lp(ep, full, **dr)]
    tot = [c.total_cost_sgd for c in costs]
    assert all(b <= a + 1e-6 for a, b in zip(tot, tot[1:], strict=False))


def test_lp_defaults_reproduce_the_original_service_lp(market):
    ep = base_episode(market)
    a = solve_service_lp(ep, ServiceConfig(interruptible_load=True, v2g=True))
    s = ep.sessions.assign(soc_min_pref=0.2)
    b = solve_service_lp(replace(ep, sessions=s), ServiceConfig(interruptible_load=True, v2g=True))
    assert a.total_cost_sgd == pytest.approx(b.total_cost_sgd, rel=1e-9)


@pytest.mark.parametrize("method", ["perfect", "profile7"])
def test_mpc_meets_targets_and_beats_uncontrolled(ep, market, method):
    mpc = ServiceMPC(PriceForecast(market, method, cols=("usep_price", "reserve_price_CONRESA",
                                                         "regulation_price")), CFG)
    k = settle_service(run_mpc(ep, mpc))
    assert k["unmet_kwh"] < UNMET_TOL
    assert k["il_reliability"] == pytest.approx(1.0)
    b1 = settle_service(b1_uncontrolled(ep, CFG))
    assert k["net_cost_per_port_day_sgd"] < b1["net_cost_per_port_day_sgd"]


def test_rules_and_early_departures(market):
    ep = add_requests(base_episode(market), RequestConfig(early_prob=0.5), seed=4)
    for core in (b2_rules(ep, CFG), lp_perfect(ep, CFG)[0]):
        k = settle_service(core)
        assert k["unmet_ontime_kwh"] < UNMET_TOL
        assert k["unmet_kwh"] == pytest.approx(k["unmet_early_kwh"] + k["unmet_ontime_kwh"])


def test_penalty_weights_change_the_reward(ep):
    env = ServiceEnv([ep], replace(CFG, method="M1"))
    env.reset(seed=0, options={"episode": ep})
    env.set_penalties(0.0, 0.0)
    assert env.lam_unmet == 0.0
    env.set_penalties(5.0, 2.0)
    assert (env.lam_unmet, env.lam_short) == (5.0, 2.0)
