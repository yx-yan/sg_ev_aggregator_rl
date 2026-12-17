from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from test_fleet_env import START, fake_market, random_episode
from test_scenario_mpc import CFG, episode, scenarios

from sg_ev_rl.forecast.quantile import QuantileForecast, QuantilePoint
from sg_ev_rl.forecast.spike_scenarios import SpikePool
from sg_ev_rl.scenarios import episodes as E
from sg_ev_rl.scheduling.mpc import RollingMPC, run_mpc
from sg_ev_rl.scheduling.robust_mpc import BudgetMPC, CVaRMPC
from sg_ev_rl.scheduling.scenario_mpc import ScenarioMPC, solve_scenario_lp
from sg_ev_rl.scheduling.service_lp import solve_service_lp
from sg_ev_rl.settlement.report import settle_episode
from sg_ev_rl.sim.fleet_env import FleetCore

HISTORY_DAYS = 30


def cvar_of(costs, alpha):
    """Rockafellar-Uryasev value: min over eta of eta + mean((c - eta)+) / (1 - alpha), at the sample quantiles."""
    return min(e + np.mean(np.maximum(costs - e, 0)) / (1 - alpha) for e in costs)


# ------------------------------------------------------------------------------------------------ CVaR LP
def test_cvar_with_zero_weight_is_the_expected_cost_lp():
    ep = episode()
    usep, conres = scenarios(ep, 5, 0.4)
    a = solve_scenario_lp(ep, usep, conres, CFG)
    b = solve_scenario_lp(ep, usep, conres, CFG, cvar=(0.0, 0.75))
    assert b.objective == pytest.approx(a.objective, rel=1e-9)
    np.testing.assert_allclose(b.charge0, a.charge0, atol=1e-7)


@pytest.mark.parametrize(("lam", "alpha"), [(1.0, 0.5), (0.5, 0.75), (0.3, 0.8)])
def test_cvar_objective_matches_the_scenario_costs_of_the_plan(lam, alpha):
    ep = episode()
    usep, conres = scenarios(ep, 8, 0.5, seed=2)
    plan = solve_scenario_lp(ep, usep, conres, CFG, cvar=(lam, alpha))
    want = (1 - lam) * plan.scenario_costs.mean() + lam * cvar_of(plan.scenario_costs, alpha)
    assert plan.objective == pytest.approx(want, rel=1e-7, abs=1e-9)


def test_cvar_plan_has_a_lighter_tail_and_a_dearer_mean_than_the_expected_cost_plan():
    ep = episode()
    usep, conres = scenarios(ep, 12, 0.6, seed=4)
    exp_plan = solve_scenario_lp(ep, usep, conres, CFG)
    risk = solve_scenario_lp(ep, usep, conres, CFG, cvar=(1.0, 0.75))
    assert cvar_of(risk.scenario_costs, 0.75) <= cvar_of(exp_plan.scenario_costs, 0.75) + 1e-9
    assert risk.scenario_costs.mean() >= exp_plan.scenario_costs.mean() - 1e-9
    assert risk.expected_cost == pytest.approx(risk.scenario_costs.mean())


def test_cvar_charges_early_when_one_scenario_has_a_late_spike():
    ep = episode()
    base = np.tile(ep.usep, (2, 1))
    base[:, 1:] = base[:, 1:].mean()  # flat prices: charging now and later costs the same in scenario 0
    base[1, 8:] *= 8  # scenario 1: from step 8 on, everything is dear
    conres = np.tile(ep.contingency_reserve_price, (2, 1))
    now = solve_scenario_lp(ep, base, conres, CFG, cvar=(1.0, 0.5)).charge0.sum()
    mean_ = solve_scenario_lp(ep, base, conres, CFG).charge0.sum()
    assert now >= mean_ - 1e-9


def test_cvar_arguments_are_checked():
    ep = episode()
    with pytest.raises(ValueError, match="cvar"):
        solve_scenario_lp(ep, ep.usep[None, :], ep.contingency_reserve_price[None, :], CFG, cvar=(0.5, 1.0))
    with pytest.raises(ValueError, match="budget"):
        solve_scenario_lp(ep, np.tile(ep.usep, (2, 1)), np.tile(ep.contingency_reserve_price, (2, 1)), CFG,
                          budget=(2.0, np.zeros(ep.n_steps)))


# ---------------------------------------------------------------------------------------------- budget LP
def worst_case_premium(delta, fleet_kwh, gamma):
    """max over z in [0,1]^T, sum z <= gamma of sum_t delta_t X_t z_t / 1000 (greedy on the largest terms)."""
    terms = np.sort(delta * fleet_kwh / 1000)[::-1]
    whole = int(np.floor(gamma))
    return terms[:whole].sum() + (gamma - whole) * (terms[whole] if whole < len(terms) else 0.0)


def test_budget_zero_or_flat_delta_zero_is_the_deterministic_lp():
    ep = episode()
    lp = solve_service_lp(ep, CFG)
    for budget in ((0.0, np.full(ep.n_steps, 30.0)), (5.0, np.zeros(ep.n_steps))):
        plan = solve_scenario_lp(ep, ep.usep[None, :], ep.contingency_reserve_price[None, :], CFG, budget=budget)
        assert plan.objective == pytest.approx(lp.total_cost_sgd, rel=1e-8)
        assert plan.expected_cost == pytest.approx(lp.total_cost_sgd, rel=1e-8)


@pytest.mark.parametrize("gamma", [1.0, 2.5, 6.0])
def test_budget_objective_is_nominal_cost_plus_the_worst_case_premium(gamma):
    ep = episode()
    rng = np.random.default_rng(5)
    delta = rng.uniform(5, 60, ep.n_steps)
    delta[0] = 0.0
    plan = solve_scenario_lp(ep, ep.usep[None, :], ep.contingency_reserve_price[None, :], CFG, budget=(gamma, delta))
    premium = worst_case_premium(delta, plan.fleet_charge, gamma)
    assert plan.objective == pytest.approx(plan.expected_cost + premium, rel=1e-7)
    lp = solve_service_lp(ep, CFG)
    assert plan.expected_cost >= lp.total_cost_sgd - 1e-9  # hedging cannot beat the nominal optimum on nominal prices
    assert plan.objective >= lp.total_cost_sgd - 1e-9


def test_budget_moves_charge_out_of_the_uncertain_slot():
    ep = episode()
    usep = np.full((1, ep.n_steps), 100.0)
    usep[0, 4:8] = 80.0  # the nominal optimum charges in steps 4..7
    conres = np.zeros((1, ep.n_steps))
    delta = np.zeros(ep.n_steps)
    delta[4:8] = 200.0  # but those are the steps that may spike
    nominal = solve_scenario_lp(ep, usep, conres, CFG)
    robust = solve_scenario_lp(ep, usep, conres, CFG, budget=(2.0, delta))
    assert robust.fleet_charge[4:8].sum() < nominal.fleet_charge[4:8].sum() - 1e-6
    assert robust.fleet_charge.sum() == pytest.approx(nominal.fleet_charge.sum(), rel=1e-7)  # same energy delivered


# ----------------------------------------------------------------------------------------- controllers
@pytest.fixture(scope="module")
def long_market():
    m = fake_market(HISTORY_DAYS + 3, 0)
    m["interval_start"] = m["interval_start"] - timedelta(days=HISTORY_DAYS)
    rng = np.random.default_rng(1)
    m["reserve_price_CONRESA"] = 12 + 8 * rng.random(len(m))
    spike = rng.random(len(m)) < 0.02
    m.loc[spike, "usep_price"] *= 6  # some spikes for the pool
    return m


@pytest.fixture(scope="module")
def qf(long_market):
    return QuantileForecast(long_market, pd.Timestamp(START).tz_localize("Asia/Singapore"), max_rows=1200,
                            origin_stride=8).fit()


@pytest.fixture(scope="module")
def pool(qf):
    return SpikePool.from_forecast(qf)


def small_episode(long_market, n=20, seed=5, days=2):
    sess = random_episode(n=n, seed=seed).sessions.drop(columns=["need_kwh", "truncated"])
    return E.episode_from_sessions(sess, long_market, START, days, n_ports=n, fleet_kw=10.0 * n, scenario_id="s")


def test_cvar_mpc_without_risk_is_the_scenario_mpc(long_market, qf, pool):
    ep = small_episode(long_market, 15, 9, 1)
    a = settle_episode(run_mpc(ep, ScenarioMPC(qf, n_scenarios=4, seed=1)))
    b = settle_episode(run_mpc(ep, CVaRMPC(qf, pool, 4, lam=0.0, rate_scale=0.0, seed=1)))
    assert b["net_cost_sgd"] == pytest.approx(a["net_cost_sgd"], rel=1e-9)


def test_budget_mpc_with_zero_budget_is_the_qr_median_mpc(long_market, qf):
    ep = small_episode(long_market, 15, 9, 1)
    a = settle_episode(run_mpc(ep, RollingMPC(QuantilePoint(qf, "median"))))
    b = settle_episode(run_mpc(ep, BudgetMPC(qf, gamma=0.0)))
    assert b["net_cost_sgd"] == pytest.approx(a["net_cost_sgd"], rel=1e-9)


@pytest.mark.parametrize("make", [
    lambda qf, pool: CVaRMPC(qf, pool, 6, lam=0.6, alpha=0.75, rate_scale=1.0, seed=1),
    lambda qf, pool: BudgetMPC(qf, gamma=4.0, q_hi="q90"),
])
def test_robust_mpc_meets_targets_respects_the_perfect_bound_and_is_deterministic(long_market, qf, pool, make):
    ep = small_episode(long_market)
    lp = solve_service_lp(ep, CFG)
    mpc = make(qf, pool)
    k = settle_episode(run_mpc(ep, mpc))
    assert k["unmet_kwh"] < 1e-6
    assert k["net_cost_sgd"] >= lp.total_cost_sgd - 1e-6
    assert mpc.stats.solves > 0 and mpc.name.startswith("B5_") and mpc.name.endswith("_aggregate")
    assert settle_episode(run_mpc(ep, make(qf, pool)))["net_cost_sgd"] == k["net_cost_sgd"]


@pytest.mark.parametrize("make", [
    lambda qf, pool: CVaRMPC(qf, pool, 4, lam=0.5, rate_scale=2.0, seed=2),
    lambda qf, pool: BudgetMPC(qf, gamma=3.0, q_hi="q98"),
])
def test_robust_mpc_does_not_read_future_prices(long_market, qf, pool, make):
    ep = small_episode(long_market, 15, 9, 1)
    core = FleetCore(ep, seed=0)
    ok = make(qf, pool).plan(core)
    later = long_market.copy()
    now = ep.timestamps[0]
    later.loc[later["interval_start"] > now, ["usep_price", "reserve_price_CONRESA"]] = 1e6
    qf2 = QuantileForecast(later, qf.fit_end, max_rows=1200, origin_stride=8)
    qf2.coef, qf2.rho_time, qf2.rho_cross = qf.coef, qf.rho_time, qf.rho_cross
    other = make(qf2, pool).plan(core)
    for a, b in zip(ok, other, strict=True):
        np.testing.assert_array_equal(a, b)


def test_robust_mpc_arguments_are_checked(qf):
    with pytest.raises(ValueError, match="pool"):
        CVaRMPC(qf, None, 4, rate_scale=1.0)
    with pytest.raises(ValueError, match="q_hi"):
        BudgetMPC(qf, q_hi="q50")
